"""Pinned native callback, two 2K/3K repeated synthetic CPU updates only."""
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'unit'))
from test_stage4_callback_bridge import OptimizerAudit,consume,make,fetch
from test_stage4_three_k_callback import make_loader
from qwen_sft.megatron.callbacks import ActionTrainCallback
from tools.flash_next_stage4_callback import _validate_native_callback_binding
from tools.flash_next_stage4_three_k_callback import ThreeKResearchBridge
from tools.flash_next_stage4_three_k_launch_binding import ThreeKResearchBinding
from qwen_sft.megatron.flash_next.three_k_qsa_model_observer import ThreeKQSAModelObserver
from qwen_sft.megatron.flash_next.three_k_qsa_admission import check_staged_batches
from qwen_sft.megatron.flash_next import qsa_native
from stage4_three_k_qsa_observer_cpu import make as make_qsa_model
import qwen_sft.megatron.callbacks as native_callbacks


def run(variant, accumulation=None):
    with TemporaryDirectory() as temp:
        reader,_,old_session,fixture,_,context=make(temp)
        loader,session,_=make_loader(variant,max_updates=2,accumulation=accumulation)
        fixture.runtime.loader=loader;fixture.runtime.update_buffer=session.buffer
        callback=ActionTrainCallback(fixture.runtime,Path(temp),None,loss_reports=[],auxiliary_reports=[],
                                     memory_diagnostic=True,flash_mfu_interval=1)
        _validate_native_callback_binding(callback,native_callbacks)
        model,_=make_qsa_model(variant)
        observer=ThreeKQSAModelObserver(model,loader)
        research=ThreeKResearchBinding(0,'a'*64,'b'*64,variant,loader.physical,2,'c'*64)
        bridge=ThreeKResearchBridge(session,callback,native_callbacks,observer,research)
        callback._no_save_research_bridge=bridge
        wrapper=torch.nn.Module();wrapper.add_module('module',model);context.model=[wrapper]
        def model_gate(_session,checked,*,device):
            assert checked.observe().physical_tokens==loader.physical
        def update_gate(current,checked,*,device):
            model_gate(current,checked,device=device)
            check_staged_batches(current.buffer.batches,accumulation=loader.grad_accumulation)
        with patch('torch.distributed.get_rank',return_value=0), \
             patch('torch.distributed.get_world_size',return_value=1), \
             patch('torch.cuda.synchronize',return_value=None), \
             patch('tools.flash_next_stage4_three_k_callback.preflight_observed_model',side_effect=model_gate), \
             patch('tools.flash_next_stage4_three_k_callback.preflight_observed_update',side_effect=update_gate), \
             patch('tools.flash_next_stage4_real_data_audit.check_occurrence',return_value=SimpleNamespace(batch=fetch(None))), \
             patch('qwen_sft.data.action58._batch_trace',return_value={'sequence_length':400}):
            callback.on_train_start(context)
            callback._cpu_optimizer_audit=OptimizerAudit();callback.router_metrics_interval=1
            callback._router_topk={name:10 for name in [*(f'trunk.{i}' for i in range(48)),'mtp.0']}
            callback.router_trace=Path(temp)/'router.jsonl'
            for iteration in range(2):
                callback.on_train_step_start(context);consume(session,callback);callback.on_train_step_end(context)
                assert loader.iteration==iteration+1
                context.train_state.iteration=iteration+1
            callback.on_train_end(context)
            trace=Path(temp)/'trace/dp_rank_00000.jsonl'
            rows=[json.loads(line) for line in trace.read_text().splitlines()]
            assert len(rows)==2*loader.grad_accumulation
            assert all(row['physical_sequence_length']==loader.physical and row['flash_mfu']['status']=='INCOMPLETE' for row in rows)
            costs=[json.loads(line) for line in (Path(temp)/'research_staging_cost/rank_00000.jsonl').read_text().splitlines()]
            assert len(costs)==2 and all(cost['fetch_calls']>0 and cost['microbatches']==loader.grad_accumulation
                                         and cost['process_read_bytes_delta']>=0 for cost in costs)
            timing=json.loads((Path(temp)/'research_step_wallclock/rank_00000.json').read_text())
            assert timing['status']=='INCOMPLETE' and timing['completed_updates']==2
            assert not any('synthetic' in f.read_text() for f in Path(temp).rglob('*.json*'))
        session.close();old_session.close();assert reader.closed


def main():
    os.environ['QWEN_FLASH_QSA_DENSE_IMPLICIT']='0';qsa_native._DENSE_MODE=None
    run('A_prime');run('B');run('B',accumulation=4)
    print(json.dumps({'status':'PASS','scope':'pinned native callback synthetic 2K/GA4 and 3K/GA2/GA4 CPU lifecycle'}))

if __name__=='__main__':main()
