"""Pinned-Megatron CPU smoke through actual ActionTrainCallback methods.

Synthetic batches and fake optimizer audit; not real 180B/GPU/EP validation.
"""
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'unit'))
from test_stage4_callback_bridge import OptimizerAudit, consume, make
from qwen_sft.megatron.callbacks import ActionTrainCallback
from tools.flash_next_stage4_callback import _ResearchBridge
import qwen_sft.megatron.callbacks as native_callbacks


def main():
    with TemporaryDirectory() as temp:
        reader, loader, session, fixture, _, context = make(temp)
        callback = ActionTrainCallback(fixture.runtime, Path(temp), None,
                                       loss_reports=[], auxiliary_reports=[],
                                       memory_diagnostic=True, flash_mfu_interval=1)
        bridge = _ResearchBridge(session, callback, native_callbacks)
        callback._no_save_research_bridge = bridge
        context.model = [torch.nn.Module()]
        with patch('torch.distributed.get_rank', return_value=0), \
             patch('torch.distributed.get_world_size', return_value=1), \
             patch('torch.cuda.synchronize', return_value=None):
            callback.on_train_start(context)
            callback._cpu_optimizer_audit = OptimizerAudit()
            callback.router_metrics_interval = 1
            callback._router_topk = {name: 10 for name in [*(f'trunk.{i}' for i in range(48)), 'mtp.0']}
            callback.router_trace = Path(temp) / 'router.jsonl'
            callback.on_train_step_start(context)
            consume(session, callback)
            callback.on_train_step_end(context)
            assert loader.iteration == 1
            context.train_state.iteration = 1
            callback.on_train_end(context)
            trace = Path(temp) / 'trace/dp_rank_00000.jsonl'
            rows = [json.loads(line) for line in trace.read_text().splitlines()]
            assert len(rows) == 3 and all(row['flash_mfu']['status'] == 'INCOMPLETE' for row in rows)
            timing = json.loads((Path(temp) / 'research_step_wallclock/rank_00000.json').read_text())
            assert (timing['status'] == 'INCOMPLETE' and timing['completed_updates'] == 1
                    and timing['records'][0]['end_boundary'] == 'train_end_entry'
                    and timing['records'][0]['local_elapsed_ns'] > 0
                    and not timing['gpu_completion']['cuda_synchronize_required'])
            assert not any('private-' in file.read_text() for file in Path(temp).rglob('*.json*'))
        session.close()
        assert reader.closed
    print(json.dumps({'status': 'PASS', 'scope': 'pinned ActionTrainCallback synthetic CPU lifecycle'}))


if __name__ == '__main__':
    main()
