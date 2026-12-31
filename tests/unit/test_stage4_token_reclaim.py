"""CPU contracts only; no claim of full-model correctness or performance."""
import ast
import hashlib
import json
import os
from pathlib import Path
import stat
import sys
import tempfile
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch
import torch

from qwen_sft.megatron.flash_next.memory_diagnostic import MemoryDiagnostic
from tools import flash_next_stage4_token_reclaim as impl

SOURCE = Path('/tmp/qwen4-kickoff-megatron/megatron/core/distributed/finalize_model_grads.py')


class Token:
    dtype=torch.int32
    device=SimpleNamespace(type='cuda')
    def __init__(self, value): self.value=torch.tensor(value,dtype=torch.int32)
    def numel(self): return 1


class ReclaimTest(unittest.TestCase):
    def harness(self, tmp):
        text=SOURCE.read_text()
        self.assertEqual(hashlib.sha256(text.encode()).hexdigest(),impl.PINNED)
        tree=ast.parse(text)
        fn=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='finalize_model_grads')
        body=ast.get_source_segment(text,fn)
        source='from __future__ import annotations\nfrom _token_reclaim_cpu_scope import *\n'+body+'\n'
        path=Path(tmp)/'finalizer.py';path.write_text(source)
        self.addCleanup(patch.stopall)
        patch.object(impl,'PINNED',hashlib.sha256(source.encode()).hexdigest()).start()
        calls=[];group=object()
        class CUDA:
            def synchronize(self):calls.append('sync')
            def empty_cache(self):calls.append('empty_cache')
            def mem_get_info(self):return (20,100)
            def memory_allocated(self):return 30
            def memory_reserved(self):return 40
            def memory_stats(self):return {'active_bytes.all.current':30,'inactive_split_bytes.all.current':3,'num_alloc_retries':2,'num_ooms':0}
        class Dist:
            def is_initialized(self):return True
            def get_world_size(self):return 16
            def get_backend(self,g):return 'nccl'
            def get_process_group_ranks(self,g):return list(range(16))
            def broadcast(self,value,*,src,group):calls.append('broadcast')
            def all_reduce(self,value,*,group):calls.append('all_reduce');value.value.mul_(2)
        fake_torch=SimpleNamespace(cuda=CUDA(),distributed=Dist(),int32=torch.int32,
                                   clamp=lambda token,min:torch.clamp(token.value,min=min))
        config=SimpleNamespace(timers=None,gtp_weight_remat_size=1,expert_gtp_weight_remat_size=1,
            calculate_per_token_loss=True,moe_router_enable_expert_bias=False,moe_router_load_balancing_type='none')
        class FakeFSDP:pass
        class Model(FakeFSDP):
            def __init__(self):
                self.grad=12.0
                self.module=SimpleNamespace(context=SimpleNamespace(post_backward=lambda:calls.append('post_backward')))
            def finish_grad_sync(self,**kwargs):calls.append('finish_grad_sync')
            def scale_gradients(self,scale):calls.append('scale');self.grad*=float(scale)
        def hook(name):
            return lambda *args,**kwargs:calls.append(name)
        scope=ModuleType('_token_reclaim_cpu_scope')
        values={'get_model_config':lambda _:config,'FullyShardedDataParallelV2':FakeFSDP,
                'torch':fake_torch,'get_pp_last_rank':lambda _group:0}
        for name in ('_allreduce_conditional_embedding_grads','_allreduce_non_tensor_model_parallel_grads',
                     '_allreduce_replicated_grads_over_gtp_remat_group','_allreduce_word_embedding_grads',
                     '_allreduce_position_embedding_grads','reset_model_temporary_tensors'):
            values[name]=hook(name)
        for name,val in values.items():setattr(scope,name,val)
        scope.__all__=list(values)
        fake_core=ModuleType('megatron.core')
        fake_core.parallel_state=SimpleNamespace(get_data_parallel_group=lambda **kwargs:group)
        patch.dict(sys.modules,{'_token_reclaim_cpu_scope':scope,'megatron.core':fake_core}).start()
        module=ModuleType('fake_finalizer');module.__file__=str(path);module.__package__=''
        exec(compile(source,str(path),'exec'),module.__dict__)
        diag=MemoryDiagnostic(output=Path(tmp)/'training',init=Path(tmp),proof=Path(tmp)/'proof',stop_step=1,local_output=True)
        boundary=impl.Boundary(diagnostic=diag,variant='B',steps=1,torch_api=fake_torch,rank=0)
        pg=SimpleNamespace(tp=object(),pp=object(),embd=None,pos_embd=None,dp_cp=group)
        return calls,Model,module,boundary,pg,fake_torch,diag

    def test_pinned_finalizer_preserves_math_and_order_and_logs_private(self):
        with tempfile.TemporaryDirectory(dir='/tmp') as temp:
            calls,Model,module,boundary,pg,_,_=self.harness(temp)
            before=Model();module.finalize_model_grads([before],Token(3),pg_collection=pg,force_all_reduce=True)
            original=list(calls);calls.clear()
            after=Model();candidate=impl.isolated_function(module,boundary)
            candidate([after],Token(3),pg_collection=pg,force_all_reduce=True)
            self.assertEqual([c for c in calls if c not in ('sync','empty_cache')],original)
            self.assertEqual(before.grad,after.grad)
            self.assertLess(calls.index('broadcast'),calls.index('empty_cache'))
            self.assertLess(calls.index('empty_cache'),calls.index('all_reduce'))
            self.assertLess(calls.index('all_reduce'),calls.index('scale'))
            boundary.close()
            path=Path(temp)/'research_token_reclaim/rank_00000.jsonl'
            self.assertEqual(stat.S_IMODE(path.stat().st_mode),0o600)
            self.assertEqual(stat.S_IMODE(path.parent.stat().st_mode),0o700)
            rows=[json.loads(line) for line in path.read_text().splitlines()]
            self.assertEqual([row['status'] for row in rows],['PASS','COMPLETE'])
            self.assertEqual(rows[1]['type'],'TIMING_TRAILER')
            self.assertGreaterEqual(rows[1]['records'][0]['boundary_through_record_write_ns'],rows[0]['empty_cache_ns'])
            self.assertEqual(rows[0]['before']['reserved'],40)
            self.assertEqual(rows[0]['after_cache']['allocated'],30)

    def test_failure_is_logged_and_never_scales_gradient(self):
        with tempfile.TemporaryDirectory(dir='/tmp') as temp:
            calls,Model,module,boundary,pg,fake,_=self.harness(temp)
            def fail(*args,**kwargs):raise RuntimeError('private input should not be logged')
            fake.distributed.all_reduce=fail
            with patch('tools.flash_next_stage4_safe_diagnostics.write_private_traceback'):
                with self.assertRaisesRegex(RuntimeError,'private input'):impl.isolated_function(module,boundary)([Model()],Token(3),pg_collection=pg)
            self.assertNotIn('scale',calls)
            boundary.close(); text=(Path(temp)/'research_token_reclaim/rank_00000.jsonl').read_text()
            self.assertNotIn('private input',text)
            self.assertEqual(json.loads(text.splitlines()[0])['status'],'FAIL')

    def test_source_drift_group_identity_and_unguarded_rejected(self):
        with tempfile.TemporaryDirectory(dir='/tmp') as temp:
            calls,Model,module,boundary,pg,_,diag=self.harness(temp)
            module.__file__=str(Path(temp)/'changed.py');Path(module.__file__).write_text('def finalize_model_grads(): pass\n')
            with self.assertRaisesRegex(ValueError,'source differs'):impl.isolated_function(module,boundary)
            with self.assertRaisesRegex(RuntimeError,'identity rejected'):boundary(Token(3),object(),pg)
            self.assertNotIn('all_reduce',calls);boundary.close()
            bad=MemoryDiagnostic(output=diag.output,init=diag.init,proof=diag.proof,stop_step=1,local_output=False)
            with self.assertRaises(ValueError):impl.Boundary(diagnostic=bad,variant='B',steps=1,torch_api=None,rank=0)
            with self.assertRaises(ValueError):impl.Boundary(diagnostic=diag,variant='A_prime',steps=1,torch_api=None,rank=0)

    def test_installer_binds_actual_config_and_restores(self):
        with tempfile.TemporaryDirectory(dir='/tmp') as temp:
            calls,Model,module,boundary,pg,fake,diag=self.harness(temp)
            boundary.close()
            # Fresh unique rank file for this independent install.
            (Path(temp)/'research_token_reclaim/rank_00000.jsonl').unlink()
            step=lambda *args,**kwargs:'ok'
            train=SimpleNamespace(train_step=step,finalize_model_grads=module.finalize_model_grads)
            with impl.token_reclaim_scope(train,diagnostic=diag,variant='B',steps=1,torch_api=fake,rank=0,finalizer_module=module):
                with self.assertRaisesRegex(RuntimeError,'not bound'):train.train_step(config=SimpleNamespace(finalize_model_grads_func=module.finalize_model_grads))
                self.assertEqual(train.train_step(config=SimpleNamespace(finalize_model_grads_func=train.finalize_model_grads)),'ok')
                train.finalize_model_grads([Model()],Token(3),pg_collection=pg)
            self.assertIs(train.train_step,step)
            self.assertIs(train.finalize_model_grads,module.finalize_model_grads)

    def test_installer_rejects_missing_boundary_on_nominal_exit(self):
        with tempfile.TemporaryDirectory(dir='/tmp') as temp:
            _,_,module,boundary,_,fake,diag=self.harness(temp)
            boundary.close();(Path(temp)/'research_token_reclaim/rank_00000.jsonl').unlink()
            step=lambda *args,**kwargs:'ok'
            train=SimpleNamespace(train_step=step,finalize_model_grads=module.finalize_model_grads)
            with self.assertRaisesRegex(RuntimeError,'boundary count'):
                with impl.token_reclaim_scope(train,diagnostic=diag,variant='B',steps=1,torch_api=fake,rank=0,finalizer_module=module):
                    pass
            self.assertIs(train.train_step,step)
            self.assertEqual(json.loads((Path(temp)/'research_token_reclaim/rank_00000.jsonl').read_text().splitlines()[-1])['status'],'INCOMPLETE')

    def test_private_directory_rejects_symlink_and_public_permissions(self):
        with tempfile.TemporaryDirectory(dir='/tmp') as temp:
            output=Path(temp)/'training'
            os.chmod(temp,0o755)
            with self.assertRaises(ValueError):impl._private_directory(output)
            os.chmod(temp,0o700)
            os.symlink('/tmp',Path(temp)/'research_token_reclaim')
            with self.assertRaises(OSError):impl._private_directory(output)

if __name__=='__main__':unittest.main()
