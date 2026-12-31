"""Synthetic composition/cleanup tests; not a trainer or GPU launch."""
from contextlib import contextmanager
from pathlib import Path
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import torch.distributed as dist
import torch.multiprocessing as mp
from tools.flash_next_stage4_three_k_entry import three_k_research_entry
from tools.flash_next_stage4_three_k_launch_binding import SameDataLedger

class EntryTest(unittest.TestCase):
    def execute(self,*,bad_manifest=False,bad_init=False,bad_body=False):
        actions=[];votes=[];base=SimpleNamespace(abort=lambda:actions.append('base_abort'))
        runtime=SimpleNamespace(loader=base,update_buffer=None,close=lambda:actions.append('close'))
        settings=SimpleNamespace(gradient_accumulation=lambda world: 2 if world==16 else 0);source=SimpleNamespace(data=SimpleNamespace(precompute_mrope=False));binding=object();callback=object();loader=object()
        session=SimpleNamespace(buffer=SimpleNamespace(device='cpu'),abort=lambda:actions.append('session_abort'))
        ids=('a'*64,'b'*64)
        def manifest_factory(got):
            self.assertEqual(got,ids)
            manifest={'node_plan_ids':list(ids),'variant':'B','steps':1}
            if bad_manifest:manifest['steps']=2
            return manifest,dict(manifest),'c'*64
        @contextmanager
        def scope(*args,**kwargs):
            self.assertIs(args[0],callback);self.assertIs(args[1],session)
            yield 'bridge'
        def init(*args,**kwargs):
            if bad_init:raise ValueError('private')
            return loader
        with patch('torch.distributed.is_initialized',return_value=True), \
             patch('torch.distributed.get_world_size',return_value=16), \
             patch('torch.distributed.get_rank',return_value=0), \
             patch('tools.flash_next_stage4_three_k_entry._world_vote',side_effect=lambda failed:votes.append(failed) or not failed), \
             patch('tools.flash_next_stage4_three_k_entry.source_settings_for_3k_variant',return_value=source), \
             patch('tools.flash_next_stage4_three_k_entry.prepare_three_k_binding',return_value=binding), \
             patch('tools.flash_next_stage4_three_k_entry.coordinate_three_k_plan_ids',return_value=ids), \
             patch('tools.flash_next_stage4_three_k_entry.ThreeKNoSaveLoader',side_effect=init), \
             patch('tools.flash_next_stage4_three_k_entry.NoSaveReplaySession',return_value=session), \
             patch('tools.flash_next_stage4_three_k_entry._require_unwrapped_model'), \
             patch('tools.flash_next_stage4_three_k_entry.create_world16_model_observer',return_value='observer'), \
             patch('tools.flash_next_stage4_three_k_entry.validate_three_k_launcher_binding',return_value='token'), \
             patch('tools.flash_next_stage4_three_k_entry.three_k_callback_scope',side_effect=scope):
            def run():
                with three_k_research_entry(runtime=runtime,source_settings=source,train_settings=settings,variant='B',
                    node_group=None,dp_group=None,reduction_device='cpu',steps=1,ledger=SameDataLedger(),
                    manifest_factory=manifest_factory,verify_private_evidence=lambda *_:True,
                    callback_factory=lambda _:callback,diagnostic=None,
                    config=SimpleNamespace(data=SimpleNamespace(dataset=SimpleNamespace(settings=settings))),
                    training=None,dcp=None,callbacks_module=None,on_progress=lambda *a:None,prewrap_model=object()) as values:
                    self.assertEqual(values,(callback,session,'bridge'))
                    actions.append(('votes_before_exit',len(votes)))
                    if bad_body:
                        votes_at_error=len(votes)
                        try:raise ValueError('private training exception')
                        finally:actions.append(('votes_at_error',votes_at_error))
            if bad_manifest or bad_init or bad_body:
                with self.assertRaisesRegex(RuntimeError,'research entry failed'):run()
            else:run()
        self.assertIn('close',actions)
        self.assertIs(runtime.loader,base)
        self.assertIsNone(runtime.update_buffer)
        self.assertIn('base_abort' if bad_init else 'session_abort',actions)
        if bad_body:
            self.assertEqual(len(votes),next(value[1] for value in actions if isinstance(value,tuple) and value[0]=='votes_at_error'))
        elif not bad_init and not bad_manifest:
            self.assertEqual(len(votes),1+next(value[1] for value in actions if isinstance(value,tuple) and value[0]=='votes_before_exit'))
    def test_success_and_fail_closed_phases(self):
        self.execute();self.execute(bad_manifest=True);self.execute(bad_init=True);self.execute(bad_body=True)

    def test_gloo_failure_exits_without_peer_cleanup_vote(self):
        with tempfile.TemporaryDirectory(dir='/tmp') as temp:
            mp.spawn(_gloo_failure_worker,args=(temp,),nprocs=2,join=True)


def _gloo_failure_worker(rank,temp):
    dist.init_process_group('gloo',init_method='file://'+str(Path(temp)/'init'),rank=rank,world_size=2)
    try:
        dist.barrier()
        done=Path(temp)/'rank0-done'
        if rank == 0:
            EntryTest().execute(bad_body=True)
            done.touch()
        else:
            deadline=time.monotonic()+8
            while not done.exists() and time.monotonic()<deadline:time.sleep(.02)
            if not done.exists():raise RuntimeError('failing peer did not finish local cleanup')
            EntryTest().execute(bad_body=True)
    finally:
        dist.destroy_process_group()

if __name__=='__main__':unittest.main()
