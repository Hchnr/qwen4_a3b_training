import os
import tempfile
from datetime import timedelta
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import torch.distributed as dist
import torch.multiprocessing as mp
from test_stage4_three_k_binding import fixture
from test_stage4_three_k_fresh_solver import node1_data
from tools.flash_next_stage4_three_k_binding import bind_occurrences,bind_fresh_occurrences
from tools.flash_next_stage4_three_k_provider import _prepare
from tools.flash_next_stage4_three_k_launch_binding import plan_identity


def worker(rank,path):
    dist.init_process_group('gloo',init_method='file://'+path,rank=rank,world_size=2,timeout=timedelta(seconds=20))
    try:
        groups=[dist.new_group([i],backend='gloo',timeout=timedelta(seconds=20)) for i in range(2)]
        captures,cert,proof=fixture();second=node1_data()
        bindings=(bind_occurrences(captures,cert,proof),bind_fresh_occurrences(second,node=1,proof=proof,expected_types=cert.types))
        for fail in (False,True):
            aborted=[]
            base=SimpleNamespace(dp_rank=rank,dp_size=16,_started=False,_closed=False,pending=(),abort=lambda:aborted.append(True))
            def capture(*args,**kwargs):
                if fail and rank==1:raise ValueError('private')
                assert kwargs['rank_offset']==rank*8
                return (captures if rank==0 else second),None
            with patch('tools.flash_next_stage4_three_k_provider.validate_project_action58_binding'), \
                 patch('tools.flash_next_stage4_three_k_provider._host_topology',return_value=True), \
                 patch('tools.flash_next_stage4_three_k_node_transport._host_topology',return_value=True), \
                 patch('tools.flash_next_stage4_three_k_provider.capture_node_for_match',side_effect=capture), \
                 patch('tools.flash_next_stage4_three_k_provider.make_fresh_binding',return_value=bindings[rank]):
                try:
                    out=_prepare(base,None,None,node_group=groups[rank],world_size=2,local_width=1,on_progress=lambda *a:None)
                    if fail:raise AssertionError('peer capture failure accepted')
                    assert plan_identity(out,rank)==plan_identity(bindings[rank],rank)
                except RuntimeError:
                    if not fail:raise
                    assert aborted
    finally:dist.destroy_process_group()

class ProviderTest(unittest.TestCase):
    def test_two_nodes_synthetic_provider_and_peer_failure(self):
        with tempfile.TemporaryDirectory() as d:
            mp.start_processes(worker,args=(os.path.join(d,'init'),),nprocs=2,join=True,start_method='spawn')

if __name__=='__main__':unittest.main()
