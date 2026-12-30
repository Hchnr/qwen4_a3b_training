import copy
from dataclasses import replace
from datetime import timedelta
import os
import tempfile
import unittest
from unittest.mock import patch
import torch.distributed as dist
import torch.multiprocessing as mp
from test_stage4_three_k_binding import fixture
from tools.flash_next_stage4_three_k_binding import bind_occurrences
from tools.flash_next_stage4_three_k_launch_binding import plan_identity
from tools.flash_next_stage4_three_k_node_transport import _encode,_decode,_distribute


def synthetic_binding():
    captures,cert,proof=fixture()
    return bind_occurrences(captures,cert,proof)


def worker(rank,path):
    dist.init_process_group('gloo',init_method='file://'+path,rank=rank,world_size=2,timeout=timedelta(seconds=20))
    try:
        source=synthetic_binding() if rank==0 else None
        result=_distribute(source,node_group=dist.group.WORLD,node=0,local_width=2,world_size=2)
        assert plan_identity(result,0)==plan_identity(synthetic_binding(),0)
        failed=replace(synthetic_binding(),b=(tuple(reversed(synthetic_binding().b[0])),*synthetic_binding().b[1:])) if rank==0 else None
        try:_distribute(failed,node_group=dist.group.WORLD,node=0,local_width=2,world_size=2)
        except RuntimeError:pass
        else:raise AssertionError('leader failure must reject all')
        if rank==1:
            with patch('tools.flash_next_stage4_three_k_node_transport._decode',side_effect=ValueError('private')):
                try:_distribute(source,node_group=dist.group.WORLD,node=0,local_width=2,world_size=2)
                except RuntimeError:pass
                else:raise AssertionError('decode failure must reject all')
        else:
            try:_distribute(source,node_group=dist.group.WORLD,node=0,local_width=2,world_size=2)
            except RuntimeError:pass
            else:raise AssertionError('peer failure must reject all')
    finally:dist.destroy_process_group()

class NodeTransportTest(unittest.TestCase):
    def test_private_roundtrip_and_malformed_rejected(self):
        binding=synthetic_binding(); encoded=_encode(binding,0)
        self.assertEqual(plan_identity(binding,0),plan_identity(_decode(encoded,0),0))
        with self.assertRaises(Exception):_decode(b'{}',0)
        with self.assertRaises(Exception):_decode(encoded,1)
    def test_two_rank_gloo_transport_and_failure_votes(self):
        with tempfile.TemporaryDirectory() as d:
            mp.start_processes(worker,args=(os.path.join(d,'init'),),nprocs=2,join=True,start_method='spawn')

if __name__=='__main__':unittest.main()
