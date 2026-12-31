import tempfile
import unittest
import json
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import patch
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from tools.flash_next_stage4_token_dp_prewarm import _warm,prewarm_token_dp


def _worker(rank,root):
    dist.init_process_group('gloo',init_method='file://'+str(Path(root)/'init'),rank=rank,world_size=2)
    try:
        group=dist.new_group(ranks=[0,1],backend='gloo')
        elapsed=_warm(group,torch.device('cpu'))
        if type(elapsed) is not int or elapsed<=0:raise AssertionError('missing prewarm timing')
        value=torch.tensor([rank+1],dtype=torch.int32)
        dist.all_reduce(value,group=group)
        if value.item()!=3:raise AssertionError('prewarm changed later reduction')
    finally:dist.destroy_process_group()


class PrewarmTest(unittest.TestCase):
    def test_two_rank_group_and_subsequent_collective(self):
        with tempfile.TemporaryDirectory(dir='/tmp') as temp:
            mp.spawn(_worker,args=(temp,),nprocs=2,join=True)

    def test_exact_default_group_and_mismatch_rejected(self):
        group=object(); other=object(); expected=[group]
        megatron=ModuleType('megatron');core=ModuleType('megatron.core')
        parallel=ModuleType('megatron.core.pipeline_parallel');schedules=ModuleType('megatron.core.pipeline_parallel.schedules')
        core.parallel_state=SimpleNamespace(get_data_parallel_group=lambda **kw:expected[0])
        schedules._build_default_pg_collection=lambda:SimpleNamespace(dp_cp_gtp_remat=group,dp_cp=group)
        modules={'megatron':megatron,'megatron.core':core,'megatron.core.pipeline_parallel':parallel,
                 'megatron.core.pipeline_parallel.schedules':schedules}
        with tempfile.TemporaryDirectory(dir='/tmp') as temp, patch.dict(sys.modules,modules), \
             patch('torch.distributed.is_initialized',return_value=True), \
             patch('torch.distributed.get_world_size',return_value=16), \
             patch('torch.distributed.get_backend',return_value='nccl'), \
             patch('torch.distributed.get_process_group_ranks',return_value=list(range(16))), \
             patch('torch.distributed.get_rank',return_value=0), \
             patch('torch.cuda.current_device',return_value=0), \
             patch('torch.cuda.mem_get_info',return_value=(100,200)), \
             patch('torch.cuda.memory_allocated',return_value=10), \
             patch('torch.cuda.memory_reserved',return_value=20), \
             patch('torch.cuda.memory_stats',return_value={'num_alloc_retries':0}), \
             patch('tools.flash_next_stage4_token_dp_prewarm._warm',return_value=123) as warm:
            callback=SimpleNamespace(out=Path(temp)/'training')
            prewarm_token_dp(callback)
            warm.assert_called_once()
            data=json.loads((Path(temp)/'research_token_dp_prewarm/rank_00000.json').read_text())
            self.assertEqual(data['elapsed_ns'],123)
            expected[0]=other
            with self.assertRaisesRegex(RuntimeError,'group identity'):prewarm_token_dp(callback)

if __name__=='__main__':unittest.main()
