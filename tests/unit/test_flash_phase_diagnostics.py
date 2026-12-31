import json
from pathlib import Path
import tempfile
import os
import stat
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from qwen_sft.megatron.flash_next.phase_diagnostics import mark,register_layers,trace_session


class FakeDist:
    def is_initialized(self):return False
    def all_reduce(self,value,group=None,async_op=False):return value


def _gloo_worker(rank,path,init):
    dist.init_process_group('gloo',init_method='file://'+init,rank=rank,world_size=2)
    try:
        schedule=SimpleNamespace(forward_step=lambda x:x,backward_step=lambda x:x)
        with trace_session(Path(path)/'training',rank,schedule,dist):
            value=torch.tensor([rank+1]);dist.all_reduce(value)
            if value.item()!=3:raise RuntimeError('all_reduce changed')
    finally:dist.destroy_process_group()


class PhaseDiagnosticsTest(unittest.TestCase):
    def test_caught_collective_error_keeps_private_trace_and_metadata(self):
        class ErrorDist(FakeDist):
            def all_reduce(self,value,group=None,async_op=False):
                raise RuntimeError('PRIVATE_COLLECTIVE_ERROR')
        fake=ErrorDist();schedule=SimpleNamespace(forward_step=lambda:None,backward_step=lambda:None)
        with tempfile.TemporaryDirectory(dir='/tmp') as temp:
            with patch.dict(os.environ,{'RANK':'0','QWEN_THREE_K_PRIVATE_RUN':temp}):
                with trace_session(Path(temp)/'training',0,schedule,fake):
                    with self.assertRaises(RuntimeError):fake.all_reduce(torch.ones(4,dtype=torch.float32))
            rows=[json.loads(x) for x in (Path(temp)/'research_phase/rank_00000.jsonl').read_text().splitlines()]
            self.assertEqual([row['event'] for row in rows],['collective.all_reduce.enter','collective.all_reduce.error'])
            self.assertEqual(rows[0]['tensor_bytes'],16)
            self.assertEqual(rows[0]['dtype'],'torch.float32')
            self.assertIn('test_flash_phase_diagnostics.py:',rows[0]['caller'])
            self.assertNotIn('PRIVATE_COLLECTIVE_ERROR',json.dumps(rows))
            logs=list((Path(temp)/'private-tracebacks').glob('*.txt'))
            self.assertEqual(len(logs),1)
            self.assertEqual(stat.S_IMODE(logs[0].stat().st_mode),0o600)
            self.assertIn('PRIVATE_COLLECTIVE_ERROR',logs[0].read_text())

    def test_real_gloo_collective_keeps_result_and_records_group(self):
        with tempfile.TemporaryDirectory(dir='/tmp') as temp:
            mp.spawn(_gloo_worker,args=(temp,str(Path(temp)/'gloo-init')),nprocs=2,join=True)
            for rank in range(2):
                rows=[json.loads(x) for x in (Path(temp)/f'research_phase/rank_{rank:05d}.jsonl').read_text().splitlines()]
                self.assertEqual([r['event'] for r in rows],['collective.all_reduce.enter','collective.all_reduce.exit'])
                self.assertEqual(rows[0]['group_ranks'],[0,1])

    def test_wraps_forward_backward_collective_and_restores(self):
        dist=FakeDist();events=[]
        def forward(value):events.append('forward');return dist.all_reduce(value,async_op=True)
        def backward(value):events.append('backward');return value+1
        schedule=SimpleNamespace(forward_step=forward,backward_step=backward)
        with tempfile.TemporaryDirectory(dir='/tmp') as temp:
            with trace_session(Path(temp)/'training',0,schedule,dist):
                self.assertEqual(schedule.forward_step('SECRET_TENSOR'), 'SECRET_TENSOR')
                self.assertEqual(schedule.backward_step(3),4)
                mark('qsa.kl.enter',layer=12);mark('qsa.kl.exit',layer=12)
            text=(Path(temp)/'research_phase/rank_00000.jsonl').read_text()
            self.assertNotIn('SECRET_TENSOR',text)
            rows=[json.loads(x) for x in text.splitlines()]
            self.assertEqual([x['event'] for x in rows],['forward.enter','collective.all_reduce.enter',
                'collective.all_reduce.exit','forward.exit','backward.enter','backward.exit',
                'qsa.kl.enter','qsa.kl.exit'])
            self.assertTrue(rows[1]['async_op']);self.assertEqual(rows[-1]['layer'],12)
            self.assertEqual([x['seq'] for x in rows],list(range(1,len(rows)+1)))
        self.assertIs(schedule.forward_step,forward);self.assertIs(schedule.backward_step,backward)
        self.assertEqual(events,['forward','backward'])

    def test_layer_hooks_record_backward_without_changing_gradient(self):
        dist=FakeDist();schedule=SimpleNamespace(forward_step=lambda:None,backward_step=lambda:None)
        layers=[torch.nn.Identity() for _ in range(49)]
        model=SimpleNamespace(language_model=SimpleNamespace(decoder=SimpleNamespace(layers=layers[:48])),
                              mtp=SimpleNamespace(decoder=SimpleNamespace(layers=layers[48:])))
        with tempfile.TemporaryDirectory(dir='/tmp') as temp:
            with trace_session(Path(temp)/'training',3,schedule,dist):
                remove=register_layers(model)
                x=torch.tensor([2.],requires_grad=True);y=layers[2](x);(y*3).sum().backward()
                self.assertEqual(x.grad.item(),3.)
                remove()
            rows=[json.loads(x) for x in (Path(temp)/'research_phase/rank_00003.jsonl').read_text().splitlines()]
            self.assertEqual([r['event'] for r in rows],['layer.forward.enter','layer.forward.exit','layer.backward.tensor'])
            self.assertTrue(all(r['layer']==2 for r in rows))


if __name__=='__main__':unittest.main()
