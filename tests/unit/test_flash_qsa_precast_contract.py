"""CPU contracts for the opt-in QSA teacher pre-cast path."""
import os
import unittest
from unittest.mock import patch

import torch
from qwen_sft.megatron.flash_next.qsa_loss import qsa_kl_loss
from qwen_sft.megatron.flash_next import qsa_native

class TeacherPrecastContract(unittest.TestCase):
    def test_modes_are_default_off_and_frozen(self):
        old=qsa_native._PRECAST_MODE
        self.addCleanup(setattr,qsa_native,'_PRECAST_MODE',old)
        qsa_native._PRECAST_MODE=None
        with patch.dict(os.environ,{},clear=True):
            self.assertFalse(qsa_native.precast_teacher_enabled())
            os.environ['QWEN_FLASH_QSA_PRECAST_TEACHER']='1'
            with self.assertRaisesRegex(RuntimeError,'cannot change'):
                qsa_native.precast_teacher_enabled()
        qsa_native._PRECAST_MODE=None
        with patch.dict(os.environ,{'QWEN_FLASH_QSA_PRECAST_TEACHER':'bad'}):
            with self.assertRaises(ValueError): qsa_native.precast_teacher_enabled()

    def test_dense_exact_and_teacher_detached(self):
        torch.set_num_threads(1)
        for dtype in (torch.bfloat16,torch.float32,torch.float64):
            for mtp in (False,True):
                with self.subTest(dtype=dtype,mtp=mtp):
                    generator=torch.Generator().manual_seed(1772)
                    lengths=(11,9,4);valid=(9,9,0)
                    iq=torch.randn((24,2,4),generator=generator,dtype=dtype)
                    keys=[torch.randn((v//4,4),generator=generator,dtype=dtype) for v in valid]
                    tq=torch.randn((24,4,4),generator=generator,dtype=dtype,requires_grad=True)
                    tk=torch.randn((24,2,4),generator=generator,dtype=dtype,requires_grad=True)
                    def run(enabled):
                        q=iq.clone().requires_grad_(); ks=[k.clone().requires_grad_() for k in keys]
                        out=qsa_kl_loss(q,ks,tq,tk,lengths,valid_lengths=valid,budget_blocks=4,
                            query_chunk=3,mtp=mtp,dense_implicit=True,precast_teacher=enabled)
                        grads=torch.autograd.grad(out.loss_sum,[q,*ks])
                        return out,grads
                    a,ga=run(False);b,gb=run(True)
                    self.assertTrue(torch.equal(a.loss_sum,b.loss_sum))
                    self.assertEqual((a.valid_queries,a.pruned_queries),(b.valid_queries,b.pruned_queries))
                    self.assertTrue(all(torch.equal(x,y) for x,y in zip(ga,gb)))
                    self.assertIsNone(tq.grad);self.assertIsNone(tk.grad)
                    with self.assertRaisesRegex(ValueError,'requires implicit dense'):
                        qsa_kl_loss(iq,keys,tq,tk,lengths,valid_lengths=valid,precast_teacher=True)


class WorldModeContract(unittest.TestCase):
    def test_two_rank_gloo_mode_agreement_and_disagreement(self):
        import subprocess, sys, tempfile
        program = '''
import sys, torch.distributed as dist
from qwen_sft.megatron.flash_next.world_modes import verify_world_modes
rank=int(sys.argv[1]); path=sys.argv[2]
dist.init_process_group('gloo',init_method='file://'+path,rank=rank,world_size=2)
try:
    verify_world_modes(dist,True,True,False)
    try: verify_world_modes(dist,True,True,bool(rank))
    except ValueError: pass
    else: raise RuntimeError('mixed rank modes incorrectly accepted')
    verify_world_modes(dist,True,True,True)
finally: dist.destroy_process_group()
'''
        with tempfile.TemporaryDirectory() as tmp:
            from pathlib import Path
            path=str(Path(tmp)/'init')
            procs=[subprocess.Popen([sys.executable,'-c',program,str(rank),path],stdout=subprocess.PIPE,stderr=subprocess.PIPE) for rank in range(2)]
            outputs=[proc.communicate(timeout=30) for proc in procs]
            for proc,(_,err) in zip(procs,outputs): self.assertEqual(proc.returncode,0,err.decode())

if __name__ == '__main__': unittest.main()
