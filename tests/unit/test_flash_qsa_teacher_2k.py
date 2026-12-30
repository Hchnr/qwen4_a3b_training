from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import json
from unittest import TestCase, main

import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1] / 'experimental'))
from flash_qsa_teacher_compare_2k import gradient_metrics, candidate_rank
from flash_qsa_dtype_compare import bitwise_equal
from flash_qsa_teacher_candidate import qsa_kl_loss


class TestTeacher2K(TestCase):
    def test_true_bitwise_gate_distinguishes_signed_zero(self):
        self.assertTrue(torch.equal(torch.tensor([0.0]),torch.tensor([-0.0])))
        self.assertFalse(bitwise_equal(torch.tensor([0.0]),torch.tensor([-0.0])))

    def test_grad_metrics_holds_threshold_and_counts_nonfinite(self):
        a={'layer.indexer.weight':torch.tensor([0.,1.]),'empty':torch.empty(0)}
        b={'layer.indexer.weight':torch.tensor([0.003,1.]),'empty':torch.empty(0)}
        row=gradient_metrics(a,b)['groups']
        self.assertEqual(row['all']['empty_shards'],1)
        self.assertEqual(row['indexer']['bf16_tolerance_violations'],1)
        self.assertEqual(row['indexer']['fp32_tolerance_violations'],1)
        b['layer.indexer.weight'][0]=float('nan')
        row=gradient_metrics(a,b)['groups']
        self.assertEqual(row['all']['nonfinite_elements'],1)
        self.assertEqual(row['all']['differing_elements'],1)

    def test_ab_strict_and_exploratory_gates_are_separate(self):
        with TemporaryDirectory() as tmp:
            a,b=Path(tmp)/'a',Path(tmp)/'b'; a.mkdir();b.mkdir()
            keys=('weights_sha256','inputs_sha256','torch_tf32_matmul','tf32_env','qsa_dense_implicit',
                  'qsa','physical_tokens','real_tokens','segment_lengths','module_hashes')
            report={key:None for key in keys}
            report['loss']={'qsa_sums':[1.0]*13}
            for path in (a,b):
                (path/'rank-0.json').write_text(json.dumps(report))
                torch.save({'layer.indexer.weight':torch.tensor([1.0])},path/'rank-0-gradients.pt')
                torch.save({'qsa_0':torch.tensor(1.0)},path/'rank-0-loss-tensors.pt')
            torch.save({'layer.indexer.weight':torch.tensor([1.0001])},b/'rank-0-gradients.pt')
            torch.save({'qsa_0':torch.tensor(1.000001)},b/'rank-0-loss-tensors.pt')
            result=candidate_rank(a,b,0)
            self.assertFalse(result['loss_bitwise_equal'])
            self.assertEqual(result['gradients']['groups']['all']['differing_tensors'],1)
            self.assertTrue(result['exploratory_pass'])
            torch.save({'layer.indexer.weight':torch.tensor([1.2])},b/'rank-0-gradients.pt')
            self.assertFalse(candidate_rank(a,b,0)['exploratory_pass'])

    def test_2k_packed_loss_modes_and_finite_gradients(self):
        # CPU geometry contract only; deliberately small proxy head widths.
        torch.manual_seed(701)
        q=torch.randn(2048,2,4,requires_grad=True)
        lengths=(701,545,802);valid=(701,545,0)
        keys=[torch.randn(v//4,4,requires_grad=True) for v in valid]
        tq=torch.randn(2048,4,4);tk=torch.randn(2048,2,4)
        results=[]
        for shared in (False,True):
            loss=qsa_kl_loss(q,keys,tq,tk,lengths,valid_lengths=valid,query_chunk=64,
                             dense_implicit=True,teacher_shared_keys=shared,mtp=True)
            gradients=torch.autograd.grad(loss.loss_sum,(q,*keys))
            self.assertEqual(loss.valid_queries,(701-4)+(545-4))
            self.assertEqual(loss.pruned_queries,0)
            self.assertTrue(all(torch.isfinite(x).all() for x in gradients))
            results.append((loss,gradients))
        torch.testing.assert_close(results[0][0].loss_sum,results[1][0].loss_sum,rtol=1e-5,atol=1e-6)
        for a,b in zip(results[0][1],results[1][1],strict=True):
            torch.testing.assert_close(a,b,rtol=1e-4,atol=1e-5)


if __name__=='__main__': main()
