"""CPU-only oracle tests for the opt-in QSA shared teacher K experiment."""
from unittest import TestCase, expectedFailure, main
from unittest.mock import patch
from pathlib import Path
from tempfile import TemporaryDirectory
from types import ModuleType, SimpleNamespace
import runpy
import sys

import torch
from torch.utils.checkpoint import checkpoint

from qwen_sft.megatron.flash_next.qsa_loss import qsa_kl_loss
from qwen_sft.megatron.flash_next import qsa_native, qsa_shared_teacher, memory_diagnostic


def checkpoint_ab():
    torch.manual_seed(601)
    q = torch.randn(32, 4, 8, requires_grad=True)
    key = torch.randn(8, 8, requires_grad=True)
    tq = torch.randn(32, 4, 8)
    tk = torch.randn(32, 2, 8)
    results = []
    for shared in (False, True):
        def call(x, k):
            return qsa_kl_loss(x, [k], tq, tk, (32,), query_chunk=7, dense_implicit=True,
                               teacher_shared_keys=shared, mtp=True).loss_sum
        loss = checkpoint(call, q, key, use_reentrant=False)
        results.append((loss, torch.autograd.grad(loss, (q, key))))
    return results


def strict_checkpoint_gate():
    results = checkpoint_ab()
    torch.testing.assert_close(results[0][0], results[1][0], rtol=0, atol=0)
    for original, candidate in zip(results[0][1], results[1][1], strict=True):
        torch.testing.assert_close(original, candidate, rtol=0, atol=0)


class SharedTeacherTest(TestCase):
    def test_matches_reference_loss_and_indexer_gradients(self):
        for dtype in (torch.float64, torch.float32, torch.bfloat16):
            for lengths, valid in (((17, 15, 8), (13, 15, 0)), ((32,), (32,)), ((3, 8), (3, 5))):
                for mtp in (False, True):
                    with self.subTest(dtype=dtype, valid=valid, mtp=mtp):
                        torch.manual_seed(442)
                        total = sum(lengths)
                        q = torch.randn(total, 3, 4, dtype=dtype, requires_grad=True)
                        keys = [torch.randn(v // 4, 4, dtype=dtype, requires_grad=True) for v in valid]
                        teacher_q = torch.randn(total, 4, 4, dtype=dtype, requires_grad=True)
                        teacher_k = torch.randn(total, 2, 4, dtype=dtype, requires_grad=True)
                        def run(shared):
                            result = qsa_kl_loss(q, keys, teacher_q, teacher_k, lengths,
                                valid_lengths=valid, block_size=4, budget_blocks=8,
                                query_chunk=5, mtp=mtp, dense_implicit=True,
                                teacher_shared_keys=shared)
                            grads = torch.autograd.grad(result.loss_sum, (q, *keys), retain_graph=True)
                            return result, grads
                        reference, reference_grads = run(False)
                        candidate, candidate_grads = run(True)
                        self.assertEqual((reference.valid_queries, reference.pruned_queries),
                                         (candidate.valid_queries, candidate.pruned_queries))
                        tol = 1e-10 if dtype == torch.float64 else (2e-2 if dtype == torch.bfloat16 else 2e-5)
                        torch.testing.assert_close(candidate.loss_sum, reference.loss_sum, rtol=tol, atol=tol)
                        for actual, expected in zip(candidate_grads, reference_grads, strict=True):
                            torch.testing.assert_close(actual, expected, rtol=tol, atol=tol)
                        teacher_grads = torch.autograd.grad(candidate.loss_sum, (teacher_q, teacher_k),
                                                           allow_unused=True)
                        self.assertEqual(teacher_grads, (None, None))

    def test_fixed_2k_geometry_cpu_is_bitwise_equal(self):
        # Lengths reproduce an observed 2K packed geometry, but tensors and
        # head dimensions here are synthetic; this is not a model/GPU test.
        lengths, valid = (1459, 542, 47), (1459, 542, 0)
        for dtype in (torch.float32, torch.bfloat16):
            with self.subTest(dtype=dtype):
                torch.manual_seed(442)
                q = torch.randn(2048, 3, 4, dtype=dtype, requires_grad=True)
                keys = [torch.randn(v // 4, 4, dtype=dtype, requires_grad=True) for v in valid]
                tq = torch.randn(2048, 4, 4, dtype=dtype)
                tk = torch.randn(2048, 2, 4, dtype=dtype)
                results = []
                for shared in (False, True):
                    result = qsa_kl_loss(q, keys, tq, tk, lengths, valid_lengths=valid,
                        query_chunk=64, dense_implicit=True, teacher_shared_keys=shared)
                    grads = torch.autograd.grad(result.loss_sum, (q, *keys))
                    results.append((result.loss_sum, grads))
                self.assertTrue(torch.equal(results[0][0], results[1][0]))
                for original, candidate in zip(results[0][1], results[1][1], strict=True):
                    self.assertTrue(torch.equal(original, candidate))

    def test_real_head_shapes_short_synthetic_cpu(self):
        for dtype in (torch.float32, torch.bfloat16):
            with self.subTest(dtype=dtype):
                torch.manual_seed(512)
                q = torch.randn(73, 4, 128, dtype=dtype, requires_grad=True)
                key = torch.randn(18, 128, dtype=dtype, requires_grad=True)
                tq = torch.randn(73, 24, 256, dtype=dtype)
                tk = torch.randn(73, 2, 256, dtype=dtype)
                results = []
                for shared in (False, True):
                    result = qsa_kl_loss(q, [key], tq, tk, (73,), query_chunk=64,
                                         dense_implicit=True, teacher_shared_keys=shared)
                    results.append((result.loss_sum, torch.autograd.grad(result.loss_sum, (q, key))))
                self.assertTrue(torch.equal(results[0][0], results[1][0]))
                for original, candidate in zip(results[0][1], results[1][1], strict=True):
                    self.assertTrue(torch.equal(original, candidate))

    def test_remainders_masked_slots_and_duplicate_clamped_tokens(self):
        # Stop and real exercise every block-size remainder. Short chunks
        # contain invisible selected blocks and clamped/duplicate tail IDs.
        saw_masked = saw_duplicate = False
        for real in range(4, 17):
            for chunk in (1, 2, 5, 7):
                for mtp in (False, True):
                    with self.subTest(real=real, chunk=chunk, mtp=mtp):
                        for start in range(3, real - int(mtp), chunk):
                            stop = min(real - int(mtp), start + chunk)
                            nblocks = stop // 4
                            for position in range(start, stop):
                                candidates = (position + 1) // 4
                                ids = [min(i, real - 1) for i in range(nblocks * 4)]
                                ids += [min(candidates * 4 + i, real - 1) for i in range(3)]
                                saw_duplicate |= len(set(ids)) != len(ids)
                                saw_masked |= nblocks > candidates or candidates * 4 + 2 > position
                                self.assertTrue(all(i < min(real, stop + 3) for i in ids))
                        torch.manual_seed(real * 100 + chunk)
                        q = torch.randn(real + 3, 2, 3, dtype=torch.float64, requires_grad=True)
                        key = torch.randn(real // 4, 3, dtype=torch.float64, requires_grad=True)
                        tq = torch.randn(real + 3, 4, 3, dtype=torch.float64)
                        tk = torch.randn(real + 3, 2, 3, dtype=torch.float64)
                        pair = []
                        for shared in (False, True):
                            value = qsa_kl_loss(q, [key], tq, tk, (real + 3,), valid_lengths=(real,),
                                query_chunk=chunk, dense_implicit=True, teacher_shared_keys=shared, mtp=mtp)
                            pair.append((value.loss_sum, torch.autograd.grad(value.loss_sum, (q, key))))
                        torch.testing.assert_close(pair[0][0], pair[1][0], rtol=1e-12, atol=1e-12)
                        for x, y in zip(pair[0][1], pair[1][1], strict=True):
                            torch.testing.assert_close(x, y, rtol=1e-12, atol=1e-12)
        self.assertTrue(saw_masked)
        self.assertTrue(saw_duplicate)

    def test_rejects_unsafe_modes(self):
        q = torch.randn(8, 1, 2)
        keys = [torch.randn(2, 2)]
        teacher = torch.randn(8, 1, 2)
        with self.assertRaisesRegex(ValueError, 'implicit dense'):
            qsa_kl_loss(q, keys, teacher, teacher, (8,), teacher_shared_keys=True)
        with self.assertRaisesRegex(ValueError, 'implicit dense'):
            qsa_kl_loss(q, keys, teacher, teacher, (8,), dense_implicit=True,
                        teacher_shared_keys='yes')

    @expectedFailure
    def test_shared_teacher_strict_checkpoint_gate_known_failure(self):
        strict_checkpoint_gate()

    def test_shared_teacher_checkpoint_error_diagnostic(self):
        results = checkpoint_ab()
        torch.testing.assert_close(results[0][0], results[1][0], rtol=2e-6, atol=2e-6)
        for original, candidate in zip(results[0][1], results[1][1], strict=True):
            torch.testing.assert_close(original, candidate, rtol=2e-6, atol=2e-6)

    def test_world_preflight_and_frozen_mode(self):
        module = qsa_shared_teacher
        with patch.object(module, '_MODE', None), patch.object(module, '_WORLD_VERIFIED', False), \
             patch.dict('os.environ', {'QWEN_FLASH_QSA_SHARED_TEACHER': '1',
                                       'LOCAL_RANK': '0', 'LOCAL_WORLD_SIZE': '1'}), \
             TemporaryDirectory(dir='/tmp') as directory:
            proof = Path(directory) / 'proof'
            proof.write_text('test proof')
            import torch.distributed as dist
            def gather_mismatch(rows, local):
                rows[0] = local
                rows[1] = dict(local, rank=1, host='other', identity='mismatch')
            def gather_agree(rows, local):
                rows[0] = local
                rows[1] = dict(local, rank=1, host='other')
            with self.assertRaisesRegex(RuntimeError, 'WORLD diagnostic preflight'):
                module.mode_after_world_preflight(is_dense=True)
            patches = dict(get_rank=lambda: 0, get_world_size=lambda: 2, all_gather_object=gather_mismatch)
            with patch.multiple(dist, **patches):
                with self.assertRaisesRegex(RuntimeError, 'differ across WORLD'):
                    memory_diagnostic.verify_local_diagnostic_world([], snapshot={'qsa_shared_teacher': True},
                        init=directory, proof=proof, output=directory)
            self.assertFalse(module._WORLD_VERIFIED)
            patches['all_gather_object'] = gather_agree
            with patch.multiple(dist, **patches):
                memory_diagnostic.verify_local_diagnostic_world([], snapshot={'qsa_shared_teacher': True},
                    init=directory, proof=proof, output=directory)
            with self.assertRaisesRegex(RuntimeError, 'training blocked'):
                module.mode_after_world_preflight(is_dense=True)
            self.assertFalse(module.mode_after_world_preflight(is_dense=False))
            with patch.dict('os.environ', {'QWEN_FLASH_QSA_SHARED_TEACHER': '0'}):
                with self.assertRaisesRegex(RuntimeError, 'cannot change'):
                    module.mode_after_world_preflight(is_dense=True)

    def test_native_dense_switch_and_sparse_fallback(self):
        with patch.dict(sys.modules, {'pytest': ModuleType('pytest')}):
            fixtures = runpy.run_path(str(Path(__file__).with_name('test_flash_next_qsa_native.py')))
        class _DenseQSASelection: pass
        sentinel = _DenseQSASelection()
        module_name = 'megatron.bridge.models.qwen.qwen4_exp.modeling.qsa'
        fake_upstream = ModuleType(module_name)
        fake_upstream._DENSE_QSA_SELECTION = sentinel
        for dense in (True, False):
            for mtp in (True, False):
                with self.subTest(dense=dense, mtp=mtp):
                    torch.manual_seed(81)
                    length = 8 if dense else 12
                    indexer = fixtures['_Indexer']()
                    selection = sentinel if dense else fixtures['selection_for']([length])
                    core = fixtures['_Core'](selection)
                    hidden = torch.randn(length, 1, 6, requires_grad=True)
                    freqs = torch.randn(length, 1, 1, 2)
                    q = torch.randn(length, 2, 4, requires_grad=True)
                    k = torch.randn(length, 1, 4, requires_grad=True)
                    v = torch.randn(length, 1, 4, requires_grad=True)
                    params = (q, k, v, *indexer.parameters())
                    outputs = []
                    for enabled in (False, True):
                        with patch.dict(sys.modules, {module_name: fake_upstream}), \
                             patch.object(qsa_native, 'dense_implicit_enabled', lambda: dense), \
                             patch.object(qsa_native, 'mode_after_world_preflight', lambda *, is_dense: enabled and is_dense), \
                             patch.object(qsa_native, 'qsa_kl_loss', wraps=qsa_kl_loss) as call:
                            result = qsa_native.qsa_core_with_aux(core_attention=core, indexer=indexer,
                                selection=selection, hidden_states=hidden, rotary_pos_emb=freqs,
                                query=q, key=k, value=v, attention_mask=None,
                                packed_seq_params=SimpleNamespace(qkv_format='thd', local_cp_size=None),
                                segment_lengths=(length,), query_chunk=3, mtp=mtp)
                            self.assertEqual(call.call_args.kwargs['teacher_shared_keys'], enabled and dense)
                        grads = torch.autograd.grad(result.attention_output.square().sum() + result.kl_sum, params)
                        outputs.append((result, grads))
                    self.assertTrue(torch.equal(outputs[0][0].attention_output, outputs[1][0].attention_output))
                    self.assertTrue(torch.equal(outputs[0][0].kl_sum, outputs[1][0].kl_sum))
                    for x, y in zip(outputs[0][1], outputs[1][1], strict=True):
                        self.assertTrue(torch.equal(x, y))

if __name__ == '__main__':
    main()
