"""Two-rank synthetic QSA shortcut gate with real Megatron FSDP v2 hooks.

Requires two explicitly allocated GPUs. This is not a 180B-model or MFU test.
The toy main and MTP modules use the actual project QSA attention/loss and
native hard block selector, while a small causal attention core replaces TE.
"""
import argparse
import gc
import json
import os
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.distributed as dist
from torch import nn
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor import Shard
from torch.utils.checkpoint import checkpoint

from megatron.core.distributed.fsdp.src.megatron_fsdp.experimental import (
    FsdpContext, Placements, fully_shard, fully_shard_context,
)
from megatron.core.distributed.fsdp.src.megatron_fsdp.mixed_precision import MixedPrecisionPolicy
from megatron.bridge.models.qwen.qwen4_exp.modeling.qsa import QSASelection, build_qsa_dense_mask
from megatron.bridge.models.qwen.qwen4_exp.modeling.qsa_selection import select_document_blocks

from qwen_sft.megatron.flash_next.qsa_attention import qsa_attention_forward
from qwen_sft.megatron.flash_next.qsa_indexer import project_indexer_features
from qwen_sft.megatron.flash_next.qsa_packed_shortcut import bind_validated_offsets


class Norm(nn.Module):
    def __init__(self, device):
        super().__init__()
        self.weight = nn.Parameter(torch.tensor([0.7, 1.0, 1.3, 0.8], device=device, dtype=torch.bfloat16))

    def forward(self, value):
        return value * torch.rsqrt(value.square().mean(-1, keepdim=True) + 1e-6) * self.weight


class Index(nn.Module):
    def __init__(self, device, lengths, budget):
        super().__init__()
        self.lengths, self.n_heads, self.kv_heads, self.head_dim = lengths, 2, 1, 4
        self.compress_ratio, self.token_budget, self.block_topk = 4, budget * 4, budget
        self.calls, self.rotary_interleaved = 0, False
        self.config = SimpleNamespace(apply_rotary_pos_emb_in_fp32=False,
                                      context_parallel_size=1, tensor_model_parallel_size=1)
        self.index_qk_proj = nn.Linear(6, 12, bias=False, device=device, dtype=torch.bfloat16)
        self.q_layernorm, self.k_layernorm = Norm(device), Norm(device)

    def forward(self, hidden, freqs, packed):
        self.calls += 1
        # Native hard selection is disconnected from the objective. Its
        # projectable inputs are detached before block selection.
        with torch.no_grad():
            features = project_indexer_features(self, hidden[:, 0], freqs[:, 0, 0], self.lengths)
            blocks = max(self.lengths) // 4
            padded = hidden.new_zeros((len(self.lengths), blocks, 4))
            valid = torch.zeros((len(self.lengths), blocks), dtype=torch.bool, device=hidden.device)
            for i, keys in enumerate(features.keys):
                padded[i, :keys.shape[0]] = keys
                valid[i, :keys.shape[0]] = True
            docs = torch.repeat_interleave(torch.arange(len(self.lengths), device=hidden.device),
                                           torch.tensor(self.lengths, device=hidden.device))
            positions = torch.cat([torch.arange(n, device=hidden.device) for n in self.lengths])
            bits, all_selected = select_document_blocks(features.queries, padded, valid, docs, positions,
                                                        compress_ratio=4, block_topk=self.block_topk)
            nbytes = bits.shape[1]
            return QSASelection(docs[None, :], positions[None, :], bits.flatten(), nbytes,
                                torch.tensor(nbytes, device=hidden.device), 4, all_selected)


class Core(nn.Module):
    softmax_scale = 0.5

    def __init__(self, lengths):
        super().__init__()
        self.lengths = lengths
        self.selection = None

    def set_selection(self, selection):
        self.selection = selection

    def forward(self, q, k, v, mask, **kwargs):
        if hasattr(self.selection, 'selected_bits'):
            allowed = build_qsa_dense_mask(self.selection, q.shape[0])[0]
        else:
            docs = torch.repeat_interleave(torch.arange(len(self.lengths), device=q.device),
                                           torch.tensor(self.lengths, device=q.device))
            pos = torch.cat([torch.arange(n, device=q.device) for n in self.lengths])
            allowed = (docs[:, None] == docs[None, :]) & (pos[:, None] >= pos[None, :])
        scores = torch.einsum('thd,shd->hts', q, k.repeat_interleave(2, dim=1)) * self.softmax_scale
        probs = scores.masked_fill(~allowed[None], -torch.inf).softmax(-1)
        return torch.einsum('hts,shd->thd', probs, v.repeat_interleave(2, dim=1)).flatten(1)


class Projection(nn.Module):
    def __init__(self, device):
        super().__init__()
        self.linear = nn.Linear(8, 6, bias=False, device=device, dtype=torch.bfloat16)

    def forward(self, hidden):
        return self.linear(hidden), None


class Attention(nn.Module):
    def __init__(self, device, lengths, budget, shortcut, mtp):
        super().__init__()
        self.config = SimpleNamespace(qwen4_mrope=True, flash_decode=False, sequence_parallel=False,
            context_parallel_size=1, tensor_model_parallel_size=1, no_rope_freq=None,
            attention_output_gate=True, apply_rope_fusion=False, qsa_force_sparse=False,
            apply_rotary_pos_emb_in_fp32=False, rotary_interleaved=False)
        self.indexer = Index(device, lengths, budget)
        self.core_attention = Core(lengths)
        self.qkv = nn.Linear(6, 24, bias=False, device=device, dtype=torch.bfloat16)
        self.linear_proj = Projection(device)
        self._flash_qsa_packed_shortcut = shortcut
        self.mtp, self.lengths = mtp, lengths
        self.layer_number, self.attn_mask_type, self.checkpoint_core_attention = 1, None, False

    def _can_skip_indexer(self, hidden, packed):
        return hidden.shape[0] <= self.indexer.token_budget + self.indexer.compress_ratio - 1

    def get_query_key_value_tensors(self, hidden, key_value_states, output_gate=False):
        q, k, v, gate = torch.split(self.qkv(hidden), [8, 4, 4, 8], dim=-1)
        return q.reshape(-1, 1, 2, 4), k.reshape(-1, 1, 1, 4), v.reshape(-1, 1, 1, 4), gate

    def _apply_output_gate(self, x, gate):
        return x * torch.sigmoid(gate)

    def forward(self, hidden, rope, packed, valid):
        result = qsa_attention_forward(self, hidden, None, rope, packed, self.lengths,
                                       valid_lengths=valid, mtp=self.mtp, query_chunk=3)
        return result.output, result.kl_sum


class Pair(nn.Module):
    def __init__(self, device, lengths, budget, shortcut, replay):
        super().__init__()
        self.main = Attention(device, lengths, budget, shortcut, False)
        self.mtp = Attention(device, lengths, budget, shortcut, True)
        self.replay = replay

    def forward(self, hidden, rope, packed, valid):
        def call(module):
            if self.replay:
                return checkpoint(lambda x: module(x, rope, packed, valid), hidden, use_reentrant=False)
            return module(hidden, rope, packed, valid)
        main, main_kl = call(self.main)
        mtp, mtp_kl = call(self.mtp)
        return main, main_kl, mtp, mtp_kl


def local(tensor):
    return tensor.to_local() if hasattr(tensor, 'to_local') else tensor


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--replay', action='store_true')
    args = parser.parse_args()
    if int(os.environ['WORLD_SIZE']) != 2 or int(os.environ['LOCAL_WORLD_SIZE']) != 2:
        raise ValueError('requires exactly two local GPUs')
    rank = int(os.environ['RANK'])
    device = torch.device('cuda', int(os.environ['LOCAL_RANK']))
    torch.cuda.set_device(device)
    dist.init_process_group('nccl', device_id=device, timeout=timedelta(seconds=180))
    try:
        mesh = init_device_mesh('cuda', (2,))
        placements = Placements(dp_axes=[0], parameter=[Shard(0)], gradient=[Shard(0)], optimizer=[Shard(0)])
        policy = MixedPrecisionPolicy(main_params_dtype=torch.bfloat16, main_grads_dtype=torch.float32)
        lengths, valid, budget = (11, 9, 2), (11, 9, 0), 2
        offsets = torch.tensor([0, 11, 20, 22], dtype=torch.int32, device=device)
        packed = SimpleNamespace(qkv_format='thd', cu_seqlens_q=offsets, cu_seqlens_kv=offsets,
                                 cu_seqlens_q_padded=None, cu_seqlens_kv_padded=None, local_cp_size=None)
        bind_validated_offsets(packed, lengths)
        torch.manual_seed(340 + rank)
        hidden_cpu = torch.randn(sum(lengths), 1, 6, dtype=torch.bfloat16)
        rope = torch.randn(sum(lengths), 1, 1, 2, device=device, dtype=torch.bfloat16)

        def one(shortcut):
            torch.manual_seed(140)
            torch.cuda.manual_seed(140)
            model = Pair(device, lengths, budget, shortcut, args.replay)
            context = FsdpContext(device=device)
            with fully_shard_context(context):
                fully_shard(model.main, mesh=mesh, placements=placements, mixed_precision_policy=policy)
                fully_shard(model.mtp, mesh=mesh, placements=placements, mixed_precision_policy=policy)
                fully_shard(model, mesh=mesh, placements=placements, mixed_precision_policy=policy)
            hidden = hidden_cpu.to(device).requires_grad_(True)
            main_out, main_kl, mtp_out, mtp_kl = model(hidden, rope, packed, valid)
            loss = .01 * main_out.float().square().sum() + .02 * mtp_out.float().square().sum() + main_kl + .1 * mtp_kl
            loss.backward()
            context.finish_grad_sync()
            torch.cuda.synchronize(device)
            values = {'main_out': main_out.detach().cpu(), 'main_kl': main_kl.detach().cpu(),
                      'mtp_out': mtp_out.detach().cpu(), 'mtp_kl': mtp_kl.detach().cpu(),
                      'hidden_grad': hidden.grad.detach().cpu()}
            for name, parameter in model.named_parameters():
                if parameter.grad is None:
                    raise RuntimeError(f'missing FSDP gradient for {name}')
                values[name] = local(parameter.grad).detach().float().cpu().clone()
            calls = [model.main.indexer.calls, model.mtp.indexer.calls]
            del model, context, hidden, main_out, main_kl, mtp_out, mtp_kl, loss
            gc.collect()
            torch.cuda.empty_cache()
            dist.barrier()
            return values, calls

        baseline, calls_a = one(False)
        candidate, calls_b = one(True)
        if set(baseline) != set(candidate) or not all(calls_a) or calls_b != [0, 0]:
            raise RuntimeError('unexpected parameters or hard-selection call counts')
        diffs = {}
        for name in baseline:
            a, b = baseline[name].float(), candidate[name].float()
            torch.testing.assert_close(a, b, rtol=.002, atol=2e-5)
            diffs[name] = float((a - b).abs().max()) if a.numel() else 0.
        # Confirm trainable Q/K projection and both norms on main + MTP have
        # nonzero gradients, rather than merely existing in the parameter list.
        grad_counts = []
        for layer in ('main', 'mtp'):
            for part in ('index_qk_proj', 'q_layernorm', 'k_layernorm'):
                tensors = [v for n, v in candidate.items() if layer in n and 'indexer' in n and part in n]
                if not tensors:
                    raise RuntimeError(f'missing {layer} {part} KL gradient on rank {rank}')
                grad_counts.append(sum(int(t.count_nonzero()) for t in tensors))
        global_counts = torch.tensor(grad_counts, dtype=torch.int64, device=device)
        dist.all_reduce(global_counts)
        if not all(global_counts.cpu().tolist()):
            raise RuntimeError('some main/MTP indexer parameters have zero WORLD KL gradient')
        args.output.mkdir(parents=True, exist_ok=True)
        with (args.output / f'rank{rank}.json').open('x') as f:
            json.dump({'rank': rank, 'world_size': 2, 'replay': args.replay,
                       'hard_selection_calls_baseline': calls_a, 'hard_selection_calls_shortcut': calls_b,
                       'max_abs_diffs': diffs, 'status': 'LOCAL_PASS',
                       'scope': 'synthetic QSA + Megatron FSDP v2; not full 180B or MFU'}, f, sort_keys=True)
        dist.barrier()
    finally:
        dist.destroy_process_group()


if __name__ == '__main__':
    main()
