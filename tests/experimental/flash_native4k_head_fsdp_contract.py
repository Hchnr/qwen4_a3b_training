"""Two-GPU NCCL/Megatron FSDP-v2 supervised-head gate; run only on explicitly allocated GPUs.

Uses two separate TP1 groups and one WORLD2 FSDP group, BF16 shared head,
native Megatron CE, real packed MTP shift and masked main/MTP losses. A tiny
model cannot establish the 180B recipe's capacity, correctness or throughput.
"""
import argparse
import gc
import faulthandler
from datetime import timedelta
import time
import traceback
import sys
import json
import os
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.distributed as dist
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor import Shard
from megatron.core.distributed.fsdp.src.megatron_fsdp.experimental import FsdpContext, Placements, fully_shard, fully_shard_context
from megatron.core.distributed.fsdp.src.megatron_fsdp.mixed_precision import MixedPrecisionPolicy
from megatron.core.distributed.fsdp.src.megatron_fsdp.experimental.parameter_group import sync_model_weights_from_main_weights
from qwen_sft.megatron.flash_next.bucketed_cpu_adamw import BucketedCPUShardAdamW
from megatron.core.ops.loss.cross_entropy import vocab_parallel_cross_entropy

from qwen_sft.megatron.flash_next.supervised_heads import prepare_selections, project_masked_losses
from qwen_sft.megatron.flash_next.mtp import shift_mtp_inputs
from qwen_sft.megatron.flash_next.loss_step import mtp_supervision_mask


class Language:
    config = SimpleNamespace(tensor_model_parallel_size=1)
    def __init__(self, group): self.group = group
    def compute_language_model_loss(self, labels, logits):
        target = labels.transpose(0, 1).contiguous()
        return vocab_parallel_cross_entropy(logits, target, tp_group=self.group).transpose(0, 1).contiguous()


class SharedPair(torch.nn.Module):
    """Both head calls occur inside one FSDP root forward, as in Flash Next."""
    def __init__(self, hidden, vocab, device, language):
        super().__init__()
        self.output_layer = torch.nn.Linear(hidden, vocab, bias=False, dtype=torch.bfloat16, device=device)
        self.language = language

    def forward(self, main, mtp, labels, mtp_labels, selections):
        if selections is None:
            main_logits = self.output_layer(main)
            mtp_logits = self.output_layer(mtp)
            return (self.language.compute_language_model_loss(labels, main_logits),
                    self.language.compute_language_model_loss(mtp_labels, mtp_logits))
        def project(_language, hidden, _weight, _gather): return self.output_layer(hidden)
        ce = project_masked_losses(self.language, main, labels, selections['main'], project_logits=project)
        mtp_ce = project_masked_losses(self.language, mtp, mtp_labels, selections['mtp'], project_logits=project)
        return ce, mtp_ce


def stage(rank, name):
    print(f'RANK={rank} MONOTONIC={time.monotonic():.6f} STAGE={name}', flush=True)


def tensor_stats(a, b, *, rtol, atol, progress=lambda _: None):
    if a.shape != b.shape or a.dtype != b.dtype or a.device != b.device:
        return {'shape_dtype_device_match': False, 'passed': False}
    progress('comparison_start')
    finite_a = torch.isfinite(a)
    finite_b = torch.isfinite(b)
    matches = torch.isclose(a, b, rtol=rtol, atol=atol, equal_nan=False)
    count = a.numel()
    nonfinite_a = count - int(finite_a.sum())
    nonfinite_b = count - int(finite_b.sum())
    mismatches = count - int(matches.sum())
    result = {'shape_dtype_device_match': True, 'count': count, 'rtol': rtol, 'atol': atol,
              'nonfinite_reference': nonfinite_a, 'nonfinite_candidate': nonfinite_b,
              'original_tolerance_mismatches': mismatches,
              'passed': mismatches == 0 and not nonfinite_a and not nonfinite_b}
    if count and not nonfinite_a and not nonfinite_b:
        x, y = a.float(), b.float()
        diff = x - y
        norm_x = torch.linalg.vector_norm(x.double())
        norm_diff = torch.linalg.vector_norm(diff.double())
        result.update(max_abs=float(diff.abs().max()), reference_max_abs=float(x.abs().max()),
                      relative_l2=(float(norm_diff / norm_x) if float(norm_x) else (0. if float(norm_diff) == 0 else None)))
        if a.dtype == torch.bfloat16:
            bits_a = a.contiguous().view(torch.int16).to(torch.int32) & 65535
            bits_b = b.contiguous().view(torch.int16).to(torch.int32) & 65535
            order_a = torch.where((bits_a & 32768) != 0, 65535 - bits_a, bits_a + 32768)
            order_b = torch.where((bits_b & 32768) != 0, 65535 - bits_b, bits_b + 32768)
            ulps = (order_a - order_b).abs()
            result['bf16_ulps'] = {'zero': int((ulps == 0).sum()), 'one': int((ulps == 1).sum()),
                                   'more_than_one': int((ulps > 1).sum()), 'max': int(ulps.max())}
    elif count == 0:
        result.update(max_abs=0., reference_max_abs=0., relative_l2=0.)
    else:
        result.update(max_abs=None, reference_max_abs=None, relative_l2=None)
    progress('comparison_done')
    return result


def compare_outputs(baseline, candidate, mask_cpu, mtp_mask_cpu, rank, debug_dir=None):
    comparisons = {}
    for key in ('ce', 'mtp_ce', 'total', 'main_grad', 'mtp_grad', 'weight_grad', 'weight', 'master', 'm', 'v', 'step', 'norm', 'clip'):
        stage(rank, f'compare_start:{key}')
        if key == 'ce': baseline[key], candidate[key] = baseline[key][mask_cpu.bool()], candidate[key][mask_cpu.bool()]
        if key == 'mtp_ce': baseline[key], candidate[key] = baseline[key][mtp_mask_cpu.bool()], candidate[key][mtp_mask_cpu.bool()]
        a, b = baseline[key], candidate[key]
        if key == 'weight':
            for name, tensor in (('reference', a), ('candidate', b)):
                stage(rank, f'weight_{name}:type={type(tensor).__module__}.{type(tensor).__qualname__},device={tensor.device},shape={tuple(tensor.shape)},stride={tuple(tensor.stride())},dtype={tensor.dtype},contiguous={tensor.is_contiguous()}')
            stage(rank, f'cpu_threads={torch.get_num_threads()},interop={torch.get_num_interop_threads()},affinity={sorted(os.sched_getaffinity(0))}')
            if debug_dir is not None:
                debug_dir.mkdir(parents=True, exist_ok=True)
                torch.save({'reference': a, 'candidate': b}, debug_dir / f'rank{rank}-weight.pt')
        atol = {'main_grad': 1e-6, 'mtp_grad': 1e-7, 'weight_grad': 1e-10, 'm': 1e-10, 'v': 1e-15}.get(key, 1e-5)
        rtol = 0.02 if key.endswith('_grad') else 1e-5
        comparisons[key] = tensor_stats(a, b, rtol=rtol, atol=atol,
                                        progress=lambda name: stage(rank, f'{key}:stats:{name}'))
        stage(rank, f'compare_done:{key}')
    return comparisons


def complete_consensus(status_group, output, report, rank, timeout_seconds=120):
    output.mkdir(parents=True, exist_ok=True)
    with (output / f'rank{rank}.local.json').open('x') as out:
        json.dump(report, out, indent=2); out.write('\n')
    stage(rank, 'local_report_written')
    # Work.wait timeout applies independently on either rank, including when
    # rank 0 never enters the Gloo collective.
    dist.barrier(group=status_group, async_op=True).wait(timeout=timedelta(seconds=timeout_seconds))
    report['status'] = 'BARRIER_RETURNED'
    with (output / f'rank{rank}.json').open('x') as out:
        json.dump(report, out, indent=2); out.write('\n')
    stage(rank, 'local_barrier_returned')
    dist.barrier(group=status_group, async_op=True).wait(timeout=timedelta(seconds=timeout_seconds))
    stage(rank, 'all_reports_confirmed')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--sequence', type=int, default=512)
    parser.add_argument('--vocab', type=int, default=65536)
    parser.add_argument('--hidden', type=int, default=128)
    parser.add_argument('--slots', type=int, default=2048)
    parser.add_argument('--case', choices=('mixed','fallback_empty','boundary'), default='mixed')
    parser.add_argument('--control-aa', action='store_true', help='run dense baseline twice with identical inputs')
    args = parser.parse_args()
    if (dist.is_initialized() or args.sequence < 8 or args.sequence % 4 or args.vocab < 8
            or min(args.hidden, args.slots) < 1 or args.slots > args.sequence):
        raise ValueError('fresh process and valid test dimensions required')
    rank = int(os.environ['RANK'])
    if int(os.environ['WORLD_SIZE']) != 2 or int(os.environ['LOCAL_WORLD_SIZE']) != 2:
        raise ValueError('requires one explicitly allocated two-GPU node')
    device = torch.device('cuda', int(os.environ['LOCAL_RANK']))
    torch.cuda.set_device(device)
    faulthandler.dump_traceback_later(60, repeat=True)
    dist.init_process_group('nccl', device_id=device, timeout=timedelta(seconds=180))
    try:
        stage(rank, 'initialized')
        status_group = dist.new_group(ranks=[0, 1], backend='gloo', timeout=timedelta(seconds=120))
        groups = [dist.new_group(ranks=[r], backend='nccl') for r in range(2)]
        language = Language(groups[rank])
        mesh = init_device_mesh('cuda',(2,))
        placements = Placements(dp_axes=[0],parameter=[Shard(0)],gradient=[Shard(0)],optimizer=[Shard(0)])
        policy = MixedPrecisionPolicy(main_params_dtype=torch.bfloat16,main_grads_dtype=torch.float32)
        torch.manual_seed(873)
        weight_cpu = torch.randn(args.vocab, args.hidden, dtype=torch.bfloat16) / 16
        torch.manual_seed(784 + rank)
        main_cpu = torch.randn(args.sequence, 1, args.hidden, dtype=torch.bfloat16)
        mtp_cpu = torch.randn(args.sequence, 1, args.hidden, dtype=torch.bfloat16)
        labels_cpu = torch.randint(args.vocab, (1, args.sequence), dtype=torch.int64)
        real = args.sequence * 3 // 4
        segments = (args.sequence // 4, args.sequence // 2, args.sequence // 4)
        valid = (segments[0], segments[1], 0)
        mask_cpu = torch.zeros((1, args.sequence))
        if args.case == 'mixed': mask_cpu[0, 1:real:2] = 1
        elif args.case == 'fallback_empty' and rank == 0: mask_cpu[0, 1:min(real, args.slots+250)] = 1
        elif args.case == 'boundary': mask_cpu[0, [1, args.sequence//4-2, args.sequence//4-1, args.sequence//4, real-2, real-1]] = 1
        labels_cpu[0,0] = -100; labels_cpu[0,1] = 0
        labels_cpu[0,args.sequence//4-2] = args.vocab-1; labels_cpu[0,real-1] = args.vocab-1
        batch = SimpleNamespace(input_ids=torch.zeros((1, args.sequence), dtype=torch.long),
                                loss_mask=mask_cpu, lengths=SimpleNamespace(physical=real),
                                segment_lengths=segments)
        mtp_mask_cpu = mtp_supervision_mask(batch)
        shifted = shift_mtp_inputs(main_cpu[:, 0], labels_cpu[0], torch.ones(args.sequence),
                                   segments, valid_lengths=valid)

        selections=prepare_selections(batch,args.slots,device=device)
        if args.case == 'fallback_empty':
            assert all(x is None for x in selections.values()) if rank == 0 else all(x.count==0 for x in selections.values())
        def one(compact):
            prefix = 'compact' if compact else 'baseline'
            stage(rank, prefix + ':start')
            gc.collect(); torch.cuda.empty_cache(); dist.barrier()
            head = SharedPair(args.hidden, args.vocab, device, language)
            with torch.no_grad(): head.output_layer.weight.copy_(weight_cpu.to(device))
            context=FsdpContext(device=device)
            with fully_shard_context(context):
                fully_shard(head,mesh=mesh,placements=placements,mixed_precision_policy=policy)
            params=list(head.parameters())
            optimizer=BucketedCPUShardAdamW([{'params':params}],lr=.001,weight_decay=.1,betas=(.9,.95),eps=1e-8,
                                           bucket_bytes=3<<30,pageable_master=False,synchronize_preflight=True)
            main = main_cpu.to(device).requires_grad_(True)
            mtp = mtp_cpu.to(device).requires_grad_(True)
            labels = labels_cpu.to(device); mtp_labels = shifted.labels.unsqueeze(0).to(device)
            mask = mask_cpu.to(device); mtp_mask = mtp_mask_cpu.to(device)
            torch.cuda.synchronize(); dist.barrier()
            torch.cuda.reset_peak_memory_stats(device)
            before = torch.cuda.memory_allocated(device)
            stage(rank, prefix + ':forward_start')
            ce,mtp_ce=head(main,mtp,labels,mtp_labels,selections if compact else None)
            counts=torch.tensor([mask.sum(),mtp_mask.sum()],device=device);dist.all_reduce(counts)
            total = (ce * mask).sum()/counts[0] + .1 * (mtp_ce * mtp_mask).sum()/counts[1]
            stage(rank, prefix + ':backward_start')
            total.backward();context.finish_grad_sync()
            stage(rank, prefix + ':backward_finished')
            torch.cuda.synchronize(); dist.barrier()
            memory = {'before_bytes': before, 'peak_allocated_bytes': torch.cuda.max_memory_allocated(device),
                      'peak_reserved_bytes': torch.cuda.max_memory_reserved(device)}
            weight_grad = params[0].grad
            if hasattr(weight_grad, 'to_local'): weight_grad = weight_grad.to_local()
            norm=weight_grad.float().norm().square();dist.all_reduce(norm);norm=norm.sqrt()
            coeff=min(1.,1e-6/(float(norm)+1e-6));assert coeff<1
            weight_grad.mul_(coeff);torch.cuda.synchronize()
            before_grad=weight_grad.detach().cpu().clone()
            stage(rank, prefix + ':optimizer_start')
            optimizer.step();dist.barrier();optimizer.confirm_global_commit();sync_model_weights_from_main_weights(params);torch.cuda.synchronize()
            stage(rank, prefix + ':optimizer_finished')
            state=optimizer.state[params[0]]
            output = {'ce': ce.detach().cpu(), 'mtp_ce': mtp_ce.detach().cpu(),
                      'total': total.detach().cpu(), 'main_grad': main.grad.cpu(),
                      'mtp_grad': mtp.grad.cpu(), 'weight_grad': before_grad, 'memory': memory,
                      'weight': params[0].to_local().detach().cpu().clone(),
                      'master': state['master_param'].clone(), 'm': state['exp_avg'].clone(),
                      'v': state['exp_avg_sq'].clone(), 'step':state['step'].clone(),
                      'norm': norm.detach().cpu(), 'clip': torch.tensor(coeff)}
            del head, main, mtp, labels, mtp_labels, mask, mtp_mask, ce, mtp_ce, total, optimizer, params, context
            torch.cuda.synchronize(); gc.collect(); torch.cuda.empty_cache()
            stage(rank, prefix + ':final_barrier_enter')
            dist.barrier()
            stage(rank, prefix + ':final_barrier_done')
            return output

        baseline, candidate = one(False), one(not args.control_aa)
        stage(rank, 'both_runs_done')
        comparisons = compare_outputs(baseline, candidate, mask_cpu, mtp_mask_cpu, rank, args.output)
        local_pass = all(item['passed'] for item in comparisons.values())
        votes = torch.tensor([int(local_pass)], dtype=torch.int32)
        stage(rank, 'all_rank_vote_start')
        dist.all_reduce(votes, op=dist.ReduceOp.MIN, group=status_group)
        global_pass = bool(votes.item())
        stage(rank, f'all_rank_vote_done:{global_pass}')
        report = {'rank': rank, 'world': 2, 'variant': 'dense_AA' if args.control_aa else 'supervised_candidate', 'kind': 'SYNTHETIC_MEGATRON_FSDP_V2_NCCL_NOT_FULL_MODEL',
                  'sequence': args.sequence, 'vocab': args.vocab, 'hidden':args.hidden, 'slots': args.slots, 'case':args.case,
                  'selections': {k: None if v is None else v.count for k,v in selections.items()},
                  'baseline_memory': baseline['memory'], 'compact_memory': candidate['memory'],
                  'comparisons': comparisons, 'local_pass': local_pass, 'global_pass': global_pass, 'status': 'LOCAL_COMPARISONS_DONE'}
        # A bounded CPU Gloo barrier gates the local reports. The
        # runner accepts PASS only if both ranks exit successfully and report.
        complete_consensus(status_group, args.output, report, rank)
        if not global_pass:
            raise RuntimeError('at least one rank failed original comparison tolerances; see both rank reports')
    except BaseException:
        traceback.print_exc()
        sys.stderr.flush()
        os._exit(1)
    finally:
        faulthandler.cancel_dump_traceback_later()
        dist.destroy_process_group()


if __name__ == '__main__':
    main()
