"""Synthetic WORLD4 EP permutation contract; no Megatron, FSDP or throughput.

NCCL mode uses BF16 expert matmuls and FP32 router/master/Adam state. The
Gloo/float64 mode exists solely to exercise the same protocol on CPU.
"""
import os
from pathlib import Path
from datetime import timedelta
import json
import time

import torch
import torch.distributed as dist
import torch.distributed.nn.functional as distributed_nn

from qwen_sft.megatron.flash_next.expert_placement_reference import ExpertPlacement

WORLD, EXPERTS, K, WIDTH, INNER = 4, 16, 10, 5, 7
PERMUTATION = (13, 2, 10, 0, 14, 7, 6, 11, 15, 1, 4, 9, 3, 8, 12, 5)
RTOL, ATOL = 1e-10, 1e-10
MAX_RELATIVE_L2 = 1e-10
DEVICE = torch.device('cpu')
EXPERT_DTYPE = torch.float64
DIFF_STATS = {'comparisons': 0, 'max_absolute': 0.0, 'max_relative_l2': 0.0}
PHASE_FD = None


def phase(name, **details):
    """Optional local failure observation; no tensor contents or argv."""
    if PHASE_FD is None:
        return
    record = {'phase': name, 'rank': int(os.environ['RANK']),
              'monotonic_ns': time.monotonic_ns(), 'wall_ns': time.time_ns(), **details}
    data = (json.dumps(record, sort_keys=True) + '\n').encode()
    offset = 0
    while offset < len(data):
        count = os.write(PHASE_FD, data[offset:])
        if count <= 0:
            raise OSError('short phase write')
        offset += count


class DevicePlacement:
    """Unwired device adapter; never imported by the model or checkpoint code."""
    def __init__(self, logical_by_physical, ep_size):
        self.reference = ExpertPlacement(tuple(logical_by_physical), ep_size)
        self.experts_per_rank = self.reference.experts_per_rank

    def logical_ids_for_rank(self, rank):
        return self.reference.logical_ids_for_rank(rank)

    def route_to_physical(self, probabilities, routing, *, topk):
        # Validate routing on CPU with the established reference before the
        # device operation; this is a correctness probe, not a perf benchmark.
        self.reference.route_to_physical(probabilities.detach().cpu(), routing.detach().cpu(), topk=topk)
        indices = torch.tensor(self.reference.logical_by_physical, device=probabilities.device)
        return probabilities.index_select(1, indices), routing.index_select(1, indices)

    def physical_to_logical(self, value):
        indices = torch.tensor(self.reference.physical_by_logical, device=value.device)
        return value.index_select(0, indices)


def sample(rank, step, scenario):
    sizes = {'varied': ((3, 0, 2, 1), (0, 2, 1, 4)),
             'empty_owner': ((2, 0, 3, 1), (1, 1, 0, 2)),
             'all_empty': ((0, 0, 0, 0), (0, 0, 0, 0))}
    g = torch.Generator().manual_seed(9123 + rank * 71 + step * 11)
    n = sizes[scenario][step][rank]
    x = torch.randn(n, WIDTH, generator=g, dtype=torch.float64)
    if scenario == 'empty_owner' and n:
        x[:, 0] = 1
    target = torch.randn(n, WIDTH, generator=g, dtype=torch.float64)
    model_dtype = torch.float32 if EXPERT_DTYPE == torch.bfloat16 else torch.float64
    return x.to(device=DEVICE, dtype=model_dtype), target.to(device=DEVICE, dtype=model_dtype)


def initial(scenario):
    g = torch.Generator().manual_seed(8123)
    gate = torch.randn(EXPERTS, WIDTH, generator=g, dtype=torch.float64)
    if scenario == 'empty_owner':
        # Exactly 10 logical experts remain, leaving rank0 with no receives
        # in both contiguous and permuted owner maps; selection has ties.
        gate.zero_()
        gate[:, 0] = 10
        gate[[0, 1, 2, 3, 10, 13], 0] = -10
    fc1 = torch.randn(EXPERTS, WIDTH, INNER, generator=g, dtype=torch.float64) / 3
    fc2 = torch.randn(EXPERTS, INNER, WIDTH, generator=g, dtype=torch.float64) / 3
    model_dtype = torch.float32 if EXPERT_DTYPE == torch.bfloat16 else torch.float64
    return tuple(x.to(device=DEVICE, dtype=model_dtype) for x in (gate, fc1, fc2))


def logical_top10(x, gate):
    logits = x @ gate.T
    top_values, ids = torch.topk(logits, K, dim=1)
    probabilities = torch.zeros_like(logits).scatter(1, ids, torch.softmax(top_values, dim=1))
    mask = torch.zeros_like(logits, dtype=torch.bool).scatter(1, ids, True)
    return probabilities, mask


def distributed_forward(x, gate, fc1, fc2, placement):
    rank = dist.get_rank()
    probabilities, logical_mask = logical_top10(x, gate)
    probs, route = placement.route_to_physical(probabilities, logical_mask, topk=K)
    token, physical = torch.nonzero(route, as_tuple=True)
    owner = torch.div(physical, placement.experts_per_rank, rounding_mode='floor')
    order = torch.argsort(owner, stable=True)
    token, physical, owner = token[order], physical[order], owner[order]
    send_splits = torch.bincount(owner, minlength=WORLD).to(torch.int64)
    receive_splits = torch.empty_like(send_splits)
    dist.all_to_all_single(receive_splits, send_splits)
    send, receive = send_splits.tolist(), receive_splits.tolist()
    received_ids = torch.empty(sum(receive), dtype=torch.int64, device=DEVICE)
    dist.all_to_all_single(received_ids, physical.contiguous(), receive, send)
    sent_x = x.index_select(0, token)
    received_x = distributed_nn.all_to_all_single(
        torch.empty((sum(receive), WIDTH), dtype=x.dtype, device=DEVICE), sent_x.contiguous(), receive, send)
    if not bool(((received_ids // placement.experts_per_rank) == rank).all()):
        raise RuntimeError('received nonlocal expert slot')
    # Zero dependencies preserve a differentiable, collective-participating
    # graph and zero (rather than absent) grads for idle experts/owners.
    processed = received_x * 0 + (fc1.sum() + fc2.sum()) * 0
    for local in range(placement.experts_per_rank):
        selected = torch.nonzero(received_ids == rank * placement.experts_per_rank + local).flatten()
        values = (torch.tanh(received_x.index_select(0, selected).to(EXPERT_DTYPE)
                             @ fc1[local].to(EXPERT_DTYPE)) @ fc2[local].to(EXPERT_DTYPE)).to(x.dtype)
        processed = processed.index_copy(0, selected, values)
    returned = distributed_nn.all_to_all_single(
        torch.empty((sum(send), WIDTH), dtype=x.dtype, device=DEVICE), processed.contiguous(), send, receive)
    result = torch.zeros_like(x).index_add(0, token, returned * probs[token, physical].unsqueeze(-1))
    return result, logical_mask.detach(), sum(receive)


def reference_forward(x, gate, fc1, fc2):
    probs, mask = logical_top10(x, gate)
    # Inputs are concatenated by source rank, matching NCCL all-to-all receive
    # order. Each expert sees just its selected rows in source/token order,
    # so BF16 matmul row geometry is no longer different merely because the
    # reference included unselected rows and accumulated sources separately.
    result = x * 0 + (fc1.sum() + fc2.sum() + probs.sum()) * 0
    for expert in range(EXPERTS):
        selected = torch.nonzero(mask[:, expert]).flatten()
        values = (torch.tanh(x.index_select(0, selected).to(EXPERT_DTYPE)
                             @ fc1[expert].to(EXPERT_DTYPE)) @ fc2[expert].to(EXPERT_DTYPE)).to(x.dtype)
        result = result.index_add(0, selected, values * probs[selected, expert].unsqueeze(-1))
    return result, mask


def gather_logical(parameter, placement):
    received = [torch.empty_like(parameter) for _ in range(WORLD)]
    dist.all_gather(received, parameter.detach().contiguous())
    return placement.physical_to_logical(torch.cat(received))


def assert_close(a, b):
    torch.testing.assert_close(a, b, rtol=RTOL, atol=ATOL, equal_nan=False)
    if a.numel():
        difference = (a.detach().double() - b.detach().double()).reshape(-1)
        delta = torch.linalg.vector_norm(difference)
        scale = torch.linalg.vector_norm(b.detach().double().reshape(-1)).clamp_min(1e-12)
        relative = float(delta / scale)
        DIFF_STATS['comparisons'] += 1
        DIFF_STATS['max_absolute'] = max(DIFF_STATS['max_absolute'], float(difference.abs().max()))
        DIFF_STATS['max_relative_l2'] = max(DIFF_STATS['max_relative_l2'], relative)
        if relative > MAX_RELATIVE_L2:
            raise AssertionError(f'relative L2 exceeds {MAX_RELATIVE_L2}: {relative}')


def run_arm(placement, scenario):
    rank = dist.get_rank()
    gate0, fc10, fc20 = initial(scenario)
    local_ids = torch.tensor(placement.logical_ids_for_rank(rank), dtype=torch.long, device=DEVICE)
    gate = torch.nn.Parameter(gate0.clone())
    fc1 = torch.nn.Parameter(fc10.index_select(0, local_ids).clone())
    fc2 = torch.nn.Parameter(fc20.index_select(0, local_ids).clone())
    params = [gate, fc1, fc2]
    opt = torch.optim.AdamW(params, lr=.002, foreach=False)
    ref_params = [torch.nn.Parameter(v.clone()) for v in (gate0, fc10, fc20)]
    ref_opt = torch.optim.AdamW(ref_params, lr=.002, foreach=False)
    history = []
    for step in range(2):
        opt.zero_grad(set_to_none=True)
        ref_opt.zero_grad(set_to_none=True)
        xx, target = sample(rank, step, scenario)
        x = xx.clone().requires_grad_()
        output, route, received = distributed_forward(x, *params, placement)
        local_loss = (output - target).square().sum()
        local_loss.backward()
        # Gate is replicated across expert ranks: sum local gate gradients.
        dist.all_reduce(gate.grad, op=dist.ReduceOp.SUM)
        inputs, targets, sizes = [], [], []
        for src in range(WORLD):
            input_, expected_target = sample(src, step, scenario)
            input_ = input_.requires_grad_()
            inputs.append(input_); targets.append(expected_target); sizes.append(input_.shape[0])
        whole_output, whole_route = reference_forward(torch.cat(inputs), *ref_params)
        loss = (whole_output - torch.cat(targets)).square().sum()
        ref_outputs, ref_routes = whole_output.split(sizes), whole_route.split(sizes)
        loss.backward()
        assert_close(output.detach(), ref_outputs[rank].detach())
        assert_close(local_loss.detach(), (ref_outputs[rank].detach() - target).square().sum())
        assert torch.equal(route, ref_routes[rank])
        assert_close(x.grad, inputs[rank].grad)
        assert_close(gate.grad, ref_params[0].grad)
        gradients = {'gate_grad': gate.grad.detach().clone(),
                     'fc1_grad': gather_logical(fc1.grad, placement),
                     'fc2_grad': gather_logical(fc2.grad, placement)}
        assert_close(gradients['fc1_grad'], ref_params[1].grad)
        assert_close(gradients['fc2_grad'], ref_params[2].grad)
        if scenario == 'empty_owner' and rank == 0:
            assert received == 0, 'expected one owner to receive no assignments'
        opt.step(); ref_opt.step()
        assert_close(gate.detach(), ref_params[0].detach())
        for actual, expected in zip((fc1, fc2), ref_params[1:], strict=True):
            assert_close(gather_logical(actual, placement), expected.detach())
        moments = {}
        for param_name, actual, expected in zip(('gate', 'fc1', 'fc2'), params, ref_params, strict=True):
            assert_close(opt.state[actual]['step'], ref_opt.state[expected]['step'])
            for name in ('exp_avg', 'exp_avg_sq'):
                state = opt.state[actual][name]
                if EXPERT_DTYPE == torch.bfloat16 and state.dtype != torch.float32:
                    raise AssertionError('BF16 trial must retain FP32 Adam moments')
                logical = state.detach().clone() if actual is gate else gather_logical(state, placement)
                assert_close(logical, ref_opt.state[expected][name])
                moments[param_name + '_' + name] = logical
        history.append({'route': route.clone(), 'output': output.detach().clone(),
                        'loss': local_loss.detach().clone(),
                        'input_grad': x.grad.detach().clone(), 'gate': gate.detach().clone(),
                        'fc1': gather_logical(fc1, placement), 'fc2': gather_logical(fc2, placement),
                        **gradients, **moments})
    return history


def main():
    global RTOL, ATOL, MAX_RELATIVE_L2, DEVICE, EXPERT_DTYPE, PHASE_FD
    observe = os.environ.get('OWNER_TEST_FAULT_OBSERVE', '0')
    if observe not in ('0', '1') or (observe == '1' and os.environ.get('OWNER_TEST_MODE') != 'fault'):
        raise RuntimeError('fault observation is opt-in and fault-only')
    fail_fast = os.environ.get('OWNER_TEST_FAULT_FAIL_FAST', '0')
    if fail_fast not in ('0', '1') or (fail_fast == '1' and observe != '1'):
        raise RuntimeError('fault fail-fast requires opt-in fault observation')
    if observe == '1':
        path = Path(os.environ['OWNER_TEST_OUTPUT']) / f"rank{int(os.environ['RANK'])}.phase.jsonl"
        PHASE_FD = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY | os.O_CLOEXEC | os.O_NOFOLLOW, 0o600)
        phase('worker_started')
    backend = os.environ.get('OWNER_TEST_BACKEND')
    if backend == 'gloo':
        if os.environ.get('CUDA_VISIBLE_DEVICES') != '':
            raise RuntimeError('CPU trial requires hidden GPUs')
    elif backend == 'nccl':
        if os.environ.get('OWNER_TEST_ENABLE_NCCL') != '1':
            raise RuntimeError('explicit NCCL opt-in required')
        devices = os.environ.get('CUDA_VISIBLE_DEVICES', '').split(',')
        if len(devices) != WORLD or len(set(devices)) != WORLD or any(not d.isdecimal() for d in devices):
            raise RuntimeError('exactly four distinct numeric CUDA devices must be specified')
        if os.environ.get('CUBLAS_WORKSPACE_CONFIG') != ':4096:8':
            raise RuntimeError('deterministic CUDA workspace not configured')
        if not torch.cuda.is_available() or torch.cuda.device_count() != WORLD:
            raise RuntimeError('four visible CUDA devices required')
        DEVICE = torch.device('cuda', int(os.environ['LOCAL_RANK']))
        torch.cuda.set_device(DEVICE)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.use_deterministic_algorithms(True)
        EXPERT_DTYPE = torch.bfloat16
        RTOL, ATOL, MAX_RELATIVE_L2 = 0.02, 0.003, 0.01
    else:
        raise RuntimeError('explicit gloo or nccl backend required')
    torch.set_num_threads(1)
    group_args = {'backend': backend, 'timeout': timedelta(seconds=15)}
    if backend == 'nccl':
        # Make rank-to-device binding explicit instead of having barrier guess.
        group_args['device_id'] = DEVICE
    print(json.dumps({'rank': int(os.environ['RANK']), 'local_rank': int(os.environ['LOCAL_RANK']),
                      'phase': 'before_init', 'backend': backend,
                      'visible_devices': os.environ['CUDA_VISIBLE_DEVICES'],
                      'current_cuda_device': torch.cuda.current_device() if backend == 'nccl' else None}), flush=True)
    phase('before_init')
    dist.init_process_group(**group_args)
    rank = dist.get_rank()
    print(json.dumps({'rank': rank, 'phase': 'after_init', 'backend': backend}), flush=True)
    phase('after_init')
    failed = False
    try:
        if dist.get_world_size() != WORLD:
            raise RuntimeError('WORLD4 required')
        if os.environ['OWNER_TEST_MODE'] == 'fault':
            print(json.dumps({'rank': rank, 'phase': 'before_fault_barrier'}), flush=True)
            phase('before_fault_barrier')
            dist.barrier()
            print(json.dumps({'rank': rank, 'phase': 'after_fault_barrier'}), flush=True)
            phase('after_fault_barrier')
            if rank == 2:
                phase('before_injected_raise')
                raise RuntimeError('INJECTED_RANK_2_FAILURE')
            phase('before_fault_all_reduce')
            dist.all_reduce(torch.tensor([rank], dtype=torch.int64, device=DEVICE))
            phase('after_fault_all_reduce')
            raise RuntimeError('expected missing rank failure')
        if os.environ['OWNER_TEST_MODE'] != 'normal':
            raise ValueError('unknown mode')
        for scenario in ('varied', 'empty_owner', 'all_empty'):
            print(json.dumps({'rank': rank, 'scenario': scenario, 'phase': 'begin'}), flush=True)
            a = run_arm(DevicePlacement(tuple(range(EXPERTS)), WORLD), scenario)
            aa = run_arm(DevicePlacement(tuple(range(EXPERTS)), WORLD), scenario)
            b = run_arm(DevicePlacement(PERMUTATION, WORLD), scenario)
            for baseline, repeat, changed in zip(a, aa, b, strict=True):
                for key in baseline:
                    if key == 'route':
                        assert torch.equal(baseline[key], repeat[key]) and torch.equal(baseline[key], changed[key])
                    else:
                        torch.testing.assert_close(baseline[key], repeat[key], rtol=0, atol=0)
                        assert_close(baseline[key], changed[key])
            print(json.dumps({'rank': rank, 'scenario': scenario, 'phase': 'complete'}), flush=True)
        dist.barrier()
        path = Path(os.environ['OWNER_TEST_OUTPUT']) / f'rank{rank}.json'
        path.write_text(json.dumps({'rank': rank, 'status': 'PASS', 'scenarios': 3, 'arms': 3,
                                    'updates_per_arm': 2, 'rtol': RTOL, 'atol': ATOL,
                                    'max_relative_l2': MAX_RELATIVE_L2,
                                    'backend': backend, 'expert_dtype': str(EXPERT_DTYPE),
                                    'master_dtype': str(torch.float32 if EXPERT_DTYPE == torch.bfloat16 else torch.float64),
                                    'observed_differences': DIFF_STATS}) + '\n')
    except BaseException as exc:
        failed = True
        phase('exception', exception_type=type(exc).__name__)
        raise
    finally:
        if failed and fail_fast == '1':
            # Diagnostic fault-only path: let torchrun see the original rank
            # failure before attempting a potentially collective PG destroy.
            # This is not used by the training code or the numeric contract.
            phase('skip_destroy_on_error')
        else:
            phase('before_destroy')
            dist.destroy_process_group()
            phase('after_destroy')
        if PHASE_FD is not None:
            os.close(PHASE_FD)
            PHASE_FD = None


if __name__ == '__main__':
    main()
