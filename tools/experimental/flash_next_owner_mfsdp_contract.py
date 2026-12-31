"""One-layer synthetic TE/MFSDP-v2 EP8/EDP2 static owner contract.

Run only with an external two-node GPU guard. This code is not a trainer, does
not use user data or checkpoints and cannot report throughput or MFU. It tests
actual Megatron routing, native all-to-all, grouped experts and FSDP forward/
backward using A1/A2 and two nontrivial placements. It does not validate an optimizer, all 49 layers, checkpointing, or
the full Action58 model. The 16-card launcher must supply a fresh process.
"""
import hashlib
import os
import re
import json
import stat
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.distributed as dist
from torch.distributed.tensor import DTensor
import torch.nn.functional as F

from megatron.core import parallel_state, tensor_parallel
from megatron.core.distributed.distributed_data_parallel_config import DistributedDataParallelConfig
from megatron.core.distributed.finalize_model_grads import finalize_model_grads
from megatron.core.distributed.fsdp.mcore_adapter_v2 import FullyShardedDataParallelV2
from megatron.core.models.gpt.moe_module_specs import get_moe_module_spec
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.transformer.module import Float16Module
from megatron.core.transformer.moe.experts import TEGroupedMLP
from megatron.core.transformer.moe.token_dispatcher import MoEAlltoAllTokenDispatcher
from megatron.core.transformer.transformer_config import TransformerConfig

from qwen_sft.megatron.flash_next.expert_placement_reference import ExpertPlacement
from qwen_sft.megatron.flash_next.memory_diagnostic import _no_checkpoint
from tools.experimental import flash_next_static_owner_ep8 as owner
from tools.experimental.flash_next_owner_contract_math import (close_enough, logical_grad_match,
    synthetic_mapping, synthetic_zero_split_mapping, synthetic_mapping_sha256)


def make_config():
    return TransformerConfig(num_layers=1, hidden_size=64, num_attention_heads=4,
        ffn_hidden_size=128, moe_ffn_hidden_size=32, num_moe_experts=512,
        tensor_model_parallel_size=1, pipeline_model_parallel_size=1, context_parallel_size=1,
        expert_model_parallel_size=8, expert_tensor_parallel_size=1, moe_router_topk=10,
        moe_router_load_balancing_type='none', moe_aux_loss_coeff=0.0, moe_grouped_gemm=True,
        moe_router_fusion=False, moe_token_dispatcher_type='alltoall',
        moe_single_grouped_weight=False, moe_single_grouped_bias=False,
        moe_expert_capacity_factor=None, moe_expert_rank_capacity_factor=None,
        moe_token_dropping=False, add_bias_linear=False, bf16=True, params_dtype=torch.bfloat16,
        gated_linear_unit=True, activation_func=F.silu, perform_initialization=False,
        use_cpu_initialization=False, calculate_per_token_loss=True, cuda_graph_impl='none',
        recompute_granularity=None, recompute_method=None, recompute_num_layers=None)


def fake_no_save_guard():
    names = ('save_checkpoint', 'save_checkpoint_and_time', 'save_grads', 'save_activations',
             'save_tokens_per_expert', 'save_dgrads', 'load_checkpoint')
    return owner.ResearchNoSaveGuard(
        callback=SimpleNamespace(_no_save_research_bridge=SimpleNamespace(active=True)),
        training=SimpleNamespace(**{name: _no_checkpoint for name in names}),
        dcp=SimpleNamespace(save=_no_checkpoint, save_state_dict=_no_checkpoint,
                            load=_no_checkpoint, load_state_dict=_no_checkpoint),
        callbacks_module=SimpleNamespace(publish_completion=_no_checkpoint),
        checkpointing=SimpleNamespace(load_checkpoint=_no_checkpoint),
        dist_checkpointing=SimpleNamespace(load=_no_checkpoint))


def initialize(moe, ep_rank, device):
    expert = re.compile(r'(experts\.linear_fc[12]\.weight)(\d+)$')
    with torch.no_grad():
        for name, parameter in moe.named_parameters():
            match = expert.search(name)
            logical = name if match is None else name[:match.start(2)] + str(ep_rank * 64 + int(match.group(2)))
            seed = int.from_bytes(hashlib.sha256(logical.encode()).digest()[:8], 'little') % (2**63 - 1)
            generator = torch.Generator(device=device).manual_seed(seed)
            parameter.normal_(0.0, 0.02, generator=generator)


def copy_parameters(source, target):
    src, dst = dict(source.named_parameters()), dict(target.named_parameters())
    if src.keys() != dst.keys():
        raise RuntimeError('tiny model parameter identity mismatch')
    with torch.no_grad():
        for name in src:
            if src[name].shape != dst[name].shape or src[name].dtype != dst[name].dtype:
                raise RuntimeError('tiny parameter metadata mismatch')
            dst[name].copy_(src[name])


def agree(ok, device):
    value = torch.tensor([int(ok)], dtype=torch.int32, device=device)
    dist.all_reduce(value, op=dist.ReduceOp.MIN)
    if int(value.item()) != 1:
        raise RuntimeError('WORLD synthetic contract mismatch')


def phase(rank, arm, name):
    print(json.dumps({'rank': rank, 'arm': arm, 'phase': name}, sort_keys=True), flush=True)


def complete(tensor, expected_shape):
    if tensor is None:
        raise RuntimeError('expert gradient missing')
    value = tensor.full_tensor() if isinstance(tensor, DTensor) else tensor
    if tuple(value.shape) != tuple(expected_shape):
        raise RuntimeError('incomplete or ambiguous expert shard')
    return value.detach().contiguous()


def logical_expert_grads(moe, shapes, ep_group):
    result = []
    for kind, linear in enumerate((moe.experts.linear_fc1, moe.experts.linear_fc2)):
        local = torch.stack([complete(linear.get_parameter(f'weight{i}').grad, shapes[kind]) for i in range(64)])
        sources = [torch.empty_like(local) for _ in range(8)]
        dist.all_gather(sources, local, group=ep_group)
        result.append(sources)
    return result


def run():
    if os.environ.get('OWNER_SINGLE_LAYER_SYNTHETIC_ONLY') != '1':
        raise ValueError('explicit synthetic-only contract required')
    config_path = Path(os.environ['OWNER_SINGLE_LAYER_CONFIG'])
    config_bytes = config_path.read_bytes()
    if (hashlib.sha256(config_bytes).hexdigest() != os.environ['OWNER_SINGLE_LAYER_CONFIG_SHA256']
            or json.loads(config_bytes) != {'version': 'owner-single-layer-v1', 'world': 16, 'ep': 8,
                                            'edp': 2, 'experts': 512, 'topk': 10, 'sequence': 128}
            or synthetic_mapping_sha256() != os.environ['OWNER_SINGLE_LAYER_MAPPING_SHA256']):
        raise ValueError('synthetic contract identity rejected')
    out = Path(os.environ['OWNER_SINGLE_LAYER_OUTPUT'])
    if (not out.is_absolute() or not out.is_relative_to('/tmp') or out.is_symlink()
            or out.resolve(strict=True) != out or not out.is_dir()
            or stat.S_IMODE(out.stat().st_mode) != 0o700):
        raise ValueError('private node-local output required')
    rank, local_rank = int(os.environ['RANK']), int(os.environ['LOCAL_RANK'])
    if int(os.environ['WORLD_SIZE']) != 16 or not 0 <= local_rank < 8:
        raise ValueError('requires two nodes with eight ranks each')
    device = torch.device('cuda', local_rank)
    torch.cuda.set_device(device)
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    dist.init_process_group('nccl', device_id=device, timeout=timedelta(seconds=180))
    try:
        parallel_state.initialize_model_parallel(tensor_model_parallel_size=1, pipeline_model_parallel_size=1,
            expert_model_parallel_size=8, expert_tensor_parallel_size=1)
        tensor_parallel.model_parallel_cuda_manual_seed(2026)
        pg = ProcessGroupCollection.use_mpu_process_groups()
        ep_rank = dist.get_rank(pg.ep)
        if (dist.get_process_group_ranks(pg.ep) != list(range((rank // 8) * 8, (rank // 8 + 1) * 8))
                or dist.get_process_group_ranks(pg.expt_dp) != [rank % 8, rank % 8 + 8]):
            raise RuntimeError('unexpected EP8/EDP2 topology')
        cfg = make_config()
        builder = get_moe_module_spec(use_te=True, num_experts=512, moe_grouped_gemm=True)
        arms = [builder(config=cfg, layer_number=1, pg_collection=pg).to(device) for _ in range(4)]
        if any(not isinstance(moe.experts, TEGroupedMLP)
               or type(moe.token_dispatcher) is not MoEAlltoAllTokenDispatcher for moe in arms):
            raise RuntimeError('real TE grouped / all-to-all path unavailable')
        initialize(arms[0], ep_rank, device)
        for candidate in arms[1:]:
            copy_parameters(arms[0], candidate)
        for moe in arms:
            owner._check_config(moe, MoEAlltoAllTokenDispatcher)
        shapes = [tuple(params[0].shape) for params in owner._weights(arms[0])]
        router_shapes = {name: tuple(param.shape) for name, param in arms[0].router.named_parameters()}
        if not router_shapes:
            raise RuntimeError('router parameters missing')
        identity = tuple(range(512))
        order = synthetic_mapping()
        zero_split_order = synthetic_zero_split_mapping()
        guard = fake_no_save_guard()
        for arm, candidate, mapping in (('B_interleaved', arms[2], order),
                                         ('B_zero_split', arms[3], zero_split_order)):
            placement = ExpertPlacement(mapping, 8)
            phase(rank, arm, 'owner_preflight')
            owner._precheck_edp_replicas([candidate], pg.expt_dp)
            for params in owner._weights(candidate):
                owner._redistribute(params, placement, pg.ep, pg.expt_dp, ep_rank)
            owner._wrap_dispatch(candidate, placement, MoEAlltoAllTokenDispatcher, guard)
            phase(rank, arm, 'owner_installed')
        ddp = DistributedDataParallelConfig(use_megatron_fsdp=True, megatron_fsdp_version=2,
            data_parallel_sharding_strategy='optim_grads_params',
            expert_data_parallel_sharding_strategy='optim_grads_params',
            megatron_fsdp_main_params_dtype=torch.bfloat16, megatron_fsdp_main_grads_dtype=torch.float32,
            overlap_grad_reduce=False, average_in_collective=False)
        wrappers = [FullyShardedDataParallelV2(cfg, ddp, Float16Module(cfg, moe),
                    fsdp_unit_modules=[TEGroupedMLP], device=device, pg_collection=pg) for moe in arms]
        generator = torch.Generator(device=device).manual_seed(10007 + rank)
        input_value = torch.randn((128, 1, 64), dtype=torch.bfloat16, device=device, generator=generator)
        output_gradient = torch.randn((128, 1, 64), dtype=torch.float32, device=device, generator=generator)
        captures = []
        for arm, moe, wrapper in zip(('A1','A2','B_interleaved','B_zero_split'), arms, wrappers, strict=True):
            captures.append({})
            slot = captures[-1]
            def remember(_module, _args, output, result=slot):
                probs, routing = output
                result['probs'], result['routing'] = probs.detach().clone(), routing.detach().clone()
            handle = moe.router.register_forward_hook(remember)
            value = input_value.detach().clone().requires_grad_(True)
            phase(rank, arm, 'forward_start')
            output, bias = wrapper(value)
            if bias is not None:
                raise RuntimeError('unexpected expert output bias')
            (output.float() * output_gradient).sum().backward()
            phase(rank, arm, 'backward_done')
            finalize_model_grads([wrapper], num_tokens=None, pg_collection=pg)
            phase(rank, arm, 'finalize_done')
            handle.remove()
            slot['output'], slot['input_grad'] = output.detach().clone(), value.grad.detach().clone()
            router_parameters = dict(moe.router.named_parameters())
            if router_parameters.keys() != router_shapes.keys():
                raise RuntimeError('router parameter inventory drift')
            slot['router_grads'] = {name: complete(router_parameters[name].grad, shape)
                                    for name, shape in router_shapes.items()}
            slot['experts'] = logical_expert_grads(moe, shapes, pg.ep)
            agree(bool((slot['routing'].sum(dim=1) == 10).all()), device)
        for index, mapping in ((1, identity), (2, order), (3, zero_split_order)):
            reference, observed = captures[0], captures[index]
            agree(torch.equal(reference['routing'], observed['routing'])
                  and close_enough(reference['probs'], observed['probs'])
                  and close_enough(reference['output'], observed['output'])
                  and close_enough(reference['input_grad'], observed['input_grad'])
                  and all(close_enough(reference['router_grads'][name], observed['router_grads'][name])
                          for name in router_shapes)
                  and logical_grad_match(reference['experts'], observed['experts'], mapping, ep_rank), device)
        dist.barrier()
        report = {'rank': rank, 'status': 'PASS', 'world_size': 16, 'ep': 8, 'edp': 2,
                  'routed_experts': 512, 'topk': 10,
                  'arms': ['A1', 'A2', 'B_interleaved', 'B_zero_split'],
                  'mapping_sha256': synthetic_mapping_sha256(),
                  'scope': 'synthetic single MoE layer TE/MFSDP forward/backward only; no optimizer or MFU'}
        fd = os.open(out / f'rank-{rank:05d}.json',
                     os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_CLOEXEC, 0o600)
        with os.fdopen(fd, 'w') as stream:
            json.dump(report, stream, sort_keys=True)
            stream.write('\n')
        print(f'rank {rank}: TE/MFSDP forward/backward logical-owner contract PASS', flush=True)
        parallel_state.destroy_model_parallel()
        dist.destroy_process_group()
    except BaseException:
        # External guard owns failure cleanup; avoid blocking in NCCL destroy.
        raise


if __name__ == '__main__':
    run()
