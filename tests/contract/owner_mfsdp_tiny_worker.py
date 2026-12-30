"""Isolated WORLD4 real TE/MFSDP tiny static-owner numeric probe, no save.

Randomly initialized model and synthetic inputs only. No real checkpoint,
model weights, training data, save/resume, 16-card run, speed or MFU claim.
A1/A2/B use one code snapshot; A arms use identity and B a fixed permutation.
The launcher must provide separate node-local 0700 output directories and hold
all device/pair locks until actual ECHILD. This module is never a training entry.
"""
import hashlib
import json
import os
import pickle
from pathlib import Path
import random
import re
import socket
import stat
from datetime import timedelta
from types import SimpleNamespace

import numpy as np
import torch
import torch.distributed as dist
import torch.distributed.checkpoint as torch_dcp
from torch.distributed.tensor import DTensor
from transformers import Qwen4ExpConfig
from megatron.bridge import AutoBridge
from megatron.bridge.models.qwen.qwen4_moe.validation.proxy import proxy_config
from megatron.bridge.models.qwen.qwen4_exp.modeling.ep_ngram_embedding import FrozenEPNgramEmbedding
from megatron.core import parallel_state, tensor_parallel, dist_checkpointing
from megatron.core.distributed.distributed_data_parallel_config import DistributedDataParallelConfig
from megatron.core.distributed.finalize_model_grads import finalize_model_grads
from megatron.core.distributed.fsdp.mcore_adapter_v2 import FullyShardedDataParallelV2, sync_model_weights_from_main_weights
from megatron.core.optimizer.optimizer_config import OptimizerConfig
from megatron.core.optimizer.fully_sharded_optimizer import FullyShardedOptimizer
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.tensor_parallel.random import get_cuda_rng_tracker
from megatron.core.transformer.module import Float16Module
from megatron.core.transformer.moe.token_dispatcher import MoEAlltoAllTokenDispatcher
from megatron.training import training, checkpointing
from qwen_sft.megatron import callbacks
from qwen_sft.megatron.fsdp_optimizer import make_cpu_fsdp_optimizer
from qwen_sft.megatron.flash_next.bucketed_cpu_adamw import BucketedCPUShardAdamW
from qwen_sft.megatron.flash_next.builder import build_flash_next_vl_model
from qwen_sft.megatron.flash_next.forward_step import flash_next_forward_step
from qwen_sft.megatron.flash_next.host_init import world_engram_cpu_initialization
from qwen_sft.megatron.flash_next.loss_step import FlashNextLossOutput, mtp_supervision_mask
from qwen_sft.megatron.flash_next.pre_wrap import prepare_flash_next_fsdp_model
from qwen_sft.megatron.flash_next.trainability import enable_flash_next_full_sft
from qwen_sft.megatron.flash_next.update_batch import LossCounts, batch_loss_counts
from tools.experimental.flash_next_static_owner_tiny import (LAYER_NAMES, TinyNoCheckpointScope,
                                                               install_tiny_static_owner)
from owner_tiny_tensor_archive import TensorArchive

PERMUTED = (0, 8, 1, 9, 2, 10, 3, 11, 4, 12, 5, 13, 6, 14, 7, 15)
EXPERT_NAME = re.compile(r'(\.mlp\.experts\.linear_fc[12]\.weight)(\d+)$')


def local(tensor):
    return tensor.to_local() if isinstance(tensor, DTensor) else tensor


def digest(tensor):
    value = local(tensor.detach()).contiguous().cpu()
    return hashlib.sha256(value.reshape(-1).view(torch.uint8).numpy().tobytes()).hexdigest()


def rng_snapshot(device):
    def serialized(value):
        return hashlib.sha256(pickle.dumps(value, protocol=4)).hexdigest()
    return {"python": serialized(random.getstate()), "numpy": serialized(np.random.get_state()),
            "cpu": digest(torch.get_rng_state()), "cuda": digest(torch.cuda.get_rng_state(device)),
            "tracker": {k: digest(v) for k, v in sorted(get_cuda_rng_tracker().get_states().items())}}


def read_local_config():
    path = Path(os.environ['OWNER_TINY_CONFIG']).resolve(strict=True)
    if not path.is_relative_to(Path('/tmp')) or not path.is_file():
        raise ValueError('config must be a node-local file; no model weights are read')
    data = path.read_bytes()
    actual = hashlib.sha256(data).hexdigest()
    if actual != os.environ['OWNER_TINY_CONFIG_SHA256']:
        raise ValueError('tiny config SHA mismatch')
    return json.loads(data), actual


def document(arm):
    permutation = tuple(range(16)) if arm in ('A1', 'A2') else PERMUTED
    return {'format': 'offline_expert_placement_v1', 'ep_size': 2, 'experts': 16,
            'layers': list(LAYER_NAMES),
            'logical_experts_by_layer_and_owner': [[list(permutation[:8]), list(permutation[8:])]
                                                   for _ in LAYER_NAMES]}


def seed_model(model, embedding, rank, ep_rank):
    experts = {}
    with torch.no_grad():
        for name, param in model.named_parameters():
            if param.is_meta or not param.is_floating_point():
                raise RuntimeError(f'invalid tiny parameter {name}')
            match = EXPERT_NAME.search(name)
            # Different physical EP owners get different logical expert seeds;
            # cross-node EDP peers get the same initial expert values.
            logical_name = (name[:match.start(2)] + str(ep_rank * 8 + int(match.group(2)))
                            if match else name)
            ident = int.from_bytes(hashlib.sha256(logical_name.encode()).digest()[:4], 'little')
            owner_rank = rank if param is embedding.weight else 0
            generator = torch.Generator(device=param.device).manual_seed((2026 + ident + 100003 * owner_rank) % (2**63 - 1))
            param.normal_(mean=0.0, std=0.02, generator=generator)
            if match:
                if logical_name in experts:
                    raise RuntimeError('duplicate logical expert parameter')
                experts[logical_name] = digest(param)
    if len(experts) != 49 * 2 * 8:
        raise RuntimeError('expected 49 layers of 8 local FC1/FC2 expert parameters')
    return experts


def input_batch(model, rank):
    length, real = 64, (64, 60, 56, 58)[rank]
    generator = torch.Generator(device='cpu').manual_seed(7001 + rank * 100)
    ids = torch.randint(20, 120, (1, length), generator=generator)
    ids[0, 1] = model.model_config.vision_start_token_id
    ids[0, 2] = model.model_config.image_token_id
    ids[0, 3] = model.model_config.vision_end_token_id
    labels = torch.randint(20, 120, (1, length), generator=generator)
    mask = torch.zeros((1, length), dtype=torch.float32)
    mask[0, 4:real] = 1
    return SimpleNamespace(input_ids=ids, labels=labels, loss_mask=mask,
                           lengths=SimpleNamespace(physical=real),
                           segment_lengths=(real,) if real == length else (real, length-real),
                           position_ids=torch.arange(length).reshape(1, 1, length).expand(3, 1, length).contiguous(),
                           pixel_values=torch.randn((4, 3*2*16*16), generator=generator),
                           image_grid_thw=torch.tensor([[1, 2, 2]], dtype=torch.long))


def extra_state_signature(value):
    if isinstance(value, torch.Tensor):
        return {'type': 'tensor', 'shape': list(value.shape), 'dtype': str(value.dtype), 'sha256': digest(value)}
    if value is None or type(value) in (bool, int, float, str):
        return value
    if isinstance(value, (bytes, bytearray)):
        return {'type': 'bytes', 'sha256': hashlib.sha256(bytes(value)).hexdigest()}
    if isinstance(value, (list, tuple)):
        return {'type': type(value).__name__, 'items': [extra_state_signature(v) for v in value]}
    if isinstance(value, dict) and all(isinstance(k, str) for k in value):
        return {key: extra_state_signature(value[key]) for key in sorted(value)}
    raise ValueError(f'unsupported TE extra state type: {type(value).__name__}')


def expert_extra_state(model):
    layers = list(model.language_model.decoder.layers) + list(model.mtp.decoder.layers)
    result = {}
    for i, layer in enumerate(layers):
        logical_layer = f'trunk.{i}' if i < 48 else 'mtp.0'
        for linear_name in ('linear_fc1', 'linear_fc2'):
            linear = getattr(layer.mlp.experts, linear_name)
            extras = {key: extra_state_signature(value) for key, value in linear.state_dict().items()
                      if 'extra_state' in key}
            result[logical_layer + '/' + linear_name] = extras
    if len(result) != 98:
        raise RuntimeError('TE extra state coverage mismatch')
    return result


def main():
    os.umask(0o077)
    arm = os.environ['OWNER_TINY_ARM']
    if arm not in ('A1', 'A2', 'B'):
        raise ValueError('unsupported owner tiny arm')
    if os.environ.get('OWNER_TINY_NO_CHECKPOINT') != '1' or os.environ.get('OWNER_TINY_SYNTHETIC_ONLY') != '1':
        raise ValueError('explicit no-checkpoint synthetic-only mode required')
    rank, local_rank = int(os.environ['RANK']), int(os.environ['LOCAL_RANK'])
    if int(os.environ['WORLD_SIZE']) != 4 or local_rank not in (0, 1):
        raise ValueError('requires WORLD4, two local ranks per host')
    out = Path(os.environ['OWNER_TINY_OUT']).resolve(strict=True)
    if (not out.is_relative_to(Path('/tmp')) or not out.is_dir()
            or stat.S_IMODE(out.stat().st_mode) != 0o700):
        raise ValueError('diagnostic output must be a private 0700 node-local directory')
    raw, config_sha = read_local_config()
    device = torch.device('cuda', local_rank)
    torch.cuda.set_device(device)
    torch.set_num_threads(8)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    dist.init_process_group('nccl', device_id=device, timeout=timedelta(seconds=90))
    # On exception, do not synchronously destroy a failed process group before
    # torchrun receives the original error; the external guard owns cleanup.
    try:
        hosts = [None] * 4
        dist.all_gather_object(hosts, hashlib.sha256(socket.gethostname().encode()).hexdigest())
        if not (hosts[0] == hosts[1] and hosts[2] == hosts[3] and hosts[0] != hosts[2]):
            raise RuntimeError('requires two hosts with two adjacent ranks each')
        modes = [None] * 4
        dist.all_gather_object(modes, (arm, config_sha))
        if any(item != modes[0] for item in modes):
            raise RuntimeError('WORLD arm/config identity mismatch')
        parallel_state.initialize_model_parallel(tensor_model_parallel_size=1, pipeline_model_parallel_size=1,
                                                 expert_model_parallel_size=2, expert_tensor_parallel_size=1)
        random.seed(2026); np.random.seed(2026); torch.manual_seed(2026)
        tensor_parallel.model_parallel_cuda_manual_seed(2026)
        rng_before_build = rng_snapshot(device)
        cfg = proxy_config(raw)
        cfg['text_config']['num_hidden_layers'] = 48
        cfg['text_config']['layer_types'] = raw['text_config']['layer_types']
        cfg['text_config']['num_experts'] = 16
        cfg['text_config']['num_experts_per_tok'] = 10
        cfg['text_config']['max_position_embeddings'] = 128
        model_cfg = AutoBridge.from_hf_config(Qwen4ExpConfig.from_dict(cfg)).get_model_config()
        t = model_cfg.transformer
        for name, value in [('tensor_model_parallel_size', 1), ('pipeline_model_parallel_size', 1),
                            ('context_parallel_size', 1), ('expert_model_parallel_size', 2),
                            ('expert_tensor_parallel_size', 1), ('moe_router_load_balancing_type', 'none'),
                            ('moe_aux_loss_coeff', 0.0), ('bf16', True), ('params_dtype', torch.bfloat16),
                            ('perform_initialization', False), ('use_cpu_initialization', False),
                            ('ple_embedding_sharding', 'ep'), ('ple_freeze_ngram_embeddings', True),
                            ('moe_single_grouped_weight', False), ('moe_single_grouped_bias', False),
                            ('calculate_per_token_loss', True), ('moe_router_fusion', False),
                            ('moe_shared_expert_overlap', False), ('moe_token_dispatcher_type', 'alltoall'),
                            ('overlap_dispatch_backward_with_experts_wgrad', False),
                            ('overlap_moe_expert_parallel_comm', False), ('moe_use_grouped_tensor', False),
                            ('moe_expert_capacity_factor', None), ('moe_expert_rank_capacity_factor', None),
                            ('moe_token_dropping', False), ('use_transformer_engine_op_fuser', False),
                            ('cuda_graph_impl', 'none'), ('recompute_granularity', None),
                            ('recompute_method', None), ('recompute_num_layers', None)]:
            setattr(t, name, value)
        if t.fp8 is not None or t.fp4 is not None:
            raise RuntimeError('tiny probe requires BF16 without FP8/FP4')
        model_cfg.seq_length, model_cfg.init_model_with_meta_device = 64, False
        pg = ProcessGroupCollection.use_mpu_process_groups()
        ep_rank = dist.get_rank(pg.ep)
        if dist.get_process_group_ranks(pg.ep) != [2*(rank//2), 2*(rank//2)+1]:
            raise RuntimeError('unexpected EP2 group membership')
        if dist.get_process_group_ranks(pg.expt_dp) != [rank%2, rank%2+2]:
            raise RuntimeError('unexpected EDP2 group membership')
        with world_engram_cpu_initialization():
            model = build_flash_next_vl_model(model_cfg, pg)
        model.train()
        embedding, = (module for module in model.modules() if isinstance(module, FrozenEPNgramEmbedding))
        initial_experts = seed_model(model, embedding, rank, ep_rank)
        replica_experts = [None] * 4
        dist.all_gather_object(replica_experts, initial_experts)
        if (replica_experts[0] != replica_experts[2] or replica_experts[1] != replica_experts[3]
                or set(replica_experts[0]) & set(replica_experts[1])
                or len(set(replica_experts[0]) | set(replica_experts[1])) != 49 * 2 * 16):
            raise RuntimeError('logical expert initialization/EDP replicas do not match contract')
        for layer in range(49):
            for fc in (1, 2):
                # Hash equality of different expert IDs would make the test
                # non-discriminating, so explicitly reject such collisions.
                prefix = (f'language_model.decoder.layers.{layer}.mlp.experts.linear_fc{fc}.weight'
                          if layer < 48 else f'mtp.decoder.layers.0.mlp.experts.linear_fc{fc}.weight')
                entries = {**replica_experts[0], **replica_experts[1]}
                try:
                    values = [entries[prefix + str(i)] for i in range(16)]
                except KeyError as exc:
                    raise RuntimeError('logical expert parameter names differ from pinned tiny model') from exc
                if len(set(values)) != 16:
                    raise RuntimeError('logical experts are not distinguishable in initialization')
        enable_flash_next_full_sft([model], expected_indexers=13, freeze_engram=True)
        prepare_flash_next_fsdp_model([model], init=None, expected_world_size=4,
                                      expected_frozen_engram=True, require_verified_import=False,
                                      dedicated_frozen_lookup_group=True)
        model.cuda(device)
        if embedding.weight.requires_grad or embedding._frozen_host_engram_owner.checkpoint_weight.device.type != 'cpu':
            raise RuntimeError('frozen CPU Engram owner invalid')
        guard = TinyNoCheckpointScope(training=training, checkpointing=checkpointing, dcp=torch_dcp,
                                      dist_checkpointing=dist_checkpointing, callbacks=callbacks)
        with guard:
            initial_extra = expert_extra_state(model)
            extra_replicas = [None] * 4
            dist.all_gather_object(extra_replicas, initial_extra)
            if any(row != extra_replicas[0] for row in extra_replicas):
                raise RuntimeError('WORLD TE expert extra state differs before mapping')
            installed = install_tiny_static_owner(model, document(arm), ep_group=pg.ep, edp_group=pg.expt_dp,
                                                  dispatcher_type=MoEAlltoAllTokenDispatcher, checkpoint_guard=guard,
                                                  no_save=True, fresh_no_optimizer=True)
            if expert_extra_state(model) != initial_extra:
                raise RuntimeError('TE expert extra state changed during mapping')
            float16 = Float16Module(t, model)
            ddp = DistributedDataParallelConfig(use_megatron_fsdp=True, megatron_fsdp_version=2,
                data_parallel_sharding_strategy='optim_grads_params', expert_data_parallel_sharding_strategy='optim_grads_params',
                megatron_fsdp_main_params_dtype=torch.bfloat16, megatron_fsdp_main_grads_dtype=torch.float32,
                overlap_grad_reduce=False, average_in_collective=False)
            wrapped = FullyShardedDataParallelV2(t, ddp, float16, device=device, pg_collection=pg)
            params = [p for p in wrapped.parameters() if p.requires_grad]
            opt_cfg = OptimizerConfig(optimizer='adam', lr=0.001, weight_decay=0.0, adam_beta1=0.9,
                                      adam_beta2=0.95, adam_eps=1e-8, bf16=True, clip_grad=1.0,
                                      use_precision_aware_optimizer=True)
            from functools import partial
            factory = partial(BucketedCPUShardAdamW, bucket_bytes=8 << 20, pageable_master=False,
                              synchronize_preflight=True, overlap_transfers=False)
            guarded_cls = make_cpu_fsdp_optimizer(FullyShardedOptimizer, owner_key='cpu_adamw_owners',
                                                  load_owner_key='cpu_adamw_owners', optimizer_factory=factory,
                                                  enforce_global_finite=True)
            temporary = torch.optim.AdamW(params, lr=0.001, weight_decay=0.0, betas=(0.9, 0.95), eps=1e-8)
            guarded_optimizer = guarded_cls(temporary, opt_cfg, None, None, model_chunks=[wrapped])
            guarded_optimizer.grad_stats_parallel_group = dist.group.WORLD
            opt = guarded_optimizer.optimizer
            opt.initialize()
            names = {p: n for n, p in wrapped.named_parameters() if p in opt.state}
            if set(names) != set(opt.state):
                raise RuntimeError('optimizer ownership missing')
            trainable_names = sorted(n for n, p in wrapped.named_parameters() if p.requires_grad)
            optimizer_owner_names = sorted(names.values())
            if not trainable_names or not optimizer_owner_names:
                raise RuntimeError("trainable parameter or optimizer owner list empty")
            batch = input_batch(model, rank)
            counts = batch_loss_counts(batch)
            vec = torch.tensor([counts.ce, counts.mtp, *counts.qsa], dtype=torch.int64, device=device)
            dist.all_reduce(vec)
            values = vec.cpu().tolist()
            if min(values) <= 0:
                raise RuntimeError('invalid synthetic supervision')
            global_counts = LossCounts(values[0], values[1], tuple(values[2:]))
            writer = TensorArchive(out, rank)
            handles = []
            try:
                for p, name in names.items():
                    writer.add('init_weight', name, p)
                    for key in ('master_param', 'exp_avg', 'exp_avg_sq', 'step'):
                        writer.add('init_optimizer_' + key, name, opt.state[p][key])
                routes = {}
                def observe_router(name):
                    def observe(_module, _args, output):
                        index = routes.get(name, 0); routes[name] = index + 1
                        probs, route = output
                        if (route.ndim != 2 or route.shape[1] != 16 or route.dtype != torch.bool
                                or probs.shape != route.shape or not bool((route.sum(dim=1) == 10).all())
                                or not bool(torch.isfinite(probs).all())
                                or not bool((probs.masked_select(~route) == 0).all())):
                            raise RuntimeError('router did not produce finite logical Top-10 probabilities')
                        writer.add('router', name + '/' + str(index), route.detach())
                        writer.add('router_prob', name + '/' + str(index), probs.detach())
                    return observe
                for i, layer in enumerate(model.language_model.decoder.layers):
                    handles.append(layer.mlp.router.register_forward_hook(observe_router(f'trunk.{i}')))
                handles.append(model.mtp.decoder.layers[0].mlp.router.register_forward_hook(observe_router('mtp.0')))
                results = []
                rng_before_step1 = rng_snapshot(device)
                for step in (1, 2):
                    guard.require_active()
                    print(json.dumps({'rank': rank, 'step': step, 'phase': 'before_forward'}), flush=True)
                    opt.zero_grad(set_to_none=True)
                    output, loss_fn = flash_next_forward_step(iter([batch]), wrapped,
                                                              update_buffer=SimpleNamespace(global_counts=global_counts))
                    if not isinstance(output, FlashNextLossOutput) or len(output.qsa_sums) != 13:
                        raise RuntimeError('missing model outputs')
                    numerator, tokens, _ = loss_fn(output)
                    if not bool(torch.isfinite(numerator).item()):
                        raise RuntimeError('nonfinite loss')
                    for i, value in enumerate(output[:15]):
                        writer.add(f'step{step}_output', f'{i:02}', value.detach())
                    writer.add(f'step{step}_output', 'numerator', numerator.detach())
                    writer.add(f'step{step}_output', 'loss_mask', batch.loss_mask)
                    writer.add(f'step{step}_output', 'mtp_mask', mtp_supervision_mask(batch))
                    numerator.backward()
                    divisor = torch.tensor(int(tokens.item()), dtype=torch.int64, device=device)
                    finalize_model_grads([wrapped], num_tokens=divisor, pg_collection=pg)
                    if int(divisor.item()) != values[0]:
                        raise RuntimeError('global token count mismatch')
                    for param, name in names.items():
                        grad = param.grad
                        if local(param).numel() and (grad is None or local(grad).shape != local(param).shape):
                            raise RuntimeError(f'missing optimizer-owner gradient: {name}')
                        if grad is not None and not bool(torch.isfinite(local(grad)).all().item()):
                            raise RuntimeError('nonfinite gradient')
                        writer.add(f'step{step}_gradient', name, grad)
                    print(json.dumps({'rank': rank, 'step': step, 'phase': 'before_optimizer'}), flush=True)
                    success = guarded_optimizer.step()
                    if not success[0] or opt.poisoned or opt.pending_global_commit:
                        raise RuntimeError('optimizer skipped or not globally committed')
                    sync_model_weights_from_main_weights(wrapped.module.parameters())
                    for param, name in names.items():
                        writer.add(f'step{step}_weight', name, param)
                        for key in ('master_param', 'exp_avg', 'exp_avg_sq', 'step'):
                            writer.add(f'step{step}_optimizer_{key}', name, opt.state[param][key])
                    if len(routes) != 49 or any(count != step for count in routes.values()):
                        raise RuntimeError('router capture missing or repeated')
                    results.append({'step': step, 'loss': float(numerator.detach().cpu()), 'tokens': int(tokens.item())})
                writer.finish()
            finally:
                for handle in handles:
                    handle.remove()
                if not writer.closed:
                    writer.abort()
            report = {'rank': rank, 'status': 'PASS', 'arm': arm, 'config_sha256': config_sha,
                      'mapping_sha256': installed.mapping_sha256, 'logical_by_physical': list(document(arm)['logical_experts_by_layer_and_owner'][0][0] + document(arm)['logical_experts_by_layer_and_owner'][0][1]),
                      'ep_rank': ep_rank, 'results': results, 'routes': routes,
                      'input_sha256': {name: digest(getattr(batch, name)) for name in ('input_ids', 'labels', 'loss_mask', 'pixel_values', 'image_grid_thw', 'position_ids')},
                      'frozen_engram_sha256': digest(embedding._frozen_host_engram_owner.checkpoint_weight),
                      'expert_extra_state': initial_extra,
                      'trainable_names': trainable_names, 'optimizer_owner_names': optimizer_owner_names,
                      'rng_before_build': rng_before_build, 'rng_before_step1': rng_before_step1,
                      'rng_after': rng_snapshot(device),
                      'scope': 'random 48-layer tiny WORLD4 EP2/EDP2, synthetic, no checkpoint or MFU'}
            (out / f'owner-tiny-rank-{rank}.json').write_text(json.dumps(report, sort_keys=True) + '\n')
        dist.barrier()
        parallel_state.destroy_model_parallel()
        dist.destroy_process_group()
    except BaseException:
        # No explicit distributed destroy here: torchrun observes the original
        # exception and the authorized external process-tree guard reaps peers.
        raise


if __name__ == '__main__':
    main()
