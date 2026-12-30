"""Research-only, all-rank GA3 launcher identity contract.

Not a launcher, a security boundary, or a grant of data access. The future
runner must derive ``observed`` from the actual runtime, independently verify
all source/model/plan/code and permission evidence, and bind this check and
its callback list to the trainer invocation. Never log private data or the
caller-provided evidence identifiers. A hard-dead peer or a broken process
group requires a bounded process-group timeout and an external supervisor.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import re

import torch
import torch.distributed as dist

_SCHEME = 'ga3-research-launch-binding-v1'
_CLOCK = 'per-rank-monotonic-entry-to-entry-world-max-incomplete-v1'
_KEYS = frozenset({
    'scheme', 'variant', 'physical_seqlen', 'micro_batch_size', 'grad_accumulation',
    'global_batch_size', 'precision', 'fp8', 'expert_topk', 'expert_parallel',
    'world_size', 'data_parallel', 'tensor_parallel', 'pipeline_parallel',
    'context_parallel', 'expert_tensor_parallel', 'fsdp_version', 'no_save',
    'resume', 'data_kind', 'router_sample_interval', 'mfu_sample_interval',
    'timing_definition', 'source_identity', 'source_permission_proof',
    'plan_identity', 'plan_source_proof', 'model_identity', 'code_identity',
    'runtime_identity', 'run_identity', 'steps', 'repetitions',
})
_IDENTITIES = frozenset({'source_identity', 'source_permission_proof', 'plan_identity',
                         'plan_source_proof', 'model_identity', 'code_identity',
                         'runtime_identity', 'run_identity'})
# A plan must be independently proven to contain the same whole source samples;
# plan identity, run identity and microbatch geometry differ between arms.
_ARM_FIELDS = frozenset({'variant', 'grad_accumulation', 'global_batch_size',
                         'plan_identity', 'plan_source_proof', 'run_identity'})


@dataclass(frozen=True)
class ResearchBinding:
    rank: int
    world_size: int
    arm_fingerprint: str
    comparison_fingerprint: str
    status: str = 'RESEARCH_INCOMPLETE_NOT_TRAINING_AUTHORIZATION'


def _canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=True,
                      allow_nan=False).encode('ascii')


def _hash(value):
    return hashlib.sha256(_canonical(value)).digest()


def _local_validate(manifest, observed, verify_private_evidence, rank, local_rank,
                    node_identity, *, world_size, local_world_size):
    if type(manifest) is not dict or set(manifest) != _KEYS or type(observed) is not dict:
        raise ValueError('invalid research manifest schema')
    if _canonical(manifest) != _canonical(observed):
        raise ValueError('observed runtime differs from the declared binding')
    if any(type(manifest[k]) is not str or re.fullmatch('[0-9a-f]{64}', manifest[k]) is None
           for k in _IDENTITIES):
        raise ValueError('missing research identity')
    variant = manifest['variant']
    if variant not in ('A', 'A_prime', 'B'):
        raise ValueError('unknown research variant')
    ga = 3 if variant == 'B' else 4
    fixed = {'scheme': _SCHEME, 'physical_seqlen': 2048, 'micro_batch_size': 1,
             'grad_accumulation': ga, 'global_batch_size': 16 * ga, 'precision': 'bf16',
             'fp8': False, 'expert_topk': 10, 'expert_parallel': 8, 'world_size': 16,
             'data_parallel': 16, 'tensor_parallel': 1, 'pipeline_parallel': 1,
             'context_parallel': 1, 'expert_tensor_parallel': 1, 'fsdp_version': 2,
             'no_save': True, 'resume': False, 'data_kind': 'private_fixed_whole_samples',
             'router_sample_interval': 1, 'mfu_sample_interval': 1,
             'timing_definition': _CLOCK}
    if any(type(manifest[k]) is not type(value) or manifest[k] != value for k, value in fixed.items()):
        raise ValueError('research recipe differs')
    if (type(manifest['steps']) is not int or type(manifest['repetitions']) is not int
            or not 1 <= manifest['repetitions'] <= 10
            or not 1 <= manifest['steps'] <= 6 * manifest['repetitions']):
        raise ValueError('invalid research iteration range')
    if (type(rank) is not int or type(local_rank) is not int or rank < 0 or rank >= world_size
            or local_rank != rank % local_world_size or type(node_identity) is not str
            or re.fullmatch('[0-9a-f]{64}', node_identity) is None):
        raise ValueError('invalid rank topology')
    # This callable is mandatory and must independently verify data permission,
    # plan-to-source binding, model/code/runtime provenance and actual settings.
    # Passing a callback is not itself evidence or an authorization mechanism.
    if not callable(verify_private_evidence) or verify_private_evidence(manifest) is not True:
        raise ValueError('research evidence verification failed')
    shared = {k: v for k, v in manifest.items() if k not in _ARM_FIELDS}
    return _hash(manifest), _hash(shared), bytes.fromhex(node_identity)


def _coordinate(manifest, observed, verify_private_evidence, *, local_rank, node_identity,
                world_size, local_world_size):
    if not dist.is_initialized() or dist.get_world_size() != world_size:
        raise RuntimeError('research process group is unavailable or has the wrong size')
    rank = dist.get_rank()
    local_failed = False
    try:
        arm, comparison, node = _local_validate(manifest, observed, verify_private_evidence,
                                                 rank, local_rank, node_identity,
                                                 world_size=world_size, local_world_size=local_world_size)
    except Exception:
        local_failed = True
        arm = comparison = node = bytes(32)
    # A fixed-size tensor avoids object deserialization and ensures a local
    # validation error still participates in the same WORLD collective.
    backend = dist.get_backend()
    if backend == 'gloo':
        device = torch.device('cpu')
    elif backend == 'nccl':
        device = torch.device('cuda', torch.cuda.current_device())
    else:
        raise RuntimeError('research binding requires Gloo or NCCL')
    raw = [int(local_failed), rank, local_rank if type(local_rank) is int and 0 <= local_rank < 256 else 255]
    raw.extend(arm + comparison + node)
    send = torch.tensor(raw, dtype=torch.int64, device=device)
    received = [torch.empty_like(send) for _ in range(world_size)]
    try:
        dist.all_gather(received, send)
        records = [tensor.cpu().tolist() for tensor in received]
        if any(row[0] != 0 or row[1] != i or row[2] != i % local_world_size
               for i, row in enumerate(records)):
            raise ValueError('a rank failed local admission or rank topology')
        if any(row[3:67] != records[0][3:67] for row in records):
            raise ValueError('rank identities differ')
        nodes = [tuple(records[i][67:99]) for i in range(0, world_size, local_world_size)]
        if len(set(nodes)) != len(nodes) or any(tuple(row[67:99]) != nodes[i // local_world_size]
                                                for i, row in enumerate(records)):
            raise ValueError('node identities differ from rank topology')
    except Exception:
        raise RuntimeError('research launch identity rejected on WORLD; do not train') from None
    return ResearchBinding(rank, world_size, arm.hex(), comparison.hex())


def validate_research_launcher_binding(manifest, observed, verify_private_evidence, *, local_rank,
                                       node_identity):
    """Check declarations and caller-verified evidence across exactly 2x8 ranks.

    The result is explicitly incomplete. Only call from a future runner that
    supplies actual local runtime identity and independently authenticated
    evidence; successful comparison cannot authorize access or launch training.
    Never serialize private identifiers, derived fingerprints, or raw evidence into logs.
    """
    return _coordinate(manifest, observed, verify_private_evidence, local_rank=local_rank,
                       node_identity=node_identity, world_size=16, local_world_size=8)
