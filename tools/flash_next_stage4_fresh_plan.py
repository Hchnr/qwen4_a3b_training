"""In-memory planning for a fresh, user-authorized Action58 research update.

No old offline-only plan, archive, GPU, model, optimizer or launcher is used.
The input must be freshly captured from the actual fixed Action58 provider;
this module does not authenticate that assertion or grant data access. Plan
objects contain private records and must not be printed, persisted, pickled,
or sent outside the authorized node. Training integration and independent
input/provenance admission are deliberately absent.
"""
from collections import Counter
from dataclasses import dataclass
import math
import random
import resource
import sys
import time

from qwen_sft.data.loader import Delivered


_PLAN_CODES = frozenset({'capture_envelope', 'capture_identity', 'source_envelope', 'source_identity',
    'sample_geometry', 'source_geometry', 'target_geometry', 'target_coverage', 'target_order',
    'plan_envelope', 'geometry_infeasible', 'search_exhausted', 'search_timeout', 'search_configuration',
    'resource_budget', 'source_timeout', 'source_capture', 'event_delivery', 'preparation_internal'})


class FreshPlanIssue(RuntimeError, ValueError):
    """Fixed, non-sensitive diagnostic code; no private exception text."""
    def __init__(self, code):
        if code not in _PLAN_CODES:
            raise ValueError('invalid plan diagnostic code')
        self.code = code
        super().__init__('independent node source preparation rejected')


@dataclass(frozen=True, repr=False)
class FreshNodePlan:
    node: int
    iteration: int
    source_packs: tuple
    aprime: tuple
    b: tuple

    def __repr__(self):
        return '<private fresh research plan; training admission not established>'

    def __reduce__(self):
        raise RuntimeError('fresh private research plan cannot be serialized')

    __getstate__ = __reduce__


def _dims(sample):
    if type(sample) is not Delivered or sample.samples or sample.skips:
        raise FreshPlanIssue('sample_geometry')
    length, vision, supervised = (sample.trace.get(k) for k in
                                  ('sequence_length', 'vision_tokens', 'supervised_tokens'))
    if (any(type(x) is not int for x in (length, vision, supervised)) or
            not 0 < length <= 2048 or not 0 <= vision <= min(length, 730)
            or not 0 <= supervised <= length):
        raise FreshPlanIssue('sample_geometry')
    return length, vision


def _validated_source(source_packs, node, iteration):
    if (type(node) is not int or node not in (0, 1) or type(iteration) is not int or iteration < 1
            or type(source_packs) not in (tuple, list) or len(source_packs) != 32):
        raise FreshPlanIssue('source_envelope')
    expected = {(rank, slot) for rank in range(8 * node, 8 * node + 8)
                for slot in range((iteration - 1) * 4, iteration * 4)}
    source = {}
    for pack in source_packs:
        if type(pack) is not Delivered or (pack.rank, pack.global_id) not in expected:
            raise FreshPlanIssue('source_identity')
        key = (pack.rank, pack.global_id)
        if key in source or pack.skips or not pack.samples:
            raise FreshPlanIssue('source_identity')
        lengths, visions = [], []
        for ordinal, sample in enumerate(pack.samples):
            if sample.rank != pack.rank:
                raise FreshPlanIssue('source_identity')
            length, vision = _dims(sample)
            lengths.append(length); visions.append(vision)
        if (sum(lengths) > 2048 or pack.trace.get('sequence_length') != sum(lengths)
                or pack.trace.get('vision_tokens') != sum(visions)
                or pack.trace.get('supervised_tokens') != sum(s.trace['supervised_tokens'] for s in pack.samples)
                or pack.trace.get('physical_sequence_length') != 2048
                or pack.trace.get('padding_tokens') != 2048 - sum(lengths)):
            raise FreshPlanIssue('source_geometry')
        source[key] = pack
    if set(source) != expected:
        raise FreshPlanIssue('source_identity')
    samples = {}
    for (rank, slot), pack in sorted(source.items()):
        for ordinal, sample in enumerate(pack.samples):
            ident = (rank, slot, ordinal)
            samples[ident] = sample
    return source, samples


def _validate_packs(groups, samples, *, ga, node):
    if type(groups) not in (tuple, list) or len(groups) != 8:
        raise FreshPlanIssue('target_geometry')
    seen = []
    for packs in groups:
        if type(packs) not in (tuple, list) or len(packs) != ga:
            raise FreshPlanIssue('target_geometry')
        for pack in packs:
            if type(pack) not in (tuple, list) or not 1 <= len(pack) <= 3:
                raise FreshPlanIssue('target_geometry')
            dims = []
            for ident in pack:
                if type(ident) is not tuple or len(ident) != 3 or ident not in samples:
                    raise FreshPlanIssue('target_coverage')
                dims.append(_dims(samples[ident])); seen.append(ident)
            if sum(x[0] for x in dims) > 2048 or sum(x[1] for x in dims) > 730:
                raise FreshPlanIssue('target_geometry')
    if Counter(seen) != Counter({ident: 1 for ident in samples}):
        raise FreshPlanIssue('target_coverage')


def audit_fresh_node(plan):
    """Independently enforce occurrence coverage, capacity and within-rank order."""
    if type(plan) is not FreshNodePlan:
        raise FreshPlanIssue('plan_envelope')
    _, samples = _validated_source(plan.source_packs, plan.node, plan.iteration)
    _validate_packs(plan.aprime, samples, ga=4, node=plan.node)
    _validate_packs(plan.b, samples, ga=3, node=plan.node)
    for four, three in zip(plan.aprime, plan.b, strict=True):
        if [x for group in four for x in group] != [x for group in three for x in group]:
            raise FreshPlanIssue('target_order')
    return True


def _bounded_pack_search(samples, *, max_attempts, max_seconds):
    """Deterministic finite best/worst/first-fit search; unknown on exhaustion.

    Every candidate uses the same capacity rules. Only elementary capacity
    bounds prove infeasibility; search timeout/exhaustion do not prove it.
    """
    if (type(max_attempts) is not int or not 1 <= max_attempts <= 384
            or type(max_seconds) not in (int, float) or not math.isfinite(max_seconds)
            or max_seconds < 0 or max_seconds > 30):
        raise FreshPlanIssue('search_configuration')
    identities = sorted(samples)
    dimensions = {ident: _dims(samples[ident]) for ident in identities}
    if (not 32 <= len(identities) <= 72 or sum(x[0] for x in dimensions.values()) > 24 * 2048
            or sum(x[1] for x in dimensions.values()) > 24 * 730):
        raise FreshPlanIssue('geometry_infeasible')
    deadline = time.monotonic() + max_seconds
    for attempt in range(max_attempts):
        if time.monotonic() >= deadline:
            raise FreshPlanIssue('search_timeout')
        seed, strategy = divmod(attempt, 3)
        if seed == 0:
            order = sorted(identities, key=lambda ident: (-dimensions[ident][0],
                                                           -dimensions[ident][1], ident))
        else:
            rng = random.Random(seed)
            jitter = {ident: rng.randrange(-256, 257) for ident in identities}
            order = sorted(identities, key=lambda ident: (-dimensions[ident][0] + jitter[ident],
                                                           -dimensions[ident][1], ident))
        bins, failed = [], False
        for index, ident in enumerate(order):
            if index % 8 == 0 and time.monotonic() >= deadline:
                raise FreshPlanIssue('search_timeout')
            length, vision = dimensions[ident]
            remaining, needs = len(order) - index, 24 - len(bins)
            fits = ([bucket for bucket in bins if len(bucket[0]) < 3 and bucket[1] + length <= 2048
                     and bucket[2] + vision <= 730] if remaining > needs else [])
            if fits:
                if strategy == 0:
                    chosen = fits[0]
                elif strategy == 1:
                    chosen = max(fits, key=lambda bucket: (bucket[1], bucket[2]))
                else:
                    chosen = min(fits, key=lambda bucket: (bucket[1], bucket[2]))
            else:
                if len(bins) >= 24:
                    failed = True
                    break
                chosen = [[], 0, 0]
                bins.append(chosen)
            chosen[0].append(ident); chosen[1] += length; chosen[2] += vision
        if not failed and len(bins) == 24 and sum(len(bucket[0]) >= 2 for bucket in bins) >= 8:
            return [bucket[0] for bucket in bins]
    raise FreshPlanIssue('search_exhausted')


def build_fresh_node(source_packs, *, node, iteration, max_search_attempts=96, max_search_seconds=10):
    """Bounded deterministic packing; exhaustion is unknown, never infeasible."""
    source, samples = _validated_source(source_packs, node, iteration)
    bins = _bounded_pack_search(samples, max_attempts=max_search_attempts, max_seconds=max_search_seconds)
    multi = [bucket for bucket in bins if len(bucket) >= 2]
    other = [bucket for bucket in bins if len(bucket) == 1]
    triples = [[multi.pop(0)] for _ in range(8)]
    rest = multi + other
    for row in triples:
        row.extend([rest.pop(0), rest.pop(0)])
    b = tuple(tuple(tuple(pack) for pack in row) for row in triples)
    aprime = tuple(((row[0][0],), tuple(row[0][1:]), *row[1:]) for row in b)
    plan = FreshNodePlan(node, iteration, tuple(source[key] for key in sorted(source)), aprime, b)
    audit_fresh_node(plan)
    return plan


@dataclass(frozen=True, repr=False)
class FreshSourceCapture:
    rank: int
    records: tuple
    source_fingerprints: tuple

    def __repr__(self):
        return '<private fresh source capture; training admission not established>'

    def __reduce__(self):
        raise RuntimeError('fresh private source capture cannot be serialized')

    __getstate__ = __reduce__


def capture_fresh_action58_update(loader, *, precompute_mrope):
    """Capture and re-fetch the first real fixed-source Action58 update on CPU.

    Opens no provider and uses no historical trace or offline plan. Caller
    constructs the real loader and independently proves its data authorization
    and source/model identities. This consumes and closes the loader; it is
    deliberately not a training or resumable loader. Any private inputs remain
    in memory, and all errors are sanitized.
    """
    import copy
    import torch
    from qwen_sft.data.loader import TransactionalLoader
    from qwen_sft.data.action58 import _batch_trace
    from qwen_sft.data.schedule import EpisodeSharder
    from tools.flash_next_stage4_real_data_audit import check_occurrence, check_pack, check_source_pack

    try:
        if (type(loader) is not TransactionalLoader or loader.dp_size != 16
                or loader.grad_accumulation != 4 or loader.schedule.mode != 'fixed'
                or loader.physical_workers or loader.prefetch_limit or loader.iteration != 0
                or loader.pending or loader._started or loader._closed
                or type(precompute_mrope) is not bool or loader.pack_token_budget != 2048
                or set(loader._fingerprints) != {'run', 'manifest', 'source_specs', 'episode_metadata',
                                                  'megatron', 'hf'}):
            raise ValueError('requires fresh fixed Action58 GA4 source loader')
        batches = [next(loader) for _ in range(4)]
        records = tuple(loader.pending)
        if len(records) != 4:
            raise ValueError('incomplete source update')
        sharders = {source: EpisodeSharder(sharder.blocks, seed=loader.schedule.seed,
                                           total_streams=16 * loader._workers[source])
                    for source, sharder in loader._sharders.items()}
        for expected_slot, (pack, actual) in enumerate(zip(records, batches, strict=True)):
            if pack.rank != loader.dp_rank or pack.global_id != expected_slot or not pack.samples:
                raise FreshPlanIssue('source_identity')
            fetched = [check_occurrence({'origin_rank': loader.dp_rank, 'sample': sample.to_record()},
                                        loader, sharders) for sample in pack.samples]
            for sample, item in zip(pack.samples, fetched, strict=True):
                actual_trace = _batch_trace(item.batch)
                if any(actual_trace[key] != sample.trace.get(key) for key in actual_trace):
                    raise ValueError('freshly hashed source tensor differs from captured trace')
            check_source_pack(pack.to_record(), fetched, loader)
            rebuilt = check_pack([item.batch for item in fetched], 2048, precompute_mrope=precompute_mrope)
            for name in ('input_ids', 'labels', 'loss_mask', 'pixel_values', 'image_grid_thw', 'position_ids'):
                left, right = getattr(actual, name), getattr(rebuilt, name)
                if (left is None) != (right is None) or (left is not None and not torch.equal(left, right)):
                    raise ValueError('source batch does not match real refetch')
            if (actual.lengths != rebuilt.lengths or actual.segment_lengths != rebuilt.segment_lengths
                    or actual.padding_tokens != rebuilt.padding_tokens):
                raise ValueError('source boundaries do not match real refetch')
        fingerprints = tuple(sorted(copy.deepcopy(loader._fingerprints).items()))
        return FreshSourceCapture(loader.dp_rank, copy.deepcopy(records), fingerprints)
    except Exception:
        raise RuntimeError('fresh Action58 source capture rejected') from None
    finally:
        if isinstance(loader, TransactionalLoader):
            loader.abort()


def assemble_fresh_node(captures, *, node):
    """Build one fresh plan only from eight matching rank-local captures.

    The caller must establish the node-local transport and all-rank failure
    vote. Capture objects and their data are private; neither this helper nor
    an in-memory match authenticates a source or allows training.
    """
    if (type(node) is not int or node not in (0, 1) or type(captures) not in (tuple, list)
            or len(captures) != 8 or any(type(x) is not FreshSourceCapture for x in captures)):
        raise FreshPlanIssue('capture_envelope')
    ordered = sorted(captures, key=lambda capture: capture.rank)
    if ([x.rank for x in ordered] != list(range(node * 8, node * 8 + 8))
            or any(x.source_fingerprints != ordered[0].source_fingerprints for x in ordered)
            or any(len(x.records) != 4 for x in ordered)):
        raise FreshPlanIssue('capture_identity')
    return build_fresh_node(tuple(pack for capture in ordered for pack in capture.records),
                            node=node, iteration=1)


def read_fresh_research_packs(plan, *, variant, rank):
    """Return private Delivered samples for one rank; never an admission proof."""
    audit_fresh_node(plan)
    if type(rank) is not int or rank not in range(plan.node * 8, plan.node * 8 + 8):
        raise ValueError('rank is outside this private node plan')
    if variant not in ('A', 'A_prime', 'B'):
        raise ValueError('unknown research variant')
    sources = {(p.rank, p.global_id, i): sample for p in plan.source_packs
               for i, sample in enumerate(p.samples)}
    if variant == 'A':
        ids = tuple(tuple((p.rank, p.global_id, i) for i in range(len(p.samples)))
                    for p in plan.source_packs if p.rank == rank)
    else:
        ids = (plan.aprime if variant == 'A_prime' else plan.b)[rank % 8]
    return tuple(tuple(sources[ident] for ident in pack) for pack in ids)


def validate_project_action58_binding(base_loader, runtime, settings):
    """Match the fresh loader to the project's fixed Action58 provider recipe.

    This checks recipe and provider provenance, not OS isolation, legal
    permission, or protection against malicious in-process monkeypatching.
    ``build_action58_loader`` has already checked the published manifest,
    training-eligible source contracts and rank metadata when it was built.
    """
    import re
    from qwen_sft.assets import MEGATRON_REVISION
    from qwen_sft.config import RunSettings
    from qwen_sft.data.action58 import LoaderRuntime
    from qwen_sft.data.catalogs import EXPECTED_MANIFEST_SHA256, EXPECTED_TOML_SHA256
    from qwen_sft.data.loader import TransactionalLoader

    project_manifest = ('/share-mixed/project/eai_pwm/home/hcr/repos/cosmos-framework-pwm/'
                        'examples/toml/sft_config/action128_pretrain_state_h1_58src_192gpu.toml')
    if type(settings) is not RunSettings or type(runtime) is not LoaderRuntime:
        raise ValueError('project Action58 runtime and settings required')
    settings.validate()
    data, sft, parallel = settings.data, settings.sft, settings.parallel
    if (type(base_loader) is not TransactionalLoader or runtime.loader is not base_loader
            or not runtime.readers or data.manifest_toml != project_manifest
            or data.manifest_sha256 != EXPECTED_TOML_SHA256
            or data.ordered_pairs_sha256 != EXPECTED_MANIFEST_SHA256
            or data.expected_sources != 58 or data.mode != 'fixed'
            or tuple(data.fixed_sources) != (27, 30, 52) or data.physical_workers or data.prefetch_limit
            or sft.sequence_length != 2048 or not sft.packing or not sft.fixed_length_padding
            or sft.pack_token_budget != 2048 or settings.gradient_accumulation(16) != 4
            or base_loader._fingerprints.get('run') != settings.fingerprint
            or base_loader._fingerprints.get('manifest') != EXPECTED_MANIFEST_SHA256
            or base_loader._fingerprints.get('megatron') != MEGATRON_REVISION
            or base_loader._fingerprints.get('hf') != settings.model.hf_revision
            or any(not isinstance(base_loader._fingerprints.get(key), str)
                   or re.fullmatch('[0-9a-f]{64}', base_loader._fingerprints[key]) is None
                   for key in ('source_specs', 'episode_metadata'))
            or base_loader.schedule.mode != 'fixed' or base_loader.schedule.seed != data.seed
            or tuple(base_loader.schedule.fixed_sources) != tuple(data.fixed_sources)
            or base_loader._schedule_identity != base_loader.schedule.identity()
            or base_loader._execution.get('settings') != {key: getattr(parallel, key)
                                                           for key in ('tp', 'pp', 'cp', 'ep', 'etp')}
            or getattr(base_loader.fetch, '__module__', None) != 'qwen_sft.data.action58'
            or getattr(base_loader.fetch, '__qualname__', None) != 'build_action58_loader.<locals>.fetch'
            or getattr(base_loader.collate, '__module__', None) != 'qwen_sft.data.action58'
            or getattr(base_loader.collate, '__qualname__', None) != 'build_action58_loader.<locals>.collate'):
        raise ValueError('project Action58 source binding mismatch')
    return True


@dataclass(frozen=True)
class NodePreparationMetrics:
    capture_elapsed_ns: tuple
    peak_process_rss_bytes: tuple
    total_elapsed_ns: int
    coordination_elapsed_ns: int = 0
    status: str = 'INCOMPLETE_PROCESS_LIFETIME_RSS'


def _process_peak_rss_bytes():
    if sys.platform != 'linux':
        raise RuntimeError('Linux process peak RSS is required')
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024


def rebuild_node_without_private_transport(base_loader, *, runtime, settings, precompute_mrope,
                                           max_prepare_seconds, max_capture_seconds, max_rss_bytes,
                                           on_progress=None, milp_fallback=False):
    """Independently re-fetch all 8 same-node sources; no record transfer.

    The base loader must come directly from the project Action58 provider.
    Every rank can construct the same plan from its own access to the existing
    dataset, so no private occurrence is serialized or sent between ranks.
    This deliberately performs up to 8x the single-rank preparation work;
    launcher must account for its I/O and cannot call it a measured train step.
    The caller owns and must close the base loader's runtime/readers. Limits
    are sampled before/after each source capture; an external watchdog and
    memory limit are required to interrupt a blocked or runaway capture.
    """
    from qwen_sft.data.loader import TransactionalLoader

    if (type(base_loader) is not TransactionalLoader or base_loader.dp_size != 16
            or base_loader.grad_accumulation != 4 or base_loader.schedule.mode != 'fixed'
            or base_loader.physical_workers or base_loader.prefetch_limit or base_loader.iteration != 0
            or base_loader.pending or base_loader._started or base_loader._closed
            or base_loader.pack_token_budget != 2048 or type(precompute_mrope) is not bool
            or type(max_rss_bytes) is not int or max_rss_bytes <= 0
            or any(type(x) not in (int, float) or not math.isfinite(x) or x <= 0
                   for x in (max_prepare_seconds, max_capture_seconds))
            or max_capture_seconds > max_prepare_seconds
            or (on_progress is not None and not callable(on_progress)) or type(milp_fallback) is not bool):
        raise ValueError('requires an untouched project Action58 source loader')
    validate_project_action58_binding(base_loader, runtime, settings)
    if precompute_mrope is not settings.data.precompute_mrope:
        raise ValueError('mRoPE preparation differs from the project source recipe')
    node = base_loader.dp_rank // 8
    captures, elapsed, rss = [], [], []
    def emit(event, rank=None, elapsed_ns=None, peak_rss=None):
        if on_progress is not None:
            try:
                on_progress(event, rank, elapsed_ns, peak_rss)
            except Exception:
                raise FreshPlanIssue('event_delivery') from None
    started = time.monotonic_ns()
    deadline = started + int(max_prepare_seconds * 1e9)
    def check_budget():
        now = time.monotonic_ns()
        peak = _process_peak_rss_bytes()
        if now >= deadline or peak > max_rss_bytes:
            raise FreshPlanIssue('resource_budget')
        return now, peak
    try:
        for rank in range(node * 8, node * 8 + 8):
            capture_started, _ = check_budget()
            emit('source_started', rank)
            peer = TransactionalLoader(
                base_loader.schedule, {key: sharder.blocks for key, sharder in base_loader._sharders.items()},
                base_loader.fetch, dp_rank=rank, dp_size=16, grad_accumulation=4,
                fingerprints=base_loader._fingerprints, execution=base_loader._execution['settings'],
                logical_workers=base_loader._workers, max_candidate_skips=base_loader.max_candidate_skips,
                physical_workers=0, prefetch_limit=0,
                samples_per_microbatch=base_loader.samples_per_microbatch,
                pack_token_budget=base_loader.pack_token_budget, collate=base_loader.collate,
            )
            try:
                captured = capture_fresh_action58_update(peer, precompute_mrope=precompute_mrope)
            except Exception:
                raise FreshPlanIssue('source_capture') from None
            captures.append(captured)
            finished, peak = check_budget()
            if finished - capture_started > max_capture_seconds * 1e9:
                raise FreshPlanIssue('source_timeout')
            elapsed.append(finished - capture_started)
            rss.append(peak)
            emit('source_done', rank, elapsed[-1], peak)
        emit('plan_started')
        try:
            plan = assemble_fresh_node(captures, node=node)
        except FreshPlanIssue as exc:
            if not milp_fallback or exc.code not in ('search_exhausted', 'search_timeout'):
                raise
            from tools.flash_next_stage4_milp_plan import solve_fresh_node_milp
            emit('milp_started')
            milp_started = time.monotonic_ns()
            ordered = sorted(captures, key=lambda capture: capture.rank)
            source_packs = tuple(pack for capture in ordered for pack in capture.records)
            plan = solve_fresh_node_milp(source_packs, node=node, iteration=1, max_seconds=20)
            emit('milp_done', None, time.monotonic_ns() - milp_started)
        finished, _ = check_budget()
        emit('plan_done')
        return plan, NodePreparationMetrics(tuple(elapsed), tuple(rss), finished - started)
    except FreshPlanIssue:
        raise
    except Exception as exc:
        # MILP is an optional offline helper, imported only after heuristic
        # exhaustion; preserve only its fixed unknown code.
        if milp_fallback:
            from tools.flash_next_stage4_milp_plan import MilpPlanUnknown
            if isinstance(exc, MilpPlanUnknown):
                raise
        raise FreshPlanIssue('preparation_internal') from None


def _plan_fingerprint(plan):
    """Hash every in-memory record and assignment; the hash remains sensitive."""
    import hashlib
    import struct
    h = hashlib.sha256()

    def visit(value):
        if value is None:
            h.update(b'n')
        elif type(value) is bool:
            h.update(b't' if value else b'f')
        elif type(value) is int:
            raw = str(value).encode('ascii')
            h.update(b'i' + len(raw).to_bytes(8, 'big') + raw)
        elif type(value) is float:
            if not math.isfinite(value):
                raise ValueError('non-finite private source field')
            h.update(b'd' + struct.pack('!d', value))
        elif type(value) is str:
            raw = value.encode('utf-8')
            h.update(b's' + len(raw).to_bytes(8, 'big') + raw)
        elif type(value) in (list, tuple):
            h.update(b'l' + len(value).to_bytes(8, 'big'))
            for item in value:
                visit(item)
        elif type(value) is dict:
            if any(type(key) is not str for key in value):
                raise ValueError('unsupported private source mapping')
            h.update(b'm' + len(value).to_bytes(8, 'big'))
            for key in sorted(value):
                visit(key); visit(value[key])
        else:
            raise ValueError('unsupported private source field')
    visit(plan.node); visit(plan.iteration)
    for pack in plan.source_packs:
        visit(pack.to_record())
    visit(plan.aprime); visit(plan.b)
    return h.digest()


def _coordinated_node_preparation(prepare, *, node_group, world_size, node_size):
    """Fail closed across WORLD; send only a sensitive 32-byte node digest.

    Process-group creation must already have completed in identical order.
    The process group needs a bounded timeout and external supervisor. These
    votes cannot rescue a hard-dead or blocked rank. Hashes are not anonymous.
    """
    import torch
    import torch.distributed as dist

    if (not dist.is_initialized() or dist.get_world_size() != world_size
            or type(node_size) is not int or node_size < 1 or world_size % node_size):
        raise RuntimeError('research node preparation group unavailable')
    backend = dist.get_backend()
    if backend == 'gloo':
        device = torch.device('cpu')
    elif backend == 'nccl':
        device = torch.device('cuda', torch.cuda.current_device())
    else:
        raise RuntimeError('research node preparation backend unsupported')
    rank = dist.get_rank()
    coordinated_started = time.monotonic_ns()

    def agree(failed):
        vote = torch.tensor([int(failed)], dtype=torch.int64, device=device)
        try:
            dist.all_reduce(vote)
            return vote.item() == 0
        except Exception:
            raise RuntimeError('research node preparation WORLD vote failed') from None

    failed = False
    try:
        ranks = list(dist.get_process_group_ranks(node_group))
        expected = list(range((rank // node_size) * node_size, (rank // node_size + 1) * node_size))
        if (ranks != expected or dist.get_backend(node_group) != backend
                or dist.get_rank(node_group) != rank % node_size or not callable(prepare)):
            raise ValueError('node group differs from WORLD topology')
    except Exception:
        failed = True
    if not agree(failed):
        raise RuntimeError('research node preparation rejected on WORLD')
    failed = False
    try:
        plan, metrics = prepare()
        if (type(metrics) is not NodePreparationMetrics or plan.node != rank // node_size
                or len(metrics.capture_elapsed_ns) != 8 or len(metrics.peak_process_rss_bytes) != 8
                or type(metrics.total_elapsed_ns) is not int or metrics.total_elapsed_ns <= 0
                or any(type(v) is not int or v < 0 for v in (*metrics.capture_elapsed_ns,
                                                                *metrics.peak_process_rss_bytes))):
            raise ValueError('invalid private node preparation')
        audit_fresh_node(plan)
        digest = _plan_fingerprint(plan)
    except Exception:
        failed = True
        plan = metrics = None
        digest = bytes(32)
    if not agree(failed):
        raise RuntimeError('research node preparation rejected on WORLD')
    failed = False
    try:
        send = torch.tensor(list(digest), dtype=torch.uint8, device=device)
        gathered = [torch.empty_like(send) for _ in range(node_size)]
        dist.all_gather(gathered, send, group=node_group)
        values = [bytes(item.cpu().tolist()) for item in gathered]
        if any(value != digest for value in values):
            raise ValueError('private node plans differ')
    except Exception:
        failed = True
    if not agree(failed):
        raise RuntimeError('research node preparation rejected on WORLD')
    from dataclasses import replace
    metrics = replace(metrics, coordination_elapsed_ns=time.monotonic_ns() - coordinated_started)
    return plan, metrics


def coordinated_node_preparation(prepare, *, node_group):
    """Check independently rebuilt plans on WORLD16 / 2x8 before any training.

    Call only after independent recipe/source authorization and rank identity
    validation. This is not wired to a trainer, does not admit training, and
    never persists or logs the potentially sensitive node fingerprint.
    """
    return _coordinated_node_preparation(prepare, node_group=node_group, world_size=16, node_size=8)
