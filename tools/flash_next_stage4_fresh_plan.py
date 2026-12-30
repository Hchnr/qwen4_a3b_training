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

from qwen_sft.data.loader import Delivered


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
        raise ValueError('requires whole, unskipped delivered samples')
    length, vision, supervised = (sample.trace.get(k) for k in
                                  ('sequence_length', 'vision_tokens', 'supervised_tokens'))
    if (any(type(x) is not int for x in (length, vision, supervised)) or
            not 0 < length <= 2048 or not 0 <= vision <= min(length, 730)
            or not 0 <= supervised <= length):
        raise ValueError('invalid source sample geometry')
    return length, vision


def _validated_source(source_packs, node, iteration):
    if (type(node) is not int or node not in (0, 1) or type(iteration) is not int or iteration < 1
            or type(source_packs) not in (tuple, list) or len(source_packs) != 32):
        raise ValueError('requires one fresh update of 8 ranks times 4 packs')
    expected = {(rank, slot) for rank in range(8 * node, 8 * node + 8)
                for slot in range((iteration - 1) * 4, iteration * 4)}
    source = {}
    for pack in source_packs:
        if type(pack) is not Delivered or (pack.rank, pack.global_id) not in expected:
            raise ValueError('unexpected source pack')
        key = (pack.rank, pack.global_id)
        if key in source or pack.skips or not pack.samples:
            raise ValueError('duplicate, skipped or unpacked source pack')
        lengths, visions = [], []
        for ordinal, sample in enumerate(pack.samples):
            if sample.rank != pack.rank:
                raise ValueError('source sample rank mismatch')
            length, vision = _dims(sample)
            lengths.append(length); visions.append(vision)
        if (sum(lengths) > 2048 or pack.trace.get('sequence_length') != sum(lengths)
                or pack.trace.get('vision_tokens') != sum(visions)
                or pack.trace.get('physical_sequence_length') != 2048
                or pack.trace.get('padding_tokens') != 2048 - sum(lengths)):
            raise ValueError('source pack geometry mismatch')
        source[key] = pack
    if set(source) != expected:
        raise ValueError('source pack coverage incomplete')
    samples = {}
    for (rank, slot), pack in sorted(source.items()):
        for ordinal, sample in enumerate(pack.samples):
            ident = (rank, slot, ordinal)
            samples[ident] = sample
    return source, samples


def _validate_packs(groups, samples, *, ga, node):
    if type(groups) not in (tuple, list) or len(groups) != 8:
        raise ValueError('target rank coverage incomplete')
    seen = []
    for packs in groups:
        if type(packs) not in (tuple, list) or len(packs) != ga:
            raise ValueError('target accumulation mismatch')
        for pack in packs:
            if type(pack) not in (tuple, list) or not 1 <= len(pack) <= 3:
                raise ValueError('invalid document count')
            dims = []
            for ident in pack:
                if type(ident) is not tuple or len(ident) != 3 or ident not in samples:
                    raise ValueError('unknown source sample')
                dims.append(_dims(samples[ident])); seen.append(ident)
            if sum(x[0] for x in dims) > 2048 or sum(x[1] for x in dims) > 730:
                raise ValueError('target pack exceeds capacity')
    if Counter(seen) != Counter({ident: 1 for ident in samples}):
        raise ValueError('source occurrence coverage mismatch')


def audit_fresh_node(plan):
    """Independently enforce occurrence coverage, capacity and within-rank order."""
    if type(plan) is not FreshNodePlan:
        raise ValueError('wrong plan type')
    _, samples = _validated_source(plan.source_packs, plan.node, plan.iteration)
    _validate_packs(plan.aprime, samples, ga=4, node=plan.node)
    _validate_packs(plan.b, samples, ga=3, node=plan.node)
    for four, three in zip(plan.aprime, plan.b, strict=True):
        if [x for group in four for x in group] != [x for group in three for x in group]:
            raise ValueError('A-prime and B rank order differs')
    return True


def build_fresh_node(source_packs, *, node, iteration):
    """Deterministic bounded greedy planner; reject if it cannot find a packing.

    A is exactly source packs; A-prime and B preserve all source occurrences
    on the same node and the same order on each target rank. This heuristic is
    not a proof that a different feasible packing does not exist.
    """
    source, samples = _validated_source(source_packs, node, iteration)
    items = sorted(samples, key=lambda ident: (-_dims(samples[ident])[0],
                                                -_dims(samples[ident])[1], ident))
    bins = []
    # Fill existing bins first while retaining at least enough items to open 24.
    for index, ident in enumerate(items):
        length, vision = _dims(samples[ident])
        remaining = len(items) - index
        needs = 24 - len(bins)
        chosen = None
        if remaining > needs:
            for bucket in bins:
                if (len(bucket[0]) < 3 and bucket[1] + length <= 2048
                        and bucket[2] + vision <= 730):
                    chosen = bucket
                    break
        if chosen is None:
            if len(bins) >= 24:
                raise ValueError('bounded greedy planner found no packing')
            chosen = [[], 0, 0]
            bins.append(chosen)
        chosen[0].append(ident); chosen[1] += length; chosen[2] += vision
    multi = [bucket[0] for bucket in bins if len(bucket[0]) >= 2]
    other = [bucket[0] for bucket in bins if len(bucket[0]) == 1]
    if len(bins) != 24 or len(multi) < 8:
        raise ValueError('bounded greedy planner cannot produce four A-prime packs per rank')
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
                raise ValueError('unexpected source pack')
            fetched = [check_occurrence({'origin_rank': loader.dp_rank, 'sample': sample.to_record()},
                                        loader, sharders) for sample in pack.samples]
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
        raise ValueError('eight private source captures are required')
    ordered = sorted(captures, key=lambda capture: capture.rank)
    if ([x.rank for x in ordered] != list(range(node * 8, node * 8 + 8))
            or any(x.source_fingerprints != ordered[0].source_fingerprints for x in ordered)
            or any(len(x.records) != 4 for x in ordered)):
        raise ValueError('source capture rank, settings or provenance mismatch')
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
