"""Build the shared Action58 loader for an ordinary data-parallel group."""

import hashlib
import json
import threading
from dataclasses import dataclass, field

import torch.distributed as dist

from qwen_sft.assets import MEGATRON_REVISION
from qwen_sft.config import RunSettings
from qwen_sft.data.catalogs import build_registry, load_manifest
from qwen_sft.data.loader import Fetched, SkipCandidate, TransactionalLoader
from qwen_sft.data.reference_packs import FixedReferencePackLoader
from qwen_sft.data.schedule import SourceSchedule
from qwen_sft.data.windows import Drop, WindowReader
from qwen_sft.sft.action_text import select_chunk
from qwen_sft.sft.collate import collate_microbatch, collate_one
from qwen_sft.sft.conversation import QwenSFTEncoder, SequenceBudgetError


@dataclass
class LoaderRuntime:
    loader: TransactionalLoader | FixedReferencePackLoader | None = None
    readers: list[WindowReader] = field(default_factory=list)
    update_buffer: object | None = None

    def close(self) -> None:
        if self.loader is not None:
            self.loader.close()
        for reader in self.readers:
            reader.close()


def _source_fingerprint(sources, spec_hash: str) -> str:
    sha = hashlib.sha256(spec_hash.encode())
    for spec in sources:
        sha.update(f"\0{spec.position}\0{spec.catalog_sha256}\0{spec.published_root}\0{spec.root}".encode())
    return sha.hexdigest()


def _sha_tensor(tensor) -> str:
    sha = hashlib.sha256(f"{tensor.dtype}/{tuple(tensor.shape)}\0".encode())
    sha.update(tensor.contiguous().numpy())
    return sha.hexdigest()


def _batch_trace(batch) -> dict:
    return {
        "input_ids_hash": _sha_tensor(batch.input_ids), "labels_hash": _sha_tensor(batch.labels),
        "mask_hash": _sha_tensor(batch.loss_mask), "pixels_hash": _sha_tensor(batch.pixel_values),
        "grid": batch.image_grid_thw.tolist(), "supervised_tokens": batch.lengths.answer,
        "sequence_length": batch.lengths.physical, "vision_tokens": batch.lengths.image,
    }


def build_action58_loader(settings: RunSettings, runtime: LoaderRuntime, *,
                          dp_group: dist.ProcessGroup | None = None) -> TransactionalLoader | FixedReferencePackLoader:
    """Create the same rank-local slots for any backend using this ordinary DP group."""
    if runtime.loader is not None:
        raise RuntimeError("Action58 provider was initialized twice")
    if not dist.is_initialized():
        raise RuntimeError("Action58 requires an initialized distributed process group")
    settings.validate()
    dp_rank, dp_size = dist.get_rank(dp_group), dist.get_world_size(dp_group)
    accumulation = settings.gradient_accumulation(dp_size)

    data = settings.data
    sources = load_manifest(
        data.manifest_toml, expected_count=data.expected_sources, expected_ratio_sum=data.expected_ratio_sum,
        expected_toml_sha256=data.manifest_sha256, expected_manifest_sha256=data.ordered_pairs_sha256,
    )
    registry = build_registry(sources)
    schedule = SourceSchedule([source.ratio for source in sources], seed=data.seed, mode=data.mode,
                              fixed_sources=data.fixed_sources)
    active = sorted(set(data.fixed_sources)) if data.mode == "fixed" else range(len(sources))
    cache_dir = data.episode_cache
    metadata_reader = WindowReader(sources, registry=registry, cache_dir=cache_dir)
    runtime.readers.append(metadata_reader)
    source_blocks = {position: metadata_reader.compact_episode_spans(sources[position]) for position in active}
    metadata_hash = hashlib.sha256()
    for position in active:
        metadata = metadata_reader.metadata(sources[position]).metadata
        metadata_hash.update(json.dumps([position, metadata], separators=(",", ":"), default=str).encode())
    identity = (_source_fingerprint(sources, registry.spec_hash), metadata_hash.hexdigest())
    rank_identities = [None] * dp_size
    dist.all_gather_object(rank_identities, identity, group=dp_group)
    if any(value != identity for value in rank_identities):
        raise RuntimeError("Action58 sources, transforms or episode metadata differ across DP ranks")

    sft = settings.sft

    def make_encoder():
        return QwenSFTEncoder.from_pretrained(
            settings.model.hf_path, revision=settings.model.hf_revision, vision_token_budget=sft.vision_token_budget,
            reserved_answer_tokens=sft.reserved_answer_tokens, max_sequence_length=sft.max_sequence_length,
        )

    serial_encoder = None if data.physical_workers else make_encoder()
    thread_data = threading.local()
    encoder_init_lock = threading.Lock()

    def _fetch(candidate):
        if serial_encoder is not None:
            reader, encoder = metadata_reader, serial_encoder
        else:
            if not hasattr(thread_data, "reader"):
                # Processor initialization uses the shared Transformers module cache.
                with encoder_init_lock:
                    thread_data.encoder = make_encoder()
                thread_data.reader = metadata_reader.fork()
                runtime.readers.append(thread_data.reader)
            reader, encoder = thread_data.reader, thread_data.encoder
        window = reader.fetch(candidate.source, candidate.index, candidate.epoch,
                              media_policy=data.camera_policy, augment=data.mode == "weighted")
        if isinstance(window, Drop):
            if data.mode == "coverage" and window.reason == "no_camera_observation":
                raise RuntimeError(f"Source {candidate.source}, window {window.key.digest()}: no verified camera")
            raise SkipCandidate(window.reason)
        chunk = select_chunk(
            window.actions, window.loss_mask, window.time_s, seed=data.seed, source_position=candidate.source,
            episode_index=window.key.episode_index, window_index=window.key.window_index, epoch=candidate.epoch,
            rows_per_chunk=sft.chunk_rows, numeric_scale=sft.numeric_scale,
        )
        key = window.key.digest()
        try:
            context_trace = {}
            if data.flash_context_mode == "single_4096":
                encoded, context_trace = encoder.encode_single_4096(window, chunk, key=key)
            else:
                encoded = encoder.encode(window, chunk)
            batch = collate_one(encoded)
        except SequenceBudgetError as exc:
            raise RuntimeError(f"Source {candidate.source}, window {key}: {exc}") from exc
        chunk_mask = window.loss_mask[chunk.row_start:chunk.row_end + 1]
        return Fetched(batch, key, chunk.row_start // sft.chunk_rows, {
            **_batch_trace(batch),
            **context_trace,
            "state_dims": int(window.state_mask.sum()) if window.state_mask is not None else 0,
            "camera_valid": list(window.camera_valid),
            "media_delta_s": [view.get("media_delta_s") for view in window.loader_meta["views"]],
            "action_rows": int(chunk_mask.any(axis=1).sum()), "action_scalars": int(chunk_mask.sum()),
            "requested_rows": [chunk.row_start, chunk.row_end],
        }, token_count=batch.lengths.physical)

    # Fixed-mode streams always resolve to the same (source, index, epoch=0) window, so the
    # fetch result is memoized instead of re-reading and re-encoding it on every step.
    cache: dict[tuple[int, int, int], Fetched] = {}
    cache_lock = threading.Lock()

    def fetch(candidate):
        if not (data.fetch_cache and data.mode == "fixed"):
            return _fetch(candidate)
        cache_key = (candidate.source, candidate.index, candidate.epoch)
        with cache_lock:
            hit = cache.get(cache_key)
        if hit is not None:
            return hit
        fetched = _fetch(candidate)
        with cache_lock:
            if len(cache) >= 256:
                cache.clear()
            cache[cache_key] = fetched
        return fetched

    def _collate(samples):
        padding_length = sft.sequence_length if sft.fixed_length_padding else None
        batch = collate_microbatch(
            tuple(sample.batch for sample in samples), padding_length=padding_length,
            max_segment_length=sft.max_sequence_length if sft.pack_token_budget is not None else None,
            precompute_mrope=data.precompute_mrope, pack_segment_alignment=data.pack_segment_alignment,
            compact_pack_padding=data.compact_pack_padding,
        )
        trace = dict(samples[0].trace)
        trace.update(_batch_trace(batch), num_questions=len(samples), padding_tokens=batch.padding_tokens,
                     physical_sequence_length=batch.input_ids.shape[1], segment_lengths=batch.segment_lengths)
        if batch.logical_segment_lengths:
            trace["logical_segment_lengths"] = batch.logical_segment_lengths
        for field in ("state_dims", "action_rows", "action_scalars"):
            trace[field] = sum(sample.trace[field] for sample in samples)
        return batch, trace

    # In fixed mode the same pack composition recurs every few microbatches; memoize the
    # concatenation and content hashes on the identity of the (cached) per-sample fetches.
    collate_cache: dict[tuple[int, ...], tuple] = {}
    collate_lock = threading.Lock()

    def collate(samples):
        if not (data.fetch_cache and data.mode == "fixed"):
            return _collate(samples)
        memo_key = tuple(id(sample.batch) for sample in samples)
        with collate_lock:
            hit = collate_cache.get(memo_key)
        if hit is not None:
            return hit
        result = _collate(samples)
        with collate_lock:
            if len(collate_cache) >= 8:
                collate_cache.clear()
            collate_cache[memo_key] = result
        return result

    reference_dp = data.fixed_pack_reference_dp or dp_size
    if reference_dp % dp_size or settings.train.global_batch_size % reference_dp:
        raise ValueError("ordinary DP must divide the reference DP and reference DP must divide GBS")
    num_lanes = reference_dp // dp_size
    lanes = []
    for lane in range(num_lanes):
        workers, extra_workers = divmod(data.physical_workers, num_lanes)
        lookahead, extra_slots = divmod(data.prefetch_limit, num_lanes)
        workers += int(lane < extra_workers)
        queue_depth = max(1, lookahead + int(lane < extra_slots)) if workers else 0
        lanes.append(TransactionalLoader(
            schedule, source_blocks, fetch, dp_rank=dp_rank + lane * dp_size, dp_size=reference_dp,
            grad_accumulation=accumulation // num_lanes,
            fingerprints={"run": settings.fingerprint, "manifest": sources[0].manifest_digest,
                          "source_specs": identity[0], "episode_metadata": identity[1],
                          "megatron": MEGATRON_REVISION, "hf": settings.model.hf_revision},
            execution={"tp": settings.parallel.tp, "pp": settings.parallel.pp, "cp": settings.parallel.cp,
                       "ep": settings.parallel.ep, "etp": settings.parallel.etp},
            max_candidate_skips=data.max_candidate_skips, physical_workers=workers,
            prefetch_limit=queue_depth, samples_per_microbatch=sft.samples_per_microbatch or 1,
            pack_token_budget=sft.pack_token_budget, pack_segment_alignment=data.pack_segment_alignment,
            collate=collate if sft.packing or sft.fixed_length_padding else None,
        ))
    runtime.loader = (FixedReferencePackLoader(lanes, dp_rank=dp_rank, dp_size=dp_size)
                      if data.fixed_pack_reference_dp else lanes[0])
    return runtime.loader
