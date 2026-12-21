"""The native external dataset provider for Action128 windows."""

import hashlib
import json
import threading
from dataclasses import dataclass, field

import torch.distributed as dist
from megatron.training.datasets.base import DATASET_PROVIDERS, CustomDatasetConfig

from qwen4_train.assets import MEGATRON_REVISION
from qwen4_train.config import RunSettings
from qwen4_train.data.catalogs import build_registry, load_manifest
from qwen4_train.data.loader import Fetched, SkipCandidate, TransactionalLoader
from qwen4_train.data.schedule import SourceSchedule
from qwen4_train.data.windows import Drop, WindowReader
from qwen4_train.sft.action_text import select_chunk
from qwen4_train.sft.collate import collate_one
from qwen4_train.sft.conversation import Qwen4SFTEncoder, SequenceBudgetError


@dataclass
class LoaderRuntime:
    loader: TransactionalLoader | None = None
    readers: list[WindowReader] = field(default_factory=list)

    def close(self) -> None:
        if self.loader is not None:
            self.loader.close()
        for reader in self.readers:
            reader.close()


@dataclass
class Action58DatasetConfig(CustomDatasetConfig):
    settings: RunSettings
    # Megatron writes dataset constructor fields to run_config.yaml.
    _runtime: LoaderRuntime = field(default_factory=LoaderRuntime, init=False, repr=False, compare=False)

    allowed_dataloader_types = ("external",)
    required_micro_batch_size = 1
    is_sft = True

    @property
    def sequence_length(self) -> int:
        return self.settings.sft.max_sequence_length

    def validate(self) -> None:
        self.settings.validate()


def _source_fingerprint(sources, spec_hash: str) -> str:
    sha = hashlib.sha256(spec_hash.encode())
    for spec in sources:
        sha.update(f"\0{spec.position}\0{spec.catalog_sha256}\0{spec.published_root}\0{spec.root}".encode())
    return sha.hexdigest()


def _sha_tensor(tensor) -> str:
    sha = hashlib.sha256(f"{tensor.dtype}/{tuple(tensor.shape)}\0".encode())
    sha.update(tensor.contiguous().numpy().tobytes())
    return sha.hexdigest()


def action58_provider(sample_counts, dataset: Action58DatasetConfig, *, native_context):
    if sample_counts[1:] != [0, 0] or native_context.micro_batch_size != 1:
        raise ValueError("Action58 expects training only and MBS=1")
    settings = dataset.settings
    runtime = dataset._runtime
    if runtime.loader is not None:
        raise RuntimeError("Action58 provider was initialized twice")
    groups = native_context.pg_collection
    if groups.dp is None:
        raise RuntimeError("Ordinary model data parallel group is required")
    dp_rank, dp_size = dist.get_rank(groups.dp), dist.get_world_size(groups.dp)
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
    dist.all_gather_object(rank_identities, identity, group=groups.dp)
    if any(value != identity for value in rank_identities):
        raise RuntimeError("Action58 sources, transforms or episode metadata differ across DP ranks")

    sft = settings.sft
    encoder = Qwen4SFTEncoder.from_pretrained(
        settings.model.hf_path, vision_token_budget=sft.vision_token_budget,
        reserved_answer_tokens=sft.reserved_answer_tokens, max_sequence_length=sft.max_sequence_length,
    )
    thread_data = threading.local()
    encode_lock = threading.Lock()

    def fetch(candidate):
        if not data.physical_workers:
            reader = metadata_reader
        else:
            if not hasattr(thread_data, "reader"):
                thread_data.reader = metadata_reader.fork()
                runtime.readers.append(thread_data.reader)
            reader = thread_data.reader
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
            with encode_lock:
                batch = collate_one(encoder.encode(window, chunk))
        except SequenceBudgetError as exc:
            raise RuntimeError(f"Source {candidate.source}, window {key}: {exc}") from exc
        chunk_mask = window.loss_mask[chunk.row_start:chunk.row_end + 1]
        return Fetched(batch, key, chunk.row_start // sft.chunk_rows, {
            "input_ids_hash": _sha_tensor(batch.input_ids), "labels_hash": _sha_tensor(batch.labels),
            "mask_hash": _sha_tensor(batch.loss_mask), "pixels_hash": _sha_tensor(batch.pixel_values),
            "grid": batch.image_grid_thw.tolist(), "supervised_tokens": batch.lengths.answer,
            "sequence_length": batch.lengths.physical, "vision_tokens": batch.lengths.image,
            "state_dims": int(window.state_mask.sum()) if window.state_mask is not None else 0,
            "camera_valid": list(window.camera_valid),
            "media_delta_s": [view.get("media_delta_s") for view in window.loader_meta["views"]],
            "action_rows": int(chunk_mask.any(axis=1).sum()), "action_scalars": int(chunk_mask.sum()),
            "requested_rows": [chunk.row_start, chunk.row_end],
        })

    runtime.loader = TransactionalLoader(
        schedule, source_blocks, fetch, dp_rank=dp_rank, dp_size=dp_size, grad_accumulation=accumulation,
        fingerprints={"run": settings.fingerprint, "manifest": sources[0].manifest_digest,
                      "source_specs": identity[0], "episode_metadata": identity[1],
                      "megatron": MEGATRON_REVISION, "hf": settings.model.hf_revision},
        execution={"tp": settings.parallel.tp, "pp": settings.parallel.pp, "cp": settings.parallel.cp,
                   "ep": settings.parallel.ep, "etp": settings.parallel.etp},
        max_candidate_skips=data.max_candidate_skips, physical_workers=data.physical_workers,
        prefetch_limit=data.prefetch_limit,
    )
    return runtime.loader, None, None


DATASET_PROVIDERS[Action58DatasetConfig] = action58_provider
