"""Connect external dialogue Parquet and a verified BFD plan to the native trainer."""

from importlib import metadata
from pathlib import Path
import hashlib
import threading

from qwen_sft.assets import QWEN4_HF_REVISION, sha256_file
from qwen_sft.sft.collate import collate_microbatch

from .action58 import _batch_trace
from .dialogue_catalog import DialogueCatalog
from .loader import Fetched

DIALOGUE_RATIOS = (4, 1)
ENCODER_SOURCES = ("action", "vqa")


class DialogueInputs:
    """Shared row coordinates and one processor/decoder per prefetch thread."""

    def __init__(self, settings):
        from . import dialogue

        data = settings.data.dialogue
        if data is None:
            raise ValueError("Expected an external dialogue configuration")
        self.settings = settings
        action, template, template_sha256 = DialogueCatalog.action(
            Path(data.action_root), data.action_manifest_sha256,
        )
        vqa = DialogueCatalog.vqa(Path(data.vqa_root), Path(data.vqa_manifest), data.vqa_manifest_sha256)
        self.catalogs = (action, vqa)
        self.media_roots = (action.root, Path(data.vqa_media_root).resolve(strict=True))
        self.template = template
        encoder_sha256 = sha256_file(Path(dialogue.__file__))
        self._encoder_class = dialogue.DialogueEncoder
        if settings.model.hf_revision == QWEN4_HF_REVISION:
            from . import dialogue_qwen4

            self._encoder_class = dialogue_qwen4.Qwen4DialogueEncoder
            qwen4_sha256 = sha256_file(Path(dialogue_qwen4.__file__))
            encoder_sha256 = hashlib.sha256(bytes.fromhex(encoder_sha256 + qwen4_sha256)).hexdigest()
        versions = {}
        packages = ("transformers", "tokenizers", "torch", "Pillow", "pyarrow", "av", "Jinja2")
        if settings.model.hf_revision == QWEN4_HF_REVISION:
            packages += ("tiktoken",)
        for package in packages:
            try:
                versions[package] = metadata.version(package)
            except metadata.PackageNotFoundError:
                versions[package] = None
        sft = settings.sft
        self.identity = {
            "schema": "qwen-sft-external-dialogue-v1",
            "sources": [
                {"name": name, "sha256": catalog.digest, "rows": len(catalog), "media_root": str(media_root)}
                for name, catalog, media_root in zip(
                    ("action", "reasoning_vqa"), self.catalogs, self.media_roots, strict=True,
                )
            ],
            "model_revision": settings.model.hf_revision,
            "template_sha256": template_sha256,
            "encoder_sha256": encoder_sha256,
            "versions": versions,
            "maximum_dialogue_tokens": sft.max_sequence_length,
            "maximum_vqa_image_tokens": sft.vision_token_budget,
        }
        self._local = threading.local()
        self._encoders = []
        self._lock = threading.Lock()

    def _encoder(self):
        if not hasattr(self._local, "encoder"):
            with self._lock:
                sft, model = self.settings.sft, self.settings.model
                encoder = self._encoder_class.from_pretrained(
                    model.hf_path, revision=model.hf_revision, template=self.template,
                    max_sequence_length=sft.max_sequence_length, vision_token_budget=sft.vision_token_budget,
                )
                self._encoders.append(encoder)
                self._local.encoder = encoder
        return self._local.encoder

    def measure(self, source: int, row: int):
        item = self.catalogs[source][row]
        return self._encoder().measure(
            item, media_root=self.media_roots[source], expected_source=ENCODER_SOURCES[source],
        )

    def fetch(self, source: int, row: int):
        item = self.catalogs[source][row]
        batch = self._encoder().encode(
            item, media_root=self.media_roots[source], expected_source=ENCODER_SOURCES[source],
        )
        key = hashlib.sha256(item["id"].encode()).hexdigest()
        return Fetched(batch, key, 0, _batch_trace(batch), token_count=batch.lengths.physical)

    def collate(self, samples):
        sft, data = self.settings.sft, self.settings.data
        batch = collate_microbatch(
            tuple(sample.batch for sample in samples),
            padding_length=sft.sequence_length, max_segment_length=sft.max_sequence_length,
            precompute_mrope=data.precompute_mrope, pack_segment_alignment=data.pack_segment_alignment,
            compact_pack_padding=data.compact_pack_padding,
        )
        if not batch.image_grid_thw.numel():
            raise ValueError("Every external dialogue pack must run the visual tower")
        trace = _batch_trace(batch)
        trace.update(
            num_questions=len(samples), padding_tokens=batch.padding_tokens,
            physical_sequence_length=batch.input_ids.shape[1],
            segment_lengths=batch.segment_lengths,
        )
        if batch.logical_segment_lengths:
            trace["logical_segment_lengths"] = batch.logical_segment_lengths
        return batch, trace

    def close(self):
        for encoder in self._encoders:
            encoder.close()
        self._encoders.clear()


def open_training_plan(settings, inputs, dp_size):
    from .bfd import open_bfd_plan

    data = settings.data.dialogue
    if data is None or data.plan is None:
        raise ValueError("Publish and pin a model-specific dialogue packing plan before training")
    plan = open_bfd_plan(
        Path(data.plan), identity=inputs.identity, dp_size=dp_size,
        accumulation=settings.gradient_accumulation(dp_size), budget=settings.sft.sequence_length,
        segment_alignment=settings.data.pack_segment_alignment, expected_sha256=data.plan_sha256,
    )
    if (plan.meta["ratios"] != list(DIALOGUE_RATIOS) or plan.meta["require_vision"] is not True
            or plan.meta["source_lengths"] != [len(catalog) for catalog in inputs.catalogs]):
        raise ValueError("Expected the full releases, 80:20 dialogue mixing and a visual sample in every pack")
    if plan.updates != settings.train.train_iters:
        raise ValueError("Set train_iters to the verified dialogue plan's full update count")
    if settings.train.balance_dialogue_packs:
        plan = plan.with_balanced_packs(data.plan)
    return plan


def build_dialogue_loader(settings, runtime, dp_group):
    import torch.distributed as dist

    from .bfd import BFDLoader

    if runtime.loader is not None:
        raise RuntimeError("The external dialogue provider was initialized twice")
    dp_size, dp_rank = dist.get_world_size(dp_group), dist.get_rank(dp_group)
    inputs = plan = error = None
    try:
        inputs = DialogueInputs(settings)
        plan = open_training_plan(settings, inputs, dp_size)
    except Exception as exc:
        error = exc
    fingerprints = [None] * dp_size
    fingerprint = None if plan is None else (plan.sha256, plan.order_version)
    dist.all_gather_object(fingerprints, fingerprint, group=dp_group)
    if fingerprint is None or any(peer != fingerprint for peer in fingerprints):
        raise RuntimeError("External dialogue plan validation failed on one or more data ranks") from error
    runtime.readers.append(inputs)
    runtime.loader = BFDLoader(
        plan, dp_rank=dp_rank, fetch=inputs.fetch, collate=inputs.collate,
        workers=settings.data.physical_workers, prefetch=settings.data.prefetch_limit,
        prefetch_collate=settings.model.is_qwen4,
    )
    return runtime.loader
