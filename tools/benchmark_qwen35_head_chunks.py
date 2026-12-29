"""On one H100, compare native full-vocabulary Qwen3.5 masked-head row chunks."""

import argparse
import hashlib
import io
import json
import math
from pathlib import Path
import random
import statistics

import torch
from torch.distributed.checkpoint import FileSystemReader
from torch.distributed.checkpoint.metadata import MetadataIndex, TensorStorageMetadata
import torch.nn.functional as F

from qwen_sft.megatron.masked_head import masked_head_loss


_ROWS, _HIDDEN, _VOCAB = 16_128, 4096, 248_320
_CHUNKS = {"native_a": 4096, "native_b": 4096, "chunk5376": 5376, "chunk8064": 8064}
_NAMES = ("rows", "scalar", "dX", "dW")
_MAX_REL = (0.002, 0.00025, 0.003, 0.003)


def fixture_hash(tensor):
    # Same byte and shape contract as Action58 _sha_tensor.
    digest = hashlib.sha256(f"{tensor.dtype}/{tuple(tensor.shape)}\0".encode())
    digest.update(tensor.contiguous().numpy())
    return digest.hexdigest()


def load_fixture(path):
    fixture = torch.load(path, map_location="cpu", weights_only=True)
    selected = ((0, 0), (1, 3))
    packs = {(p["rank"], p["slot"]): p for p in fixture["packs"]}
    for rank, slot in selected:
        pack = packs[rank, slot]
        labels, mask = pack["labels"], pack["mask"]
        if (labels.shape != (1, _ROWS) or mask.shape != labels.shape or labels.dtype != torch.int64
                or fixture_hash(labels) != pack["labels_hash"] or fixture_hash(mask) != pack["mask_hash"]
                or not torch.isfinite(mask).all() or (mask < 0).any()
                or int(mask.sum()) != pack["num_supervised"] or pack["num_supervised"] <= 0
                or ((labels != -100) & ((labels < 0) | (labels >= _VOCAB))).any()):
            raise ValueError(f"Invalid verified Action58 pack: rank={rank} slot={slot}")
        yield {
            "rank": rank, "slot": slot, "iteration": fixture["iteration"],
            "labels_hash": pack["labels_hash"], "mask_hash": pack["mask_hash"], "supervised": pack["num_supervised"],
        }, labels.flatten(), mask.flatten()


def load_weight(path):
    key = "language_model.output_layer.weight"
    metadata = FileSystemReader(path).read_metadata()
    spec = metadata.state_dict_metadata[key]
    if not isinstance(spec, TensorStorageMetadata) or spec.size != (_VOCAB, _HIDDEN) or spec.properties.dtype != torch.bfloat16:
        raise ValueError("Expected the Qwen3.5 BF16 full-vocabulary checkpoint head")
    weight = torch.empty(spec.size, dtype=torch.bfloat16)
    end = 0
    digest = hashlib.sha256()
    for chunk in sorted(spec.chunks, key=lambda value: value.offsets[0]):
        first, column = chunk.offsets
        rows, width = chunk.sizes
        if first != end or column != 0 or width != _HIDDEN:
            raise ValueError("Checkpoint output-weight extents overlap or leave a gap")
        storage = metadata.storage_data[MetadataIndex(key, chunk.offsets)]
        with (path / storage.relative_path).open("rb") as stream:
            stream.seek(storage.offset)
            part = torch.load(io.BytesIO(stream.read(storage.length)), weights_only=True, map_location="cpu")
        if (part.shape != chunk.sizes or part.dtype != torch.bfloat16 or not torch.isfinite(part).all()):
            raise ValueError("Invalid output-weight checkpoint extent")
        end += rows
        weight[first:end].copy_(part)
        copied = weight[first:end].view(torch.uint8)
        if not torch.equal(copied, part.contiguous().view(torch.uint8)):
            raise RuntimeError("Output-weight checkpoint extent was changed during staging")
        digest.update(copied.numpy())
    if end != _VOCAB:
        raise ValueError("Incomplete checkpoint head")
    return weight, digest.hexdigest()


def run_head(x, w, labels, mask, chunk, upstream):
    rows, scalar = masked_head_loss(x, w, labels, mask, chunk)
    dx, dw = torch.autograd.grad(scalar, (x, w), upstream)
    return rows, scalar.detach(), dx, dw


def metrics(a, b, block_size=4 << 20):
    if a.shape != b.shape:
        raise ValueError("Output shape mismatch")
    a, b = a.reshape(-1), b.reshape(-1)
    errors = torch.zeros(4, dtype=torch.float64, device=a.device)
    raw_mismatches = torch.zeros((), dtype=torch.int64, device=a.device)
    for offset in range(0, a.numel(), block_size):
        aa, bb = a[offset:offset + block_size], b[offset:offset + block_size]
        if aa.dtype == bb.dtype:
            raw_mismatches += (aa.view(torch.uint8) != bb.view(torch.uint8)).count_nonzero()
        aa, bb = aa.double(), bb.double()
        delta = (aa - bb).abs()
        errors[:2] += torch.stack((delta.square().sum(), bb.square().sum()))
        errors[2:] = torch.maximum(errors[2:], torch.stack((delta.max(), bb.abs().max())))
    error_sq, ref_sq, maximum, ref_maximum = errors.tolist()
    if not all(math.isfinite(t) for t in (error_sq, ref_sq, maximum, ref_maximum)):
        raise RuntimeError("Nonfinite head result")
    return {"relative_l2": math.sqrt(error_sq) / max(math.sqrt(ref_sq), 1e-30), "max_abs": maximum,
            "reference_max_abs": ref_maximum, "different_bytes": int(raw_mismatches) if a.dtype == b.dtype else None}


def pair_metrics(a, b):
    return dict(zip(_NAMES, (metrics(x, y) for x, y in zip(a, b, strict=True)), strict=True))


def acceptable(comparison, fraction=1.0):
    for name, relative in zip(_NAMES, _MAX_REL, strict=True):
        result = comparison[name]
        max_limit = 0.001 + 0.006 * result["reference_max_abs"]
        if result["relative_l2"] > relative * fraction or result["max_abs"] > max_limit * fraction:
            return False
    return True


@torch.no_grad()
def fp32_reference(x, w, labels, mask, upstream):
    """Full-vocabulary FP32 CE; FP32 dX on selected tokens and dW on selected vocab rows."""
    w32 = w.float()
    boundaries = (0, 3840, 4096, 5376, 8064, 8192, 10_752, 12_288, _ROWS)
    boundary_rows = torch.tensor(sorted({idx for boundary in boundaries
                                         for idx in (boundary - 1, boundary, boundary + 1) if 0 <= idx < _ROWS}),
                                 device=x.device)
    supervised = ((mask != 0) & (labels != -100)).nonzero(as_tuple=True)[0]
    positions = torch.linspace(0, supervised.numel() - 1, min(supervised.numel(), 16), device=x.device).long()
    tokens = torch.unique(torch.cat((boundary_rows, supervised[positions])))
    ids = torch.unique(labels[supervised])
    measured_vocab = torch.unique(torch.cat((ids[:64], torch.linspace(0, _VOCAB - 1, 64, device=x.device).long())))
    sampled_dw = torch.zeros((measured_vocab.numel(), _HIDDEN), dtype=torch.float32, device=x.device)
    sampled_dx = torch.empty((tokens.numel(), _HIDDEN), dtype=torch.float32, device=x.device)
    rows = torch.empty(_ROWS, dtype=torch.float32, device=x.device)
    # Keep FP32 temporaries bounded. Each denominator covers the full vocabulary.
    for start in range(0, _ROWS, 256):
        end = min(_ROWS, start + 256)
        small = x[start:end].float()
        labels_chunk = labels[start:end]
        active = (labels_chunk != -100).float() * mask[start:end].float()
        logits = F.linear(small, w32)
        rows[start:end] = F.cross_entropy(logits, labels_chunk, reduction="none")
        probs = logits.softmax(dim=1)
        delta = (probs[:, measured_vocab] - (labels_chunk[:, None] == measured_vocab).float()) * active[:, None]
        sampled_dw.addmm_(delta.T, small)
        selected = (tokens >= start) & (tokens < end)
        if selected.any():
            labels_valid = labels_chunk.masked_fill(labels_chunk == -100, 0)
            probs.scatter_add_(1, labels_valid[:, None], -(labels_chunk != -100).float()[:, None])
            sampled_dx[selected] = (probs[tokens[selected] - start] * active[tokens[selected] - start, None]) @ w32
    return tokens, measured_vocab, (rows, (rows * mask.float()).sum(), sampled_dx * upstream, sampled_dw * upstream)


def sampled_metrics(accelerated, reference):
    tokens, vocab, expected = reference
    rows, scalar, dx, dw = accelerated
    return pair_metrics((rows, scalar, dx[tokens], dw[vocab]), expected)


def compare_lanes(x, w, labels, mask, upstream):
    reference = fp32_reference(x, w, labels, mask, upstream)
    a = run_head(x, w, labels, mask, _CHUNKS["native_a"], upstream)
    b = run_head(x, w, labels, mask, _CHUNKS["native_b"], upstream)
    native_repeat = pair_metrics(b, a)
    native_fp32 = sampled_metrics(a, reference)
    del b
    calibrated = acceptable(native_repeat, fraction=0.1)
    outcomes = {}
    for name in ("chunk5376", "chunk8064"):
        candidate = run_head(x, w, labels, mask, _CHUNKS[name], upstream)
        pair = pair_metrics(candidate, a)
        candidate_fp32 = sampled_metrics(candidate, reference)
        improved_ref_limit = all(candidate_fp32[k]["relative_l2"] <= native_fp32[k]["relative_l2"] + 0.001
                                 for k in _NAMES)
        valid_mask = not candidate[0][labels == -100].count_nonzero() and not (
            candidate[2][(labels == -100) | (mask == 0)].count_nonzero())
        outcomes[name] = {"vs_native": pair, "vs_fp32_sampled": candidate_fp32,
                          "pass": bool(calibrated and acceptable(pair) and improved_ref_limit and valid_mask)}
        del candidate
    return {"native_repeat": native_repeat, "native_vs_fp32_sampled": native_fp32,
            "calibrated": calibrated, "candidates": outcomes}


def timing(x, w, labels, mask, upstream, warmup, reps, names):
    pairs = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
             for _ in range(reps * len(names))]
    for start, end in pairs:
        start.record()
        end.record()
    torch.cuda.synchronize()
    pairs = iter(pairs)
    results = {name: [] for name in names}
    peak = {name: 0 for name in names}
    rng = random.Random(375)
    for i in range(warmup + reps):
        order = list(names)
        rng.shuffle(order)
        for name in order:
            if i >= warmup:
                torch.cuda.reset_peak_memory_stats()
                start, end = next(pairs)
                start.record()
            output = run_head(x, w, labels, mask, _CHUNKS[name], upstream)
            if i >= warmup:
                end.record()
                results[name].append((start, end))
                peak[name] = max(peak[name], torch.cuda.max_memory_allocated())
            del output
    torch.cuda.synchronize()
    summary = {}
    for name, events in results.items():
        samples = sorted(start.elapsed_time(end) for start, end in events)
        summary[name] = {"median_ms": statistics.median(samples), "p95_ms": samples[math.ceil(reps * 0.95) - 1],
                         "samples_ms": samples, "peak_allocated_gib": peak[name] / (1 << 30)}
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixture", required=True, type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path, help="node-local DCP iteration directory")
    parser.add_argument("--warmup", type=int, default=4)
    parser.add_argument("--reps", type=int, default=12)
    args = parser.parse_args()
    if args.warmup < 2 or args.reps < 8:
        parser.error("use at least 2 warmups and 8 repetitions")
    if (not torch.cuda.is_available() or torch.cuda.device_count() != 1
            or torch.cuda.get_device_capability() != (9, 0)):
        raise RuntimeError("Expose exactly one H100 to the benchmark")
    torch.set_float32_matmul_precision("highest")
    weight, sha = load_weight(args.checkpoint)
    w = weight.cuda().requires_grad_()
    del weight
    print(json.dumps({"weight_raw_sha256": sha, "weight_shape": list(w.shape), "torch": torch.__version__,
                      "scope": "native BF16 TE masked head, real checkpoint/masks, seeded synthetic hidden"}), flush=True)
    g = torch.Generator(device="cuda").manual_seed(1267)
    decisions = {name: [] for name in ("chunk5376", "chunk8064")}
    for index, (provenance, labels, mask) in enumerate(load_fixture(args.fixture)):
        x = torch.randn((_ROWS, _HIDDEN), device="cuda", dtype=torch.bfloat16, generator=g).requires_grad_()
        labels, mask = labels.cuda(), mask.cuda()
        numerical_scale = torch.tensor((1.0, -0.5)[index], device="cuda")
        stats = compare_lanes(x, w, labels, mask, numerical_scale)
        names = ["native_a", "native_b", *(name for name in decisions if stats["candidates"][name]["pass"])]
        observations = timing(x, w, labels, mask, torch.ones_like(numerical_scale), args.warmup, args.reps, names)
        base = min(observations[name]["median_ms"] for name in ("native_a", "native_b"))
        native_p95 = max(observations[name]["p95_ms"] for name in ("native_a", "native_b"))
        for name in decisions:
            promote = (name in observations and abs(observations["native_a"]["median_ms"] - observations["native_b"]["median_ms"]) <= 1.0
                       and base - observations[name]["median_ms"] >= 6.25
                       and observations[name]["p95_ms"] <= native_p95)
            decisions[name].append(promote)
        print(json.dumps({**provenance, "numeric_scale": float(numerical_scale), **stats,
                          "timing": observations}, allow_nan=False), flush=True)
    print(json.dumps({"promote": {k: len(v) == 2 and all(v) for k, v in decisions.items()}}), flush=True)


if __name__ == "__main__":
    main()
