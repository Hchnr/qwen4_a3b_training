"""Offline, full-shard diagnostic comparison; never a performance measurement."""
import argparse
import copy
from contextlib import ExitStack
import hashlib
import json
import math
from pathlib import Path

import numpy as np


_DTYPES = {
    "torch.bfloat16": ("<u2", 2), "torch.float32": ("<f4", 4),
    "torch.float64": ("<f8", 8), "torch.float16": ("<f2", 2),
    "torch.int16": ("<i2", 2), "torch.int32": ("<i4", 4),
    "torch.int64": ("<i8", 8), "torch.uint8": ("u1", 1), "torch.bool": ("?", 1),
}
_CHUNK = 1 << 20


def _manifest(path, *, rank, stage, steps):
    result = json.loads(path.read_text())
    if result.get("version") != 1 or result.get("rank") != rank or result.get("stage") != stage:
        raise ValueError(f"Invalid parity manifest: {path}")
    expected_step = 0 if stage == "initial-weights" else int(stage.split("-")[1])
    if result.get("step") != expected_step or expected_step not in range(steps + 1):
        raise ValueError(f"Unexpected parity step: {path}")
    name = result["binary"]
    if Path(name).name != name:
        raise ValueError(f"Invalid snapshot binary name: {name}")
    data = path.parent / name
    entries = result["entries"]
    if len({v["name"] for v in entries}) != len(entries):
        raise ValueError(f"Duplicate entries: {path}")
    offset = 0
    with data.open("rb") as stream:
        for v in entries:
            if v["dtype"] not in _DTYPES or v["offset"] != offset:
                raise ValueError(f"Unknown dtype or noncontiguous snapshot: {path}")
            size = _DTYPES[v["dtype"]][1]
            if math.prod(v["shape"]) != v["numel"] or v["nbytes"] != v["numel"] * size:
                raise ValueError(f"Inconsistent tensor dimensions: {path} {v['name']}")
            remaining = v["nbytes"]
            digest = hashlib.sha256()
            while remaining:
                chunk = stream.read(min(remaining, _CHUNK * size))
                if not chunk:
                    raise ValueError(f"Truncated parity binary: {data}")
                digest.update(chunk)
                remaining -= len(chunk)
            if digest.hexdigest() != v["sha256"]:
                raise ValueError(f"Parity checksum mismatch: {data} {v['name']}")
            offset += v["nbytes"]
        if stream.read(1):
            raise ValueError(f"Trailing data in parity binary: {data}")
    return result, data


def _index(root, stage, steps, world_size):
    indexed = {}
    group_metadata = None
    for rank in range(world_size):
        directory = root / f"rank-{rank:05d}"
        done = json.loads((directory / "complete.json").read_text())
        if done != {"version": 1, "rank": rank, "steps": steps}:
            raise ValueError(f"Incomplete parity rank: {directory}")
        manifest, data = _manifest(directory / f"{stage}.json", rank=rank, stage=stage, steps=steps)
        if group_metadata is None:
            group_metadata = manifest["metadata"]
        elif manifest["metadata"] != group_metadata:
            raise ValueError(f"Optimizer group metadata varies by rank: {directory}")
        for e in manifest["entries"]:
            shape = e["global_shape"]
            local, offset = e["shape"], e["global_offset"]
            if not shape or len(local) != len(shape) or len(offset) != len(shape):
                raise ValueError(f"Unsupported global shard dimensionality: {e['name']}")
            if offset[1:] != [0] * (len(shape)-1) or local[1:] != shape[1:]:
                raise ValueError(f"Expected contiguous full trailing dimensions: {e['name']}")
            if e["placements"] != ["S(0)"] or sorted(e["mesh_ranks"]) != list(range(world_size)):
                raise ValueError(f"Expected one-dimensional DP sharding: {e['name']}")
            width = math.prod(shape[1:])
            start = offset[0] * width
            end = start + local[0] * width
            if start < 0 or end > math.prod(shape) or end-start != e["numel"]:
                raise ValueError(f"Invalid global shard range: {e['name']}")
            indexed.setdefault(e["name"], []).append(dict(entry=e, path=data, start=start, end=end))
    for name, pieces in indexed.items():
        pieces.sort(key=lambda x: (x["start"], x["end"]))
        expected_shape = pieces[0]["entry"]["global_shape"]
        expected_dtype = pieces[0]["entry"]["dtype"]
        if len(pieces) != world_size or any(
            x["entry"]["global_shape"] != expected_shape or x["entry"]["dtype"] != expected_dtype for x in pieces
        ):
            raise ValueError(f"Incomplete or inconsistent tensor shards: {name}")
        cursor = 0
        for x in pieces:
            if x["start"] != cursor:
                raise ValueError(f"Missing or overlapping global tensor shard: {name}")
            cursor = x["end"]
        if cursor != math.prod(expected_shape):
            raise ValueError(f"Incomplete global tensor coverage: {name}")
    return indexed, group_metadata


def _read(piece, start, count, streams, stack):
    entry = piece["entry"]
    numpy_dtype, size = _DTYPES[entry["dtype"]]
    if piece["path"] not in streams:
        streams[piece["path"]] = stack.enter_context(piece["path"].open("rb"))
    stream = streams[piece["path"]]
    stream.seek(entry["offset"] + (start - piece["start"]) * size)
    value = stream.read(count * size)
    if len(value) != count * size:
        raise ValueError(f"Truncated tensor during comparison: {entry['name']}")
    return np.frombuffer(value, dtype=numpy_dtype)


def _float(values, dtype):
    if dtype == "torch.bfloat16":
        return (values.astype(np.uint32) << 16).view(np.float32).astype(np.float64)
    return values.astype(np.float64)


def _master(weight_bits, remainder):
    # TE d05e4b8 stores rounded BF16 high bits and signed 16-bit low bits.
    high = weight_bits.view(np.int16).astype(np.int64) - (remainder < 0).astype(np.int64)
    bits = ((high << 16) | (remainder.astype(np.int64) & 0xffff)) & 0xffffffff
    return bits.astype(np.uint32).view(np.float32).astype(np.float64)


def _compare_tensor(name, reference, candidate, *, atol, rtol, reference_weights=None, candidate_weights=None):
    if reference[0]["entry"]["global_shape"] != candidate[0]["entry"]["global_shape"]:
        raise ValueError(f"Global tensor shape differs: {name}")
    dtype = reference[0]["entry"]["dtype"]
    if dtype != candidate[0]["entry"]["dtype"]:
        raise ValueError(f"Tensor dtype differs: {name}")
    groups = [reference, candidate]
    reconstruct = name.endswith("::master_param") and dtype == "torch.int16"
    if reconstruct:
        if reference_weights is None or candidate_weights is None:
            raise ValueError(f"Missing BF16 model weights for master remainder {name}")
        if (reference_weights[0]["entry"]["dtype"] != "torch.bfloat16"
                or candidate_weights[0]["entry"]["dtype"] != "torch.bfloat16"):
            raise ValueError(f"Master remainder requires BF16 weights: {name}")
        if any(pieces[0]["entry"]["global_shape"] != reference[0]["entry"]["global_shape"]
               for pieces in (reference_weights, candidate_weights)):
            raise ValueError(f"Master remainder and model weight dimensions differ: {name}")
        groups.extend((reference_weights, candidate_weights))
    idx = [0] * len(groups)
    pos = 0
    total = math.prod(reference[0]["entry"]["global_shape"])
    max_abs = sum_squared = ref_squared = 0.0
    violations = nonfinite = 0
    with ExitStack() as stack:
        streams = {}
        while pos < total:
            while any(idx[i] < len(group) and group[idx[i]]["end"] <= pos for i, group in enumerate(groups)):
                for i, group in enumerate(groups):
                    while idx[i] < len(group) and group[idx[i]]["end"] <= pos:
                        idx[i] += 1
            if any(idx[i] == len(group) or group[idx[i]]["start"] > pos for i, group in enumerate(groups)):
                raise ValueError(f"Missing aligned tensor segment: {name}")
            count = min(_CHUNK, total-pos, *(group[idx[i]]["end"]-pos for i, group in enumerate(groups)))
            values = [_read(group[idx[i]], pos, count, streams, stack) for i, group in enumerate(groups)]
            if reconstruct:
                a, b = _master(values[2], values[0]), _master(values[3], values[1])
            else:
                a, b = _float(values[0], dtype), _float(values[1], dtype)
            finite = np.isfinite(a) & np.isfinite(b)
            nonfinite += int((~finite).sum())
            difference = np.abs(a[finite] - b[finite])
            if difference.size:
                max_abs = max(max_abs, float(difference.max()))
                sum_squared += float(np.dot(difference, difference))
                ref_squared += float(np.dot(a[finite], a[finite]))
                violations += int((difference > (atol + rtol * np.abs(a[finite]))).sum())
            pos += count
    relative_l2 = math.sqrt(sum_squared) / math.sqrt(ref_squared) if ref_squared else (0.0 if not sum_squared else None)
    return dict(name=name, global_shape=reference[0]["entry"]["global_shape"], dtype=dtype,
                compared_elements=total, max_absolute_difference=max_abs, relative_l2=relative_l2,
                violations=violations, nonfinite=nonfinite, reconstructed_fp32_master=reconstruct)


def compare(root_a, root_b, *, steps, atol, rtol, world_size=8):
    if not 1 <= steps <= 3 or not all(math.isfinite(x) and x >= 0 for x in (atol, rtol)):
        raise ValueError("Expected 1–3 updates and explicit nonnegative finite tolerances")
    root_a, root_b = Path(root_a), Path(root_b)
    expected_ranks = {f"rank-{rank:05d}" for rank in range(world_size)}
    for root in (root_a, root_b):
        actual_ranks = {path.name for path in root.iterdir() if path.is_dir() and path.name.startswith("rank-")}
        if actual_ranks != expected_ranks:
            raise ValueError(f"Parity rank set differs from DP world size: {root}")
    stages = ["initial-weights"] + [f"step-{i:03d}-{kind}" for i in range(1, steps+1)
                                     for kind in ("grad", "weights", "optimizer")]
    results, weights_a, weights_b, parameter_names = [], None, None, None
    for stage in stages:
        a, metadata_a = _index(root_a, stage, steps, world_size)
        b, metadata_b = _index(root_b, stage, steps, world_size)
        if a.keys() != b.keys() or metadata_a != metadata_b:
            raise ValueError(f"Parameter names or optimizer metadata differ: {stage}")
        if stage == "initial-weights":
            parameter_names = set(a)
            if not parameter_names:
                raise ValueError("No initial parameters were captured")
        elif stage.endswith(("grad", "weights")):
            if set(a) != parameter_names:
                raise ValueError(f"Parameter coverage differs from the complete initial snapshot: {stage}")
        else:
            required = {f"{name}::{field}" for name in parameter_names
                        for field in ("exp_avg", "exp_avg_sq", "master_param")}
            if not required.issubset(a) or any(name.rsplit("::", 1)[0] not in parameter_names for name in a):
                raise ValueError(f"Incomplete or unrecognized optimizer state coverage: {stage}")
        if stage.endswith("weights") and stage != "initial-weights":
            weights_a, weights_b = a, b
        for name in sorted(a):
            wa = wb = None
            if stage.endswith("optimizer") and name.endswith("::master_param"):
                parameter_name = name.removesuffix("::master_param")
                if a[name][0]["entry"]["dtype"] == "torch.int16":
                    if parameter_name not in weights_a or parameter_name not in weights_b:
                        raise ValueError(f"Missing matching model weight for {name}")
                    wa, wb = weights_a[parameter_name], weights_b[parameter_name]
            result = _compare_tensor(name, a[name], b[name], atol=0 if stage == "initial-weights" else atol,
                                     rtol=0 if stage == "initial-weights" else rtol,
                                     reference_weights=wa, candidate_weights=wb)
            result["stage"] = stage
            results.append(result)
    return {"status": "PASS" if all(not (x["violations"] or x["nonfinite"]) for x in results) else "MISMATCH",
            "steps": steps, "world_size": world_size, "atol": atol, "rtol": rtol,
            "initial_weights_exact": all(not (x["violations"] or x["nonfinite"])
                                         for x in results if x["stage"] == "initial-weights"),
            "tensors": results}


def compare_traces(run_a, run_b, *, steps, atol, rtol, world_size=8, ga=3, pack_length=24576):
    """Require the same complete packed samples and compare every recorded loss."""
    fields = (
        "rank", "iteration", "optimizer_step", "global_id", "execution_rank", "execution_microbatch",
        "input_ids_hash", "labels_hash", "mask_hash", "pixels_hash", "segment_lengths", "grid",
        "sequence_length", "physical_sequence_length", "padding_tokens", "supervised_tokens", "vision_tokens",
        "num_questions", "samples", "source", "key", "chunk", "epoch", "position", "index", "worker", "skips",
        "action_rows", "action_scalars", "camera_valid", "media_delta_s", "requested_rows", "state_dims",
    )
    optional = ("logical_segment_lengths",)
    numeric = ("local_loss_sum", "loss", "grad_norm")
    results, vision_tokens = [], 0
    counts_by_step = [set() for _ in range(steps)]
    routes = [set() for _ in range(steps)]
    for rank in range(world_size):
        name = f"dp_rank_{rank:05d}.jsonl"
        paths = [Path(root) / "trace" / name for root in (run_a, run_b)]
        rows = [[json.loads(line) for line in path.read_text().splitlines()] for path in paths]
        if len(rows[0]) != steps * ga or len(rows[1]) != steps * ga:
            raise ValueError(f"Missing microbatch trace rows: {name}")
        for slot, (a, b) in enumerate(zip(*rows, strict=True)):
            if any(field not in a or field not in b for field in (*fields, *numeric, "local_loss_tokens", "lr")):
                raise ValueError(f"Missing input or loss field: {name} {slot}")
            if any(a[field] != b[field] for field in fields) or any(a.get(k) != b.get(k) for k in optional):
                raise ValueError(f"Input, sample or routing mismatch: {name} {slot}")
            if (a["rank"], a["iteration"], a["optimizer_step"], a["physical_sequence_length"]) != (
                rank, slot // ga + 1, slot // ga + 1, pack_length
            ):
                raise ValueError(f"Unexpected logical-pack trace geometry: {name} {slot}")
            if a["local_loss_tokens"] != a["supervised_tokens"] or b["local_loss_tokens"] != b["supervised_tokens"]:
                raise ValueError(f"Loss token count mismatch: {name} {slot}")
            counts_by_step[slot // ga].add(a["local_loss_tokens"])
            if a["lr"] != b["lr"]:
                raise ValueError(f"Learning-rate mismatch: {name} {slot}")
            routes[slot // ga].add((a["execution_rank"], a["execution_microbatch"]))
            vision_tokens += a["vision_tokens"]
            for field in numeric:
                ref, actual = float(a[field]), float(b[field])
                if not math.isfinite(ref) or not math.isfinite(actual):
                    raise ValueError(f"Nonfinite loss or gradient norm: {name} {slot} {field}")
                delta = abs(ref - actual)
                results.append(dict(rank=rank, slot=slot, field=field, reference=ref, candidate=actual,
                                    absolute_difference=delta, exceeds_tolerance=delta > atol + rtol * abs(ref)))
    expected = {(rank, mb) for rank in range(world_size) for mb in range(ga)}
    if any(route != expected for route in routes) or vision_tokens <= 0:
        raise ValueError("Missing packed execution routes or actual vision tokens")
    if pack_length == 16128 and ga == 4 and any(len(counts) < 2 for counts in counts_by_step):
        raise ValueError("Pair gate requires unequal supervised-token counts in every optimizer update")
    return dict(status="PASS" if all(not x["exceeds_tolerance"] for x in results) else "MISMATCH",
                compared_packs=steps * world_size * ga, vision_tokens=vision_tokens,
                atol=atol, rtol=rtol, values=results)


def compare_run_configs(run_a, run_b, *, comparison):
    """For a mixed run, permit only the explicitly scoped replay knobs to differ."""
    for run in (run_a, run_b):
        root = Path(run).parent
        if (root / "exit").read_text().strip() != "0":
            raise ValueError(f"Diagnostic did not exit successfully: {root}")
        if json.loads((root / "integrity.json").read_text()).get("status") != "PASS":
            raise ValueError(f"Diagnostic input/trace integrity audit failed: {root}")
    snapshots = [json.loads((Path(run) / "run_config.json").read_text()) for run in (run_a, run_b)]
    for field in ("backend", "code_sha256", "megatron_revision", "packages", "world_size"):
        if field not in snapshots[0] or snapshots[0][field] != snapshots[1].get(field):
            raise ValueError(f"Run provenance mismatch: {field}")
    for field in ("diagnostic_torch_deterministic", "diagnostic_cublas_workspace_config"):
        if snapshots[0].get(field) != snapshots[1].get(field):
            raise ValueError(f"Diagnostic environment mismatch: {field}")
    if snapshots[0]["world_size"] != 8:
        raise ValueError("Parity requires DP8")
    a, b = (copy.deepcopy(snapshot["settings"]) for snapshot in snapshots)
    before, after = a["train"], b["train"]
    reference_geometry = (a["sft"].get("pack_token_budget"), snapshots[0]["gradient_accumulation"],
                          before.get("micro_batch_size"), before.get("global_batch_size"))
    if reference_geometry not in ((24576, 3, 1, 24), (16128, 4, 1, 32)):
        raise ValueError("Unsupported baseline parity geometry")
    if comparison == "repeat":
        if a != b or snapshots[0]["gradient_accumulation"] != snapshots[1]["gradient_accumulation"]:
            raise ValueError("Repeated baseline settings differ")
    elif comparison == "paired":
        if (snapshots[0]["gradient_accumulation"], snapshots[1]["gradient_accumulation"],
            before.get("micro_batch_size"), after.get("micro_batch_size"),
            before.get("pair_fixed_packs", False), after.get("pair_fixed_packs", False),
            a["sft"].get("pack_token_budget"), before.get("global_batch_size")) != (4, 2, 1, 2, False, True, 16128, 32):
            raise ValueError("Paired parity requires the same DP8 logical GA4 packs and physical GA2 candidate")
        for train in (before, after):
            train.pop("micro_batch_size", None)
            train.pop("pair_fixed_packs", None)
        if a != b:
            raise ValueError("Paired parity changed settings other than the two batching knobs")
    elif comparison == "mixed":
        if snapshots[0]["gradient_accumulation"] != 3 or snapshots[1]["gradient_accumulation"] != 3:
            raise ValueError("Mixed parity requires DP8 GA3")
        if (before.get("diagnostic_mixed_gdn_core_ffn", False)
                or before.get("gdn_core_recompute_positions", [])
                or after.get("diagnostic_mixed_gdn_core_ffn") is not True
                or not after.get("gdn_core_recompute_positions")):
            raise ValueError("Mixed parity requires a full-GDN replay reference and explicit core-replay candidate")
        for train in (before, after):
            train.pop("diagnostic_mixed_gdn_core_ffn", None)
            train.pop("gdn_core_recompute_positions", None)
        if a != b:
            raise ValueError("Mixed parity changed settings other than the allowed replay knobs")
    else:
        raise ValueError("Choose repeat or mixed comparison")
    return dict(status="PASS", comparison=comparison, code_sha256=snapshots[0]["code_sha256"],
                megatron_revision=snapshots[0]["megatron_revision"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--steps", type=int, required=True)
    parser.add_argument("--atol", type=float, required=True)
    parser.add_argument("--rtol", type=float, required=True)
    parser.add_argument("--reference-run", type=Path, required=True)
    parser.add_argument("--candidate-run", type=Path, required=True)
    parser.add_argument("--loss-atol", type=float, required=True)
    parser.add_argument("--loss-rtol", type=float, required=True)
    parser.add_argument("--comparison", choices=("repeat", "mixed", "paired"), required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    if not all(math.isfinite(x) and x >= 0 for x in (args.loss_atol, args.loss_rtol)):
        raise ValueError("Loss tolerances must be nonnegative and finite")
    run_configs = compare_run_configs(args.reference_run, args.candidate_run, comparison=args.comparison)
    result = compare(args.reference, args.candidate, steps=args.steps, atol=args.atol, rtol=args.rtol)
    result["run_configs"] = run_configs
    reference_config = json.loads((Path(args.reference_run) / "run_config.json").read_text())
    pack_length = reference_config["settings"]["sft"]["pack_token_budget"]
    ga = 4 if pack_length == 16128 else 3
    result["traces"] = compare_traces(args.reference_run, args.candidate_run, steps=args.steps,
                                       atol=args.loss_atol, rtol=args.loss_rtol, ga=ga, pack_length=pack_length)
    if result["traces"]["status"] != "PASS":
        result["status"] = "MISMATCH"
    with args.out.open("x") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(f"{result['status']}: {len(result['tensors'])} global tensors checked", flush=True)
    if result["status"] != "PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
