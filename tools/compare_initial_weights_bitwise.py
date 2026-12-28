"""Check every initial parameter bit across complete FSDP snapshot shards.

This is an additional, read-only correctness check. It does not establish
gradient or optimizer equivalence, and it never substitutes for the full
parity comparator. Snapshot SHA-256 and global shard coverage are checked by
the original comparator before any cross-run byte comparison.
"""

import argparse
from contextlib import ExitStack
import json
import math
from pathlib import Path

import numpy as np

try:
    from compare_full_model_parity import _CHUNK, _DTYPES, _float, _index, _read, compare_run_configs
except ModuleNotFoundError:
    from tools.compare_full_model_parity import _CHUNK, _DTYPES, _float, _index, _read, compare_run_configs


def _compare_bits(name, reference, candidate):
    ref_entry, candidate_entry = reference[0]["entry"], candidate[0]["entry"]
    shape, dtype = ref_entry["global_shape"], ref_entry["dtype"]
    if shape != candidate_entry["global_shape"] or dtype != candidate_entry["dtype"]:
        raise ValueError(f"Initial global tensor shape or dtype differs: {name}")
    _, size = _DTYPES[dtype]
    total = math.prod(shape)
    indexes = [0, 0]
    groups = [reference, candidate]
    pos = different_bytes = different_elements = nonfinite = 0
    first_difference = None
    with ExitStack() as stack:
        streams = {}
        while pos < total:
            for i, group in enumerate(groups):
                while indexes[i] < len(group) and group[indexes[i]]["end"] <= pos:
                    indexes[i] += 1
            if any(indexes[i] == len(group) or group[indexes[i]]["start"] > pos
                   for i, group in enumerate(groups)):
                raise ValueError(f"Missing aligned initial tensor segment: {name}")
            count = min(_CHUNK, total - pos,
                        *(group[indexes[i]]["end"] - pos for i, group in enumerate(groups)))
            left, right = (_read(group[indexes[i]], pos, count, streams, stack)
                           for i, group in enumerate(groups))
            # Comparing the original bytes, not float-converted values, catches
            # +0 versus -0 and preserves distinct NaN payloads and dtypes.
            byte_diff = left.view(np.uint8).reshape(count, size) != right.view(np.uint8).reshape(count, size)
            element_diff = np.any(byte_diff, axis=1)
            different_bytes += int(byte_diff.sum())
            different_elements += int(element_diff.sum())
            if first_difference is None and element_diff.any():
                first_difference = pos + int(np.flatnonzero(element_diff)[0])
            if dtype in ("torch.bfloat16", "torch.float16", "torch.float32", "torch.float64"):
                nonfinite += int((~np.isfinite(_float(left, dtype))).sum())
                nonfinite += int((~np.isfinite(_float(right, dtype))).sum())
            pos += count
    return dict(name=name, global_shape=shape, dtype=dtype, compared_elements=total,
                compared_bytes=total * size, different_elements=different_elements,
                different_bytes=different_bytes, nonfinite_values=nonfinite,
                first_different_global_element=first_difference)


def compare_initial(reference, candidate, *, steps, world_size=8,
                    expected_tensors=None, expected_elements=None):
    if not 1 <= steps <= 3 or world_size < 1:
        raise ValueError("Expected 1–3 completed updates and a positive world size")
    roots = (Path(reference), Path(candidate))
    expected_ranks = {f"rank-{rank:05d}" for rank in range(world_size)}
    for root in roots:
        actual = {path.name for path in root.iterdir() if path.is_dir() and path.name.startswith("rank-")}
        if actual != expected_ranks:
            raise ValueError(f"Parity rank set differs from DP world size: {root}")
    ref, ref_metadata = _index(roots[0], "initial-weights", steps, world_size)
    cand, cand_metadata = _index(roots[1], "initial-weights", steps, world_size)
    if not ref or ref.keys() != cand.keys() or ref_metadata != cand_metadata:
        raise ValueError("Initial parameter names or metadata differ")
    total_elements = sum(math.prod(pieces[0]["entry"]["global_shape"]) for pieces in ref.values())
    if expected_tensors is not None and len(ref) != expected_tensors:
        raise ValueError("Captured initial parameter count differs from the expected model")
    if expected_elements is not None and total_elements != expected_elements:
        raise ValueError("Captured initial element count differs from the expected model")
    tensors = [_compare_bits(name, ref[name], cand[name]) for name in sorted(ref)]
    return dict(status="PASS" if all(not (x["different_bytes"] or x["nonfinite_values"]) for x in tensors)
                else "MISMATCH", scope="complete initial parameter bytes only", steps=steps,
                world_size=world_size, compared_tensors=len(tensors),
                compared_elements=sum(x["compared_elements"] for x in tensors),
                compared_bytes_per_run=sum(x["compared_bytes"] for x in tensors), tensors=tensors)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--reference-run", type=Path, required=True)
    parser.add_argument("--candidate-run", type=Path, required=True)
    parser.add_argument("--steps", type=int, required=True)
    parser.add_argument("--comparison", choices=("repeat", "mixed", "paired"), required=True)
    parser.add_argument("--expected-tensors", type=int, required=True)
    parser.add_argument("--expected-elements", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    provenance = compare_run_configs(args.reference_run, args.candidate_run, comparison=args.comparison)
    if args.expected_tensors < 1 or args.expected_elements < 1:
        raise ValueError("Expected model parameter and element counts must be positive")
    result = compare_initial(args.reference, args.candidate, steps=args.steps,
                             expected_tensors=args.expected_tensors, expected_elements=args.expected_elements)
    result["run_configs"] = provenance
    with args.out.open("x") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(f"{result['status']}: {result['compared_tensors']} tensors, "
          f"{result['compared_bytes_per_run']} bytes per run checked", flush=True)
    if result["status"] != "PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
