"""Parallel, fail-closed full-shard diagnostic comparison.

Uses the existing SHA/metadata/index and numeric tensor comparators unchanged.
Adds byte-exact initial parameter comparison and immutable-file checks. It is
an offline correctness diagnostic, never a training performance measurement.
"""

import os

# This executable runs entirely on CPU. Each process uses one BLAS thread; the
# CLI permits at most seven workers plus this coordinator (eight CPUs total).
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import math
import multiprocessing
from pathlib import Path
import stat

from compare_full_model_parity import _compare_tensor, _index, compare_run_configs, compare_traces
from compare_initial_weights_bitwise import _compare_bits


_CONTEXT = None


def _identity(path):
    info = path.lstat()
    if not stat.S_ISREG(info.st_mode):
        raise ValueError(f"Parity snapshot must contain regular files: {path}")
    return (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns)


def _snapshot_identities(roots, stages, world_size):
    """Record completion, manifest, and binary identities without reading data."""
    identities = {}
    expected = {f"rank-{rank:05d}" for rank in range(world_size)}
    for root in map(Path, roots):
        actual = {p.name for p in root.iterdir() if p.is_dir() and p.name.startswith("rank-")}
        if actual != expected:
            raise ValueError(f"Parity rank set differs from DP world size: {root}")
        for rank in range(world_size):
            directory = root / f"rank-{rank:05d}"
            complete = directory / "complete.json"
            identities[str(complete)] = _identity(complete)
            for stage in stages:
                manifest = directory / f"{stage}.json"
                identities[str(manifest)] = _identity(manifest)
                meta = json.loads(manifest.read_text())
                name = meta["binary"]
                if Path(name).name != name:
                    raise ValueError(f"Invalid snapshot binary name: {name}")
                binary = directory / name
                identities[str(binary)] = _identity(binary)
    return identities


def _verified_stage(args):
    """Run the original complete rank-by-rank SHA/coverage checks in a worker."""
    root_a, root_b, stage, steps, world_size = args
    print(f"[parity] verify {stage}", flush=True)
    a, metadata_a = _index(root_a, stage, steps, world_size)
    b, metadata_b = _index(root_b, stage, steps, world_size)
    if a.keys() != b.keys() or metadata_a != metadata_b:
        raise ValueError(f"Parameter names or optimizer metadata differ: {stage}")
    return stage, a, b


def _check_stage_coverage(indexes, stages, expected_tensors, expected_elements):
    initial, _ = indexes["initial-weights"]
    parameters = set(initial)
    if not parameters:
        raise ValueError("No initial parameters were captured")
    total = sum(math.prod(pieces[0]["entry"]["global_shape"]) for pieces in initial.values())
    if expected_tensors is not None and len(parameters) != expected_tensors:
        raise ValueError("Captured initial parameter count differs from the expected model")
    if expected_elements is not None and total != expected_elements:
        raise ValueError("Captured initial element count differs from the expected model")
    for stage in stages[1:]:
        a, _ = indexes[stage]
        if stage.endswith(("grad", "weights")):
            if set(a) != parameters:
                raise ValueError(f"Parameter coverage differs from the complete initial snapshot: {stage}")
        else:
            required = {f"{name}::{field}" for name in parameters
                        for field in ("exp_avg", "exp_avg_sq", "master_param")}
            if not required.issubset(a) or any(name.rsplit("::", 1)[0] not in parameters for name in a):
                raise ValueError(f"Incomplete or unrecognized optimizer state coverage: {stage}")
    return parameters, total


def _compare_item(item):
    stage, name = item
    indexes, atol, rtol = _CONTEXT
    a, b = indexes[stage]
    wa = wb = None
    if stage.endswith("optimizer") and name.endswith("::master_param"):
        parameter_name = name.removesuffix("::master_param")
        if a[name][0]["entry"]["dtype"] == "torch.int16":
            weights_a, weights_b = indexes[stage.removesuffix("optimizer") + "weights"]
            if parameter_name not in weights_a or parameter_name not in weights_b:
                raise ValueError(f"Missing matching model weight for {name}")
            wa, wb = weights_a[parameter_name], weights_b[parameter_name]
    result = _compare_tensor(name, a[name], b[name], atol=0 if stage == "initial-weights" else atol,
                             rtol=0 if stage == "initial-weights" else rtol,
                             reference_weights=wa, candidate_weights=wb)
    result["stage"] = stage
    bits = _compare_bits(name, a[name], b[name]) if stage == "initial-weights" else None
    return result, bits


def compare_parallel(reference, candidate, *, steps, atol, rtol, world_size=8, workers=4,
                     expected_tensors=None, expected_elements=None):
    """Compare every stored numeric element; input SHA and bitwise init are mandatory."""
    global _CONTEXT
    if not 1 <= steps <= 3 or world_size < 1 or not 1 <= workers <= 7:
        raise ValueError("Expected 1–3 updates, positive world size, and 1–7 workers")
    if not all(math.isfinite(x) and x >= 0 for x in (atol, rtol)):
        raise ValueError("Expected explicit nonnegative finite tolerances")
    if _CONTEXT is not None:
        raise RuntimeError("Parallel comparator cannot be nested")
    roots = (Path(reference), Path(candidate))
    stages = ["initial-weights"] + [f"step-{i:03d}-{kind}" for i in range(1, steps + 1)
                                    for kind in ("grad", "weights", "optimizer")]
    identities = _snapshot_identities(roots, stages, world_size)
    context = multiprocessing.get_context("fork")
    args = [(roots[0], roots[1], stage, steps, world_size) for stage in stages]
    indexes = {}
    # Hash every input file in this invocation; no previously cached audit
    # results are accepted. A stage is usable only after both indexes return.
    with ProcessPoolExecutor(max_workers=workers, mp_context=context) as pool:
        for stage, a, b in pool.map(_verified_stage, args, chunksize=1):
            if stage in indexes:
                raise ValueError(f"Duplicate verified stage: {stage}")
            indexes[stage] = (a, b)
    if set(indexes) != set(stages):
        raise ValueError("Missing verified snapshot stage")
    _, elements = _check_stage_coverage(indexes, stages, expected_tensors, expected_elements)
    if _snapshot_identities(roots, stages, world_size) != identities:
        raise ValueError("Parity snapshot changed during file verification")
    items = [(stage, name) for stage in stages for name in sorted(indexes[stage][0])]
    results, bits = [], []
    try:
        # Fork after verified indices are assembled: the read-only metadata is
        # shared COW rather than repeatedly pickled with every tensor task.
        _CONTEXT = (indexes, atol, rtol)
        print(f"[parity] compare {len(items)} complete global tensors", flush=True)
        with ProcessPoolExecutor(max_workers=workers, mp_context=context) as pool:
            for result, bit_result in pool.map(_compare_item, items, chunksize=8):
                results.append(result)
                if bit_result is not None:
                    bits.append(bit_result)
    finally:
        _CONTEXT = None
    if len(results) != len(items) or len(bits) != len(indexes["initial-weights"][0]):
        raise ValueError("Incomplete tensor comparison")
    if _snapshot_identities(roots, stages, world_size) != identities:
        raise ValueError("Parity snapshot changed during numeric comparison")
    initial_exact = all(not (x["different_bytes"] or x["nonfinite_values"]) for x in bits)
    status = "PASS" if initial_exact and all(not (x["violations"] or x["nonfinite"]) for x in results) else "MISMATCH"
    return dict(status=status, steps=steps, world_size=world_size, atol=atol, rtol=rtol,
                initial_weights_exact=initial_exact, initial_bitwise=bits, initial_elements=elements,
                workers=workers, tensors=results)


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
    parser.add_argument("--comparison", choices=("repeat", "mixed"), required=True)
    parser.add_argument("--expected-tensors", type=int, required=True)
    parser.add_argument("--expected-elements", type=int, required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    if (args.expected_tensors < 1 or args.expected_elements < 1
            or not all(math.isfinite(x) and x >= 0 for x in (args.loss_atol, args.loss_rtol))):
        raise ValueError("Expected positive model counts and nonnegative finite loss tolerances")
    provenance = compare_run_configs(args.reference_run, args.candidate_run, comparison=args.comparison)
    traces = compare_traces(args.reference_run, args.candidate_run, steps=args.steps,
                            atol=args.loss_atol, rtol=args.loss_rtol)
    result = compare_parallel(args.reference, args.candidate, steps=args.steps, atol=args.atol, rtol=args.rtol,
                              workers=args.workers, expected_tensors=args.expected_tensors,
                              expected_elements=args.expected_elements)
    result["run_configs"], result["traces"] = provenance, traces
    if traces["status"] != "PASS":
        result["status"] = "MISMATCH"
    with args.out.open("x") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(f"{result['status']}: {len(result['tensors'])} global tensors checked", flush=True)
    if result["status"] != "PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
