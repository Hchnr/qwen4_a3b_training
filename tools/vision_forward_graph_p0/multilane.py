"""Four independent diagnostic lanes and deterministic rank-consistent ordering."""

import json

from metrics import compare_tensor

LANES = ("baseline_a", "baseline_b", "candidate_a", "candidate_b")
CANDIDATES = ("candidate_a", "candidate_b")
PAIRS = (("baseline_b", "baseline_a"), ("candidate_a", "baseline_a"),
         ("candidate_b", "baseline_a"), ("candidate_b", "candidate_a"))
_SCHEDULE = (LANES, tuple(reversed(LANES)),
             (LANES[2], LANES[3], LANES[0], LANES[1]),
             (LANES[1], LANES[0], LANES[3], LANES[2]))


def rotating_lanes(step, slot):
    if type(step) is not int or step < 0 or type(slot) is not int or not 0 <= slot < 4:
        raise ValueError("step must be nonnegative and GA4 slot must be in 0..3")
    return _SCHEDULE[(step + slot) % len(_SCHEDULE)]


def write_comparisons(stream, *, rank, step, slot, category, bundles, extra=None):
    if set(bundles) != set(LANES):
        raise RuntimeError(f"{category} requires exactly four diagnostic lanes")
    names = set(bundles["baseline_a"])
    if any(set(bundle) != names for bundle in bundles.values()):
        raise RuntimeError(f"{category} tensor names differ across lanes")
    for trial, reference in PAIRS:
        for name in sorted(names):
            metrics = compare_tensor(bundles[reference][name], bundles[trial][name])
            record = {"event": "tensor_metrics", "rank": rank, "step": step, "slot": slot,
                      "category": category, "name": name, "trial": trial, "reference": reference,
                      "metrics": metrics}
            if extra:
                record.update(extra)
            stream.write(json.dumps(record, allow_nan=False) + "\n")
            if any(metrics["reference_nonfinite"].values()) or any(metrics["actual_nonfinite"].values()):
                raise RuntimeError(f"nonfinite {category} tensor: {trial}/{name}")
