"""Offline EP8 padding balance by moving whole packs within one rank and update."""

import argparse
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from qwen_sft.assets import QWEN4_HF_REVISION, sha256_file
from qwen_sft.data.bfd import open_bfd_plan, read_bfd_plan_manifest

EP = 8


def verified(path, digest):
    meta, _ = read_bfd_plan_manifest(path, expected_sha256=digest)
    if (meta["identity"]["model_revision"] != QWEN4_HF_REVISION or meta["dp_size"] % EP
            or meta["segment_alignment"] != 1):
        raise ValueError("Expected Qwen4 dialogue, contiguous EP8 groups and unaligned pack lengths")
    return open_bfd_plan(path, expected_sha256=digest, identity=meta["identity"], dp_size=meta["dp_size"],
                         accumulation=meta["accumulation"], budget=meta["budget"])


def padding(plan):
    meta = plan.meta
    pad = meta["budget"] - np.add.reduceat(plan.docs[:, 2], plan.offsets[:-1])
    return pad.reshape(plan.updates, meta["accumulation"], meta["dp_size"] // EP, EP)


def balance_group(pad):
    """Select disjoint same-rank swaps. Only commit a strictly smaller peak."""
    sums = pad.sum(axis=1)
    source = int(sums.argmax())
    other = set(range(len(sums))) - {source}
    ranks = set(range(EP))
    swaps = []
    while ranks and other:
        peak = int(sums.max())
        best = None
        for target in sorted(other):
            for rank in sorted(ranks):
                delta = int(pad[source, rank] - pad[target, rank])
                trial = sums.copy()
                trial[source] -= delta
                trial[target] += delta
                score = (int(trial.max()), int(trial @ trial), rank, target)
                if score[0] < peak and (best is None or score < best[0]):
                    best = score, trial
        if best is None:
            break
        (_, _, rank, target), sums = best
        ranks.remove(rank)
        other.remove(target)
        swaps.append((rank, source, target))
    return swaps


def summarize(pad, capacity):
    totals = pad.sum(axis=-1)
    peak = int(totals.max())
    return dict(peak_ep8_padding=peak, peak_fraction=peak / capacity,
                over_10pct_ep8_microsteps=int(np.count_nonzero(totals * 10 > capacity)),
                peak_single_pack=int(pad.max()), total_padding=int(totals.sum()))


def balance(source, digest, out, audit):
    if any(path.resolve().is_relative_to(source.resolve()) for path in (out, audit)):
        raise ValueError("New artifacts must be outside the source plan")
    if audit.resolve().is_relative_to(out.resolve()):
        raise ValueError("Keep the audit separate from the training plan")
    if out.exists() or audit.exists():
        raise FileExistsError("Use fresh destinations for the new plan and audit")
    plan = verified(source, digest)
    pad = padding(plan)
    ga, groups = pad.shape[1:3]
    capacity = EP * plan.meta["budget"]
    affected = pad.sum(axis=-1).max(axis=1) * 10 > capacity
    docs, offsets = plan.docs.copy(), plan.offsets.copy()
    width = ga * groups * EP
    changes = []
    for step in np.flatnonzero(affected.any(axis=1)).tolist():
        order = np.arange(step * width, (step + 1) * width).reshape(ga, groups, EP)
        swaps = []
        for group in np.flatnonzero(affected[step]).tolist():
            for rank, a, b in balance_group(pad[step, :, group]):
                order[a, group, rank], order[b, group, rank] = order[b, group, rank], order[a, group, rank]
                swaps.append([group * EP + rank, a, b])
        if not swaps:
            continue
        start, stop = step * width, (step + 1) * width
        permutation = order.reshape(-1)
        if pad.reshape(-1)[order].sum(axis=-1).max() >= pad[step].sum(axis=-1).max():
            continue
        bounds = offsets[start:stop + 1]
        bounds[1:] = bounds[0] + np.cumsum(plan.offsets[permutation + 1] - plan.offsets[permutation])
        docs[bounds[0]:bounds[-1]] = np.concatenate(
            [plan.docs[plan.offsets[i]:plan.offsets[i + 1]] for i in permutation]
        )
        changes.append(dict(update=step + 1, swaps=swaps))
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent, prefix=".ep8-") as tmp:
        stage = Path(tmp)
        files = {}
        for name, array in (("dialogs", docs), ("offsets", offsets)):
            path = stage / f"{name}.npy"
            np.save(path, array, allow_pickle=False)
            files[name] = sha256_file(path)
        manifest = stage / "plan.json"
        manifest.write_text(json.dumps({**plan.meta, "files": files}, indent=2, sort_keys=True, allow_nan=False) + "\n")
        new_digest = sha256_file(manifest)
        result = verified(stage, new_digest)
        after = padding(result)
        # Replay the audit independently against the published array slices.
        # All unaffected ranges must be byte-identical, including boundaries.
        cursor = 0
        for change in changes:
            step = change["update"] - 1
            start, stop = step * width, (step + 1) * width
            _unchanged(plan, result, cursor, start)
            cursor = stop
            a, b = summarize(pad[step], capacity), summarize(after[step], capacity)
            if b["peak_ep8_padding"] >= a["peak_ep8_padding"]:
                raise ValueError("Optimizer update peak did not improve")
            change.update(before=a, after=b)
            for rank in range(groups * EP):
                origin = list(range(ga))
                for r, left, right in change["swaps"]:
                    if r == rank:
                        origin[left], origin[right] = origin[right], origin[left]
                for dst, src in enumerate(origin):
                    if not np.array_equal(plan.pack(step * ga + src, rank), result.pack(step * ga + dst, rank)):
                        raise ValueError("Pack crossed a rank or update, or its contents changed")
        _unchanged(plan, result, cursor, plan.updates * width)
        nswaps = sum(len(change["swaps"]) for change in changes)
        report = dict(source_plan_sha256=digest, plan_sha256=new_digest, updates=plan.updates,
                      packs=plan.updates * width, rows=len(docs), ep8_capacity=capacity,
                      changed_updates=len(changes), swaps=nswaps, moved_packs=2 * nswaps,
                      before=summarize(pad, capacity), after=summarize(after, capacity),
                      swap_format="one-based update, [zero-based rank, zero-based GA slot, zero-based GA slot]",
                      changes=changes)
        stage.rename(out)
    with audit.open("x") as stream:
        json.dump(report, stream, separators=(",", ":"), allow_nan=False)
        stream.write("\n")
    return report


def _unchanged(old, new, start, stop):
    if (not np.array_equal(old.offsets[start:stop + 1], new.offsets[start:stop + 1])
            or not np.array_equal(old.docs[old.offsets[start]:old.offsets[stop]],
                                  new.docs[new.offsets[start]:new.offsets[stop]])):
        raise ValueError("Unselected optimizer updates changed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--audit", required=True, type=Path)
    args = parser.parse_args()
    report = balance(args.source, args.sha256, args.out, args.audit)
    print(json.dumps({**report, "changes": [item["update"] for item in report["changes"]]}, indent=2))


if __name__ == "__main__":
    main()
