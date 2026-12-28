"""Compare separately executed native and overlay TE GPU lanes."""
import argparse
import json
from pathlib import Path

import torch


def check(name, a, b, *, initial=False):
    if a.shape != b.shape or a.dtype != b.dtype:
        raise AssertionError(f"{name}: shape or dtype differs")
    if not torch.isfinite(a).all() or not torch.isfinite(b).all():
        raise AssertionError(f"{name}: non-finite value")
    if initial:
        torch.testing.assert_close(a, b, rtol=0, atol=0)
        return 0.0
    a, b = a.float(), b.float()
    error, scale = (a - b).norm().item(), b.norm().item()
    relative = error / max(scale, 1e-30)
    if error > 0.015 * scale + 1e-8 * b.numel() ** 0.5:
        raise AssertionError(f"{name}: relative_l2={relative} norm={scale} error={error}")
    return relative


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    all_max = 0.0
    for rank in range(2):
        reference = torch.load(args.directory / f"baseline-rank{rank}.pt", map_location="cpu", weights_only=True)
        actual = torch.load(args.directory / f"overlay-rank{rank}.pt", map_location="cpu", weights_only=True)
        if reference.keys() != actual.keys():
            raise AssertionError("baseline and overlay result keys differ")
        if reference["initial"].keys() != actual["initial"].keys():
            raise AssertionError("baseline and overlay parameter names differ")
        for name in reference["initial"]:
            check(f"rank{rank}/initial/{name}", actual["initial"][name], reference["initial"][name], initial=True)
        for name in reference.keys() - {"initial"}:
            all_max = max(all_max, check(f"rank{rank}/{name}", actual[name], reference[name]))
        graphs = json.loads((args.directory / f"overlay-rank{rank}-graphs.json").read_text())
        if not graphs["graphs"] or not graphs["te_linear_nodes"]:
            raise AssertionError("overlay did not capture actual TE Linear custom op")
    print(json.dumps({"status": "PASS", "max_relative_l2": all_max,
                      "scope": "2 rank BF16 TE SwiGLU + FSDP2 GA4, 3 GPU FP32-master AdamW updates",
                      "limitations": "reduced FFN, no GDN, no full multimodal model, not MFU"}), flush=True)


if __name__ == "__main__":
    main()
