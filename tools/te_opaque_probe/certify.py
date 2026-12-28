"""Fail closed before using a separately gated private TE overlay in training."""
import argparse
import ast
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

from build_overlay import EXPECTED

PATCHED = "ecc500b0a873ac654a2834fb110fd2260b96db998f7965f395bd30c2cc9cd5b3"
PATCHED_PATH = "pytorch/dynamo/custom_op.py"


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def files(root):
    root = Path(root)
    return {str(p.relative_to(root)): p for p in root.rglob("*") if p.is_file()
            and "__pycache__" not in p.parts and p.suffix != ".pyc"}


def tree_hash(root):
    entries = [(name, digest(path)) for name, path in sorted(files(root).items())]
    return hashlib.sha256(json.dumps(entries, separators=(",", ":")).encode()).hexdigest()


def check_graph_records(gate):
    for rank in range(2):
        record = json.loads((gate / f"overlay-rank{rank}-graphs.json").read_text())
        if record.get("graphs", 0) <= 0 or record.get("te_linear_nodes", 0) <= 0:
            raise ValueError(f"rank {rank} overlay did not capture TE Linear")
        full = record.get("fullgraph_probe", {})
        if full.get("status") != "PASS" or not full.get("te_nodes"):
            raise ValueError(f"rank {rank} actual TE fullgraph probe did not pass")


def check_gdn_log(log):
    marker = "GDN compiled TE custom-op nodes: "
    records = [ast.literal_eval(line.split(marker, 1)[1].strip())
               for line in log.splitlines() if marker in line]
    if len(records) != 4 or sum(bool(record) for record in records) != 2:
        raise ValueError("expected two baseline and two TE-capturing GDN rank records")
    if any(not isinstance(record, list) or any("transformer_engine_compile" not in str(n) for n in record)
           for record in records):
        raise ValueError("unexpected GDN capture record")
    # torchrun's two ranks can write their pytest summaries on the same line.
    if log.count("1 passed") < 4:
        raise ValueError("GDN two-lane rank tests did not all pass")


def certify(gate, site, destination, comparator):
    gate, site, destination = Path(gate).resolve(strict=True), Path(site).resolve(strict=True), Path(destination).resolve()
    if (gate / "exit").read_text().strip() != "0":
        raise ValueError("GPU gate did not finish successfully")
    if destination == site or destination.is_relative_to(site) or destination.is_relative_to(gate):
        raise ValueError("destination must be separate from source site and completed gate")
    check_graph_records(gate)
    check_gdn_log((gate / "gate.log").read_text())
    overlay = gate / "overlay"
    manifest = json.loads((overlay / "overlay-manifest.json").read_text())
    if manifest.get("source_sha256") != EXPECTED or manifest.get("patched_custom_op_sha256") != PATCHED:
        raise ValueError("gate overlay manifest does not match pinned signed-zero-safe source")
    if Path(manifest["source"]).resolve() != site:
        raise ValueError("gate source site differs")
    subprocess.run([sys.executable, str(comparator), str(gate)], check=True)
    for name, sha in EXPECTED.items():
        if digest(site / name) != sha:
            raise ValueError(f"pinned TE source changed: {name}")
    original, candidate = files(site / "transformer_engine"), files(overlay / "transformer_engine")
    if original.keys() != candidate.keys():
        raise ValueError("overlay package file set differs from pinned TE")
    for name in original:
        expected = PATCHED if name == PATCHED_PATH else digest(original[name])
        if digest(candidate[name]) != expected:
            raise ValueError(f"unexpected overlay change: {name}")
    dist = "transformer_engine-2.22.0+d05e4b83.dist-info"
    if tree_hash(site / dist) != tree_hash(overlay / dist):
        raise ValueError("overlay distribution metadata differs from pinned TE")
    before = tree_hash(overlay)
    shutil.copytree(overlay, destination, symlinks=False)
    after = tree_hash(destination)
    if before != after or tree_hash(overlay) != before:
        shutil.rmtree(destination)
        raise ValueError("overlay changed while making the experiment copy")
    return {"status": "PASS", "gate": str(gate), "site": str(site), "overlay": str(destination),
            "overlay_tree_sha256": after, "patched_custom_op_sha256": PATCHED,
            "scope": "GDN intra-lane plus BF16 FFN cross-lane; not full model parity"}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--gate", required=True)
    p.add_argument("--site", required=True)
    p.add_argument("--destination", required=True)
    args = p.parse_args()
    result = certify(args.gate, args.site, args.destination, Path(__file__).with_name("compare_gpu.py"))
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
