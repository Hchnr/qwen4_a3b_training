"""Fail-closed observer loaded only for the opt-in qwen_sft training process.

The probe patches the callable used by the *same* Inductor backend and options
to count FX nodes at compilation. It does not alter the generated graph.
"""
import atexit
import hashlib
import importlib.metadata
import json
import os
import sys
import traceback
from functools import wraps
from pathlib import Path


def _is_train_module():
    args = getattr(sys, "orig_argv", ())
    return any(a == "-m" and i + 1 < len(args) and args[i + 1] == "qwen_sft.train"
               for i, a in enumerate(args))


def _install():
    import torch
    import torch._inductor.compile_fx as compile_fx
    import transformer_engine
    from transformer_engine.pytorch.module import linear

    expected_sha = "ecc500b0a873ac654a2834fb110fd2260b96db998f7965f395bd30c2cc9cd5b3"
    overlay = Path(os.environ["QWEN_TE_PROBE_OVERLAY"]).resolve(strict=True)
    capture_dir = Path(os.environ["QWEN_TE_PROBE_CAPTURE_DIR"]).resolve(strict=True)
    rank = int(os.environ["RANK"])
    if not 0 <= rank < 8 or int(os.environ["WORLD_SIZE"]) != 8:
        raise RuntimeError("TE probe requires the specified DP8 rank environment")
    module_path = Path(transformer_engine.__file__).resolve(strict=True)
    if not module_path.is_relative_to(overlay) or linear._linear_op is None:
        raise RuntimeError("TE probe did not import the certified compile-enabled overlay")
    module_file = overlay / "transformer_engine/pytorch/dynamo/custom_op.py"
    if hashlib.sha256(module_file.read_bytes()).hexdigest() != expected_sha:
        raise RuntimeError("TE probe overlay digest differs from the signed-zero-safe gate")
    if not torch.__version__.startswith("2.12.0a0+0291f960b6"):
        raise RuntimeError("TE probe requires the pinned PyTorch build")

    native = compile_fx.compile_fx
    counts = {"compile_fx_calls": 0, "te_linear_nodes": 0, "te_node_names": []}

    @wraps(native)
    def observed(gm, *args, **kwargs):
        counts["compile_fx_calls"] += 1
        graph = getattr(gm, "graph", None)
        if graph is not None:
            found = [str(node.target) for node in graph.nodes
                     if node.op == "call_function" and "transformer_engine_compile" in str(node.target)
                     and "linear" in str(node.target)]
            counts["te_linear_nodes"] += len(found)
            counts["te_node_names"].extend(found)
        return native(gm, *args, **kwargs)

    compile_fx.compile_fx = observed

    @atexit.register
    def record():
        counters = torch._dynamo.utils.counters
        data = {"rank": rank, "te_file": str(module_path), "custom_op_sha256": expected_sha,
                "torch": torch.__version__, "torch_distribution": importlib.metadata.version("torch"),
                "te_distribution": importlib.metadata.version("transformer-engine"),
                "linear_registered": linear._linear_op is not None,
                "capture": counts, "dynamo_stats": dict(counters["stats"]),
                "graph_breaks": sum(counters["graph_break"].values())}
        target = capture_dir / f"rank{rank:02d}.json"
        tmp = capture_dir / f"rank{rank:02d}.{os.getpid()}.tmp"
        tmp.write_text(json.dumps(data, indent=2) + "\n")
        os.replace(tmp, target)

    print(json.dumps({"te_probe_rank": rank, "te_file": str(module_path),
                      "custom_op_sha256": expected_sha, "linear_registered": True}), flush=True)


if os.environ.get("QWEN_TE_PROBE_CAPTURE") == "1" and _is_train_module():
    try:
        _install()
    except BaseException:
        traceback.print_exc()
        sys.stderr.flush()
        os._exit(84)
