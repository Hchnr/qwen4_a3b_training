"""Build an isolated, fail-closed BF16 TE opaque API compatibility probe.

This is experimental and must not be installed into the shared venv.  It does
not claim numeric correctness, FP8 support, or a performance improvement.
"""
import argparse
import hashlib
import json
import shutil
from pathlib import Path


EXPECTED = {
    "transformer_engine/pytorch/dynamo/custom_op.py": "e812ce2db47a6125ed251cdd97692f9dc4fb5a564163a6cb8ab2f3a9527f4a7b",
    "transformer_engine/pytorch/quantized_tensor.py": "49f4b52ccd83c1f65b65ebbeb243d95848881bf0c36badcde4c289fe17ed26c1",
    "transformer_engine/pytorch/module/linear.py": "2a0df591bfde1c3cb5eee4c55bc479f16a09657f975feff603e1e666f9c91c5b",
    "transformer_engine/libtransformer_engine.so": "9e50f295657ad3abb7b1a8250a293e3793680dbc48c4511bc7583f1558d30ddf",
    "transformer_engine/transformer_engine_torch.cpython-312-x86_64-linux-gnu.so": "512096fb5a16567b3a04b18ad48e3b2c65e7ccced1579a3f1dec42b113f587b4",
}


def replace_once(text, old, new):
    if text.count(old) != 1:
        raise ValueError(f"expected exactly one patch target: {old[:80]!r}")
    return text.replace(old, new, 1)


def patch_source(source):
    source = replace_once(
        source, "class OpaqueValueBundle:\n",
        "from torch._library.opaque_object import OpaqueBase as _QwenBF16OpaqueBase\n\n"
        "class OpaqueValueBundle(_QwenBF16OpaqueBase):\n",
    )
    source = replace_once(
        source, "is_opaque_constant_type as _is_opaque_constant_type,\n        register_custom_class,",
        "is_opaque_value_type as _is_opaque_constant_type,\n        register_opaque_type as register_custom_class,",
    )
    source = replace_once(
        source, 'register_custom_class(OpaqueValueBundle, typ="constant")',
        'register_custom_class(OpaqueValueBundle, typ="value")',
    )
    # Upstream caches the bundle hash but stores mutable nested containers by
    # reference. They can change without a guard change. BF16 Linear needs
    # immutable metadata only; fail closed for mutable or opaque values.
    source = replace_once(
        source, '        data = dict(data) if data else {}\n        for k, v in data.items():\n',
        '        data = dict(data) if data else {}\n'
        '        def _qwen_bf16_immutable(value):\n'
        '            if type(value) is torch.Size:\n'
        '                return all(type(item) is int for item in value)\n'
        '            if type(value) is tuple:\n'
        '                return all(_qwen_bf16_immutable(item) for item in value)\n'
        '            if type(value) is float:\n'
        '                return math.isfinite(value) and not (value == 0.0 and math.copysign(1.0, value) < 0)\n'
        '            if isinstance(value, Enum):\n'
        '                return _qwen_bf16_immutable(value.value)\n'
        '            return type(value) in (type(None), bool, int, str, torch.dtype, torch.device)\n'
        '        for k, v in data.items():\n'
        '            if not isinstance(k, str) or not _qwen_bf16_immutable(v):\n'
        '                raise TypeError(f"unsupported mutable or non-BF16 opaque metadata: {k}")\n',
    )
    return source


def build(site, destination):
    site, destination = Path(site).resolve(strict=True), Path(destination).resolve()
    if destination == site or destination.is_relative_to(site) or site.is_relative_to(destination):
        raise ValueError("overlay and source site must be disjoint")
    for name, digest in EXPECTED.items():
        if hashlib.sha256((site / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"unexpected pinned source digest: {name}")
    dist = site / "transformer_engine-2.22.0+d05e4b83.dist-info"
    if not dist.is_dir():
        raise ValueError("expected pinned Transformer Engine distribution")
    destination.mkdir(parents=True, exist_ok=False)
    try:
        shutil.copytree(site / "transformer_engine", destination / "transformer_engine",
                        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"), symlinks=False)
        shutil.copytree(dist, destination / dist.name)
        p = destination / "transformer_engine/pytorch/dynamo/custom_op.py"
        p.write_text(patch_source(p.read_text()))
        (destination / "overlay-manifest.json").write_text(json.dumps({
            "source": str(site), "source_sha256": EXPECTED,
            "patched_custom_op_sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
            "scope": "experimental immutable-metadata BF16 custom-op compatibility; not production validated",
        }, indent=2) + "\n")
    except BaseException:
        shutil.rmtree(destination)
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--site", required=True)
    parser.add_argument("--destination", required=True)
    args = parser.parse_args()
    build(args.site, args.destination)
