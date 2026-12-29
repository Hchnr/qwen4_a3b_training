"""Verify the pinned local assets without importing any model code."""

import hashlib
import json
import math
import struct
from dataclasses import dataclass
from pathlib import Path

QWEN4_HF_REVISION = "849378c8db0d4537b7c6731738147378729d8920"
QWEN38_HF_REVISION = "1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0"
QWEN35_HF_REVISION = "c202236235762e1c871ad0ccb60c8ee5ba337b9a"
QWEN38_FLASH_NEXT_HF_REVISION = "de4b8e4d43b917e7706784d8bb445c9af86a3540"
MEGATRON_REVISION = "5c5da125f91bad5503894347972bfd876f38e60d"
MEGATRON_TREE = "6cf503fb073ec55dc85d2c85de68d776628cb6ed"
QWEN4_MODEL_HASHES = {
    "config.json": "14f1a7430d1af641c545ad54bff3c0541994dc5a8061cd58245ff6f484a0b1ba",
    "model.safetensors.index.json": "0e83dee470bca51ebfd44394ac57cd7136e3ce497660af7c47c171348242e947",
    "tokenizer_config.json": "905ca410d792e6ac350c8b3047f49ea51ab5e9a2e83f054226a68cf458112d15",
    "preprocessor_config.json": "87f21cf5bc2c54d3932ae6f9c1a7a7bae4fa08f622a78b92242ff291f1aaad3b",
    "processor_config.json": "7d9a7834fe6f1b1510142f99002d51cef1654761976925642f08997b4dc276af",
    "video_preprocessor_config.json": "c84e9c5e79d3d05b7cdd19362a03d9b41cc1cc1af4c41b7ddabe399c1628a85a",
    "encoding_qwen4.py": "65b904c1196040fce39387469b9c94a80d005a031eef441fdcdc282f2ee50ad7",
    "tokenization_qwen4.py": "ce4252e2cbc736892abbb28b20270c3aa72246c42699367d926de1128e6eaa18",
    "processing_qwen4.py": "8dc71255f89c3011b1b5ff58fc273b924c758a7cc08b80655a319d41b582bef8",
    "tiktoken.model": "0962a705e31bbe4a227efd28017240ad97378a5aeb16ea0fa0b818048dda7315",
    "qwen4_detector.py": "c2d6667ed07497bda43030ad7e5b971d5248dd36a1e95f85fa2d80c8f42c3e05",
}
QWEN38_MODEL_HASHES = {
    "config.json": "191e0af232104ed8b65258cf3fb2b842e288008baca7633c11b82a1ac7203aab",
    "model.safetensors.index.json": "77042094076611b69791a610065f28b7013b8c621795fa86ddccc8bac7d1b9df",
    "tokenizer_config.json": "207c03c41a06a9c3b0cc527d8a56115159c1eac6b59a4ffae85b646e773d074e",
    "tokenizer.json": "0997f410c57a1f4e53b09e4be8f4a172d90edd9564368fb0847030937229b9f3",
    "chat_template.jinja": "af16f654968d47d09a6c604e00370b12dbc21f76456f59c9e98b82e84d9f6375",
    "preprocessor_config.json": "27225450ac9c6529872ee1924fcb0962ff5634834f817040f444118116f4e516",
    "video_preprocessor_config.json": "7768af27c1fafa9cc9011c1dc20067e03f8915e03b63504550e11d5066986d13",
}
QWEN35_MODEL_HASHES = {
    "config.json": "d0883072e01861ed0b2d47be3c16c36a8e81c224c7ffaa310c6558fb3f932b05",
    "model.safetensors.index.json": "26d3539b516be613f39563617cb9d33b3f83d401298125be392c80cefb8f7fe5",
    "tokenizer_config.json": "316230d6a809701f4db5ea8f8fc862bc3a6f3229c937c174e674ff3ca0a64ac8",
    "tokenizer.json": "5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42",
    "chat_template.jinja": "a4aee8afcf2e0711942cf848899be66016f8d14a889ff9ede07bca099c28f715",
    "preprocessor_config.json": "27225450ac9c6529872ee1924fcb0962ff5634834f817040f444118116f4e516",
    "video_preprocessor_config.json": "7768af27c1fafa9cc9011c1dc20067e03f8915e03b63504550e11d5066986d13",
}
QWEN38_FLASH_NEXT_MODEL_HASHES = {
    "config.json": "889658f2508e8c61d409b02e70e0d78d8d4452ec65aaafbe129805d213d2e74b",
    "model.safetensors.index.json": "99e815241ef03325536b0aaa4441deea45174c17fae31e10f0bb456410c590de",
    "tokenizer.json": "0997f410c57a1f4e53b09e4be8f4a172d90edd9564368fb0847030937229b9f3",
    "tokenizer_config.json": "b11349aafa7cdc6a320767cf7ceb29ed82f7eda5d65e8e0819e76f0ce947bf27",
    "chat_template.jinja": "c3cf9e34abf4f9e36c2d72165aa9c132d3e2a725b6c2586aaa3a8af9d7a81041",
    "preprocessor_config.json": "27225450ac9c6529872ee1924fcb0962ff5634834f817040f444118116f4e516",
    "video_preprocessor_config.json": "7768af27c1fafa9cc9011c1dc20067e03f8915e03b63504550e11d5066986d13",
    "merges.txt": "a9d356d7bdf1ef4949e3e748e95b8e10ad9d4e2e838eddc38a0a7b6b94d1db8d",
    "vocab.json": "ce99b4cb2983d118806ce0a8b777a35b093e2000a503ebde25853284c9dfa003",
}
@dataclass(frozen=True)
class ModelSpec:
    key: str
    name: str
    revision: str
    hashes: dict[str, str]
    dense: bool
    inventory: tuple[int, int, int]
    megatron_layers: int | None = None
    hidden_size: int | None = None
    attention_heads: int | None = None
    query_groups: int | None = None
    chat_template: str | None = None


MODEL_SPECS = {
    QWEN38_FLASH_NEXT_HF_REVISION: ModelSpec(
        key="qwen38_flash_next", name="Qwen3.8-Flash-Next-180B", revision=QWEN38_FLASH_NEXT_HF_REVISION,
        hashes=QWEN38_FLASH_NEXT_MODEL_HASHES, dense=False, inventory=(1658, 131, 31),
        megatron_layers=48, hidden_size=2560, attention_heads=24, query_groups=2,
    ),
    QWEN4_HF_REVISION: ModelSpec(
        key="qwen4", name="Qwen4-35B-A3B", revision=QWEN4_HF_REVISION,
        hashes=QWEN4_MODEL_HASHES, dense=False, inventory=(1466, 33, 31),
    ),
    QWEN38_HF_REVISION: ModelSpec(
        key="qwen38", name="Qwen3.8-27B", revision=QWEN38_HF_REVISION,
        hashes=QWEN38_MODEL_HASHES, dense=True, inventory=(1199, 18, 15),
        megatron_layers=128, hidden_size=5120, attention_heads=24, query_groups=4,
        chat_template="Qwen3.8 Jinja",
    ),
    QWEN35_HF_REVISION: ModelSpec(
        key="qwen35", name="Qwen3.5-9B", revision=QWEN35_HF_REVISION,
        hashes=QWEN35_MODEL_HASHES, dense=True, inventory=(775, 4, 15),
        megatron_layers=64, hidden_size=4096, attention_heads=16, query_groups=4,
        chat_template="Qwen3.5 Jinja",
    ),
}
PINNED_MODEL_HASHES = {revision: spec.hashes for revision, spec in MODEL_SPECS.items()}
DENSE_HF_REVISIONS = frozenset(revision for revision, spec in MODEL_SPECS.items() if spec.dense)


def model_spec(revision: str) -> ModelSpec:
    try:
        return MODEL_SPECS[revision]
    except KeyError:
        raise ValueError("Unexpected model snapshot revision") from None


def sha256_file(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def model_revision(path: Path) -> str:
    revision_file = path / ".cache/huggingface/download/config.json.metadata"
    with revision_file.open() as stream:
        return stream.readline().strip()


def verify_model_assets(path: Path | str, revision: str | None = None) -> dict[str, str]:
    root = Path(path).resolve(strict=True)
    local_revision = model_revision(root)
    if local_revision not in MODEL_SPECS or (revision is not None and local_revision != revision):
        raise ValueError("Unexpected model snapshot revision")
    hashes = MODEL_SPECS[local_revision].hashes
    for name, expected in hashes.items():
        if sha256_file(root / name) != expected:
            raise ValueError(f"Pinned model asset differs: {name}")
    return dict(hashes)


@dataclass(frozen=True)
class TensorRecord:
    shard: str
    dtype: str
    shape: tuple[int, ...]
    offset: int
    size: int


_ITEM_BYTES = {"BF16": 2, "F16": 2, "F32": 4, "F64": 8, "I32": 4, "I64": 8, "U8": 1}


def inspect_weights(root: Path) -> dict[str, TensorRecord]:
    """Check safetensors coverage, shape/size consistency and byte ranges."""
    index_path = root / "model.safetensors.index.json"
    index = json.loads(index_path.read_text()) if index_path.is_file() else None
    if index is None:
        shards = sorted(root.glob("*.safetensors"))
        if len(shards) != 1:
            raise ValueError("Expected a safetensors index or a single safetensors file")
        shard_names = [shards[0].name]
    else:
        shard_names = sorted(set(index["weight_map"].values()))
        if shard_names != sorted(p.name for p in root.glob("*.safetensors")):
            raise ValueError("Safetensors shard inventory differs from the index")

    records = {}
    for shard in shard_names:
        with (root / shard).open("rb") as stream:
            length_bytes = stream.read(8)
            if len(length_bytes) != 8:
                raise ValueError(f"Truncated safetensors header in {shard}")
            header_length = struct.unpack("<Q", length_bytes)[0]
            if header_length > 100_000_000:
                raise ValueError(f"Oversized safetensors header in {shard}")
            header = json.loads(stream.read(header_length))
        header.pop("__metadata__", None)
        data_start = 8 + header_length
        end = 0
        for key, spec in sorted(header.items(), key=lambda item: item[1]["data_offsets"]):
            begin, stop = spec["data_offsets"]
            shape = tuple(spec["shape"])
            dtype = spec["dtype"]
            if (begin != end or any(d < 0 for d in shape) or dtype not in _ITEM_BYTES
                    or stop - begin != math.prod(shape) * _ITEM_BYTES[dtype]):
                raise ValueError(f"Invalid tensor byte range for {key} in {shard}")
            if key in records:
                raise ValueError(f"Duplicate tensor {key}")
            records[key] = TensorRecord(shard, dtype, shape, data_start + begin, stop - begin)
            end = stop
        if data_start + end != (root / shard).stat().st_size:
            raise ValueError(f"Shard byte count differs from the header for {shard}")

    if index is not None:
        if {key: record.shard for key, record in records.items()} != index["weight_map"]:
            raise ValueError("Tensor names or shard assignment differ from the index")
        if sum(record.size for record in records.values()) != index["metadata"]["total_size"]:
            raise ValueError("Index total_size differs from the tensor byte count")
    return records


def compare_export(original: Path, exported: Path, *, buffer_size: int = 8 * 1024**2, include_mtp: bool = False) -> dict:
    """Verify an HF roundtrip by streaming the original and exported bytes per key."""
    if buffer_size < 1:
        raise ValueError("buffer_size must be positive")
    source = inspect_weights(original)
    result = inspect_weights(exported)
    skipped = sorted(name for name in source if name.startswith("mtp.")) if not include_mtp else []
    expected = set(source) - set(skipped)
    missing = sorted(expected - result.keys())
    unexpected = sorted(result.keys() - expected)
    matched = 0
    differences = {}
    for name in sorted(expected & result.keys()):
        left, right = source[name], result[name]
        if (left.dtype, left.shape) != (right.dtype, right.shape):
            differences[name] = "shape_or_dtype"
            continue
        with (original / left.shard).open("rb") as stream, (exported / right.shard).open("rb") as other:
            stream.seek(left.offset)
            other.seek(right.offset)
            for offset in range(0, left.size, buffer_size):
                read_size = min(buffer_size, left.size - offset)
                if stream.read(read_size) != other.read(read_size):
                    differences[name] = f"content_diff_in_block_at_{offset}"
                    break
            else:
                matched += 1
    return {
        "expected": len(expected), "matched": matched, "skipped_mtp": skipped,
        "missing": missing, "unexpected": unexpected, "differences": differences,
        "status": "PASS" if matched == len(expected) and not unexpected else "FAIL",
    }
