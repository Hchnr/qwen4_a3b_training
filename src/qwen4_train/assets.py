"""Verify the pinned local assets without importing any model code."""

import hashlib
import json
import math
import struct
from dataclasses import dataclass
from pathlib import Path

HF_REVISION = "849378c8db0d4537b7c6731738147378729d8920"
MEGATRON_REVISION = "5c5da125f91bad5503894347972bfd876f38e60d"
MEGATRON_TREE = "6cf503fb073ec55dc85d2c85de68d776628cb6ed"
MODEL_HASHES = {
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


def sha256_file(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify_model_assets(path: Path | str) -> dict[str, str]:
    root = Path(path).resolve(strict=True)
    for name, expected in MODEL_HASHES.items():
        if sha256_file(root / name) != expected:
            raise ValueError(f"Pinned Qwen4 asset differs: {name}")
    revision_file = root / ".cache/huggingface/download/config.json.metadata"
    with revision_file.open() as stream:
        if stream.readline().strip() != HF_REVISION:
            raise ValueError("Unexpected Qwen4 snapshot revision")
    return dict(MODEL_HASHES)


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


def compare_export(original: Path, exported: Path, *, buffer_size: int = 8 * 1024**2) -> dict:
    """Verify an HF roundtrip by streaming the original and exported bytes per key."""
    if buffer_size < 1:
        raise ValueError("buffer_size must be positive")
    source = inspect_weights(original)
    result = inspect_weights(exported)
    skipped = sorted(name for name in source if name.startswith("mtp."))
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
