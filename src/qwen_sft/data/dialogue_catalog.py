"""Read immutable ActionTrace and Reasoning VQA Parquet releases by global row."""

from bisect import bisect_right
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import threading

from qwen_sft.assets import sha256_file


COLUMNS = ("id", "type", "dataset", "data", "provenance")
RELEASE_TEMPLATE = "reference/all-turns.jinja"


def read_pinned_json(path: Path, expected: str | None = None):
    data = path.read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    if expected is not None and digest != expected:
        raise ValueError(f"Unexpected manifest SHA-256: {path.name}")
    return json.loads(data), digest


def _shard_path(root: Path, relative: str) -> Path:
    path = Path(relative)
    if path.is_absolute() or ".." in path.parts or path.suffix != ".parquet":
        raise ValueError("Invalid dialogue shard path")
    candidate = root / path
    if not candidate.resolve().is_relative_to(root):
        raise ValueError("Dialogue shard is outside its release root")
    return candidate


def _open_parquet(path):
    import pyarrow as pa
    import pyarrow.parquet as pq

    parquet = pq.ParquetFile(path)
    schema = parquet.schema_arrow
    if set(schema.names) != set(COLUMNS) or any(
        not (pa.types.is_string(field.type) or pa.types.is_large_string(field.type)) for field in schema
    ):
        parquet.close()
        raise ValueError("Expected the five string columns of the published dialogue protocol")
    return parquet


@dataclass(frozen=True)
class Shard:
    path: str
    size: int
    sha256: str
    rows: int


class DialogueCatalog:
    """Locate rows with the release's lexicographic shard order and bounded row-group cache."""

    def __init__(self, root: Path, shards: list[Shard], digest: str):
        self.root = root.resolve(strict=True)
        self.digest = digest
        names = [shard.path for shard in shards]
        if not names or names != sorted(set(names)):
            raise ValueError("Dialogue shards must be unique and in canonical path order")
        self.shards = tuple(shards)
        ends = []
        total = 0
        for shard in self.shards:
            if (type(shard.rows) is not int or shard.rows < 1
                    or type(shard.size) is not int or shard.size < 1
                    or not isinstance(shard.sha256, str) or len(shard.sha256) != 64
                    or any(c not in "0123456789abcdef" for c in shard.sha256)):
                raise ValueError("Invalid dialogue shard metadata")
            path = Path(shard.path)
            if path.is_absolute() or ".." in path.parts or path.suffix != ".parquet":
                raise ValueError("Invalid dialogue shard path")
            total += shard.rows
            ends.append(total)
        self._ends = tuple(ends)
        self._verified = {}
        self._worker = threading.local()
        self._lock = threading.Lock()

    @classmethod
    def action(cls, root: Path, sha256: str):
        root = root.resolve(strict=True)
        success, _ = read_pinned_json(root / "_SUCCESS.json")
        manifest, digest = read_pinned_json(root / "manifest.json", sha256)
        files = manifest["files"]
        if (success["sha256"]["manifest.json"] != digest or success["files"] != len(files)
                or success["release"] != manifest["name"] or manifest["format"] != "dialogue-r5"
                or any(meta.get("packed") is not False or meta.get("includes_vqa") is not False
                       or meta.get("epochs") != 1 for meta in (success, manifest))):
            raise ValueError("Expected a completed un-packed dialogue-r5 Action-only release")
        shards = [Shard(row["file"], row["bytes"], row["sha256"], row["stats"]["windows"]) for row in files]
        if any(not shard.path.startswith("robot/") for shard in shards):
            raise ValueError("Expected Action release shards below robot/")
        catalog = cls(root, shards, digest)
        if len(catalog) != success["unique_ids"]:
            raise ValueError("Action release shard counts differ from _SUCCESS.json")
        template = root / RELEASE_TEMPLATE
        if not template.resolve(strict=True).is_relative_to(root):
            raise ValueError("Action template is outside its release root")
        template_sha = sha256_file(template)
        if template_sha != success["sha256"][RELEASE_TEMPLATE]:
            raise ValueError("Action release chat template checksum differs")
        return catalog, template, template_sha

    @classmethod
    def vqa(cls, root: Path, manifest: Path, sha256: str):
        data, digest = read_pinned_json(manifest, sha256)
        if data["schema"] != "qwen-sft-reasoning-vqa-parquet-v1":
            raise ValueError("Unsupported Reasoning VQA catalog")
        return cls(root, [Shard(**item) for item in data["files"]], digest)

    def __len__(self):
        return self._ends[-1]

    def _verify(self, index, path, shard):
        def version():
            st = path.stat()
            if st.st_size != shard.size:
                raise ValueError("Dialogue shard size differs from its manifest")
            return st.st_dev, st.st_ino, st.st_mtime_ns, st.st_ctime_ns

        observed = version()
        with self._lock:
            previous = self._verified.get(index)
        if previous == observed:
            return observed
        if previous is not None or sha256_file(path) != shard.sha256 or version() != observed:
            raise ValueError("Dialogue shard was replaced or differs from its manifest")
        with self._lock:
            confirmed = self._verified.setdefault(index, observed)
        if confirmed != observed:
            raise ValueError("Dialogue shard changed during verification")
        return observed

    def __getitem__(self, row: int):
        if type(row) is not int or not 0 <= row < len(self):
            raise IndexError("Dialogue row outside release")
        index = bisect_right(self._ends, row)
        offset = row - (self._ends[index - 1] if index else 0)
        shard = self.shards[index]
        path = _shard_path(self.root, shard.path)
        version = self._verify(index, path, shard)
        cache = getattr(self._worker, "cache", None)
        if cache is not None and cache[0] == (index, version) and cache[1] <= offset < cache[1] + len(cache[2]):
            return cache[2].slice(offset - cache[1], 1).to_pylist()[0]
        parquet = _open_parquet(path)
        try:
            if parquet.metadata.num_rows != shard.rows:
                raise ValueError("Dialogue shard row count differs from its manifest")
            start = 0
            for group in range(parquet.num_row_groups):
                count = parquet.metadata.row_group(group).num_rows
                if offset < start + count:
                    table = parquet.read_row_group(group, columns=list(COLUMNS), use_threads=False)
                    self._worker.cache = ((index, version), start, table)
                    return table.slice(offset - start, 1).to_pylist()[0]
                start += count
        finally:
            parquet.close()
        raise ValueError("Parquet row groups do not cover the declared row count")


def build_vqa_manifest(root: Path) -> dict:
    """Fingerprint the provided VQA shards once, outside the training job."""
    root = root.resolve(strict=True)
    files = []
    for path in sorted(root.rglob("*.parquet")):
        relative = str(path.relative_to(root))
        _shard_path(root, relative)
        before = path.stat()
        parquet = _open_parquet(path)
        try:
            rows = parquet.metadata.num_rows
        finally:
            parquet.close()
        digest = sha256_file(path)
        after = path.stat()
        if (before.st_ino, before.st_size, before.st_mtime_ns, before.st_ctime_ns) != (
            after.st_ino, after.st_size, after.st_mtime_ns, after.st_ctime_ns
        ):
            raise ValueError("VQA Parquet changed while building the catalog")
        if rows < 1:
            raise ValueError("VQA Parquet shard is empty")
        files.append(dict(path=relative, size=after.st_size, sha256=digest, rows=rows))
    if not files:
        raise ValueError("No Reasoning VQA Parquet shards")
    return dict(schema="qwen-sft-reasoning-vqa-parquet-v1", files=files)
