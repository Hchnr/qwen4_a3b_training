"""Read the ordered 58-source data recipe and publisher-owned contracts."""

from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import tomllib

from ._cosmos.contracts import _require_published_action128_contract, build_action128_spec, stable_hash
from ._cosmos.jpeg_tar import image_storage_fingerprint
from ._cosmos.pretrain_state import load_state_transforms
from .errors import CatalogSchemaError

EXPECTED_TOML_SHA256 = "68c7c039e26e0a7f5e2a4a439d2b95d34bf41932b19c0695d6584677688a8440"
EXPECTED_MANIFEST_SHA256 = "5f1c2e97378ada897857c29f632bb1f866f1814472e36c95fba223750a73690b"
ALIAS_ROOT = Path("/share/mixed")
CANONICAL_ROOT = Path("/share-mixed")
POLICIES = {
    "domain-slot-q01-q99-v1": "A",
    "domain-slot-shared-state-action-q01-q99-v1": "A",
    "domain-slot-separate-state-action-q01-q99-v1": "C",
    "eef-local-delta-state-action-separate-q01-q99-20261029-v1": "B",
    "robot-limit-affine-no-clip-v1": "D",
}


def _alias(path: Path) -> Path:
    if path.is_relative_to(ALIAS_ROOT) and not ALIAS_ROOT.exists():
        return CANONICAL_ROOT / path.relative_to(ALIAS_ROOT)
    return path


def resolve_path(root: Path, reference: str | Path) -> Path:
    """Resolve local references, including absolute symlink targets using the older mount."""
    if "://" in str(reference):
        raise CatalogSchemaError("dataset references must be local paths")
    logical = root / reference
    mapped = _alias(logical)
    if mapped.exists():
        return mapped
    pending = list(mapped.parts[1:])
    current = Path(mapped.anchor)
    symlinks = 0
    while pending:
        component = pending.pop(0)
        if component == "..":
            current = current.parent
            continue
        candidate = current / component
        if candidate.is_symlink():
            symlinks += 1
            if symlinks > 40:
                raise CatalogSchemaError(f"symlink loop: {logical}")
            target = _alias(current / os.readlink(candidate))
            current = Path(target.anchor)
            pending[:0] = target.parts[1:]
        else:
            current = candidate
    return current


@dataclass(frozen=True)
class SourceSpec:
    position: int
    dataset: str
    catalog_path: str
    ratio: int
    published_root: Path
    root: Path
    source_schema_version: str
    original_use_state: bool
    manifest_digest: str
    catalog_sha256: str
    max_row_group_bytes: int
    decode_timeout_seconds: float
    video_decode_threads: int
    reuse_seek_groups: bool
    seed: int

    @property
    def identity(self) -> str:
        return f"{self.dataset}:{self.position}"


def load_manifest(
    path: str | Path,
    *,
    expected_count: int | None = 58,
    expected_ratio_sum: int | None = 100_000,
    expected_toml_sha256: str | None = EXPECTED_TOML_SHA256,
    expected_manifest_sha256: str | None = EXPECTED_MANIFEST_SHA256,
) -> list[SourceSpec]:
    import pyarrow.parquet as pq

    path = Path(path).resolve()
    contents = path.read_bytes()
    if expected_toml_sha256 and hashlib.sha256(contents).hexdigest() != expected_toml_sha256:
        raise CatalogSchemaError("unexpected data TOML SHA-256")
    data = tomllib.loads(contents.decode())["dataloader_train"]
    entries = data["datasets"]
    pairs = [[entry["path"], entry["ratio"]] for entry in entries]
    digest = hashlib.sha256(json.dumps(pairs, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()
    if expected_manifest_sha256 and digest != expected_manifest_sha256:
        raise CatalogSchemaError("unexpected ordered data catalog/ratio SHA-256")
    if expected_count is not None and len(pairs) != expected_count:
        raise CatalogSchemaError(f"expected {expected_count} source entries")
    if not pairs or any(type(ratio) is not int or ratio <= 0 for _, ratio in pairs):
        raise CatalogSchemaError("source ratios must be positive integers")
    if len({p for p, _ in pairs}) != len(pairs):
        raise CatalogSchemaError("duplicate catalog path")
    if expected_ratio_sum is not None and sum(ratio for _, ratio in pairs) != expected_ratio_sum:
        raise CatalogSchemaError(f"expected total source ratio {expected_ratio_sum}")
    if data.get("action_use_state") is not True:
        raise CatalogSchemaError("Action128 manifest must enable the global state override")
    seed = data["seed"]
    if type(seed) is not int or data.get("logical_workers") != [0] * len(entries):
        raise CatalogSchemaError("expected a seed and one logical worker per source")
    media = data.get("media") or {}
    sources = []
    for position, (catalog, ratio) in enumerate(pairs):
        catalog_file = resolve_path(path.parent, catalog)
        with pq.ParquetFile(catalog_file) as reader:
            if reader.metadata.num_rows != 1:
                raise CatalogSchemaError(f"source {position}: expected a one-row catalog")
            row = reader.read(columns=["type", "dataset", "data"]).to_pylist()[0]
        publication = json.loads(row["data"])
        schema = publication["source_schema_version"]
        if (
            row["type"] != "action"
            or publication["adapter"] != "unified_action128"
            or schema not in {"unified-lerobot-action128-v1", "unified-lerobot-action128-v2"}
            or publication["episode_filter"] != {"data_role": "training", "training_eligible": True}
            or publication["window_duration_seconds"] != 2
            or publication["window_stride_seconds"] != 2
            or publication["tail_policy"] != "pad_mask"
            or type(publication["use_state"]) is not bool
        ):
            raise CatalogSchemaError(f"source {position}: unsupported catalog data contract ({schema})")
        raw_root = Path(publication["root"])
        root = resolve_path(catalog_file.parent, raw_root)
        sources.append(SourceSpec(
            position=position,
            dataset=row["dataset"],
            catalog_path=catalog,
            ratio=ratio,
            published_root=raw_root,
            root=root,
            source_schema_version=schema,
            original_use_state=publication["use_state"],
            manifest_digest=digest,
            catalog_sha256=hashlib.sha256(catalog_file.read_bytes()).hexdigest(),
            max_row_group_bytes=media.get("action_max_row_group_bytes", 256 * 1024**2),
            decode_timeout_seconds=media.get("decode_timeout_sec", 300),
            video_decode_threads=media.get("video_decode_threads", 1),
            reuse_seek_groups=media.get("reuse_seek_groups", False),
            seed=seed,
        ))
    return sources


@dataclass(frozen=True)
class Domain:
    index: int
    name: str
    embodiment: str
    action_space: str
    action: dict
    state: dict
    action_projection_id: int
    state_projection_id: int


@dataclass(frozen=True)
class Registry:
    domains: dict[str, Domain]
    policies: dict[int, tuple[str, str]]
    spec_hash: str
    source_specs: dict[int, dict]


def build_registry(sources: list[SourceSpec]) -> Registry:
    """Validate every source before any debugging subset is materialized."""
    action_spec = build_action128_spec([str(source.root) for source in sources])
    raw = action_spec["registry"]
    state_transforms = {}
    spaces = {}
    policies = {}
    source_specs = {}
    for source in sources:
        action_doc, gate = _require_published_action128_contract(source.root)
        state_doc = load_state_transforms(source.root)
        if set(action_doc["domains"]) != set(state_doc["domains"]):
            raise CatalogSchemaError(f"source {source.identity}: Action128/State128 domains differ")
        policies[source.position] = action_doc["policy_version"], state_doc["policy_version"]
        source_specs[source.position] = {
            "catalog_sha256": source.catalog_sha256,
            "root": str(source.root),
            "action": stable_hash(action_doc),
            "state": stable_hash(state_doc),
            "structural_gate": stable_hash(gate),
        }
        image_storage = image_storage_fingerprint(source.root)
        if image_storage is not None:
            source_specs[source.position]["image_storage"] = image_storage
        for name, record in state_doc["domains"].items():
            transform = record["transform"]
            space = action_doc["domains"][name]["action_space"]
            if name in state_transforms and (state_transforms[name] != transform or spaces[name] != space):
                raise CatalogSchemaError(f"conflicting State128 transform or action semantics for {name}")
            state_transforms[name] = transform
            spaces[name] = space
    domains = {
        name: Domain(
            index=i,
            name=name,
            embodiment=raw["embodiments"][raw["domain_embodiments"][i]],
            action_space=spaces[name],
            action=action_spec["transforms"][i],
            state=state_transforms[name],
            action_projection_id=raw["domain_projection_ids"][i],
            state_projection_id=raw["domain_state_projection_ids"][i],
        )
        for i, name in enumerate(raw["domains"])
    }
    fingerprint = stable_hash({
        "action": action_spec,
        "state": state_transforms,
        "source_specs": source_specs,
    })
    return Registry(domains=domains, policies=policies, spec_hash=fingerprint, source_specs=source_specs)
