# Adapted from cosmos-framework-pwm at e41e0ad0218b0ca80d8dbaf2213d02853e08da01.
# License and source paths: third_party/cosmos_data/.
"""Action128 publication validation and stable registry from Cosmos."""

import hashlib
import json
from pathlib import Path

import numpy as np

from ..errors import CatalogSchemaError
from .projection_routing import (
    EEF_ABSOLUTE_STATE_HEAD_ID,
    NUM_PROJECTION_SLOTS,
    PROJECTION_HEAD_IDS,
    PROJECTION_ROUTING_VERSION,
    PUBLISHED_PROJECTION_FAMILY_IDS,
    projection_family_id,
    projection_head_id,
)


def stable_hash(value) -> str:
    return hashlib.blake2b(json.dumps(value, sort_keys=True).encode(), digest_size=16).hexdigest()


_NORMALIZATION_REFERENCE = {
    "path": "meta/action_normalization.json",
    "schema_version": "action-normalization-v1",
    "policy_version": "domain-slot-q01-q99-v1",
    "storage": "raw_action_plus_dataloader_transform",
    "authoritative_key": "action_domain",
}
_A1_REFERENCE = {"path": "meta/a1_structural_gate.json", "status": "passed"}


def _require_published_action128_contract(root_path: Path) -> tuple[dict, dict]:
    """Load the mandatory publisher-owned transform and structural gate."""
    root = str(root_path)
    try:
        info = json.loads((root_path / "meta/info.json").read_text())
        manifest = json.loads((root_path / "manifest.json").read_text())
    except (FileNotFoundError, json.JSONDecodeError) as error:
        raise CatalogSchemaError(f"missing or invalid Action128 publication metadata: {root}") from error
    reference = info.get("action_normalization")
    compact = info.get("schema_version") == "action-state-r2-parquet-delivery-20261028-v1"
    if not isinstance(reference, (dict, str)):
        raise CatalogSchemaError(f"invalid or missing Action128 normalization reference in meta/info.json: {root}")
    if isinstance(reference, str):
        reference = {"path": reference}
    if reference.get("path") != _NORMALIZATION_REFERENCE["path"]:
        raise CatalogSchemaError(f"invalid Action128 normalization path: {root}")
    manifest_reference = manifest.get("action_normalization")
    if isinstance(manifest_reference, str):
        manifest_reference = {"path": manifest_reference}
    if isinstance(manifest_reference, dict) and manifest_reference.get("path") != reference["path"]:
        raise CatalogSchemaError(f"invalid or missing Action128 normalization reference in manifest.json: {root}")
    if not compact and (
        info.get("a1_structural_gate") != _A1_REFERENCE or manifest.get("a1_structural_gate") != _A1_REFERENCE
    ):
        raise CatalogSchemaError(f"invalid or missing Action128 A1 reference: {root}")
    try:
        document = json.loads((root_path / _NORMALIZATION_REFERENCE["path"]).read_text())
        gate = json.loads((root_path / _A1_REFERENCE["path"]).read_text()) if not compact else {}
    except (FileNotFoundError, json.JSONDecodeError) as error:
        raise CatalogSchemaError(f"missing or invalid mandatory Action128 sidecar: {root}") from error
    required_document = {
        "schema_version": "action-normalization-v1",
        "action_storage": "raw_physical_or_source_units",
    }
    if any(document.get(key) != value for key, value in required_document.items()):
        raise CatalogSchemaError(f"unsupported Action128 normalization contract: {root}")
    if document.get("policy_version") not in {
        "domain-slot-q01-q99-v1",
        "domain-slot-shared-state-action-q01-q99-v1",
        "domain-slot-separate-state-action-q01-q99-v1",
        "eef-local-delta-state-action-separate-q01-q99-20261029-v1",
        "robot-limit-affine-no-clip-v1",
    }:
        raise CatalogSchemaError(f"unsupported Action128 normalization policy: {root}")
    required_fit_scope = {
        "data_role": "training",
        "training_eligible": True,
        "row_mask": "action_valid",
        "slot_mask": "action_dim_mask",
        "control_mask_used_for_fit": False,
    }
    required_application = {
        "performed_by": "training dataloader",
        "parquet_values_pre_scaled": False,
        "do_not_apply_additional_mean_std": True,
        "authoritative_key": "action_domain",
    }
    # The parallel publisher omits the redundant control-mask flag when fitting
    # with action_valid/action_dim_mask, and identifies the normalized field.
    # Accept that representation alongside the original publication format.
    fit_scope = dict(document.get("fit_scope") or {})
    fit_scope.setdefault("control_mask_used_for_fit", False)
    application = dict(document.get("application") or {})
    field = application.pop("field", "action")
    if compact:
        fit_scope = required_fit_scope
        application = required_application
        field = "action"
    revised_eef = document.get("eef_state_action_statistics_fitted_separately") is True
    if revised_eef and document.get("normalization_target") == "action":
        fit_scope = required_fit_scope
    if document.get("policy_version") == "robot-limit-affine-no-clip-v1":
        from .physical_normalization import validate_physical_document

        validate_physical_document(document, field="action")
        fit_scope = required_fit_scope
    if fit_scope != required_fit_scope or application != required_application or field != "action":
        raise CatalogSchemaError(f"unsupported Action128 fit/application contract: {root}")
    if not compact and (
        gate.get("schema_version") != "a1-structural-action128-v1"
        or gate.get("status") != "passed"
        or gate.get("dataset_name") != document.get("dataset_name")
        or gate.get("failures")
    ):
        raise CatalogSchemaError(f"Action128 A1 structural gate has not passed: {root}")
    return document, gate


def build_action128_spec(roots: list[str]) -> dict:
    domains = {}
    heads = {}
    transforms = {}
    sources = {}
    for root in roots:
        root_path = Path(root)
        document, _ = _require_published_action128_contract(root_path)
        physical = document.get("policy_version") == "robot-limit-affine-no-clip-v1"
        compact = (
            json.loads((root_path / "meta/info.json").read_text()).get("schema_version")
            == "action-state-r2-parquet-delivery-20261028-v1"
        )
        domain_path = root_path / "meta/domains.json"
        local_domains = (
            json.loads(domain_path.read_text())["domains"] if domain_path.exists() else document.get("domains", {})
        )
        if set(local_domains) != set(document.get("domains", {})):
            raise CatalogSchemaError(f"Action128 normalization/domain registry mismatch: {root}")
        routing_path = root_path / "meta/state_action_projection_routing.json"
        published_routing = json.loads(routing_path.read_text()).get("domains", {}) if routing_path.exists() else {}
        for domain, record in document["domains"].items():
            transform = record["transform"]
            statistics = record.get("statistics", {})
            kinds = transform.get("kind")
            if compact and kinds == "domain_slot_affine_q01_q99_to_minus1_plus1":
                kinds = ["robust_quantile" if m else "identity" for m in transform["normalization_mask"]]
            required_statistics = (
                ("lower_bound", "upper_bound")
                if physical
                else (
                    ("count", "q01", "q99")
                    if compact
                    else ("count", "min", "max", "mean", "std", "q01", "q99", "sampled")
                )
            )
            if (
                record.get("slot_count") != 128
                or not isinstance(kinds, list)
                or len(kinds) != 128
                or any(
                    kind not in {"inactive", "identity", "robot_limit_affine" if physical else "robust_quantile"}
                    for kind in kinds
                )
                or any(
                    not isinstance(statistics.get(key), list) or len(statistics[key]) != 128
                    for key in required_statistics
                )
            ):
                raise CatalogSchemaError(f"incomplete Action128 per-slot contract: {domain}")
            normalized = {
                "normalization_mask": transform["normalization_mask"],
                "scale": transform["scale"],
                "bias": transform["bias"],
                "clip_min": transform.get("clip_min"),
                "clip_max": transform.get("clip_max"),
            }
            if physical:
                normalized["clip_policy"] = "none"
            if any(len(normalized[key]) != 128 for key in ("normalization_mask", "scale", "bias")):
                raise CatalogSchemaError(f"Action128 normalization arrays must have length 128: {domain}")
            mask = np.asarray(normalized["normalization_mask"], dtype=np.bool_)
            expected_mask = np.asarray(
                [kind == ("robot_limit_affine" if physical else "robust_quantile") for kind in kinds], dtype=np.bool_
            )
            scale = np.asarray(normalized["scale"], dtype=np.float64)
            bias = np.asarray(normalized["bias"], dtype=np.float64)
            if (
                not np.array_equal(mask, expected_mask)
                or not np.isfinite(scale).all()
                or not np.isfinite(bias).all()
                or (scale[mask] <= 0).any()
            ):
                raise CatalogSchemaError(f"invalid Action128 affine transform: {domain}")
            if not physical and (normalized["clip_min"] != -1.0 or normalized["clip_max"] != 1.0):
                raise CatalogSchemaError(f"unsupported Action128 clipping range: {domain}")
            if domain in transforms and transforms[domain] != normalized:
                raise CatalogSchemaError(f"conflicting Action128 normalization for shared domain: {domain}")
            previous_route = (heads[domain], sources[domain]["state_projection_id"]) if domain in heads else None
            domains[domain] = domain.split("/", 1)[0]
            route = published_routing.get(domain)
            heads[domain] = (
                projection_family_id(route["action_projection_key"])
                if route
                else projection_head_id(record["action_space"], domains[domain])
            )
            if route:
                sources[domain] = {
                    "normalization": stable_hash(record),
                    "state_projection_id": projection_family_id(route["state_projection_key"]),
                }
            transforms[domain] = normalized
            if not route:
                sources[domain] = {
                    "normalization": stable_hash(record),
                    "state_projection_id": EEF_ABSOLUTE_STATE_HEAD_ID
                    if record["action_space"] == "eef20"
                    else heads[domain],
                }
            if previous_route is not None and previous_route != (heads[domain], sources[domain]["state_projection_id"]):
                raise CatalogSchemaError(f"conflicting Action128 projection routing for shared domain: {domain}")
    names = sorted(set(domains.values()))
    ordered = sorted(domains)
    registry = {
        "version": "action128-v3",
        "domains": ordered,
        "embodiments": names,
        "domain_embodiments": [names.index(domains[d]) for d in ordered],
        "domain_projection_ids": [heads[d] for d in ordered],
        "domain_state_projection_ids": [sources[d]["state_projection_id"] for d in ordered],
    }
    return {
        "registry": registry,
        "projection_routing": {
            "version": PROJECTION_ROUTING_VERSION,
            "num_slots": NUM_PROJECTION_SLOTS,
            "keys": {**PROJECTION_HEAD_IDS, **PUBLISHED_PROJECTION_FAMILY_IDS},
        },
        "transforms": [transforms[d] for d in ordered],
        "source_digests": [sources[d] for d in ordered],
    }
