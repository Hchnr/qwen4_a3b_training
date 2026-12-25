"""Count the dominant useful operations of the pinned Qwen4 VL recipe."""

import json
import math
from collections import Counter
from pathlib import Path

from qwen_sft.assets import MEGATRON_REVISION, QWEN4_HF_REVISION, inspect_weights, verify_model_assets


def _coefficients(model, weights, last_block):
    text, vision = model["transformer"], model["vision_config"]
    if (model["vocab_size"] != 248_320 or text["num_layers"] != 40
            or text["num_moe_experts"] != 256 or text["moe_router_topk"] != 8
            or text["qsa_force_sparse"] or text["moe_expert_capacity_factor"] is not None
            or text["mtp_num_layers"] not in (0, None) or vision["deepstack_visual_indexes"]):
        raise ValueError("Qwen4 MFU requires the pinned dense-segment QSA geometry, no expert dropping and MTP off")

    def elements(prefix, *names):
        return sum(math.prod(weights[prefix + name]) for name in names)

    def mixer(prefix):
        return elements(prefix, "input_mix_weight_down.weight", "input_mix_weight_up.weight")

    dim = text["hidden_size"]
    key_dim = text["linear_key_head_dim"]
    value_dim = text["linear_value_head_dim"] * text["linear_num_value_heads"]
    conv_dim = (2 * key_dim * text["linear_num_key_heads"] + value_dim) * text["linear_conv_kernel_dim"]
    recurrent_macs = 4 * key_dim * value_dim  # Pinned Megatron GDN recurrence proxy.
    qsa_width = text["num_attention_heads"] * text["kv_channels"]
    coefficients = Counter()
    layers = Counter()
    for layer in range(text["num_layers"]):
        prefix = f"model.language_model.layers.{layer}."
        factor = 6 if not last_block or layer == 39 else 2
        gdn = prefix + "linear_attn."
        if gdn + "conv1d.weight" in weights:
            layers["gdn"] += 1
            if elements(gdn, "conv1d.weight") != conv_dim:
                raise ValueError("Unexpected Qwen4 GDN depthwise-convolution geometry")
            coefficients["gdn"] += factor * (
                elements(gdn, "in_proj_qkv.weight", "in_proj_z.weight", "in_proj_a.weight", "in_proj_b.weight",
                         "out_proj.weight") + conv_dim + recurrent_macs
            )
        else:
            layers["qsa"] += 1
            coefficients["qsa_linear"] += factor * elements(
                prefix + "self_attn.", "q_proj.weight", "k_proj.weight", "v_proj.weight", "o_proj.weight"
            )
            coefficients["qsa_core"] += factor * 2 * qsa_width
        moe = prefix + "mlp."
        experts = moe + "experts."
        for name in ("gate_up_proj", "down_proj"):
            shape = weights[experts + name]
            if shape[0] != text["num_moe_experts"]:
                raise ValueError("Unexpected Qwen4 routed-expert geometry")
            coefficients["moe_routed"] += factor * text["moe_router_topk"] * math.prod(shape[1:])
        coefficients["moe_shared"] += factor * elements(
            moe + "shared_expert.", "down_proj.weight", "gate_proj.weight", "up_proj.weight"
        )
        coefficients["moe_router_and_gate"] += factor * elements(moe, "gate.weight", "shared_expert_gate.weight")
        for part in ("attn", "mlp"):
            hp = prefix + f"{part}_hyper_connection."
            coefficients["residual_mixers"] += factor * (mixer(hp) + elements(hp, "block_inject_weight.weight"))
        ple = prefix + "ple."
        if ple + "key_proj.weight" in weights:
            layers["ple"] += 1
            coefficients["ple"] += factor * (
                elements(ple, "key_proj.weight", "value_proj.weight", "conv1d.weight")
                + text["mhc_num_residual_streams"] * dim
            )
    if layers != {"gdn": 30, "qsa": 10, "ple": 1}:
        raise ValueError("Unexpected Qwen4 GDN, QSA or PLE layer count")

    coefficients["residual_mixers"] += 6 * mixer("model.language_model.hyper_connection_mixer.")
    coefficients["lm_head"] = (4 if last_block else 6) * elements("", "lm_head.weight")
    vision_factor = 2 if last_block else 6
    # Patch input needs no gradient. The stem uses forward and a weight gradient.
    coefficients["vision_patch_linears"] = (2 if last_block else 4) * elements(
        "model.visual.patch_embed.", "proj.weight"
    )
    for layer in range(vision["depth"]):
        coefficients["vision_patch_linears"] += vision_factor * elements(
            f"model.visual.blocks.{layer}.", "attn.qkv.weight", "attn.proj.weight",
            "mlp.linear_fc1.weight", "mlp.linear_fc2.weight"
        )
    coefficients["vision_core"] = vision_factor * 2 * vision["hidden_size"] * vision["depth"]
    coefficients["vision_merger"] = vision_factor * elements(
        "model.visual.merger.", "linear_fc1.weight", "linear_fc2.weight"
    )
    return coefficients


_COMPONENT_GEOMETRY = {
    "qsa_core": "language_causal_pairs",
    "vision_patch_linears": "vision_raw_patches",
    "vision_core": "vision_noncausal_pairs",
    "vision_merger": "vision_merged_tokens",
}


def _step_geometry(rows, dense_limit, merge_unit, *, supervised_output=False):
    steps = {}
    for row in rows:
        geometry = steps.setdefault(row["iteration"], Counter())
        if supervised_output:
            count = row["supervised_tokens"]
            if not 0 < count <= row["sequence_length"]:
                raise ValueError("Invalid supervised LM head row count")
            geometry["projected_positions"] += count
        samples = row.get("samples", [row])
        for sample in samples:
            length = sample["sequence_length"]
            if not 0 < length <= dense_limit:
                raise ValueError("Sparse QSA documents are outside this MFU estimate")
            geometry["language_positions"] += length
            geometry["language_causal_pairs"] += length * (length + 1) // 2
            merged = 0
            for t, h, w in sample["grid"]:
                frame = h * w
                if min(t, h, w) <= 0 or frame % merge_unit:
                    raise ValueError("Invalid Qwen4 vision grid")
                geometry["vision_raw_patches"] += t * frame
                geometry["vision_noncausal_pairs"] += t * frame**2
                merged += t * frame // merge_unit
            if merged != sample["vision_tokens"]:
                raise ValueError("Qwen4 vision grid does not match the recorded merged-token count")
            geometry["vision_merged_tokens"] += merged
        lengths = row.get("segment_lengths") or [row.get("physical_sequence_length", row["sequence_length"])]
        if max(lengths) > dense_limit:
            raise ValueError("Sparse QSA padding segments are outside this MFU estimate")
    return steps


def _component_flops(coefficients, geometry):
    result = {name: count * geometry[_COMPONENT_GEOMETRY.get(name, "language_positions")]
              for name, count in coefficients.items()}
    if "projected_positions" in geometry:
        result["lm_head"] = coefficients["lm_head"] * geometry["projected_positions"]
    return result


def qwen4_mfu(report, snapshot, rows, peak_bf16_tflops):
    """Weight real token and vision geometry by the observed step durations."""
    settings = snapshot["settings"]["model"]
    if (settings["hf_revision"] != QWEN4_HF_REVISION or settings["trainable"] not in ("all", "last_block")
            or settings["mtp"] or snapshot["megatron_revision"] != MEGATRON_REVISION):
        raise ValueError("Qwen4 MFU requires the pinned Qwen4 model and Megatron revision")
    hf_path = Path(settings["hf_path"])
    verify_model_assets(hf_path, QWEN4_HF_REVISION)
    model = json.loads((Path(report["run"]) / "native_config.json").read_text(encoding="utf-8"))["model"]
    weights = {name: record.shape for name, record in inspect_weights(hf_path).items()}
    coefficients = _coefficients(model, weights, settings["trainable"] == "last_block")
    text = model["transformer"]
    ratio = text["qsa_indexer_compress_ratio"]
    dense_limit = text["qsa_indexer_budget"] // ratio * ratio + ratio - 1
    merge_unit = model["vision_config"]["spatial_merge_size"] ** 2
    warmup = report["warmup_steps"]
    supervised_output = snapshot["settings"]["train"].get("supervised_output", False)
    geometry = _step_geometry(
        (row for row in rows.values() if row["iteration"] > warmup), dense_limit, merge_unit,
        supervised_output=supervised_output,
    )
    peak_flops = peak_bf16_tflops * 1e12 * report["world_size"]
    step_results = {}
    totals = Counter()
    elapsed = []
    for step, batch in sorted(geometry.items()):
        seconds = report["step_seconds"][step]
        useful = _component_flops(coefficients, batch)
        total = sum(useful.values())
        elapsed.append(seconds)
        totals.update(useful)
        step_results[step] = {
            "seconds": seconds, "geometry": dict(batch), "useful_tflop": total / 1e12,
            "useful_tflop_by_component": {name: count / 1e12 for name, count in useful.items()},
            "useful_mfu_percent": 100 * total / (peak_flops * seconds),
        }
    total = sum(totals.values())
    seconds = math.fsum(elapsed)
    return {
        "useful_mfu_percent": 100 * total / (peak_flops * seconds),
        "lm_head_rows": "supervised" if supervised_output else "nonpadding",
        "full_head_equivalent_mfu_percent": 100 * (total + coefficients["lm_head"] * sum(
            batch["language_positions"] - batch.get("projected_positions", batch["language_positions"])
            for batch in geometry.values()
        )) / (peak_flops * seconds),
        "useful_tflop_sum": total / 1e12,
        "peak_bf16_tflops_per_gpu": peak_bf16_tflops,
        "timed_seconds_sum": seconds,
        "useful_flops_share_percent": {name: 100 * count / total for name, count in totals.items()},
        "useful_tflop_by_component_sum": {name: count / 1e12 for name, count in totals.items()},
        "step_results": step_results,
        "method": "Dominant forward/backward math from pinned weight shapes, routed top-k and real sequence/vision grids. "
                  "GDN recurrence uses the pinned Megatron operation estimate. "
                  "Excludes padding, activation replay, QSA indexer, lookup/scatter and pointwise operations.",
    }
