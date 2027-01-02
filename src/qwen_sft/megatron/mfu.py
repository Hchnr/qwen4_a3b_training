"""Count useful model operations for the pinned BF16 Qwen4 VL recipe.

For a BFD run, replay the committed trace with the measured per-step timer:
    python -m qwen_sft.megatron.mfu RUN/training --warmup-steps 1
"""

import json
import math
from collections import Counter
from pathlib import Path

from qwen_sft.assets import MEGATRON_REVISION, QWEN4_HF_REVISION, inspect_weights, verify_model_assets
from qwen_sft.sft.pack_geometry import validate_packed_segments


# The nonzero ranks need the same geometry before their first collective. Only
# rank zero reads the model headers and checks these constants against the run.
_QSA_RATIO = 4
_QSA_BUDGET = 2048
_MERGE_UNIT = 4
_METHOD = (
    "Useful model FLOPs from pinned weight shapes, routed top-k and committed nonpadding sample/frame sizes "
    "divided by measured update seconds and aggregate BF16 peak. For 1-based query j within each dialogue, "
    "QSA counts min((j // r) * r, budget) + j % r keys, assuming finite eligible scores. "
    "Vision counts t * (h*w)^2 attention pairs per grid. GDN uses the pinned Megatron recurrence proxy. "
    "Excludes padding, activation replay, QSA indexer, lookup/scatter and pointwise operations. "
    "The numerator follows the model FLOP convention."
)


def _coefficients(model, weights, last_block):
    text, vision = model["transformer"], model["vision_config"]
    if (model["vocab_size"] != 248_320 or text["num_layers"] != 40
            or text["num_moe_experts"] != 256 or text["moe_router_topk"] != 8
            or text["qsa_force_sparse"] or text["moe_expert_capacity_factor"] is not None
            or text["mtp_num_layers"] not in (0, None) or vision["deepstack_visual_indexes"]):
        raise ValueError("Qwen4 MFU requires the pinned QSA geometry, no expert dropping and MTP off")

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


def _qsa_pairs(length, ratio, budget):
    """Sum visible top-k keys plus the still incomplete block in O(1) per real sample."""
    if (type(length) is not int or length < 1 or type(ratio) is not int or ratio < 1
            or type(budget) is not int or budget < ratio or budget % ratio):
        raise ValueError("Invalid Qwen4 QSA length, compression ratio or block budget")
    dense = min(length, budget)
    tail = length - dense
    blocks, remainder = divmod(tail, ratio)
    return (dense * (dense + 1) // 2 + tail * budget
            + blocks * ratio * (ratio - 1) // 2 + remainder * (remainder + 1) // 2)


def _step_geometry(rows, dense_limit, merge_unit, *, supervised_output=False, qsa_ratio=None):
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
            if qsa_ratio is None and not 0 < length <= dense_limit:
                raise ValueError("Sparse QSA documents are outside this MFU estimate")
            geometry["language_positions"] += length
            geometry["language_causal_pairs"] += (
                length * (length + 1) // 2 if qsa_ratio is None
                else _qsa_pairs(length, qsa_ratio, dense_limit + 1 - qsa_ratio)
            )
            merged = 0
            for t, h, w in sample["grid"]:
                frame = h * w
                if any(type(v) is not int or v <= 0 for v in (t, h, w)) or frame % merge_unit:
                    raise ValueError("Invalid Qwen4 vision grid")
                geometry["vision_raw_patches"] += t * frame
                geometry["vision_noncausal_pairs"] += t * frame**2
                merged += t * frame // merge_unit
            if merged != sample["vision_tokens"]:
                raise ValueError("Qwen4 vision grid does not match the recorded merged-token count")
            geometry["vision_merged_tokens"] += merged
        lengths = row.get("segment_lengths") or [row.get("physical_sequence_length", row["sequence_length"])]
        if qsa_ratio is None and max(lengths) > dense_limit:
            raise ValueError("Sparse QSA padding segments are outside this MFU estimate")
    return steps


def dialogue_geometry(rows, snapshot):
    """Validate one rank's complete GA window, excluding all padding segments."""
    settings = snapshot["settings"]
    plan = settings["data"]["dialogue"]["plan_sha256"]
    ga, world = snapshot["gradient_accumulation"], snapshot["world_size"]
    if len(rows) != ga or ga < 1:
        raise ValueError("Incomplete dialogue microbatch window")
    pack_index = order_version = None
    if settings["train"].get("balance_dialogue_packs", False):
        from qwen_sft.data.packed_qsa_order import ORDER_VERSION, trace_pack_index

        pack_index = trace_pack_index(settings["data"]["dialogue"]["plan"], plan, world, ga)
        order_version = ORDER_VERSION
    iteration, rank = rows[0]["iteration"], rows[0]["rank"]
    for i, row in enumerate(rows):
        slot = (iteration - 1) * ga + i
        samples = row["samples"]
        if (not 0 <= rank < world or iteration < 1 or row["iteration"] != iteration
                or row["optimizer_step"] != iteration or row["rank"] != rank
                or row["global_id"] != slot or row.get("bfd_order_version") != order_version
                or row["bfd_pack"] != (pack_index(slot, rank) if pack_index is not None else slot * world + rank)
                or not plan or row["bfd_plan_sha256"] != plan or not samples or row["num_questions"] != len(samples)
                or row["physical_sequence_length"] != settings["sft"]["pack_token_budget"]
                or row["physical_sequence_length"] != row["sequence_length"] + row["padding_tokens"]
                or any(row[k] != sum(s[k] for s in samples) for k in ("supervised_tokens", "vision_tokens"))
                or any(not 0 < s["supervised_tokens"] <= s["sequence_length"] <= settings["sft"]["max_sequence_length"]
                       for s in samples)):
            raise ValueError("Qwen4 dialogue trace does not match the pinned pack and update")
        validate_packed_segments(row, [s["sequence_length"] for s in samples],
                                 settings["data"].get("pack_segment_alignment", 1))
    geometry = _step_geometry(
        rows, _QSA_BUDGET + _QSA_RATIO - 1, _MERGE_UNIT,
        supervised_output=settings["train"].get("supervised_output", False), qsa_ratio=_QSA_RATIO,
    )[iteration]
    geometry["microbatches"] = ga
    geometry["supervised_positions"] = sum(row["supervised_tokens"] for row in rows)
    return geometry


def _component_flops(coefficients, geometry):
    result = {name: count * geometry[_COMPONENT_GEOMETRY.get(name, "language_positions")]
              for name, count in coefficients.items()}
    if "projected_positions" in geometry:
        result["lm_head"] = coefficients["lm_head"] * geometry["projected_positions"]
    return result


def qwen4_coefficients(run, snapshot):
    """Read tensor headers once, validating the pinned runtime behind the geometry counters."""
    settings = snapshot["settings"]["model"]
    train = snapshot["settings"]["train"]
    if (settings["hf_revision"] != QWEN4_HF_REVISION or settings["trainable"] not in ("all", "last_block")
            or settings["mtp"] or snapshot["megatron_revision"] != MEGATRON_REVISION
            or train["precision"] != "bf16" or train.get("fp8") is not None or train.get("fp8_param")):
        raise ValueError("Qwen4 MFU requires the pinned BF16 Qwen4 model and Megatron revision")
    if snapshot["settings"]["data"].get("dialogue") is not None:
        parallel = snapshot["settings"]["parallel"]
        if (settings["trainable"] != "all" or train["micro_batch_size"] != 1
                or train["global_batch_size"] != snapshot["world_size"] * snapshot["gradient_accumulation"]
                or any(parallel[key] != 1 for key in ("tp", "pp", "cp", "etp"))):
            raise ValueError("Qwen4 dialogue MFU requires full SFT and one pack per ordinary DP rank")
    model = json.loads((Path(run) / "native_config.json").read_text(encoding="utf-8"))["model"]
    text = model["transformer"]
    if (text["qsa_indexer_compress_ratio"] != _QSA_RATIO or text["qsa_indexer_budget"] != _QSA_BUDGET
            or model["vision_config"]["spatial_merge_size"] ** 2 != _MERGE_UNIT
            or not text["bf16"] or text.get("fp8") is not None or text.get("fp8_param")):
        raise ValueError("Qwen4 runtime geometry or precision differs from the pinned BF16 recipe")
    hf_path = Path(settings["hf_path"])
    verify_model_assets(hf_path, QWEN4_HF_REVISION)
    weights = {name: record.shape for name, record in inspect_weights(hf_path).items()}
    return _coefficients(model, weights, settings["trainable"] == "last_block")


def qwen4_mfu(report, snapshot, rows, peak_bf16_tflops):
    """Weight real token and vision geometry by the observed step durations."""
    coefficients = qwen4_coefficients(report["run"], snapshot)
    warmup = report["warmup_steps"]
    supervised_output = snapshot["settings"]["train"].get("supervised_output", False)
    geometry = _step_geometry(
        (row for row in rows.values() if row["iteration"] > warmup), _QSA_BUDGET + _QSA_RATIO - 1, _MERGE_UNIT,
        supervised_output=supervised_output, qsa_ratio=_QSA_RATIO,
    )
    measured = {step: sec for step, sec in report["step_seconds"].items() if step > warmup}
    return _summary(geometry, measured, report["world_size"], peak_bf16_tflops, coefficients, supervised_output)


def _summary(geometry, measured, world_size, peak_bf16_tflops, coefficients, supervised_output):
    peak_flops = peak_bf16_tflops * 1e12 * world_size
    if (not geometry or geometry.keys() != measured.keys() or not math.isfinite(peak_flops) or peak_flops <= 0
            or any(not math.isfinite(t) or t <= 0 for t in measured.values())):
        raise ValueError("Require a positive peak and measured time for every included update")
    step_results = {}
    totals = Counter()
    elapsed = []
    for step, batch in sorted(geometry.items()):
        seconds = measured[step]
        useful = _component_flops(coefficients, batch)
        total = sum(useful.values())
        elapsed.append(seconds)
        totals.update(useful)
        step_results[step] = {
            "seconds": seconds, "geometry": dict(batch), "useful_tflop": total / 1e12,
            "nonpadding_tokens_per_second": batch["language_positions"] / seconds,
            "useful_tflop_by_component": {name: count / 1e12 for name, count in useful.items()},
            "useful_mfu_percent": 100 * total / (peak_flops * seconds),
        }
    total = sum(totals.values())
    seconds = math.fsum(elapsed)
    return {
        "useful_mfu_percent": 100 * total / (peak_flops * seconds),
        "nonpadding_tokens_per_second": sum(g["language_positions"] for g in geometry.values()) / seconds,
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
        "method": _METHOD,
    }


def replay_dialogue_mfu(run, *, warmup_steps=1, last_step=None):
    """Recompute from every DP trace, retaining only one GA window and per-step totals."""
    run = Path(run)
    snapshot = json.loads((run / "run_config.json").read_text(encoding="utf-8"))
    if snapshot["settings"]["data"].get("dialogue") is None or warmup_steps < 0:
        raise ValueError("Require a Qwen4 dialogue run and nonnegative warmup")
    coefficients = qwen4_coefficients(run, snapshot)
    ga, world = snapshot["gradient_accumulation"], snapshot["world_size"]
    timings = {}
    with (run / "telemetry/steps.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            if not line.endswith("\n"):
                break  # The writer may be appending the next step.
            row = json.loads(line)
            step = row["iteration"]
            if timings and step != next(reversed(timings)) + 1:
                raise ValueError("Missing or duplicate telemetry step")
            timings[step] = row
            if step == last_step:
                break
    if len(timings) <= warmup_steps or (last_step is not None and last_step not in timings):
        raise ValueError("Incomplete measured window after warmup")
    steps = list(timings)[warmup_steps:]
    geometry = {step: Counter() for step in steps}
    for rank in range(world):
        with (run / "trace" / f"dp_rank_{rank:05d}.jsonl").open(encoding="utf-8") as stream:
            for step in steps:
                rows = []
                for line in stream:
                    row = json.loads(line)
                    if step == steps[0] and not rows and row["iteration"] < step:
                        continue
                    if row["rank"] != rank or row["iteration"] != step:
                        raise ValueError(f"Unexpected trace row on rank {rank} for step {step}")
                    rows.append(row)
                    if len(rows) == ga:
                        break
                geometry[step].update(dialogue_geometry(rows, snapshot))
    peak = timings[steps[0]]["mfu/peak_bf16_tflops_per_gpu"]
    result = _summary(geometry, {s: timings[s]["elapsed_seconds"] for s in steps}, world, peak,
                      coefficients, snapshot["settings"]["train"].get("supervised_output", False))
    for step, stat in result["step_results"].items():
        logged = timings[step]
        batch = geometry[step]
        if (logged["mfu/world_size"] != world or logged["mfu/peak_bf16_tflops_per_gpu"] != peak
                or batch["language_positions"] != logged["tokens/nonpadding"]
                or batch["supervised_positions"] != logged["tokens/supervised"]
                or batch["vision_raw_patches"] != logged["mfu/count/vision_patch_count"]
                or not math.isclose(stat["nonpadding_tokens_per_second"], logged["nonpadding_tokens_per_second"])
                or ("mfu/useful_percent" in logged
                    and not math.isclose(stat["useful_mfu_percent"], logged["mfu/useful_percent"]))):
            raise ValueError(f"Telemetry differs from committed traces at step {step}")
    return result


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="training directory containing run_config.json, trace and telemetry")
    parser.add_argument("--warmup-steps", type=int, default=1)
    parser.add_argument("--last-step", type=int, help="last iteration to include, default last logged iteration")
    args = parser.parse_args()
    print(json.dumps(replay_dialogue_mfu(args.run, warmup_steps=args.warmup_steps, last_step=args.last_step),
                     indent=2, allow_nan=False))
