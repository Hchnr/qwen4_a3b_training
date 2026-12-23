#!/usr/bin/env python3
"""Compare selected Qwen4 decoder layers and actual expert routing on one fixed case."""

import argparse
import json
import math
import os
from contextlib import ExitStack
from datetime import timedelta
from functools import partial
from importlib.metadata import version
from pathlib import Path
from unittest.mock import patch

from qwen_sft.assets import QWEN4_HF_REVISION, MEGATRON_REVISION, sha256_file, verify_model_assets


_DEFAULT_LAYERS = (1, 2, 3, 4, 8, 16, 24, 32, 40)


def _load_case(path, torch):
    files = ["tokens.json", "targets.pt"]
    tokens = torch.tensor(json.loads((path / files[0]).read_text())["input_ids"], dtype=torch.long)
    targets = torch.load(path / files[1], weights_only=True, map_location="cpu")
    mask, labels = targets["loss_mask"].bool(), targets["labels"]
    if tokens.ndim != 2 or tokens.shape[0] != 1 or not tokens.shape[1]:
        raise ValueError("Expected one nonempty, unpadded input_ids sequence")
    if mask.shape != tokens.shape or labels.shape != tokens.shape or not mask.any():
        raise ValueError("Expected a matching, nonempty answer mask and labels")
    visual = {}
    if (path / "visual.pt").is_file():
        files.append("visual.pt")
        visual = torch.load(path / files[-1], weights_only=True, map_location="cpu")
        if visual.keys() != {"pixel_values", "image_grid_thw"}:
            raise ValueError("Expected pixel_values and image_grid_thw in visual.pt")
    return tokens, labels, mask, visual, {name: sha256_file(path / name) for name in files}


def _rows(tensor, tokens):
    # TP1 and batch size one make [S,B,H] and [B,S,H] equivalent token orders.
    if tensor.ndim not in (2, 3) or tensor.numel() != tokens * tensor.shape[-1]:
        raise ValueError(f"Expected one unpadded activation for each of {tokens} input tokens")
    return tensor.detach().reshape(tokens, tensor.shape[-1]).cpu().clone()


def _decoder_hook(capture, tokens, _module, _inputs, output):
    hidden = output[0] if isinstance(output, tuple) else output
    capture["output"] = _rows(hidden, tokens)


def _answer_ce(logits, labels, mask, torch):
    ce = float(torch.nn.functional.cross_entropy(logits[mask].float(), labels[mask]))
    if not math.isfinite(ce):
        raise ValueError("Non-finite cross-entropy on supervised positions")
    return ce


def _reference(args, case, dtype, torch):
    from transformers import Qwen4MoeForConditionalGeneration

    tokens, labels, mask, visual, hashes = case
    model = Qwen4MoeForConditionalGeneration.from_pretrained(
        args.hf, dtype=dtype, device_map="cpu", local_files_only=True,
        attn_implementation="eager", use_kernels=False,
    ).eval()
    layers = model.model.language_model.layers
    selected = sorted(set(args.layers))
    if any(not 1 <= number <= len(layers) for number in selected):
        raise ValueError("Selected decoder layer is outside the HF model")
    captures = {number: {} for number in selected}
    experts, weights = {}, {}
    count = tokens.shape[1]

    def router_hook(number, _module, inputs, output):
        logits, _, indices = output
        experts[number] = indices.detach().cpu().clone()
        selected_weights = logits.float().softmax(dim=-1).gather(1, indices)
        weights[number] = (selected_weights / selected_weights.sum(dim=-1, keepdim=True)).cpu()
        if number in captures:
            captures[number].update(router_input=_rows(inputs[0], count), router_logits=_rows(logits, count),
                                    routes=experts[number])

    with ExitStack() as stack, torch.inference_mode():
        for number, layer in enumerate(layers, 1):
            stack.callback(layer.mlp.gate.register_forward_hook(partial(router_hook, number)).remove)
            if number in captures:
                stack.callback(layer.register_forward_hook(partial(_decoder_hook, captures[number], count)).remove)
        inputs = dict(visual)
        if visual:
            inputs["mm_token_type_ids"] = (tokens == model.config.image_token_id).int()
        logits = model(input_ids=tokens, use_cache=False, **inputs).logits
        ce = _answer_ce(logits, labels, mask, torch)
    with args.out.open("xb") as stream:
        torch.save({
            "tokens": tokens, "expert_ids": torch.stack([experts[n] for n in range(1, len(layers) + 1)]),
            "weights": torch.stack([weights[n] for n in range(1, len(layers) + 1)]),
            "layers": captures, "answer_ce": ce, "case_hashes": hashes,
            "dtype": args.dtype, "hf_revision": QWEN4_HF_REVISION, "transformers": version("transformers"),
        }, stream)


def _capture_megatron(stack, layers, captures, count, torch):
    def observe_gating(call, sample, value):
        logits = call(value)
        sample["router_input"] = _rows(value, count)
        sample["router_logits"] = _rows(logits, count)
        return logits

    def observe_routes(sample, topk, _module, _inputs, output):
        route_map = output[1]
        if route_map.dtype != torch.bool or route_map.ndim != 2 or route_map.shape[0] != count:
            raise ValueError("Expected the pinned all-to-all router's dense Boolean map")
        if not bool((route_map.sum(dim=-1) == topk).all()):
            raise ValueError("A token was routed to an unexpected number of experts")
        sample["routes"] = route_map.nonzero()[:, 1].reshape(count, topk).cpu()

    for number, sample in captures.items():
        layer = layers[number - 1]
        router = layer.mlp.router
        stack.enter_context(patch.object(router, "gating", partial(observe_gating, router.gating, sample)))
        stack.callback(router.register_forward_hook(partial(observe_routes, sample, router.topk)).remove)
        stack.callback(layer.register_forward_hook(partial(_decoder_hook, sample, count)).remove)


def _probe(args, case, dtype, torch):
    import torch.distributed as dist
    from megatron.bridge import AutoBridge
    from megatron.bridge.models.qwen.qwen4_moe.validation import image_text

    from qwen_sft.evaluation.parity import compare_routers, compare_tensors
    from qwen_sft.train import _verify_megatron

    _verify_megatron()
    if int(os.environ.get("WORLD_SIZE", "1")) != 8:
        raise ValueError("Launch the parity probe with torchrun on eight TP1/EP8 ranks")
    if args.dtype == "fp32":
        image_text._require_fp32_arithmetic()
    tokens, labels, mask, visual, hashes = case
    reference = torch.load(args.reference, weights_only=True, map_location="cpu")
    if (reference["hf_revision"] != QWEN4_HF_REVISION or reference["dtype"] != args.dtype
            or reference["case_hashes"] != hashes or not torch.equal(reference["tokens"], tokens)):
        raise ValueError("HF reference must come from the same inputs, weight revision and precision")
    device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    torch.cuda.set_device(device)
    dist.init_process_group("nccl", timeout=timedelta(minutes=15))
    rank = dist.get_rank()
    try:
        bridge = AutoBridge.from_hf_pretrained(args.hf, local_files_only=True)
        model, = bridge.load_megatron_model(args.init, wrap_with_ddp=False, mixed_precision_wrapper=None,
            mp_overrides={"tensor_model_parallel_size": 1, "pipeline_model_parallel_size": 1,
                          "expert_model_parallel_size": 8, "expert_tensor_parallel_size": 1,
                          "tp_comm_overlap": False, "sequence_parallel": False, "seq_length": 2048,
                          "ple_embedding_sharding": "ep", "ple_freeze_ngram_embeddings": True,
                          "params_dtype": dtype, "pipeline_dtype": dtype, "bf16": args.dtype == "bf16",
                          "moe_aux_loss_coeff": 0, "moe_router_load_balancing_type": "none",
                          "moe_enable_routing_replay": True})
        model.eval()
        tokens, labels, mask = (value.to(device) for value in (tokens, labels, mask))
        inputs = {name: value.to(device=device, dtype=dtype if name == "pixel_values" else value.dtype)
                  for name, value in visual.items()}
        reports = {}
        for mode in ("native", "hf_route_replay"):
            captures = {number: {} for number in reference["layers"]} if rank == 0 else {}
            with ExitStack() as stack, torch.inference_mode():
                _capture_megatron(stack, model.language_model.decoder.layers, captures, tokens.shape[1], torch)
                replay = None
                if mode == "hf_route_replay":
                    stack.enter_context(patch.dict(os.environ, {image_text.ROUTES_ENV: str(args.reference.resolve())}))
                    if image_text._replays_weights():
                        raise ValueError("This probe replays HF expert IDs while retaining Megatron mixing weights")
                    replay = image_text._replay_hf_routes(tokens, torch.arange(tokens.shape[1], device=device)[None])
                logits = model(input_ids=tokens, runtime_gather_output=True, **inputs)
                if replay is not None:
                    replay = image_text._finish_replay(replay)
                if rank == 0:
                    layers = []
                    for number, tap in captures.items():
                        ref = reference["layers"][number]
                        layers.append({"layer": number, "output": compare_tensors(tap["output"], ref["output"]),
                                       "router_input": compare_tensors(tap["router_input"], ref["router_input"]),
                                       "router": compare_routers(tap["router_logits"], ref["router_logits"],
                                                                 tap["routes"], ref["routes"])})
                    reports[mode] = {"answer_ce": _answer_ce(logits, labels, mask, torch), "layers": layers,
                                     "replay": replay}
                del logits
            dist.barrier()
        if rank == 0:
            with args.out.open("x") as stream:
                json.dump({"dtype": args.dtype, "hf_revision": QWEN4_HF_REVISION, "megatron_revision": MEGATRON_REVISION,
                           "case_hashes": hashes, "sequence_length": tokens.shape[1],
                           "supervised_tokens": int(mask.sum()), "hf_ce": reference["answer_ce"],
                           "hf_transformers": reference["transformers"], "comparisons": reports},
                          stream, indent=2, allow_nan=False)
                stream.write("\n")
    finally:
        dist.destroy_process_group()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("reference", "probe"))
    parser.add_argument("--hf", required=True, type=Path, help="Pinned official Qwen4 snapshot")
    parser.add_argument("--case", required=True, type=Path, help="Directory with tokens.json, targets.pt and optional visual.pt")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--dtype", choices=("fp32", "bf16"), default="fp32")
    parser.add_argument("--layers", type=int, nargs="+", help="One-based decoder layer numbers for reference capture")
    parser.add_argument("--init", type=Path, help="Native checkpoint for the probe")
    parser.add_argument("--reference", type=Path, help="Output of the reference command")
    args = parser.parse_args()
    if args.mode == "reference" and (args.init or args.reference):
        parser.error("reference capture does not take --init or --reference")
    if args.mode == "probe" and (not args.init or not args.reference or args.layers):
        parser.error("probe needs --init and --reference and uses the reference's layers")
    if args.out.exists():
        raise FileExistsError(args.out)
    args.layers = args.layers or _DEFAULT_LAYERS
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    verify_model_assets(args.hf, QWEN4_HF_REVISION)

    import torch

    dtype = torch.float32 if args.dtype == "fp32" else torch.bfloat16
    case = _load_case(args.case, torch)
    (_reference if args.mode == "reference" else _probe)(args, case, dtype, torch)


if __name__ == "__main__":
    main()
