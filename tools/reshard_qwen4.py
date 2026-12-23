#!/usr/bin/env python3
"""Audit TP1/EP8 Qwen4 weight reload and optionally export a Hugging Face checkpoint."""

import argparse
import json
import os
import re
from bisect import bisect_right
from datetime import timedelta
from itertools import accumulate
from pathlib import Path

from qwen_sft.assets import QWEN4_HF_REVISION, inspect_weights, verify_model_assets


_TABLE_KEY = re.compile(r"(.+\.ple\.ple_embedding)\.ngram_embedding\.shard_(\d+)\.weight$")


def _reference_table(weights):
    shards = {}
    prefixes = set()
    for key, tensor in weights.items():
        match = _TABLE_KEY.fullmatch(key)
        if match is None:
            continue
        prefixes.add(match[1])
        number = int(match[2])
        if number in shards or tensor.dtype != "BF16" or len(tensor.shape) != 2 or not all(tensor.shape):
            raise ValueError(f"Invalid Qwen4 PLE reference tensor {key}")
        shards[number] = (key, tensor)
    if len(prefixes) != 1 or set(shards) != set(range(128)):
        raise ValueError("The Qwen4 reference must contain one PLE table with 128 shards")
    table = [shards[index] for index in range(len(shards))]
    if len({tensor.shape[1] for _, tensor in table}) != 1:
        raise ValueError("Qwen4 PLE shard column counts differ")
    return prefixes.pop(), table, [0, *accumulate(tensor.shape[0] for _, tensor in table)]


def _verify_row_layout(records, row_count):
    first = 0
    for rank, item in enumerate(sorted(records, key=lambda record: record["ep_rank"])):
        if item["ep_rank"] != rank or item["row_start"] != first or item["row_stop"] <= first:
            raise RuntimeError("Qwen4 PLE row ownership is not a contiguous partition")
        first = item["row_stop"]
    if first != row_count:
        raise RuntimeError("Qwen4 PLE row ownership does not cover the reference table")


def _audit_rank(model, hf, tensors, torch):
    from megatron.bridge.models.qwen.qwen4_exp.modeling.ep_ngram_embedding import FrozenEPNgramEmbedding
    from megatron.bridge.models.qwen.qwen4_exp.modeling.per_layer_embedding import NGramEmbedding
    from safetensors import safe_open

    tables = [(name, module) for name, module in model.named_modules() if isinstance(module, NGramEmbedding)]
    if len(tables) != 1:
        raise RuntimeError("Expected one Megatron PLE module")
    module_name, module = tables[0]
    table = module.ngram_embedding
    if not isinstance(table, FrozenEPNgramEmbedding) or table.ep_size != 8 or table.weight.requires_grad:
        raise RuntimeError("Checkpoint did not reload into frozen EP8 PLE")

    prefix, shards, offsets = _reference_table(tensors)
    if (table.global_num_embeddings, table.embedding_dim) != (offsets[-1], shards[0][1].shape[1]):
        raise RuntimeError("Megatron PLE shape differs from the source table")
    for name in ("layer_multipliers", "ngram_heads_offsets", "ngram_heads_vocab_sizes"):
        key = f"{prefix}.{name}"
        with safe_open(hf / tensors[key].shard, framework="pt", device="cpu") as file:
            expected = file.get_tensor(key)
        if not torch.equal(getattr(module, name).cpu(), expected):
            raise RuntimeError(f"Qwen4 PLE hash buffer differs from reference: {name}")

    # Cover EOS resets and both local and remote EP ownership boundaries.
    tokens = torch.tensor([[11 + table.ep_rank, 237, 3265, module.eos_token_id, 37, 11]], device=table.weight.device)
    selected = module.compute_ngram_ids(tokens).flatten().tolist()
    selected.extend([table.row_start, table.row_end - 1, table.row_end % offsets[-1]])
    rows = sorted(set(selected))
    reference_rows = []
    for row in rows:
        shard = bisect_right(offsets, row) - 1
        key, tensor = shards[shard]
        with safe_open(hf / tensor.shard, framework="pt", device="cpu") as file:
            reference_rows.append(file.get_slice(key)[row - offsets[shard]])
    expected = torch.stack(reference_rows)
    result = table(torch.tensor(rows, device=table.weight.device, dtype=torch.int64)).cpu()
    if result.dtype != expected.dtype or not torch.equal(result.view(torch.int16), expected.view(torch.int16)):
        raise RuntimeError("Frozen EP8 PLE lookup differs from the Hugging Face reference bytes")

    covered = [index for index in range(len(shards))
               if offsets[index] < table.row_end and offsets[index + 1] > table.row_start]
    return {
        "module": module_name, "ep_rank": table.ep_rank, "row_start": table.row_start,
        "row_stop": table.row_end, "hf_shards": covered, "dtype": str(table.weight.dtype),
        "local_shape": list(table.weight.shape), "rows_compared": len(rows),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hf", type=Path, required=True, help="Pinned local Hugging Face Qwen4 snapshot")
    parser.add_argument("--megatron-path", type=Path, required=True, help="Imported torch_dist checkpoint")
    parser.add_argument("--report", type=Path, required=True, help="Write the rank-level PLE audit JSON")
    parser.add_argument("--out", type=Path, help="Optionally export the reloaded weights to this new HF directory")
    args = parser.parse_args()

    import torch
    from megatron.bridge import AutoBridge
    from megatron.bridge.conversion.checkpoint import load_model_config
    from megatron.bridge.decorators import torchrun_main

    @torchrun_main
    def run():
        if int(os.environ.get("WORLD_SIZE", "1")) != 8:
            raise SystemExit("Launch with torchrun --nproc-per-node=8 for TP1/EP8")
        if args.report.exists() or (args.out is not None and args.out.exists()):
            raise FileExistsError("The report and export paths must be new")
        hf = args.hf.resolve(strict=True)
        source = args.megatron_path.resolve(strict=True)
        verify_model_assets(hf, QWEN4_HF_REVISION)

        torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
        torch.distributed.init_process_group("nccl", timeout=timedelta(minutes=60))
        rank = torch.distributed.get_rank()
        saved_config, _ = load_model_config(source)
        saved_transformer = saved_config.transformer
        source_tp = saved_transformer.tensor_model_parallel_size
        source_ep = saved_transformer.expert_model_parallel_size
        source_ple_sharding = saved_transformer.ple_embedding_sharding
        overrides = {
            "tensor_model_parallel_size": 1, "pipeline_model_parallel_size": 1,
            "expert_model_parallel_size": 8, "expert_tensor_parallel_size": 1,
            "sequence_parallel": False, "ple_embedding_sharding": "ep",
            "ple_freeze_ngram_embeddings": True,
        }
        bridge = AutoBridge.from_hf_pretrained(hf, trust_remote_code=True, local_files_only=True, torch_dtype=torch.bfloat16)
        models = bridge.load_megatron_model(source, mp_overrides=overrides, wrap_with_ddp=False)
        if len(models) != 1:
            raise RuntimeError("Qwen4 EP8 audit requires one complete PP1 model")
        tensors = inspect_weights(hf)
        local = _audit_rank(models[0], hf, tensors, torch)
        audits = [None] * 8
        torch.distributed.all_gather_object(audits, local)
        _verify_row_layout(audits, _reference_table(tensors)[-1][-1])

        if rank == 0:
            report = {
                "status": "PASS", "hf_revision": QWEN4_HF_REVISION,
                "source": {"tp": source_tp, "ep": source_ep, "ple_sharding": source_ple_sharding},
                "destination": {"tp": 1, "ep": 8, "ple_sharding": "ep", "ple_frozen": True},
                "ranks": sorted(audits, key=lambda item: item["ep_rank"]),
            }
            args.report.parent.mkdir(parents=True, exist_ok=True)
            with args.report.open("x") as file:
                file.write(json.dumps(report, indent=2) + "\n")
            print(f"Qwen4 PLE EP8 audit passed: {args.report}", flush=True)

        if args.out is not None:
            # The PLE audit remains available if HF processor or weight serialization fails.
            exported = AutoBridge.from_auto_config(str(source), str(hf), trust_remote_code=True)
            bridge.hf_pretrained.config = exported.hf_pretrained
            bridge.save_hf_pretrained(models, args.out, source_path=hf, strict=True,
                                      distributed_save=True, weight_dtype="source")
            if rank == 0:
                print(f"Qwen4 HF export complete: {args.out}", flush=True)

    run()


if __name__ == "__main__":
    main()
