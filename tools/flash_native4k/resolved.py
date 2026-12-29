#!/usr/bin/env python3
"""Resolve and pin the single-change 4K experiment geometry on CPU."""
from dataclasses import asdict
import json
from pathlib import Path

from qwen_sft.config import load_run_settings

root = Path(__file__).resolve().parents[2]
configs = root / 'configs/run'
base = load_run_settings(configs / 'flash_next_16gpu_2k_frozen_engram_bucketed_ga4_diagnostic.toml')
items = {}
for ga in (1, 2):
    name = f'flash_next_16gpu_native4k_ga{ga}_diagnostic.toml'
    cfg = load_run_settings(configs / name)
    diffs = {f'{section}.{key}': [asdict(base)[section][key], val]
             for section, fields in asdict(cfg).items() for key, val in fields.items()
             if val != asdict(base)[section][key]}
    expected = {'sft.max_sequence_length': [2048, 4096], 'sft.pack_token_budget': [2048, 4096],
                'train.global_batch_size': [64, 16 * ga]}
    if diffs != expected or cfg.gradient_accumulation(16) != ga:
        raise ValueError(f'{name}: unexpected baseline differences: {diffs}')
    if (cfg.data.flash_context_mode != 'native' or cfg.data.mode != 'fixed'
        or not cfg.sft.packing or not cfg.sft.fixed_length_padding or cfg.sft.sequence_length != 4096
        or cfg.train.precision != 'bf16' or not cfg.model.freeze_ngram_embeddings):
        raise ValueError(f'{name}: required recipe changed')
    items[name] = {'fingerprint': cfg.fingerprint, 'ga': ga, 'differences_from_ga4': diffs,
                   'settings': asdict(cfg)}
print(json.dumps({'baseline_fingerprint': base.fingerprint, 'candidates': items}, indent=2, sort_keys=True))
