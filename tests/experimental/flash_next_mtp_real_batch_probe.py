#!/usr/bin/env python3
"""CPU audit of MTP shift using actual Action58 inputs and single-rank stand-ins.

No model, collective, optimizer, GPU or throughput is exercised. Source/sample
identities and tensor values are not printed. This probes rank-0 loader slots;
it does not independently validate WORLD16 or the entire dataset.
"""
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import torch

from qwen_sft.config import load_run_settings
from qwen_sft.data import action58
from qwen_sft.megatron.flash_next.loss_step import mtp_supervision_mask
from qwen_sft.megatron.flash_next.mtp import shift_mtp_inputs
from qwen_sft.megatron.flash_next.mtp_shift_vectorized import prepare_mtp_shift, shift_mtp_inputs_masked


def fake_gather(values, value, group=None):
    values[:] = [value] * len(values)


def digest(tensor):
    data = tensor.detach().cpu().contiguous()
    return hashlib.sha256(f'{data.dtype}/{tuple(data.shape)}\0'.encode() + data.numpy().tobytes()).hexdigest()


def main():
    torch.set_num_threads(1)
    path = Path(__file__).resolve().parents[2] / 'configs/run/flash_next_16gpu_2k_frozen_engram_bucketed.toml'
    settings = load_run_settings(path)
    runtime = action58.LoaderRuntime()
    original_dist = action58.dist
    action58.dist = SimpleNamespace(is_initialized=lambda: True, get_rank=lambda group=None: 0,
                                    get_world_size=lambda group=None: 16, all_gather_object=fake_gather)
    summaries = []
    try:
        loader = action58.build_action58_loader(settings, runtime)
        for step in range(1, 5):
            batch = next(loader)
            total, physical = batch.input_ids.shape[1], batch.lengths.physical
            lengths = tuple(batch.segment_lengths) or tuple(x for x in (physical, total - physical) if x)
            offset, valid = 0, []
            for length in lengths:
                valid.append(max(0, min(length, physical - offset)))
                offset += length
            prepared = prepare_mtp_shift(lengths, tuple(valid), device='cpu')
            generator = torch.Generator().manual_seed(step)
            hidden = torch.randn(total, 4, generator=generator, requires_grad=True)
            copy = hidden.detach().clone().requires_grad_(True)
            reference = shift_mtp_inputs(hidden, batch.labels[0], batch.loss_mask[0], lengths,
                                         valid_lengths=tuple(valid))
            actual = shift_mtp_inputs_masked(copy, batch.labels[0], batch.loss_mask[0], prepared.mask)
            for a, b in zip(reference.__dict__.values(), actual.__dict__.values(), strict=True):
                torch.testing.assert_close(a, b, rtol=0, atol=0)
            torch.testing.assert_close(actual.loss_mask, mtp_supervision_mask(batch)[0], rtol=0, atol=0)
            reference.embeddings.square().sum().backward()
            actual.embeddings.square().sum().backward()
            torch.testing.assert_close(hidden.grad, copy.grad, rtol=0, atol=0)
            summaries.append({'step': step, 'total': total, 'physical': physical,
                              'segment_lengths': lengths, 'valid_lengths': valid,
                              'supervised_tokens': int(batch.loss_mask.sum()),
                              'mask_sha256': digest(prepared.mask), 'mtp_mask_sha256': digest(actual.loss_mask)})
            loader.commit_update(step)
    finally:
        runtime.close()
        action58.dist = original_dist
    print(json.dumps({'scope': 'rank0 real Action58 batches, DP identity gather stubbed locally; no distributed or model test',
                      'batches': summaries, 'all_shift_values_and_input_gradients_exact': True}, indent=2))


if __name__ == '__main__':
    main()
