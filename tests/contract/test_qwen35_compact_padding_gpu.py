"""Real Action58 pack: full native GDN/FlashQLA with two padding partitions.

Opt in with QWEN_COMPACT_PADDING_GPU_GATE=1 and QWEN_PAD_TRACE=<raw trace.jsonl>.
The complete input IDs/labels/mask and physical document boundaries are refetched
and SHA-checked.  Embedding activations come from the actual model weights, but
image placeholder embeddings are not replaced with vision features: this is a
single-mixer numerical contract, not a full-model or convergence test.
"""

import json
import os
from contextlib import nullcontext
from functools import partial
from pathlib import Path

import pytest
import torch


def _trace_record(path):
    with open(path) as f:
        for line in f:
            row = json.loads(line)
            if (row.get("physical_sequence_length") == 16128 and row.get("padding_tokens", 0) >= 128
                    and row.get("samples") and row.get("segment_lengths")):
                return row
    raise AssertionError("no fixed 16128-row traced pack with sufficient padding")


def _assert_trace_segments(recorded, original, compact):
    """A trace must match one complete independently reconstructed layout."""
    assert tuple(recorded) in (tuple(original), tuple(compact)), "traced segment layout differs"


def _load_real_pack(settings, record):
    from qwen_sft.data.action58 import _batch_trace
    from qwen_sft.data.catalogs import build_registry, load_manifest
    from qwen_sft.data.windows import Drop, WindowReader
    from qwen_sft.sft.action_text import select_chunk
    from qwen_sft.sft.collate import collate_microbatch, collate_one
    from qwen_sft.sft.conversation import QwenSFTEncoder

    data, sft = settings.data, settings.sft
    sources = load_manifest(data.manifest_toml, expected_count=data.expected_sources,
                            expected_ratio_sum=data.expected_ratio_sum, expected_toml_sha256=data.manifest_sha256,
                            expected_manifest_sha256=data.ordered_pairs_sha256)
    registry = build_registry(sources)
    reader = WindowReader(sources, registry=registry, cache_dir=data.episode_cache)
    encoder = QwenSFTEncoder.from_pretrained(settings.model.hf_path, revision=settings.model.hf_revision,
        vision_token_budget=sft.vision_token_budget, reserved_answer_tokens=sft.reserved_answer_tokens,
        max_sequence_length=sft.max_sequence_length)
    samples = []
    try:
        for reference in record["samples"]:
            source, index, epoch = reference["source"], reference["index"], reference["epoch"]
            window = reader.fetch(source, index, epoch, media_policy=data.camera_policy, augment=False)
            assert not isinstance(window, Drop)
            assert window.key.digest() == reference["key"]
            chunk = select_chunk(window.actions, window.loss_mask, window.time_s, seed=data.seed,
                                 source_position=source, episode_index=window.key.episode_index,
                                 window_index=window.key.window_index, epoch=epoch,
                                 rows_per_chunk=sft.chunk_rows, numeric_scale=sft.numeric_scale)
            assert [chunk.row_start, chunk.row_end] == reference["requested_rows"]
            sample = collate_one(encoder.encode(window, chunk))
            actual = _batch_trace(sample)
            for field in ("input_ids_hash", "labels_hash", "mask_hash", "pixels_hash", "sequence_length"):
                assert actual[field] == reference[field], field
            samples.append(sample)
    finally:
        reader.close()
    args = dict(padding_length=sft.sequence_length, max_segment_length=sft.max_sequence_length,
                precompute_mrope=data.precompute_mrope, pack_segment_alignment=data.pack_segment_alignment)
    original = collate_microbatch(samples, **args)
    compact = collate_microbatch(samples, compact_pack_padding=True, **args)
    # The input trace can have been recorded by either packing policy.  Both
    # collations are reconstructed from the individually hash-checked samples;
    # accept only an exact match to one of those two layouts.
    _assert_trace_segments(record["segment_lengths"], original.segment_lengths, compact.segment_lengths)
    assert compact.segment_lengths != original.segment_lengths
    assert original.padding_tokens == compact.padding_tokens == record["padding_tokens"]
    assert original.lengths == compact.lengths
    for field in ("input_ids", "labels", "loss_mask", "pixel_values", "image_grid_thw", "position_ids"):
        a, b = getattr(original, field), getattr(compact, field)
        # Dummy segment-relative position IDs may differ in padding; they are
        # unused by GDN and must match on every real token.
        if field == "position_ids" and a is not None:
            torch.testing.assert_close(a[..., :original.lengths.physical], b[..., :original.lengths.physical], rtol=0, atol=0)
        elif a is not None:
            torch.testing.assert_close(a, b, rtol=0, atol=0)
    actual = _batch_trace(original)
    for field in ("input_ids_hash", "labels_hash", "mask_hash", "pixels_hash", "sequence_length"):
        assert actual[field] == record[field], field
    assert not original.loss_mask[0, original.lengths.physical:].any()
    assert int(original.loss_mask.sum()) == record["supervised_tokens"]
    return original, compact


def _check_relative(name, actual, reference, rtol):
    """Compare each complete tensor by FP32 relative L2; report per-parameter error."""
    assert actual.shape == reference.shape and torch.isfinite(actual).all() and torch.isfinite(reference).all(), name
    # Chunking avoids an extra multi-GiB temporary for the full vocabulary head.
    a, b = actual.reshape(-1), reference.reshape(-1)
    err2 = ref2 = 0.0
    for start in range(0, a.numel(), 4_000_000):
        x = a[start:start + 4_000_000].float()
        y = b[start:start + 4_000_000].to(x.device).float()
        err2 += (x - y).square().sum().item()
        ref2 += y.square().sum().item()
    error, scale = err2 ** .5, ref2 ** .5
    print(f"{name}: relative_l2={error / max(scale, 1e-30):.8g} norm={scale:.8g}", flush=True)
    assert error <= rtol * scale + 1e-8 * a.numel() ** .5, name


@pytest.mark.skipif(os.environ.get("QWEN_COMPACT_PADDING_GPU_GATE") != "1", reason="explicit real-data GPU gate")
def test_real_pack_native_gdn_flashqla_masked_loss_all_grads(tmp_path):
    assert torch.cuda.is_available()
    pytest.importorskip("flash_qla")
    trace = os.environ["QWEN_PAD_TRACE"]
    from safetensors import safe_open
    from megatron.core.ssm.gated_delta_net.common import l2norm
    from megatron.core.jit import jit_fuser
    from megatron.core.transformer.spec_utils import build_module
    from qwen_sft.config import load_run_settings
    from qwen_sft.megatron.ffn_norm_replay import configure_projection_norm_replay, ffn_norm_replay
    from qwen_sft.megatron.gdn_conv import packed_gdn_cuda_convolution
    from qwen_sft.megatron.gdn_core_recompute import _atomic_mixer, _forward
    from qwen_sft.megatron.gdn_flashqla import FlashQLAGatedDeltaNetAttention
    from qwen_sft.megatron.gdn_gva import _prepare_grouped_inputs
    from qwen_sft.megatron.masked_head import masked_head_loss
    from qwen_sft.megatron.packing import action58_packed_seq_params
    from test_qwen35_gdn_core_recompute import build_spec, FLASHQLA_RECIPE
    import torch.distributed as dist

    torch.cuda.set_device(0)
    settings = load_run_settings(FLASHQLA_RECIPE)
    record = _trace_record(trace)
    original, compact = _load_real_pack(settings, record)
    model_file = Path(settings.model.hf_path) / "model.safetensors-00001-of-00004.safetensors"
    with safe_open(model_file, framework="pt", device="cpu") as weights:
        embedding = weights.get_tensor("model.language_model.embed_tokens.weight")
        base_x = embedding.index_select(0, original.input_ids.reshape(-1)).unsqueeze(1).to("cuda")
        del embedding
        head = torch.nn.Parameter(weights.get_tensor("lm_head.weight").to("cuda"))
    labels = original.labels.reshape(-1).to("cuda")
    mask = original.loss_mask.reshape(-1).to("cuda")
    ids = original.input_ids.to("cuda")
    dist.init_process_group("nccl", init_method=(tmp_path / "pg").as_uri(), rank=0, world_size=1)
    try:
        model, cfg, pg = build_spec(tmp_path, "cuda", recipe=FLASHQLA_RECIPE, model_group=dist.group.WORLD)
        layer = build_module(model.hybrid_stack_spec().submodules.gdn_layer, config=cfg, layer_number=3, pg_collection=pg)
        mixer = layer.self_attention
        mixer._prepare_input_for_gated_delta_rule = partial(jit_fuser(_prepare_grouped_inputs), mixer, l2norm)
        mixer.core_attention = mixer.gated_delta_rule = FlashQLAGatedDeltaNetAttention()
        torch.manual_seed(1931)
        with torch.no_grad():
            for name, param in mixer.named_parameters():
                if "norm" in name and param.ndim == 1:
                    param.fill_(1)
                else:
                    param.normal_(0, .02)
        configure_projection_norm_replay(mixer.in_proj)
        mixer.forward = partial(_forward, mixer)
        mixer.supports_two_stage_attention = _atomic_mixer
        mixer.train()
        saved = []
        for batch in (original, compact):
            mixer.zero_grad(set_to_none=True)
            head.grad = None
            x = base_x.detach().clone().requires_grad_(True)
            packed = action58_packed_seq_params(ids, batch.segment_lengths, retain_host_offsets=True)
            with packed_gdn_cuda_convolution(), ffn_norm_replay():
                y, bias = mixer(x, attention_mask=None, packed_seq_params=packed)
                assert bias is None and y.dtype == torch.bfloat16 and y.shape == x.shape
                # Full vocabulary, every physical row, native BF16 head and TE CE.
                row_loss, loss = masked_head_loss((y + x).reshape(-1, x.shape[-1]), head, labels, mask, 4096)
                (loss / mask.sum()).backward()
            assert torch.isfinite(loss) and x.grad is not None and head.grad is not None
            assert x.grad[original.lengths.physical:].count_nonzero().item() == 0, "padding gradient leak"
            grads = {}
            for name, param in mixer.named_parameters():
                assert param.grad is not None and torch.isfinite(param.grad).all(), name
                grads[name] = param.grad.detach().cpu().clone()
            saved.append((y[:original.lengths.physical].detach().cpu(), row_loss[mask.bool()].cpu(),
                          loss.detach().cpu(), x.grad[:original.lengths.physical].cpu(), grads, head.grad.detach().cpu()))
            del x, y, row_loss, loss, packed
        ref, got = saved
        # Existing Qwen3.5 BF16 native CP tests use loss tolerances .003/.03
        # and per-tensor gradient relative-L2 tolerance .06.  Tighter .01 is
        # required here because the arithmetic backend is identical.
        torch.testing.assert_close(got[0], ref[0], rtol=.003, atol=.03)
        torch.testing.assert_close(got[1], ref[1], rtol=.003, atol=.03)
        torch.testing.assert_close(got[2], ref[2], rtol=.002, atol=.03)
        _check_relative("input-gradient", got[3], ref[3], .01)
        assert got[4].keys() == ref[4].keys()
        for name in ref[4]:
            _check_relative(name, got[4][name], ref[4][name], .01)
        _check_relative("full-vocabulary-head-gradient", got[5], ref[5], .01)
        print(f"trace={trace} source={record['source']} index={record['index']} "
              f"documents={len(record['samples'])} pad={record['padding_tokens']} "
              f"supervised={record['supervised_tokens']} old_segments={len(original.segment_lengths)} "
              f"compact_segments={len(compact.segment_lengths)}", flush=True)
    finally:
        dist.destroy_process_group()


def test_trace_selection_and_tensor_error_detection(tmp_path):
    trace = tmp_path / "trace.jsonl"
    record = {"physical_sequence_length": 16128, "padding_tokens": 370, "samples": [{}],
              "segment_lengths": [15758, 370]}
    trace.write_text(json.dumps({"physical_sequence_length": 10}) + "\n" + json.dumps(record) + "\n")
    assert _trace_record(trace) == record
    with pytest.raises(AssertionError, match="different"):
        _check_relative("different", torch.ones(20), torch.zeros(20), .01)
    _check_relative("same", torch.ones(20), torch.ones(20), .01)
