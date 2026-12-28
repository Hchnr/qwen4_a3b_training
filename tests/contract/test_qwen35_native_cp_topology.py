"""Build both full Action58 pilot models on meta using the pinned native group and model builders."""

import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
from torch.overrides import TorchFunctionMode

from qwen_sft.config import load_run_settings


class _MetaFactories(TorchFunctionMode):
    """Redirect explicit CUDA allocations during TE parameter initialization to meta."""

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs = dict(kwargs or {})
        if kwargs.get("device") is not None and torch.device(kwargs["device"]).type == "cuda":
            kwargs["device"] = torch.device("meta")
        return func(*args, **kwargs)


@pytest.mark.skipif(os.environ.get("QWEN_MEGATRON_CPU_CONTRACT") != "1",
                    reason="requires the pinned local Qwen3.5 snapshot and Torch/TE stack")
@pytest.mark.parametrize("cp,chunked,split_frames", [(1, False, False), (2, False, False),
                                                    (2, True, False), (2, True, True)])
def test_native_pilot_builds_full_meta_vl_and_connects_dp_cp_groups(tmp_path, cp, chunked, split_frames):
    from torch.testing._internal.distributed.fake_pg import FakeStore
    from megatron.core import parallel_state
    from megatron.core.extensions.transformer_engine import TEDotProductAttention
    from megatron.core.ssm.gated_delta_net import GatedDeltaNet
    from megatron.training import training

    from qwen_sft.megatron import provider
    from qwen_sft.megatron.fsdp import configure_torch_fsdp2_units
    from qwen_sft.megatron.recipe import build_recipe

    configs = Path(__file__).resolve().parents[2] / "configs" / "run"
    suffix = "_no_recompute_ce1024" if chunked else ""
    if split_frames:
        suffix += "_vision_frames"
    settings = load_run_settings(configs / f"qwen35_bf16_16128_g32_aligned_cp{cp}{suffix}.toml")
    cfg = build_recipe(settings, tmp_path)
    # Construct MCore's native rank lists. No collectives are executed by the fake backend.
    dist.init_process_group("fake", store=FakeStore(), rank=0, world_size=8)
    try:
        groups = parallel_state.initialize_model_parallel(context_parallel_size=cp, create_gloo_process_groups=False)
        cfg.dist.world_size = 8
        cfg.model.init_model_with_meta_device = True
        cfg.finalize()
        with patch.object(provider, "build_action58_loader", return_value=object()) as construct:
            context = SimpleNamespace(pg_collection=groups, micro_batch_size=1)
            provider.action58_provider([32, 0, 0], cfg.data.dataset, native_context=context)
            dp = construct.call_args.kwargs["dp_group"]
        assert dist.get_process_group_ranks(dp) == list(range(0, 8, cp))
        assert dist.get_process_group_ranks(groups.cp) == list(range(cp))
        assert settings.gradient_accumulation(dp.size()) == 4 * cp

        # Supply only hardware discovery / a stream placeholder. The complete real model,
        # including every native GDN/attention/vision parameter, is constructed without storage.
        with (torch.device("meta"), _MetaFactories(), patch.object(TEDotProductAttention, "cp_stream", object()),
              patch.object(torch.cuda, "is_available", return_value=True),
              patch.object(torch.cuda, "current_device", return_value=torch.device("meta")),
              patch.object(torch.cuda, "get_device_capability", return_value=(9, 0))):
            native = cfg.model.get_builder_cls()(cfg.model).build_model(groups)
        assert native.config.linear_cp_mode == "headwise" and native.config.global_cp_layout == "zigzag"
        assert native.config.vision_dp_when_cp is split_frames
        assert native.vision_model.config.context_parallel_size == 1
        assert len(native.vision_model.decoder.layers) == 27
        for layer in native.vision_model.decoder.layers:
            assert layer.self_attention.core_attention.cp_group is None
        assert all(p.is_meta and p.requires_grad for p in native.parameters())
        assert sum(p.numel() for p in native.parameters()) == 9_409_813_744
        gdn = [m for m in native.language_model.modules() if isinstance(m, GatedDeltaNet)]
        attention = [m for m in native.language_model.modules() if isinstance(m, TEDotProductAttention)]
        assert len(gdn) == 24 and len(attention) == 8
        for mixer in gdn:
            assert mixer.gdn_backend == "transformer_engine" and not mixer.gdn_pre_gated_delta_rule_fusion
            assert mixer.cp_size == cp
            assert (mixer.num_k_heads_local_tp // cp, mixer.num_v_heads_local_tp // cp) == (16 // cp, 32 // cp)
        for module in attention:
            assert module.cp_group is (groups.cp if cp == 2 else None)
        from qwen_sft.megatron.linear_ce import enable_chunked_head
        hooks = [hook for hook in cfg.model.pre_wrap_hooks if getattr(hook, "func", None) is enable_chunked_head]
        assert len(hooks) == int(chunked)
        if chunked:
            assert hooks[0].keywords == {"chunk_rows": 1024}
            hooks[0]([native])
            assert native.language_model.output_layer.weight.shape == (248320, 4096)
        configure_torch_fsdp2_units([native])
        assert type(native.vision_model.merger) in native._fsdp_modules

        # Observe the group passed by the production wrap dispatcher before allocating a CUDA mesh.
        with patch.object(training, "torch_FSDP", autospec=True) as wrap:
            training.wrap_model_chunks_with_ddp([native], cfg.model.transformer, cfg.ddp,
                                                pg_collection=groups, DP=wrap)
            sharding_group = wrap.call_args.kwargs["process_group"]
        assert dist.get_process_group_ranks(sharding_group) == list(range(8))
    finally:
        parallel_state.destroy_model_parallel()
        dist.destroy_process_group()
