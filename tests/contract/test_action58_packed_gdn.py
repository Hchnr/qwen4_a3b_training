import pytest
import torch


pytest.importorskip("megatron.core")

from qwen_sft.megatron.packed_gdn import _fla_with_host_offsets, _resolve_packed_offsets
from qwen_sft.megatron.packing import action58_cpu_offsets, action58_packed_seq_params


def _packed_offsets(*, retain_host_offsets=True):
    packed = action58_packed_seq_params(
        torch.arange(13).unsqueeze(0), (4, 5, 4), retain_host_offsets=retain_host_offsets,
    )
    assert packed.cu_seqlens_q is packed.cu_seqlens_kv
    return packed.cu_seqlens_q


def test_gdn_resolver_uses_host_metadata_for_both_offset_views():
    def native(*args, **kwargs):
        pytest.fail("Native GDN should reuse the validated Action58 offsets")

    offsets = _packed_offsets()
    for name in ("cu_seqlens_q", "cu_seqlens_kv"):
        assert _resolve_packed_offsets(native, None, offsets, 13, name) is offsets
    assert action58_cpu_offsets(offsets).cpu.tolist() == [0, 4, 9, 13]


def test_default_packed_offsets_do_not_retain_host_metadata():
    assert action58_cpu_offsets(_packed_offsets(retain_host_offsets=False)) is None


@pytest.mark.parametrize("case", ["padded", "foreign", "mutated", "length_mismatch", "context_parallel"])
def test_gdn_resolver_preserves_native_fallback(case):
    offsets = _packed_offsets()
    if case == "foreign":
        offsets = offsets.clone()
    elif case == "mutated":
        offsets[1] += 1
    padded = offsets.clone() if case == "padded" else None
    total = 12 if case == "length_mismatch" else 13
    cp_size = 2 if case == "context_parallel" else 1

    def native(padded_arg, offsets_arg, total_arg, name, *, cp_size):
        assert padded_arg is padded and offsets_arg is offsets and total_arg == total
        assert name == "cu_seqlens_q"
        return cp_size

    assert _resolve_packed_offsets(native, padded, offsets, total, "cu_seqlens_q", cp_size) == cp_size


def test_fla_receives_matching_stable_cpu_offsets():
    offsets = _packed_offsets()
    kwargs = _fla_with_host_offsets(dict, cu_seqlens=offsets)
    assert kwargs["cu_seqlens"] is offsets
    assert kwargs["cu_seqlens_cpu"] is action58_cpu_offsets(offsets).cpu
    torch.testing.assert_close(kwargs["cu_seqlens_cpu"], offsets)
    offsets[1] += 1
    assert "cu_seqlens_cpu" not in _fla_with_host_offsets(dict, cu_seqlens=offsets)


@pytest.mark.parametrize("alternative", ["cp_context", "chunk_indices", "cu_seqlens_cpu"])
def test_fla_keeps_existing_chunk_layout_or_cpu_offsets(alternative):
    overrides = {alternative: object()}
    result = _fla_with_host_offsets(dict, cu_seqlens=_packed_offsets(), **overrides)
    assert result[alternative] is overrides[alternative]
    if alternative != "cu_seqlens_cpu":
        assert "cu_seqlens_cpu" not in result


def test_compiled_gdn_rechecks_host_offsets_after_mutation():
    calls = []

    def native(padded, actual, total, name, cp_size):
        calls.append(name)
        return actual

    @torch.compile(backend="eager", dynamic=False)
    def resolve(offsets):
        result = _resolve_packed_offsets(native, None, offsets, 13, "cu_seqlens_q")
        return result + 1

    offsets = _packed_offsets()
    torch.testing.assert_close(resolve(offsets), offsets + 1)
    assert calls == []
    offsets[1] += 1
    torch.testing.assert_close(resolve(offsets), offsets + 1)
    assert calls == ["cu_seqlens_q"]
