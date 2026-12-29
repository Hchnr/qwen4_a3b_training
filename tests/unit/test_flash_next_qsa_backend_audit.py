from types import SimpleNamespace as NS

import hashlib
import torch

from qwen_sft.megatron.flash_next import qsa_backend_audit as observer


class Core(torch.nn.Module):
    def __init__(self, *, backend='flex', force=False):
        super().__init__()
        self.sparse_backend = backend
        self.config = NS(qsa_force_sparse=force)
        self._selection = None

    def forward(self): pass
    def _flex_forward(self): pass
    def _dense_masked_forward(self): pass


class Dense: pass


class Sparse:
    def __init__(self, all_selected=False): self.all_selected = all_selected


_DenseQSASelection = Dense
_METHODS = (Core.forward, Core._flex_forward, Core._dense_masked_forward)
CONTRACT = (Core, Dense, Sparse, _METHODS, tuple(method.__code__ for method in _METHODS))


def classify(core, selection, rows, contract=CONTRACT):
    core._selection = selection
    return observer.classify_control_flow(core, selection, rows, contract)


def test_dense_shortcut_and_explicit_dense_masked():
    assert classify(Core(), Dense(), 2048) == 'dense_core_path'
    assert classify(Core(), Sparse(True), 2048) == 'dense_core_path'
    assert classify(Core(backend='dense_masked'), Sparse(), 2048) == 'dense_masked_sdpa_path'
    assert classify(Core(backend='dense_masked', force=True), Sparse(True), 2048) == 'dense_masked_sdpa_path'


def test_flex_fallback_is_unknown_at_2k_and_no_silent_fallback_after_4096():
    core, selection = Core(), Sparse()
    assert classify(core, selection, 2048) == 'unknown_flex_or_dense_fallback'
    assert classify(core, selection, 4096) == 'unknown_flex_or_dense_fallback'
    assert classify(core, selection, 4097) == 'flex_path_returned'


def test_unknown_or_patched_core_fails_closed():
    assert classify(Core(), Sparse(), 5000, None) == 'unknown'
    assert classify(Core(backend='other'), Sparse(), 5000) == 'unknown'
    assert observer.classify_control_flow(object(), Sparse(), 5000, CONTRACT) == 'unknown'
    core = Core()
    core._dense_masked_forward = lambda: None
    assert classify(core, Sparse(), 5000) == 'unknown'
    assert classify(Core(force=True), Dense(), 2048) == 'unknown'


def test_forward_hooks_and_changed_selection_are_unknown():
    core, selection = Core(), Sparse()
    assert classify(core, selection, 5000) == 'flex_path_returned'
    hook = core.register_forward_pre_hook(lambda *args: None)
    try:
        assert classify(core, selection, 5000) == 'unknown'
    finally:
        hook.remove()
    assert observer.classify_control_flow(core, Sparse(), 5000, CONTRACT) == 'unknown'


def test_method_code_mutation_after_contract_validation_is_unknown():
    core, selection = Core(), Sparse()
    assert classify(core, selection, 5000) == 'flex_path_returned'
    original = Core.forward.__code__
    try:
        Core.forward.__code__ = original.replace(co_stacksize=original.co_stacksize + 1)
        assert classify(core, selection, 5000) == 'unknown'
    finally:
        Core.forward.__code__ = original


def test_padding_and_mtp_tail_are_geometry_not_observed_pairs(monkeypatch):
    monkeypatch.setattr(observer, 'pinned_contract', lambda: CONTRACT)
    q, k, v = torch.zeros((8, 4, 16)), torch.zeros((8, 2, 16)), torch.zeros((8, 2, 16))
    core, selection = Core(), Sparse()
    core._selection = selection
    result = observer.observe_core(core, selection, q, k, v, (6, 2), (4, 0), mtp=True)
    assert result['backend'] == 'unknown_flex_or_dense_fallback'
    g = result['geometry']
    assert (g['physical_rows'], g['nonpadding_input_rows'], g['padding_rows']) == (8, 4, 4)
    assert g['mtp_positions_upper_bound_from_lengths'] == 3
    assert g['causal_pairs_upper_bound_from_nonpadding_lengths'] == 10
    assert g['causal_pairs_upper_bound_from_physical_lengths'] == 24
    assert g['actual_main_attention_pairs'] is None and g['executed_kernel_pairs'] is None
    assert observer.observe_core(Core(), Sparse(), q, k, v, (6, 2), (7, 0), mtp=False)['geometry'] is None


def test_disabled_observer_never_reads_contract(monkeypatch):
    from qwen_sft.megatron.flash_next.mfu_runtime import prepare_qsa_core, record_qsa_core
    monkeypatch.setattr(observer, 'observe_core', lambda *a, **kw: (_ for _ in ()).throw(AssertionError('should not run')))
    monkeypatch.setattr(observer, 'pinned_contract', lambda: (_ for _ in ()).throw(AssertionError('should not run')))
    assert prepare_qsa_core(None, None, None) is None
    record_qsa_core(None, None, None, None, None, None, (), (), mtp=False)


def test_hook_removed_during_forward_cannot_make_backend_known(tmp_path, monkeypatch):
    from qwen_sft.megatron.flash_next.mfu_runtime import FlashRuntimeAudit, capture_forward, prepare_qsa_core, record_qsa_core
    monkeypatch.setattr(observer, 'pinned_contract', lambda: CONTRACT)
    audit = FlashRuntimeAudit(tmp_path, 1, rank=0, world_size=1, dp_rank=0, dp_size=1,
                              synchronize=lambda: None, clock=lambda: 1.)
    audit.begin(1)
    core, selection = Core(), Sparse()
    core._selection = selection
    q = torch.zeros((4097, 1, 1))
    hook = core.register_forward_pre_hook(lambda *a: None)
    with capture_forward(audit):
        before = prepare_qsa_core(core, selection, q)
        hook.remove()  # It may have removed itself during the real forward.
        record_qsa_core(object(), core, selection, q, q, q, (4097,), (4097,), mtp=False, pre_backend=before)
    assert before == 'unknown' and audit.qsa_main[0]['backend'] == 'unknown'


def test_enabled_sample_records_main_geometry_but_remains_incomplete(tmp_path, monkeypatch):
    from qwen_sft.megatron.flash_next.mfu_runtime import FlashRuntimeAudit, capture_forward, record_qsa_core
    monkeypatch.setattr(observer, 'pinned_contract', lambda: CONTRACT)
    ticks = iter((1., 2.))
    audit = FlashRuntimeAudit(tmp_path, 1, rank=0, world_size=1, dp_rank=0, dp_size=1,
                              synchronize=lambda: None, clock=lambda: next(ticks))
    indexer = object()
    audit.qsa_names[id(indexer)] = 'language_model.decoder.layers.3.self_attention.indexer'
    audit.begin(1)
    q = torch.zeros((8, 4, 16))
    with capture_forward(audit):
        record_qsa_core(indexer, Core(), Sparse(), q, q, q, (6, 2), (4, 0), mtp=True)
    audit.end()
    audit.observe(NS(input_ids=torch.ones((1, 8)), loss_mask=torch.tensor([[0, 1, 1, 1, 0, 0, 0, 0]]),
                     lengths=NS(physical=4), segment_lengths=(4, 4), pixel_values=torch.ones((4, 8)),
                     image_grid_thw=torch.tensor([[1, 2, 2]])),
                  NS(ce=torch.ones((1, 8)), mtp=torch.ones((1, 8)), qsa_queries=(0,) * 13))
    payload = audit.commit([NS(to_record=lambda: {'global_id': 0, 'sequence_length': 4, 'supervised_tokens': 3})], None)
    assert payload['status'] == 'INCOMPLETE' and 'qsa_executed_and_useful_geometry' in payload['missing']
    assert payload['qsa_main_observations'][0]['geometry']['actual_main_attention_pairs'] is None


def test_pinned_source_is_recognized_or_safely_unknown():
    from pathlib import Path
    from megatron.bridge.models.qwen.qwen4_exp.modeling import qsa
    digest = hashlib.sha256(Path(qsa.__file__).read_bytes()).hexdigest()
    contract = observer.pinned_contract()
    if digest == observer._PINNED_QSA_SHA256:
        assert contract is not None
    else:
        assert contract is None


def test_loaded_method_bytecode_change_fails_closed(monkeypatch):
    from types import FunctionType
    from megatron.bridge.models.qwen.qwen4_exp.modeling import qsa
    if observer.pinned_contract() is None:
        return
    original = qsa.QSACoreAttention.forward
    altered = original.__code__.replace(co_stacksize=original.__code__.co_stacksize + 1)
    with monkeypatch.context() as patch:
        patch.setattr(qsa.QSACoreAttention, 'forward', FunctionType(altered, original.__globals__))
        observer.pinned_contract.cache_clear()
        assert observer.pinned_contract() is None
    observer.pinned_contract.cache_clear()
    assert observer.pinned_contract() is not None


def test_real_pinned_dense_core_dispatch_is_identified_without_wrapping():
    from megatron.bridge.models.qwen.qwen4_exp.modeling import qsa
    contract = observer.pinned_contract()
    if contract is None:
        return  # Unsupported source must remain unknown, tested above.
    class DenseCore(torch.nn.Module):
        def forward(self, query, key, value, *args, **kwargs):
            return query + 2
    core = qsa.QSACoreAttention.__new__(qsa.QSACoreAttention)
    torch.nn.Module.__init__(core)
    core.config = NS(qsa_force_sparse=False)
    core.dense_core_attention = DenseCore()
    core.sparse_backend = 'flex'
    core.set_selection(qsa._DENSE_QSA_SELECTION)
    query = torch.ones((4, 2, 8))
    result = core(query, query, query, None)
    assert torch.equal(result, query + 2)
    assert observer.classify_control_flow(core, qsa._DENSE_QSA_SELECTION, 4, contract) == 'dense_core_path'
