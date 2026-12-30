"""Exercise staged updates through the actual provider, callback and Megatron IO."""

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist

pytest.importorskip('megatron.training.callbacks')

from megatron.core.rerun_state_machine import (RerunDataIterator, RerunMode,
                                                destroy_rerun_state_machine,
                                                initialize_rerun_state_machine)
from megatron.training.checkpointing import maybe_load_dataloader_state, maybe_save_dataloader_state
from qwen_sft.data.loader import Fetched, TransactionalLoader
from qwen_sft.data.schedule import SourceSchedule
from qwen_sft.megatron import provider
from qwen_sft.megatron.callbacks import ActionTrainCallback


def make_loader(*, ga=3, include_image=True):
    def fetch(candidate):
        batch = SimpleNamespace(
            input_ids=torch.tensor([[candidate.global_id, 1, 2, 3, 0]]),
            loss_mask=torch.tensor([[0., 1., 1., 1., 0.]]),
            pixel_values=torch.ones((4, 8)) if include_image else torch.empty((0, 8)),
            image_grid_thw=torch.tensor([[1, 2, 2]]) if include_image else torch.empty((0, 3), dtype=torch.long),
            lengths=SimpleNamespace(physical=4), segment_lengths=(4, 1),
        )
        return Fetched(batch, f'window-{candidate.index}', 0,
                       {'supervised_tokens': 3, 'sequence_length': 4, 'physical_sequence_length': 5})
    return TransactionalLoader(SourceSchedule([1], seed=7), [[(i * 10, 10) for i in range(8)]], fetch,
                               dp_rank=0, dp_size=1, grad_accumulation=ga, fingerprints={'test': 'v1'})


def make_dataset(monkeypatch, *, flash=True, ga=3, include_image=True):
    settings = SimpleNamespace(model=SimpleNamespace(text_only=False, is_flash_next=flash),
                               parallel=SimpleNamespace(tp=1),
                               data=SimpleNamespace(tp_batch_broadcast=False, balance_fixed_packs=False))
    dataset = provider.Action58DatasetConfig(settings=settings)

    def build(_settings, runtime, *, dp_group):
        assert dp_group is dist.group.WORLD
        runtime.loader = make_loader(ga=ga, include_image=include_image)
        return runtime.loader

    monkeypatch.setattr(provider, 'build_action58_loader', build)
    native = SimpleNamespace(micro_batch_size=1, pg_collection=SimpleNamespace(dp=dist.group.WORLD))
    loader, valid, test = provider.action58_provider([10, 0, 0], dataset, native_context=native)
    assert valid is test is None
    return dataset, loader


@pytest.fixture
def gloo(tmp_path):
    assert not dist.is_initialized()
    dist.init_process_group('gloo', init_method=f'file://{tmp_path / "rdzv"}', rank=0, world_size=1)
    initialize_rerun_state_machine(mode=RerunMode.DISABLED)
    try:
        yield dist.group.WORLD
    finally:
        destroy_rerun_state_machine()
        dist.destroy_process_group()


def context(iteration=0):
    return SimpleNamespace(model=[torch.nn.Module()], optimizer=SimpleNamespace(param_groups=[{'lr': 0.01}]),
                           train_state=SimpleNamespace(iteration=iteration),
                           loss_dict={'lm loss': torch.tensor(1.)}, grad_norm=1., skipped_iter=False)


def test_provider_callback_and_checkpoint_restore(monkeypatch, tmp_path, gloo):
    dataset, buffered = make_dataset(monkeypatch)
    runtime, loader = dataset._runtime, dataset._runtime.loader
    assert runtime.update_buffer is buffered and buffered.loader is loader
    assert buffered.device == torch.device('cpu')
    native_iter = RerunDataIterator(buffered)
    cb = ActionTrainCallback(runtime, tmp_path, None, text_only=False)
    ctx = context()
    cb.on_train_start(ctx)
    cb.on_train_step_start(ctx)
    assert len(loader.pending) == 3 and loader.iteration == 0
    assert buffered.global_counts.ce == 9
    with pytest.raises(RuntimeError, match='during a staged update'):
        buffered.save_state()
    first = [next(native_iter).input_ids[0, 0].item() for _ in range(3)]
    assert first == [0, 1, 2]
    cb.on_train_step_end(ctx)
    assert loader.iteration == 1 and not loader.pending and buffered.global_counts is None
    save_root = str(tmp_path / 'dataloader')
    maybe_save_dataloader_state(native_iter, 1, save_root, tp_group=gloo, pp_group=gloo,
                                dp_group=gloo, cp_group=gloo)
    assert (Path(save_root) / 'iter_0000001/mp_rank_00/train_dataloader_dprank000.pt').exists()
    ctx.train_state.iteration = 1
    cb.on_train_step_start(ctx)
    expected = [next(native_iter).input_ids[0, 0].item() for _ in range(3)]
    cb.on_train_step_end(ctx)
    assert expected == [3, 4, 5]
    restored_dataset, restored_buffer = make_dataset(monkeypatch)
    restored_iter = RerunDataIterator(restored_buffer)
    maybe_load_dataloader_state(restored_iter, 1, save_root, pp_group=gloo, dp_group=gloo, strict=True)
    assert restored_buffer.save_state()['iteration'] == 1
    restored_cb = ActionTrainCallback(restored_dataset._runtime, tmp_path, 1, text_only=False)
    restored_cb.on_train_start(context(1))
    restored_cb.on_train_step_start(context(1))
    assert [next(restored_iter).input_ids[0, 0].item() for _ in range(3)] == expected
    restored_cb.on_train_step_end(context(1))
    assert restored_buffer.save_state()['iteration'] == 2
    loader.close()
    restored_dataset._runtime.close()


def test_incomplete_or_skipped_step_never_commits(monkeypatch, tmp_path, gloo):
    for reason in ('incomplete', 'skipped'):
        dataset, buffered = make_dataset(monkeypatch)
        loader = dataset._runtime.loader
        cb = ActionTrainCallback(dataset._runtime, tmp_path / reason, None, text_only=False)
        ctx = context()
        cb.out.mkdir()
        cb.on_train_start(ctx)
        cb.on_train_step_start(ctx)
        next(buffered)
        if reason == 'skipped':
            ctx.skipped_iter = True
        with pytest.raises(RuntimeError):
            cb.on_train_step_end(ctx)
        assert loader.iteration == 0
        with pytest.raises(RuntimeError, match='closed'):
            next(loader)


def test_legacy_provider_remains_unbuffered(monkeypatch, gloo):
    dataset, loader = make_dataset(monkeypatch, flash=False)
    assert loader is dataset._runtime.loader and dataset._runtime.update_buffer is None
    assert loader.grad_accumulation == 3
    dataset._runtime.close()


def test_flash_callback_records_auxiliary_parameter_group_samples(monkeypatch, tmp_path, gloo):
    import json

    dataset, buffer = make_dataset(monkeypatch, ga=1)
    model = torch.nn.Module()
    model.language_model = torch.nn.Module()
    model.language_model.decoder = torch.nn.Module()
    trunk = torch.nn.Module()
    trunk.per_layer_embedding = torch.nn.Module()
    trunk.per_layer_embedding.key_proj = torch.nn.Linear(2, 2, bias=False)
    trunk.self_attention = torch.nn.Module()
    trunk.self_attention.indexer = torch.nn.Module()
    trunk.self_attention.indexer.index_qk_proj = torch.nn.Linear(2, 2, bias=False)
    trunk.mlp = torch.nn.Module()
    trunk.mlp.experts = torch.nn.Linear(2, 2, bias=False)
    model.language_model.decoder.layers = torch.nn.ModuleList([trunk])
    model.mtp = torch.nn.Module()
    model.mtp.fusion = torch.nn.Linear(2, 2, bias=False)
    model.mtp.decoder = torch.nn.Module()
    mtp_layer = torch.nn.Module()
    mtp_layer.self_attention = torch.nn.Module()
    mtp_layer.self_attention.indexer = torch.nn.Module()
    mtp_layer.self_attention.indexer.index_qk_proj = torch.nn.Linear(2, 2, bias=False)
    model.mtp.decoder.layers = torch.nn.ModuleList([mtp_layer])
    model.vision_model = torch.nn.Linear(2, 2, bias=False)
    ctx = context()
    ctx.model = [model]
    cb = ActionTrainCallback(dataset._runtime, tmp_path, None)
    cb.on_train_start(ctx)
    expected = {'ple_non_table', 'qsa_indexer', 'mtp', 'mtp_qsa_indexer', 'vision', 'expert'}
    assert expected <= cb.param_probes.keys()
    assert '.per_layer_embedding.key_proj.' in cb.param_probes['ple_non_table'][0]
    assert cb.param_probes['mtp_qsa_indexer'][0].startswith('mtp.')
    cb.on_train_step_start(ctx)
    next(buffer)
    model.vision_model(torch.ones(1, 2))
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.add_(1)
            parameter.grad = torch.ones_like(parameter)
    cb.on_train_step_end(ctx)
    row = json.loads(cb.trace.read_text())
    assert row['flash_mfu']['status'] == 'INCOMPLETE'
    for group in expected:
        observation = row['parameter_probes'][group]
        assert observation['changed_values'] == observation['sampled_values'] > 0
        assert observation['grad_max_abs'] == 1
    dataset._runtime.close()


def test_flash_callback_suppresses_unverified_mfu_without_changing_legacy(monkeypatch, tmp_path, gloo):
    class Telemetry:
        enabled, rank, world_size = True, 1, 1
        snapshot = {'settings': {'train': {}}}
        mfu_coefficients = {'merge_unit': 1}
        def local_counts(self, rows):
            return {'tokens': 4., 'supervised_tokens': 2., 'physical_tokens': 5.}
        def reduce_stats(self, values, replica):
            return values
        def flop_breakdown(self, counts):
            return 12345., {'incorrect_generic_estimate': 12345.}
        def end_step(self):
            return {}
        def record_step(self, iteration, *, metrics_inputs, phase_seconds):
            self.recorded = metrics_inputs
        def flush_step(self, elapsed_seconds, megatron_tflops_per_gpu):
            self.logged_tflops = megatron_tflops_per_gpu

    dataset, _ = make_dataset(monkeypatch, ga=1)
    telemetry = Telemetry()
    cb = ActionTrainCallback(dataset._runtime, tmp_path, None, telemetry=telemetry)
    cb._record_telemetry(dataset._runtime.loader, 1, 1., 1., [])
    assert telemetry.recorded['useful_flops'] == 0
    assert telemetry.recorded['flop_breakdown'] == {}
    assert telemetry.recorded['mfu_coefficients'] is None
    assert telemetry.recorded['extra_metrics']['mfu/incomplete'] == 1
    cb.on_log(SimpleNamespace(elapsed_time_per_iteration=1., throughput=123.))
    assert telemetry.logged_tflops is None
    dataset._runtime.close()

    legacy = Telemetry()
    cb = ActionTrainCallback(SimpleNamespace(update_buffer=None), tmp_path, None, telemetry=legacy)
    cb.on_log(SimpleNamespace(elapsed_time_per_iteration=1., throughput=123.))
    assert legacy.logged_tflops == 123.


def _router_model(monkeypatch, *, trunk_layers=48):
    from megatron.core.transformer.moe import router

    class FakeRouter(torch.nn.Module):
        def __init__(self, number):
            super().__init__()
            self.layer_number = number
            self.topk = 2
            self.config = SimpleNamespace(moe_pad_expert_input_to_capacity=False, num_moe_experts=3)

        def forward(self, assignments):
            return None, assignments

    def stack(count):
        module = torch.nn.Module()
        module.decoder = torch.nn.Module()
        module.decoder.layers = torch.nn.ModuleList()
        for index in range(count):
            layer = torch.nn.Module()
            layer.mlp = torch.nn.Module()
            layer.mlp.router = FakeRouter(index + 1)
            module.decoder.layers.append(layer)
        return module

    monkeypatch.setattr(router, 'TopKRouter', FakeRouter)
    model = torch.nn.Module()
    model.language_model = stack(trunk_layers)
    model.mtp = stack(1)  # Both trunk.0 and mtp.0 have native layer_number=1.
    return model


def test_flash_router_names_and_useful_counts_exclude_padding_and_mtp_tail(monkeypatch, tmp_path, gloo):
    from megatron.core.activation_policy.recompute.checkpointing import activation_recompute_context
    import json

    dataset, buffer = make_dataset(monkeypatch)
    model = _router_model(monkeypatch)
    ctx = context()
    ctx.model = [model]
    cb = ActionTrainCallback(dataset._runtime, tmp_path, None, text_only=False, router_metrics_interval=1)
    cb.on_train_start(ctx)
    cb.on_train_step_start(ctx)
    assignments = torch.tensor([[True, True, False]] * 5)
    routers = [layer.mlp.router for layer in model.language_model.decoder.layers]
    routers.append(model.mtp.decoder.layers[0].mlp.router)
    for _ in range(3):
        next(buffer)
        for router in routers:
            router(assignments)
            with activation_recompute_context():
                router(assignments)
    cb.on_train_step_end(ctx)
    rows = [json.loads(line) for line in cb.router_trace.read_text().splitlines()]
    assert len(rows) == 1 and len(rows[0]['layers']) == 49
    assert [row['layer'] for row in rows[0]['layers']] == [*(f'trunk.{i}' for i in range(48)), 'mtp.0']
    for row in rows[0]['layers']:
        assert row['tokens'] == 15 and row['actual_assignments'] == 30
        assert row['expert_counts'] == [15, 15, 0] and row['omitted_assignments'] == 0
        useful = 9 if row['layer'] == 'mtp.0' else 12
        assert row['useful_tokens'] == useful and row['useful_assignments'] == 2 * useful
        assert row['invalid_token_rows'] == 0
    dataset._runtime.close()


def test_flash_router_registration_rejects_missing_layer(monkeypatch, tmp_path, gloo):
    dataset, _ = make_dataset(monkeypatch)
    ctx = context()
    ctx.model = [_router_model(monkeypatch, trunk_layers=47)]
    cb = ActionTrainCallback(dataset._runtime, tmp_path, None, router_metrics_interval=1)
    with pytest.raises(RuntimeError, match='all 48 trunk layers'):
        cb.on_train_start(ctx)
    dataset._runtime.close()


@pytest.mark.parametrize('dtype', [torch.int32, torch.int64])
def test_flash_router_accepts_valid_compact_indices(monkeypatch, tmp_path, gloo, dtype):
    import json

    dataset, buffer = make_dataset(monkeypatch, ga=1)
    model = _router_model(monkeypatch)
    ctx = context()
    ctx.model = [model]
    cb = ActionTrainCallback(dataset._runtime, tmp_path, None, router_metrics_interval=1)
    cb.on_train_start(ctx)
    cb.on_train_step_start(ctx)
    next(buffer)
    indices = torch.tensor([[0, 2]] * 5, dtype=dtype)
    for layer in model.language_model.decoder.layers:
        layer.mlp.router(indices)
    model.mtp.decoder.layers[0].mlp.router(indices)
    cb.on_train_step_end(ctx)
    rows = json.loads(cb.router_trace.read_text())['layers']
    assert all(row['expert_counts'] == [5, 0, 5] and row['invalid_token_rows'] == 0 for row in rows)
    dataset._runtime.close()


def test_flash_router_rejects_dropped_assignment_without_committing(monkeypatch, tmp_path, gloo):
    dataset, buffer = make_dataset(monkeypatch, ga=1)
    model = _router_model(monkeypatch)
    ctx = context()
    ctx.model = [model]
    cb = ActionTrainCallback(dataset._runtime, tmp_path, None, router_metrics_interval=1)
    cb.on_train_start(ctx)
    cb.on_train_step_start(ctx)
    next(buffer)
    valid = torch.tensor([[True, True, False]] * 5)
    dropped = valid.clone()
    dropped[0, 1] = False
    for layer in model.language_model.decoder.layers:
        layer.mlp.router(valid)
    model.mtp.decoder.layers[0].mlp.router(dropped)
    with pytest.raises(RuntimeError, match='omitted expert assignments'):
        cb.on_train_step_end(ctx)
    assert dataset._runtime.loader.iteration == 0


@pytest.mark.parametrize('kind', ['cancelled_boolean_errors', 'duplicate_expert', 'out_of_range_expert'])
def test_flash_router_rejects_invalid_per_token_assignments(monkeypatch, tmp_path, gloo, kind):
    dataset, buffer = make_dataset(monkeypatch, ga=1)
    model = _router_model(monkeypatch)
    ctx = context()
    ctx.model = [model]
    cb = ActionTrainCallback(dataset._runtime, tmp_path, None, router_metrics_interval=1)
    cb.on_train_start(ctx)
    cb.on_train_step_start(ctx)
    next(buffer)
    valid = torch.tensor([[True, True, False]] * 5)
    for layer in model.language_model.decoder.layers:
        layer.mlp.router(valid)
    if kind == 'cancelled_boolean_errors':
        # Both positions are real and not the MTP segment tail. The aggregate
        # and useful assignment totals remain unchanged despite two bad rows.
        bad = valid.clone()
        bad[0] = torch.tensor([True, False, False])
        bad[1] = torch.tensor([True, True, True])
    else:
        bad = torch.tensor([[0, 1]] * 5)
        bad[0, 1] = 0 if kind == 'duplicate_expert' else 3
    model.mtp.decoder.layers[0].mlp.router(bad)
    with pytest.raises(RuntimeError, match='omitted expert assignments or produced invalid per-token routing'):
        cb.on_train_step_end(ctx)
    assert dataset._runtime.loader.iteration == 0
    dataset._runtime.close()


def test_auxiliary_reports_follow_staged_batches_and_enter_trace(monkeypatch, tmp_path, gloo):
    import json
    from qwen_sft.megatron.flash_next.update_batch import batch_loss_counts

    dataset, buffer = make_dataset(monkeypatch)
    auxiliary = [{'stale': True}]
    cb = ActionTrainCallback(dataset._runtime, tmp_path, None, auxiliary_reports=auxiliary)
    ctx = context()
    cb.on_train_start(ctx)
    cb.on_train_step_start(ctx)
    assert auxiliary == []
    for i in range(3):
        batch = next(buffer)
        counts = batch_loss_counts(batch)
        auxiliary.append({'mtp_sum': torch.tensor(i + 0.5), 'mtp_tokens': counts.mtp,
                          'qsa_sums': tuple(torch.tensor(i + j / 10) for j in range(13)),
                          'qsa_queries': counts.qsa})
    cb.on_train_step_end(ctx)
    records = [json.loads(line) for line in cb.trace.read_text().splitlines()]
    assert len(records) == 3
    for i, record in enumerate(records):
        assert record['mtp_loss_sum'] == pytest.approx(i + 0.5)
        assert record['mtp_loss_tokens'] == 3
        assert record['qsa_loss_sums'] == pytest.approx([i + j / 10 for j in range(13)])
        assert record['qsa_loss_queries'] == [1] * 12 + [0]
    assert dataset._runtime.loader.iteration == 1
    dataset._runtime.close()


@pytest.mark.parametrize('invalid', ['missing', 'count', 'nan'])
def test_bad_auxiliary_report_cannot_commit(monkeypatch, tmp_path, gloo, invalid):
    from qwen_sft.megatron.flash_next.update_batch import batch_loss_counts

    dataset, buffer = make_dataset(monkeypatch, ga=1)
    auxiliary = []
    cb = ActionTrainCallback(dataset._runtime, tmp_path, None, auxiliary_reports=auxiliary)
    ctx = context()
    cb.on_train_start(ctx)
    cb.on_train_step_start(ctx)
    batch = next(buffer)
    counts = batch_loss_counts(batch)
    entry = {'mtp_sum': torch.tensor(1.), 'mtp_tokens': counts.mtp,
             'qsa_sums': tuple(torch.tensor(0.) for _ in range(13)), 'qsa_queries': counts.qsa}
    if invalid == 'count':
        entry['mtp_tokens'] += 1
    elif invalid == 'nan':
        entry['mtp_sum'] = torch.tensor(float('nan'))
    if invalid != 'missing':
        auxiliary.append(entry)
    with pytest.raises(RuntimeError, match='Auxiliary|auxiliary'):
        cb.on_train_step_end(ctx)
    assert dataset._runtime.loader.iteration == 0


def test_opt_in_runtime_audit_commits_only_finished_step(monkeypatch, tmp_path, gloo):
    import json
    from qwen_sft.megatron.flash_next.update_batch import batch_loss_counts

    sync = []
    monkeypatch.setattr(torch.cuda, 'synchronize', lambda: sync.append(True))
    dataset, buffer = make_dataset(monkeypatch, ga=1)
    cb = ActionTrainCallback(dataset._runtime, tmp_path, None, flash_mfu_interval=1)
    ctx = context()
    cb.on_train_start(ctx)
    cb.on_train_step_start(ctx)
    batch = next(buffer)
    counts = batch_loss_counts(batch)
    output = SimpleNamespace(ce=torch.ones((1, 5)), mtp=torch.ones((1, 5)), qsa_queries=counts.qsa)
    dataset._runtime.flash_mfu_audit.observe(batch, output)
    cb.on_train_step_end(ctx)
    paths = list((tmp_path / 'flash_mfu_runtime' / 'iter_0000001').glob('rank_*.json'))
    assert len(paths) == 1 and sync == [True, True]
    payload = json.loads(paths[0].read_text())
    assert payload['status'] == 'INCOMPLETE' and payload['microbatches'][0]['nonpadding_tokens'] == 4
    assert payload['microbatches'][0]['global_id'] == 0
    assert dataset._runtime.loader.iteration == 1
    dataset._runtime.close()
