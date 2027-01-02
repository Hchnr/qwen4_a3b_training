"""No-save plus sampled timing must fail closed on rank and callback failures."""

from datetime import timedelta
import json
import os
from pathlib import Path
import signal
import sys
import time
from types import SimpleNamespace as S

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from megatron.training.callbacks import Callback, CallbackManager
from qwen_sft.megatron.flash_next.memory_diagnostic import MemoryDiagnostic, forbid_checkpoint_publication
from qwen_sft.megatron.flash_next.mfu_window import (
    DistributedCoordinatorWindow, WindowCallbacks, install_window_callbacks,
)


def policy_config(out, stop=60):
    policy = MemoryDiagnostic(output=out, init=out.parent / 'init', proof=out.parent / 'proof',
                              stop_step=stop, local_output=True)
    settings = S(model=S(is_flash_next=True, freeze_ngram_embeddings=True),
                 parallel=S(megatron_fsdp=True),
                 train=S(optimizer_cpu_offload=True, cpu_optimizer_bucket_bytes=1024,
                         flash_streaming_dcp=False))
    cfg = S(data=S(dataset=S(settings=settings)), checkpoint=S(save=None, load=None),
            train=S(exit_interval=stop))
    return policy, cfg


class Action(Callback):
    def __init__(self, out, rank=0, mode='ok'):
        self.out, self.rank, self.mode = out, rank, mode
        self.memory_diagnostic, self.flash_mfu_interval = True, 1
        self.runtime = S(loader=S(dp_size=16, dp_rank=rank))
        self.committed, self.events = [], []

    def on_train_step_start(self, ctx):
        self.events.append(('start', ctx.train_state.iteration + 1, time.monotonic_ns()))

    def on_train_step_end(self, ctx):
        iteration = ctx.train_state.iteration + 1
        if self.rank == 1 and self.mode == 'callback_failure' and iteration == 13:
            raise RuntimeError('injected action callback failure')
        if self.rank == 1 and self.mode == 'post_window_failure' and iteration == 55:
            raise RuntimeError('injected callback failure after measured window')
        if self.rank == 1 and self.mode == 'rank_loss' and iteration == 13:
            os.kill(os.getpid(), signal.SIGKILL)
        self.committed.append(iteration)
        self.events.append(('end', iteration, time.monotonic_ns()))

    def on_checkpoint_saved(self, ctx):
        raise RuntimeError('memory diagnostic forbids checkpoint completion')

    def on_train_end(self, ctx):
        if self.rank == 1 and self.mode == 'train_end_failure':
            raise RuntimeError('injected train-end callback failure')
        self.events.append(('train_end', ctx.train_state.iteration, time.monotonic_ns()))


def setup_manager(out, *, action=None):
    action = action or Action(out)
    window = WindowCallbacks(action, first=1, last=50, out=out, session='s1', diagnostic_stop_step=60)
    return action, window, install_window_callbacks(action, window, CallbackManager)


def test_real_pinned_manager_order_and_runtime_guard(tmp_path):
    action, window, manager = setup_manager(tmp_path)
    policy, cfg = policy_config(tmp_path)
    policy.validate_runtime(cfg, manager)
    assert manager.list_callbacks('on_train_step_start') == [window.before_step, action.on_train_step_start]
    assert manager.list_callbacks('on_train_step_end') == [action.on_train_step_end, window.after_step]
    assert manager.list_callbacks('on_train_end') == [action.on_train_end, window.after_train]
    with pytest.raises(RuntimeError, match='forbids checkpoint'):
        manager.callback_context.durable_iteration = 1
        manager.trigger('on_checkpoint_saved')


@pytest.mark.parametrize('case', ['extra_hook', 'reorder', 'wrong_output', 'interval',
                                  'too_short', 'no_local', 'bad_save', 'different_window'])
def test_diagnostic_combination_rejects_unsafe_runtime(tmp_path, case):
    action, window, manager = setup_manager(tmp_path)
    policy, cfg = policy_config(tmp_path)
    if case == 'extra_hook':
        manager.register('on_train_end', lambda ctx: None)
    elif case == 'reorder':
        manager._callbacks['on_train_step_end'].reverse()
    elif case == 'wrong_output':
        action.out = tmp_path / 'other'
    elif case == 'interval':
        action.flash_mfu_interval = 0
    elif case == 'too_short':
        policy = MemoryDiagnostic(output=tmp_path, init=tmp_path, proof=tmp_path, stop_step=50, local_output=True)
        cfg.train.exit_interval = 50
    elif case == 'no_local':
        policy = MemoryDiagnostic(output=tmp_path, init=tmp_path, proof=tmp_path, stop_step=60, local_output=False)
    elif case == 'bad_save':
        cfg.checkpoint.save = 'checkpoints'
    else:
        window.diagnostic_stop_step = 59
    with pytest.raises(ValueError):
        policy.validate_runtime(cfg, manager)


def test_cli_binds_window_and_sampling_to_local_world_snapshot(tmp_path, monkeypatch):
    from qwen_sft import train
    from qwen_sft.config import load_run_settings

    config = Path(__file__).resolve().parents[2] / 'configs/run/flash_next_16gpu_2k_frozen_engram_bucketed_diagnostic.toml'
    settings = load_run_settings(config)
    init, proof, out = tmp_path / 'init', tmp_path / 'proof', tmp_path / 'out'
    init.mkdir(); proof.write_text('{}')
    argv = ['train', '--config', str(config), '--out', str(out), '--init', str(init),
            '--import-proof', str(proof), '--no-checkpoint', '--memory-diagnostic',
            '--diagnostic-local-output', '--stop-after-step', '60']
    monkeypatch.setattr(sys, 'argv', argv)
    for key, value in {'RANK': '0', 'WORLD_SIZE': '16', 'LOCAL_RANK': '0', 'LOCAL_WORLD_SIZE': '8',
                       'QWEN_FLASH_MFU_WINDOW': '5:54', 'QWEN_FLASH_MFU_SESSION': 's1',
                       'QWEN_FLASH_MFU_INTERVAL': '1'}.items():
        monkeypatch.setenv(key, value)
    monkeypatch.setattr(train, 'load_run_settings', lambda *_: settings)
    snapshot = {}
    monkeypatch.setattr(train, '_run_snapshot', lambda *_: snapshot)
    def reached():
        raise RuntimeError('reached native preflight')
    monkeypatch.setattr(train, '_verify_megatron', reached)
    with pytest.raises(RuntimeError, match='reached native preflight'):
        train.main()
    assert snapshot['diagnostic_output_mode'] == 'node-local'
    assert snapshot['diagnostic_mfu'] == {'window': [5, 54], 'session': 's1', 'interval': 1}
    monkeypatch.setenv('QWEN_FLASH_MFU_WINDOW', '11:60')
    with pytest.raises(ValueError, match='following step'):
        train.main()
    monkeypatch.setenv('QWEN_FLASH_MFU_WINDOW', '5:54')
    monkeypatch.setenv('QWEN_FLASH_MFU_INTERVAL', '2')
    with pytest.raises(ValueError, match='per-step sampling'):
        train.main()


def test_no_checkpoint_entrypoints_remain_blocked_with_timed_manager(tmp_path):
    action, _, manager = setup_manager(tmp_path)
    policy, cfg = policy_config(tmp_path)
    policy.validate_runtime(cfg, manager)
    def save():
        return 'unpatched'
    training = S(save_checkpoint=save, save_checkpoint_and_time=save, save_grads=save,
                 save_activations=save, save_tokens_per_expert=save, save_dgrads=save)
    dcp = S(save=save, save_state_dict=save)
    callbacks_module = S(publish_completion=save)
    with forbid_checkpoint_publication(training, dcp, callbacks_module):
        for fn in (training.save_checkpoint, training.save_checkpoint_and_time, training.save_grads,
                   training.save_activations, training.save_tokens_per_expert, training.save_dgrads,
                   dcp.save, dcp.save_state_dict, callbacks_module.publish_completion):
            with pytest.raises(RuntimeError, match='forbids checkpoint'):
                fn()
        with pytest.raises(RuntimeError, match='forbids checkpoint'):
            manager.trigger('on_checkpoint_saved')
    assert training.save_checkpoint() == dcp.save() == callbacks_module.publish_completion() == 'unpatched'


def test_real_cli_constructs_guarded_pinned_manager(tmp_path, monkeypatch):
    import torch
    from qwen_sft import train
    from qwen_sft.config import load_run_settings
    import qwen_sft.megatron.recipe as recipe
    import qwen_sft.megatron.fsdp as fsdp
    import qwen_sft.telemetry as telemetry

    config = Path(__file__).resolve().parents[2] / 'configs/run/flash_next_16gpu_2k_frozen_engram_bucketed_diagnostic.toml'
    settings = load_run_settings(config)
    init, proof, out = tmp_path / 'init', tmp_path / 'proof', tmp_path / 'out'
    init.mkdir(); proof.write_text('{}')
    monkeypatch.setattr(sys, 'argv', ['train', '--config', str(config), '--out', str(out), '--init', str(init),
        '--import-proof', str(proof), '--no-checkpoint', '--memory-diagnostic', '--diagnostic-local-output',
        '--stop-after-step', '60'])
    for key, value in {'RANK': '0', 'WORLD_SIZE': '16', 'LOCAL_RANK': '0', 'LOCAL_WORLD_SIZE': '8',
                       'QWEN_FLASH_MFU_WINDOW': '5:54', 'QWEN_FLASH_MFU_SESSION': 's1',
                       'QWEN_FLASH_MFU_INTERVAL': '1'}.items():
        monkeypatch.setenv(key, value)
    runtime = S(close=lambda: None)
    cfg = S(data=S(dataset=S(settings=settings, _runtime=runtime)),
            checkpoint=S(save='disabled-before-run', load=None), train=S(exit_interval=60),
            model=S(pre_wrap_hooks=[]), to_dict=lambda: {'mode': 'test'})
    monkeypatch.setattr(train, '_verify_megatron', lambda: Path('/verified-mock'))
    monkeypatch.setattr(train, '_run_snapshot', lambda *_: {'source': 'test'})
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: True)
    monkeypatch.setattr(recipe, 'build_recipe', lambda *a, **k: cfg)
    monkeypatch.setattr(telemetry, 'TrainingTelemetry', lambda *a, **k: S(enabled=False, close=lambda *, state: None))
    seen = []
    def fake_pretrain(actual, forward_step, *, callbacks):
        policy = actual.data.dataset._runtime._memory_diagnostic
        policy.validate_runtime(actual, callbacks)
        assert actual.checkpoint.save is None and actual.checkpoint.load is None
        assert callbacks.list_callbacks('on_train_step_start')[0].__self__.first == 5
        assert callbacks.list_callbacks('on_train_end')[-1].__self__.diagnostic_stop_step == 60
        assert cfg.model.pre_wrap_hooks[0].keywords['snapshot']['diagnostic_mfu'] == {
            'window': [5, 54], 'session': 's1', 'interval': 1}
        with pytest.raises(RuntimeError, match='forbids checkpoint'):
            callbacks.trigger('on_checkpoint_saved')
        seen.append(True)
    monkeypatch.setattr(fsdp, 'pretrain_fsdp', fake_pretrain)
    train.main()
    assert seen == [True] and (out / 'DIAGNOSTIC_NOT_RESUMABLE').is_file()
    assert not (out / 'checkpoints').exists()


def _worker(rank, rendezvous, root, mode):
    dist.init_process_group('gloo', init_method=f'file://{rendezvous}', rank=rank, world_size=2,
                            timeout=timedelta(seconds=8))
    out = Path(root) / f'node{rank}'
    out.mkdir()
    action, window, manager = setup_manager(out, action=Action(out, rank=rank, mode=mode))
    policy, cfg = policy_config(out)
    policy.validate_runtime(cfg, manager)
    window.timer = DistributedCoordinatorWindow(first=1, last=50,
        output=out / 'flash_mfu_window/s1', session='s1', sync=lambda: None,
        defer_close=True, defer_publication=True)
    status = {'rank': rank, 'mode': mode}
    try:
        ctx = manager.callback_context
        for iteration in range(1, 61):
            ctx.train_state = S(iteration=iteration - 1)
            ctx.skipped_iter = mode == 'skipped' and rank == 1 and iteration == 13
            manager.trigger('on_train_step_start')
            manager.trigger('on_train_step_end')
            if iteration == 50:
                assert not (out / 'flash_mfu_window/s1/candidate.json').exists()
            if iteration == 55:
                assert not (out / 'flash_mfu_window/s1/candidate.json').exists()
        ctx.train_state = S(iteration=60)
        manager.trigger('on_train_end')
        status.update(state='ok', committed=action.committed, events=action.events)
    except Exception as exc:
        status.update(state='error', error=f'{type(exc).__name__}: {exc}', committed=action.committed)
    finally:
        (Path(root) / f'status{rank}.json').write_text(json.dumps(status))
        dist.destroy_process_group()


@pytest.mark.parametrize('mode', ['ok', 'callback_failure', 'post_window_failure',
                                  'train_end_failure', 'skipped', 'rank_loss'])
def test_real_manager_gloo_failure_never_publishes_result(tmp_path, mode):
    root = tmp_path / mode
    root.mkdir()
    processes = [mp.Process(target=_worker, args=(rank, str(root/'rdzv'), str(root), mode)) for rank in range(2)]
    for proc in processes:
        proc.start()
    for proc in processes:
        proc.join(20)
    for proc in processes:
        if proc.is_alive():
            proc.terminate(); proc.join(3)
            pytest.fail('distributed timing test did not exit')
    candidate = root / 'node0/flash_mfu_window/s1/candidate.json'
    assert not list(root.rglob('result.json'))
    if mode == 'ok':
        assert [p.exitcode for p in processes] == [0, 0]
        records = [json.loads((root / f'status{rank}.json').read_text()) for rank in range(2)]
        assert all(r['state'] == 'ok' and r['committed'] == list(range(1, 61)) for r in records)
        result = json.loads(candidate.read_text())
        assert result['status'] == 'PROVISIONAL_REQUIRES_ZERO_LAUNCHER_EXIT_AND_16_RANK_TRACES'
        events = [event for record in records for event in record['events']]
        assert result['coordinator_start_ns'] <= min(t for k, i, t in events if k == 'start' and i == 1)
        assert result['coordinator_end_ns'] >= max(t for k, i, t in events if k == 'end' and i == 50)
    else:
        assert not candidate.exists()
        if mode == 'rank_loss':
            assert processes[1].exitcode == -signal.SIGKILL
        else:
            records = [json.loads((root / f'status{rank}.json').read_text()) for rank in range(2)]
            assert any(r['state'] == 'error' for r in records)


class TinySampledAction(Action):
    def __init__(self, out, rank, ga):
        from qwen_sft.megatron.flash_next.mfu_runtime import FlashRuntimeAudit
        super().__init__(out, rank)
        self.ga = ga
        self.audit = FlashRuntimeAudit(out, 1, rank=rank, world_size=2, dp_rank=rank, dp_size=2,
                                       synchronize=lambda: None)

    def on_train_step_start(self, ctx):
        self.audit.begin(ctx.train_state.iteration + 1)
        super().on_train_step_start(ctx)

    def on_train_step_end(self, ctx):
        iteration = ctx.train_state.iteration + 1
        self.audit.end()
        records = [S(to_record=lambda slot=slot: {'global_id': (iteration - 1) * self.ga + slot,
                                                   'sequence_length': 4, 'supervised_tokens': 3})
                   for slot in range(self.ga)]
        self.audit.commit(records, None)
        super().on_train_step_end(ctx)


def _tiny_worker(rank, rendezvous, root, ga):
    from contextlib import nullcontext
    import hashlib
    dist.init_process_group('gloo', init_method=f'file://{rendezvous}', rank=rank, world_size=2,
                            timeout=timedelta(seconds=15))
    out = Path(root) / f'node{rank}'
    out.mkdir()
    (out / 'DIAGNOSTIC_NOT_RESUMABLE').write_text('test diagnostic only\n')
    action, window, manager = setup_manager(out, action=TinySampledAction(out, rank, ga))
    policy, cfg = policy_config(out)
    policy.validate_runtime(cfg, manager)
    window.timer = DistributedCoordinatorWindow(first=1, last=50, output=out/'flash_mfu_window/s1',
        session='s1', sync=lambda: None, defer_close=True, defer_publication=True)
    torch.manual_seed(101)
    model = torch.nn.parallel.DistributedDataParallel(
        torch.nn.Sequential(torch.nn.Linear(4, 4), torch.nn.SiLU(), torch.nn.Linear(4, 1)).to(torch.bfloat16))
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    batch = S(input_ids=torch.tensor([[1, 2, 3, 4, 0, 0]]),
              loss_mask=torch.tensor([[0, 1, 1, 1, 0, 0]]),
              lengths=S(physical=4), segment_lengths=(4, 2), pixel_values=torch.ones((4, 8)),
              image_grid_thw=torch.tensor([[1, 2, 2]]))
    status = {'rank': rank}
    try:
        ctx = manager.callback_context
        for iteration in range(1, 61):
            ctx.train_state, ctx.skipped_iter = S(iteration=iteration - 1), False
            manager.trigger('on_train_step_start')
            optimizer.zero_grad(set_to_none=True)
            for microbatch in range(ga):
                sync = model.no_sync() if microbatch < ga - 1 else nullcontext()
                with sync:
                    x = torch.full((1, 6, 4), (rank + iteration % 3 + microbatch + 1) / 4, dtype=torch.bfloat16)
                    logits = model(x).squeeze(-1)
                    output = S(ce=logits, mtp=logits, qsa_queries=(1,) * 12 + (0,))
                    action.audit.observe(batch, output)
                    (logits.float().square().mean() / ga).backward()
            optimizer.step()
            manager.trigger('on_train_step_end')
        ctx.train_state = S(iteration=60)
        manager.trigger('on_train_end')
        digest = hashlib.sha256()
        for parameter in model.module.parameters():
            digest.update(parameter.detach().contiguous().view(torch.uint8).numpy().tobytes())
        status.update(state='ok', model_sha256=digest.hexdigest(), committed=action.committed)
    except Exception as exc:
        status.update(state='error', error=f'{type(exc).__name__}: {exc}')
    finally:
        (Path(root) / f'tiny-status{rank}.json').write_text(json.dumps(status))
        dist.destroy_process_group()


@pytest.mark.parametrize('ga', [1, 3])
def test_gloo_tiny_bf16_real_updates_with_window_and_runtime_sampling(tmp_path, ga):
    from qwen_sft.megatron.flash_next.mfu_runtime import aggregate_rank_records
    root = tmp_path / 'tiny'; root.mkdir()
    processes = [mp.Process(target=_tiny_worker, args=(rank, str(root/'rdzv'), str(root), ga)) for rank in range(2)]
    for process in processes:
        process.start()
    for process in processes:
        process.join(30)
    for process in processes:
        if process.is_alive():
            process.terminate(); process.join(3)
            pytest.fail('tiny distributed training did not exit')
    assert [p.exitcode for p in processes] == [0, 0]
    states = [json.loads((root/f'tiny-status{rank}.json').read_text()) for rank in range(2)]
    assert all(s['state'] == 'ok' and s['committed'] == list(range(1, 61)) for s in states), states
    assert states[0]['model_sha256'] == states[1]['model_sha256']
    assert (root/'node0/flash_mfu_window/s1/candidate.json').is_file()
    assert not list(root.rglob('result.json')) and not list(root.rglob('*.distcp'))
    records = []
    for rank in range(2):
        for iteration in range(1, 61):
            matches = list((root/f'node{rank}/flash_mfu_runtime/iter_{iteration:07d}').glob(f'rank_{rank:05d}_*.json'))
            assert len(matches) == 1
            if iteration == 50:
                records.append(json.loads(matches[0].read_text()))
    combined = aggregate_rank_records(records, iteration=50, world_size=2)
    assert combined['status'] == 'INCOMPLETE' and combined['mfu'] is None
    assert combined['tokens']['nonpadding_tokens'] == 8 * ga
