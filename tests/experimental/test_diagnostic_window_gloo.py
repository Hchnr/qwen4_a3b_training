"""CPU-only experimental harness; pinned Manager, fake Action, two Gloo ranks.

Run with PINNED_CALLBACKS=/absolute/path/to/pinned/callbacks.py and PYTHONPATH=src.
The separate output directories simulate local nodes, not actual mount isolation.
"""
import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile
import types
from datetime import timedelta

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from qwen_sft.megatron.flash_next import mfu_window as window_mod
from qwen_sft.megatron.flash_next.memory_diagnostic import MemoryDiagnostic, forbid_checkpoint_publication


def load_pinned_and_fake_action():
    for name in ('megatron', 'megatron.training'):
        if name not in sys.modules:
            module = types.ModuleType(name)
            module.__path__ = []
            sys.modules[name] = module
    name = 'megatron.training.callbacks'
    spec = importlib.util.spec_from_file_location(name, os.environ['PINNED_CALLBACKS'])
    pinned = importlib.util.module_from_spec(spec)
    sys.modules[name] = pinned
    spec.loader.exec_module(pinned)
    fake = types.ModuleType('qwen_sft.megatron.callbacks')

    class Action(pinned.Callback):
        def __init__(self, out, rank, fail):
            self.out = Path(out)
            self.memory_diagnostic = True
            self.runtime = types.SimpleNamespace(loader=types.SimpleNamespace(dp_size=16, dp_rank=rank))
            self.rank, self.fail = rank, fail
            self.events = []

        def on_train_step_start(self, ctx):
            self.events.append(('action_start', ctx.train_state.iteration + 1))

        def on_train_step_end(self, ctx):
            step = ctx.train_state.iteration + 1
            if (self.fail == 'error' and step == 13) or ctx.skipped_iter:
                raise RuntimeError('injected skipped or failed update')
            self.events.append(('trace_commit', step))
            with (self.out / f'rank_{self.rank}.trace').open('a') as stream:
                stream.write(f'{step}\n')

        def on_checkpoint_saved(self, ctx):
            raise RuntimeError('memory diagnostic forbids checkpoint completion')

    fake.ActionTrainCallback = Action
    sys.modules[fake.__name__] = fake
    return pinned, Action


def worker(rank, root, mode):
    root = Path(root)
    output = root / f'node{rank}'
    output.mkdir()
    pinned, Action = load_pinned_and_fake_action()
    dist.init_process_group('gloo', init_method=f'file://{root / "rdzv"}', rank=rank,
                            world_size=2, timeout=timedelta(seconds=4))
    real_world_size = dist.get_world_size
    # Only the harness emulates the production WORLD16 loader admission check;
    # the actual coordinator and collectives still use the real 2-rank group.
    dist.get_world_size = lambda group=None: 16 if group is None else real_world_size(group)
    torch.cuda.synchronize = lambda: None
    status = {'rank': rank}
    try:
        session = 'other' if mode == 'disagree' and rank == 1 else 'trial'
        action = Action(output, rank, mode if mode == 'error' and rank == 1 else None)
        class InstrumentedTimer(window_mod.DistributedCoordinatorWindow):
            def begin_step(self, iteration):
                action.events.append(('window_begin', iteration))
                return super().begin_step(iteration)

            def end_step(self, iteration, *, successful):
                action.events.append(('window_end', iteration))
                return super().end_step(iteration, successful=successful)

        def factory(**kwargs):
            return InstrumentedTimer(group=dist.group.WORLD, **kwargs)
        win = window_mod.WindowCallbacks(action, first=1, last=50, out=output, session=session)
        win.diagnostic_timing = True
        manager = window_mod.install_window_callbacks(action, win, pinned.CallbackManager)
        settings = types.SimpleNamespace(model=types.SimpleNamespace(is_flash_next=True, freeze_ngram_embeddings=True),
            parallel=types.SimpleNamespace(megatron_fsdp=True),
            train=types.SimpleNamespace(optimizer_cpu_offload=True, cpu_optimizer_bucket_bytes=1024,
                                        flash_streaming_dcp=False))
        config = types.SimpleNamespace(checkpoint=types.SimpleNamespace(), train=types.SimpleNamespace(exit_interval=60),
            data=types.SimpleNamespace(dataset=types.SimpleNamespace(settings=settings)))
        policy = MemoryDiagnostic(output=output, init=root, proof=root, stop_step=60, local_output=True,
                                  timing=True, timing_spec=(1, 50, session))
        policy.validate_runtime(config, manager)
        for key in ('save', 'load', 'ckpt_convert_format', 'ckpt_convert_save',
                    'non_persistent_save_interval', 'save_params_interval', 'save_activations_interval',
                    'save_tokens_per_expert_interval', 'save_wgrads_interval', 'save_dgrads_interval'):
            setattr(config.checkpoint, key, '/forbidden')
            try:
                policy.validate_runtime(config, manager)
                raise AssertionError(f'{key} accepted')
            except ValueError:
                pass
            setattr(config.checkpoint, key, None)
        manager.register('on_log', lambda _: None)
        try:
            policy.validate_runtime(config, manager)
            raise AssertionError('extra callback accepted')
        except ValueError:
            pass
        try:
            action.on_checkpoint_saved(None)
            raise AssertionError('completion accepted')
        except RuntimeError:
            pass
        win.timer_factory = factory  # CPU harness only; runtime validation has already checked the production factory.
        manager = window_mod.install_window_callbacks(action, win, pinned.CallbackManager)
        if mode == 'collision' and rank == 0:
            (output / 'flash_mfu_window' / session).mkdir(parents=True)
        for i in range(1, 52 if mode != 'missing_next' else 51):
            manager.callback_context.train_state = types.SimpleNamespace(iteration=i - 1)
            manager.callback_context.skipped_iter = mode == 'skip' and rank == 1 and i == 13
            manager.trigger('on_train_step_start')
            manager.trigger('on_train_step_end')
        status['state'] = 'ok'
        status['events'] = action.events
    except Exception as exc:
        status.update(state='error', message=f'{type(exc).__name__}: {exc}')
    finally:
        dist.destroy_process_group()
        (root / f'status{rank}.json').write_text(json.dumps(status))


def run(mode):
    root = Path(tempfile.mkdtemp(prefix=f'diag-{mode}-'))
    mp.start_processes(worker, args=(str(root), mode), nprocs=2, join=True, start_method='fork')
    status = [json.loads((root / f'status{i}.json').read_text()) for i in range(2)]
    result = root / 'node0/flash_mfu_window/trial/result.json'
    assert not (root / 'node1/flash_mfu_window/trial/result.json').exists()
    assert not list(root.rglob('*completion*')) and not list(root.rglob('*checkpoint*'))
    if mode == 'success':
        assert all(s['state'] == 'ok' for s in status), status
        payload = json.loads(result.read_text())
        assert payload['completed_updates_per_rank'] == 50 and payload['mfu'] is None
        assert payload['mode'] == 'MEMORY_DIAGNOSTIC_NON_RESUMABLE'
        assert 'iterator hook is excluded' in payload['timing_boundary_note']
        for i in range(2):
            assert len((root / f'node{i}/rank_{i}.trace').read_text().splitlines()) == 51
            events = status[i]['events']
            assert events.index(['window_begin', 1]) < events.index(['action_start', 1])
            assert events.index(['trace_commit', 50]) < events.index(['window_end', 50])
            assert events.index(['window_end', 50]) < events.index(['window_begin', 51]) < events.index(['action_start', 51])
    else:
        assert not result.exists(), (mode, status)
        if mode != 'missing_next':
            assert all(s['state'] == 'error' for s in status), status
    print(json.dumps({'mode': mode, 'status': [s['state'] for s in status], 'root': str(root)}), flush=True)


def test_policy_admission():
    root = Path(tempfile.mkdtemp(prefix='diag-policy-', dir='/tmp'))
    init, proof = root / 'init', root / 'proof'
    init.mkdir()
    proof.write_text('{}')
    args = types.SimpleNamespace(no_checkpoint=True, init=init, resume=None, validate_config=False,
        stop_after_save=None, stop_after_step=60, import_proof=proof, out=root / 'out',
        diagnostic_local_output=True, memory_diagnostic_timing=True)
    settings = types.SimpleNamespace(model=types.SimpleNamespace(is_flash_next=True, freeze_ngram_embeddings=True),
        parallel=types.SimpleNamespace(megatron_fsdp=True, tp=1, pp=1, cp=1),
        train=types.SimpleNamespace(optimizer_cpu_offload=True, cpu_optimizer_bucket_bytes=1024,
            flash_streaming_dcp=False, precision='bf16', train_iters=60, router_metrics_interval=1))
    os.environ.update(RANK='0', LOCAL_RANK='0', LOCAL_WORLD_SIZE='2',
                      QWEN_FLASH_MFU_WINDOW='6:55', QWEN_FLASH_MFU_SESSION='unique')
    policy = MemoryDiagnostic.from_args(args, settings)
    assert policy.timing_spec == (6, 55, 'unique')
    for spec in ('11:60', '6:54', '12:60', 'bad'):
        os.environ['QWEN_FLASH_MFU_WINDOW'] = spec
        try:
            MemoryDiagnostic.from_args(args, settings)
            raise AssertionError(f'invalid window accepted: {spec}')
        except ValueError:
            pass
    os.environ['QWEN_FLASH_MFU_WINDOW'] = '6:55'
    args.diagnostic_local_output = False
    try:
        MemoryDiagnostic.from_args(args, settings)
        raise AssertionError('nonlocal timing accepted')
    except ValueError:
        pass
    args.diagnostic_local_output = True
    settings.train.router_metrics_interval = 2
    try:
        MemoryDiagnostic.from_args(args, settings)
        raise AssertionError('router sampling not enforced')
    except ValueError:
        pass
    print(json.dumps({'mode': 'policy_admission', 'state': 'ok'}), flush=True)


def test_default_cli_and_save_guards():
    from qwen_sft import train
    root = Path(tempfile.mkdtemp(prefix='diag-cli-', dir='/tmp'))
    init, proof = root / 'init', root / 'proof'
    init.mkdir()
    proof.write_text('{}')
    config = Path('configs/run/flash_next_16gpu_2k_frozen_engram_bucketed_diagnostic.toml').resolve()
    original = sys.argv
    sys.argv = ['train', '--config', str(config), '--out', str(root / 'out'), '--init', str(init),
                '--import-proof', str(proof), '--memory-diagnostic', '--no-checkpoint', '--stop-after-step', '60']
    try:
        try:
            train.main()
            raise AssertionError('default diagnostic accepted timing environment')
        except ValueError as exc:
            assert 'does not support MFU window' in str(exc), str(exc)
    finally:
        sys.argv = original
    make = lambda names: types.SimpleNamespace(**{name: (lambda: 'original') for name in names})
    t = make(('save_checkpoint', 'save_checkpoint_and_time', 'save_grads', 'save_activations',
              'save_tokens_per_expert', 'save_dgrads'))
    d = make(('save', 'save_state_dict'))
    c = make(('publish_completion',))
    with forbid_checkpoint_publication(t, d, c):
        for obj in (t, d, c):
            for fn in vars(obj).values():
                try:
                    fn()
                    raise AssertionError('save/completion accepted')
                except RuntimeError:
                    pass
    assert t.save_checkpoint() == d.save() == c.publish_completion() == 'original'
    print(json.dumps({'mode': 'default_cli_and_save_guards', 'state': 'ok'}), flush=True)


if __name__ == '__main__':
    test_policy_admission()
    test_default_cli_and_save_guards()
    for mode in ('success', 'missing_next', 'skip', 'error', 'disagree', 'collision'):
        run(mode)
