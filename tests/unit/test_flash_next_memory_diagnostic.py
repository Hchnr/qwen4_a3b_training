from pathlib import Path
from types import SimpleNamespace

import pytest

from qwen_sft.config import load_run_settings
from qwen_sft.megatron.flash_next.memory_diagnostic import MemoryDiagnostic, forbid_checkpoint_publication
from qwen_sft.megatron.flash_next.optimizer_progress import optimizer_progress_writer
from qwen_sft.train import parse_args

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / 'configs/run/flash_next_16gpu_2k_frozen_engram_bucketed.toml'


def _args(tmp_path):
    init = tmp_path / 'checked-init'
    init.mkdir()
    proof = tmp_path / 'proof.json'
    proof.write_text('{}')
    return parse_args(['--config', str(CONFIG), '--out', str(tmp_path / 'diagnostic'), '--init', str(init),
                       '--import-proof', str(proof), '--no-checkpoint', '--memory-diagnostic',
                       '--stop-after-step', '1'])


def test_policy_requires_explicit_fresh_diagnostic(tmp_path, monkeypatch):
    args = _args(tmp_path)
    settings = load_run_settings(CONFIG)
    policy = MemoryDiagnostic.from_args(args, settings)
    assert policy.output == (tmp_path / 'diagnostic').resolve()
    assert policy.stop_step == 1 and not policy.output.exists()
    for attr, invalid in [('no_checkpoint', False), ('resume', tmp_path), ('validate_config', True),
                          ('stop_after_save', 1), ('stop_after_step', 129), ('import_proof', None)]:
        old = getattr(args, attr)
        setattr(args, attr, invalid)
        with pytest.raises(ValueError): MemoryDiagnostic.from_args(args, settings)
        setattr(args, attr, old)
    args.out.mkdir()
    with pytest.raises(ValueError, match='new and disjoint'): MemoryDiagnostic.from_args(args, settings)
    monkeypatch.setenv('RANK', '1')
    # Rank zero may have created the shared output while this rank starts.
    assert MemoryDiagnostic.from_args(args, settings).output == args.out.resolve()


def test_policy_accepts_bounded_multistep_and_rejects_nonpositive(tmp_path):
    from dataclasses import replace

    args = _args(tmp_path)
    settings = load_run_settings(CONFIG)
    for step in (2, 60, 128):
        args.stop_after_step = step
        assert MemoryDiagnostic.from_args(args, settings).stop_step == step
    for step in (0, -1, 129, None, True):
        args.stop_after_step = step
        with pytest.raises(ValueError):
            MemoryDiagnostic.from_args(args, settings)
    args.stop_after_step = 60
    with pytest.raises(ValueError, match='frozen-Engram'):
        MemoryDiagnostic.from_args(args, replace(settings, train=replace(settings.train, flash_streaming_dcp=True)))


def test_local_output_requires_tmp_and_one_creator_per_node(tmp_path, monkeypatch):
    args = _args(tmp_path)
    settings = load_run_settings(CONFIG)
    args.diagnostic_local_output = True
    monkeypatch.setenv('LOCAL_WORLD_SIZE', '8')
    monkeypatch.setenv('RANK', '8')
    monkeypatch.setenv('LOCAL_RANK', '0')
    assert MemoryDiagnostic.from_args(args, settings).local_output
    args.out.mkdir()
    with pytest.raises(ValueError, match='new and disjoint'):
        MemoryDiagnostic.from_args(args, settings)
    monkeypatch.setenv('RANK', '9')
    monkeypatch.setenv('LOCAL_RANK', '1')
    assert MemoryDiagnostic.from_args(args, settings).local_output
    monkeypatch.setenv('LOCAL_RANK', '2')
    with pytest.raises(ValueError, match='consistent local rank'):
        MemoryDiagnostic.from_args(args, settings)


def test_local_world_identity_collectively_rejects_mismatch(tmp_path, monkeypatch):
    import copy
    import torch.distributed as dist
    from qwen_sft.megatron.flash_next import memory_diagnostic as module

    init = tmp_path / 'init'; init.mkdir()
    proof = tmp_path / 'proof'; proof.write_text('proof')
    monkeypatch.setenv('LOCAL_RANK', '0')
    monkeypatch.setenv('LOCAL_WORLD_SIZE', '1')
    monkeypatch.setattr(module.socket, 'gethostname', lambda: 'node0')
    monkeypatch.setattr(dist, 'get_rank', lambda: 0)
    monkeypatch.setattr(dist, 'get_world_size', lambda: 2)
    mismatch = [False]
    def gather(out, value):
        other = copy.deepcopy(value)
        other.update(rank=1, host='node1')
        if mismatch[0]: other['identity'] = 'different'
        out[:] = [value, other]
    monkeypatch.setattr(dist, 'all_gather_object', gather)
    models = [object()]
    kwargs = dict(snapshot={'fingerprint': 'x'}, init=init, proof=proof, output=tmp_path / 'out')
    assert module.verify_local_diagnostic_world(models, **kwargs) is models
    mismatch[0] = True
    with pytest.raises(RuntimeError, match='differ across WORLD'):
        module.verify_local_diagnostic_world(models, **kwargs)


def test_runtime_forbids_save_resume_conversion_and_unguarded_callback(tmp_path):
    args = _args(tmp_path)
    settings = load_run_settings(CONFIG)
    policy = MemoryDiagnostic.from_args(args, settings)
    checkpoint = SimpleNamespace(save=None, load=None, ckpt_convert_format=None)
    config = SimpleNamespace(checkpoint=checkpoint, train=SimpleNamespace(exit_interval=1),
                             data=SimpleNamespace(dataset=SimpleNamespace(settings=settings)))
    cb = SimpleNamespace(memory_diagnostic=True, out=policy.output)
    policy.validate_runtime(config, [cb])
    for key in ('save', 'load', 'ckpt_convert_format', 'ckpt_convert_save',
                'non_persistent_save_interval', 'save_params_interval', 'save_activations_interval',
                'save_tokens_per_expert_interval', 'save_wgrads_interval', 'save_dgrads_interval'):
        setattr(checkpoint, key, '/unexpected')
        with pytest.raises(ValueError, match='forbids checkpoint'): policy.validate_runtime(config, [cb])
        setattr(checkpoint, key, None)
    cb.memory_diagnostic = False
    with pytest.raises(ValueError, match='guarded training callback'): policy.validate_runtime(config, [cb])


def test_events_stay_under_diagnostic_output_without_checkpoint(tmp_path, monkeypatch):
    from qwen_sft.megatron.flash_next import optimizer_progress as progress
    monkeypatch.setattr(progress.dist, 'is_initialized', lambda: True)
    monkeypatch.setattr(progress.dist, 'get_rank', lambda: 3)
    out = tmp_path / 'diagnostic'
    out.mkdir()
    record = optimizer_progress_writer(None, diagnostic_output=out)
    record({'phase': 'test'})
    events = out / 'cpu_optimizer_events/rank_00003.jsonl'
    assert events.is_file() and '"phase":"test"' in events.read_text()
    assert sorted(p.relative_to(out).as_posix() for p in out.rglob('*') if p.is_file()) == [
        'cpu_optimizer_events/rank_00003.jsonl']
    with pytest.raises(ValueError): optimizer_progress_writer(out / 'checkpoints', diagnostic_output=out)
    with pytest.raises(ValueError): optimizer_progress_writer(None)


def test_save_entrypoints_and_completion_are_blocked_then_restored():
    def save(): return 'original'
    training = SimpleNamespace(save_checkpoint=save, save_checkpoint_and_time=save,
                               save_grads=save, save_activations=save, save_tokens_per_expert=save,
                               save_dgrads=save)
    dcp = SimpleNamespace(save=save, save_state_dict=save)
    callbacks = SimpleNamespace(publish_completion=save)
    with forbid_checkpoint_publication(training, dcp, callbacks):
        for fn in (training.save_checkpoint, training.save_checkpoint_and_time, training.save_grads,
                   training.save_activations, training.save_tokens_per_expert, training.save_dgrads, dcp.save,
                   dcp.save_state_dict, callbacks.publish_completion):
            with pytest.raises(RuntimeError, match='forbids checkpoint'): fn()
    assert training.save_checkpoint() == dcp.save() == callbacks.publish_completion() == 'original'


def test_callback_rejects_unexpected_checkpoint_before_access(tmp_path):
    pytest.importorskip('megatron.core.optimizer')
    from qwen_sft.megatron.callbacks import ActionTrainCallback
    callback = ActionTrainCallback(SimpleNamespace(), tmp_path, None, memory_diagnostic=True)
    with pytest.raises(RuntimeError, match='forbids checkpoint completion'):
        callback.on_checkpoint_saved(None)
    with pytest.raises(ValueError, match='cannot resume'):
        ActionTrainCallback(SimpleNamespace(), tmp_path, 1, memory_diagnostic=True)


def test_diagnostic_output_is_rejected_by_resume_entrypoint(tmp_path, monkeypatch):
    import sys
    from qwen_sft import train

    out = tmp_path / 'diagnostic'
    out.mkdir()
    (out / 'DIAGNOSTIC_NOT_RESUMABLE').write_text('diagnostic only')
    monkeypatch.setattr(sys, 'argv', ['train', '--config', str(CONFIG), '--out', str(out),
                                    '--resume', str(out)])
    with pytest.raises(ValueError, match='cannot be resumed'):
        train.main()


def test_diagnostic_rejects_unverified_mfu_callback_combination(tmp_path, monkeypatch):
    import sys
    from qwen_sft import train

    args = _args(tmp_path)
    monkeypatch.setattr(sys, 'argv', ['train', '--config', str(CONFIG), '--out', str(args.out),
        '--init', str(args.init), '--import-proof', str(args.import_proof), '--no-checkpoint',
        '--memory-diagnostic', '--stop-after-step', '1'])
    monkeypatch.setenv('QWEN_FLASH_MFU_WINDOW', '1')
    with pytest.raises(ValueError, match='requires node-local output'):
        train.main()


def test_cli_mocked_native_call_keeps_diagnostic_separate(tmp_path, monkeypatch):
    import sys
    import torch
    import qwen_sft.train as train
    import qwen_sft.megatron.recipe as recipe
    import qwen_sft.megatron.fsdp as fsdp
    import qwen_sft.telemetry as telemetry
    from qwen_sft.megatron.flash_next import optimizer_progress as progress

    args = _args(tmp_path)
    settings = load_run_settings(CONFIG)
    runtime = SimpleNamespace(close=lambda: None)
    checkpoint = SimpleNamespace(save='configured-checkpoints', load=None, ckpt_convert_format=None)
    cfg = SimpleNamespace(data=SimpleNamespace(dataset=SimpleNamespace(settings=settings, _runtime=runtime)),
                          checkpoint=checkpoint, train=SimpleNamespace(exit_interval=1),
                          to_dict=lambda: {'mode': 'test'})
    monkeypatch.setattr(sys, 'argv', ['train', '--config', str(CONFIG), '--out', str(args.out),
        '--init', str(args.init), '--import-proof', str(args.import_proof), '--no-checkpoint',
        '--memory-diagnostic', '--stop-after-step', '1'])
    monkeypatch.setenv('RANK', '0')
    monkeypatch.setenv('WORLD_SIZE', '16')
    monkeypatch.setattr(train, '_verify_megatron', lambda: Path('/verified-mock'))
    monkeypatch.setattr(train, '_run_snapshot', lambda *_: {'snapshot': 'test'})
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: True)
    monkeypatch.setattr(recipe, 'build_recipe', lambda *a, **k: cfg)
    monkeypatch.setattr(progress.dist, 'is_initialized', lambda: True)
    monkeypatch.setattr(progress.dist, 'get_rank', lambda: 0)
    monkeypatch.setattr(telemetry, 'TrainingTelemetry', lambda *a, **k: SimpleNamespace(
        enabled=False, close=lambda *, state: None))
    observed = []
    def fake_pretrain(actual, forward_step, *, callbacks):
        actual.data.dataset._runtime._memory_diagnostic.validate_runtime(actual, callbacks)
        assert actual.checkpoint.save is None and actual.checkpoint.load is None
        with pytest.raises(RuntimeError, match='forbids checkpoint completion'):
            callbacks[0].on_checkpoint_saved(None)
        optimizer_progress_writer(None, diagnostic_output=args.out)({'phase': 'mock'})
        observed.append(True)
    monkeypatch.setattr(fsdp, 'pretrain_fsdp', fake_pretrain)
    train.main()
    assert observed == [True]
    assert (args.out / 'DIAGNOSTIC_NOT_RESUMABLE').is_file()
    assert (args.out / 'cpu_optimizer_events/rank_00000.jsonl').is_file()
    assert not (args.out / 'checkpoints').exists()
    assert not any('completion' in p.name for p in args.out.rglob('*'))
