import pytest

from qwen_sft.train import parse_args


def test_validation_world_size_is_explicit_and_positive():
    args = parse_args(["--config", "run.toml", "--out", "out", "--validate-config", "--validate-world-size", "16"])
    assert args.validate_config and args.validate_world_size == 16
    default = parse_args(["--config", "run.toml", "--out", "out", "--validate-config"])
    assert default.validate_world_size is None


@pytest.mark.parametrize("tail", [
    ["--validate-config", "--validate-world-size", "0"],
    ["--validate-config", "--validate-world-size", "-1"],
    ["--init", "init", "--validate-world-size", "16"],
    ["--resume", "run", "--validate-world-size", "16"],
])
def test_validation_world_size_rejects_invalid_usage(tail):
    with pytest.raises(SystemExit):
        parse_args(["--config", "run.toml", "--out", "out", *tail])


def test_import_proof_requires_fresh_initialization():
    base = ["--config", "run.toml", "--out", "out"]
    args = parse_args([*base, "--init", "init", "--import-proof", "proof.json"])
    assert str(args.import_proof) == "proof.json"
    for mode in (["--resume", "run"], ["--validate-config"]):
        with pytest.raises(SystemExit):
            parse_args([*base, *mode, "--import-proof", "proof.json"])


def test_native_fault_diagnostics_are_explicit_and_installed_after_preload(monkeypatch):
    import sys
    from types import ModuleType
    from qwen_sft import train

    args = parse_args(['--config', 'run.toml', '--out', 'out', '--init', 'init', '--native-fault-diagnostics'])
    assert args.native_fault_diagnostics
    calls = []
    handler = ModuleType('faulthandler')
    handler.enable = lambda **kwargs: calls.append(kwargs)
    monkeypatch.setitem(sys.modules, 'faulthandler', handler)
    monkeypatch.setitem(sys.modules, 'tilelang', ModuleType('tilelang'))
    monkeypatch.setitem(sys.modules, 'tvm_ffi', ModuleType('tvm_ffi'))
    train._enable_native_fault_diagnostics()
    assert calls == [{'all_threads': True}]
