import importlib.util
from pathlib import Path

import pytest
import torch

PATH = Path(__file__).resolve().parents[2] / 'tools/sm_margin_gate/compare.py'
spec = importlib.util.spec_from_file_location('sm_margin_compare', PATH)
gate = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gate)


def save(path, tensor):
    torch.save(tensor, path)


def test_exact_and_different(tmp_path):
    a, b = tmp_path / 'a.pt', tmp_path / 'b.pt'
    save(a, torch.tensor([1, 2], dtype=torch.bfloat16))
    save(b, torch.tensor([1, 2], dtype=torch.bfloat16))
    assert gate.compare_file(a, b)['different_elements'] == 0
    save(b, torch.tensor([1, 3], dtype=torch.bfloat16))
    result = gate.compare_file(a, b)
    assert result['different_elements'] == 1
    assert result['max_abs'] == 1
    assert result['relative_l2'] == pytest.approx(1 / 5 ** .5)


def test_nonfinite_and_shape_fail_closed(tmp_path):
    a, b = tmp_path / 'a.pt', tmp_path / 'b.pt'
    save(a, torch.tensor([float('nan')]))
    save(b, torch.tensor([float('nan')]))
    with pytest.raises(ValueError, match='non-finite'):
        gate.compare_file(a, b)
    save(a, torch.tensor([1.]))
    save(b, torch.tensor([1., 2.]))
    with pytest.raises(ValueError, match='shape or dtype'):
        gate.compare_file(a, b)
    save(b, torch.tensor([1.]))
    with pytest.raises(ValueError, match='unexpected tensor shape'):
        gate.compare_file(a, b, ((2,), torch.float32))


def test_expected_inventory():
    assert len(gate.expected_names()) == 120
    assert gate.expected_tensor('gdn_in-s0-m0-output.pt') == ((16128, 12352), torch.bfloat16)
    assert gate.expected_tensor('ffn_down-s2-master.pt') == ((2048, 12288), torch.float32)
    assert gate.expected_tensor('ffn_up-s1-weight-grad.pt') == ((12288, 4096), torch.bfloat16)


def test_torchrun_inherited_distributed_environment_is_cleared():
    import os
    import subprocess
    script = PATH.with_name('clean_env.sh')
    polluted = ('NVTE_EXT_MARGIN_SM', 'RANK', 'LOCAL_RANK', 'WORLD_SIZE', 'LOCAL_WORLD_SIZE',
                'NODE_RANK', 'GROUP_RANK', 'ROLE_RANK', 'ROLE_WORLD_SIZE', 'GROUP_WORLD_SIZE',
                'MASTER_ADDR', 'MASTER_PORT', 'PET_NNODES', 'PET_SOME_FUTURE_SETTING',
                'TORCHELASTIC_RUN_ID', 'TORCHELASTIC_FUTURE_SETTING')
    environment = os.environ.copy()
    environment.update({key: '2' for key in polluted})
    environment['SM_GATE_TEST_KEEP'] = 'retained'
    command = '''source "$1"; make_torchrun_unset_args; env "${torchrun_unset_args[@]}" python -c 'import json,os; print(json.dumps(dict(os.environ)))' '''
    result = subprocess.run(['bash', '-c', command, '_', str(script)], env=environment,
                            check=True, capture_output=True, text=True)
    import json
    clean = json.loads(result.stdout)
    assert all(key not in clean for key in polluted)
    assert clean['SM_GATE_TEST_KEEP'] == 'retained'


def test_runner_explicit_single_node_rank():
    text = PATH.with_name('run_gate.sh').read_text()
    assert '--nnodes=1 --node-rank=0 --nproc-per-node=2' in text
    assert '"${torchrun_unset_args[@]}"' in text
