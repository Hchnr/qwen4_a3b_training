import sys
from pathlib import Path
from types import SimpleNamespace
import pytest,torch
from qwen_sft import train
from qwen_sft.megatron.flash_next.diagnostic_threads import requested_diagnostic_threads, verify_actual_threads

CONFIG=Path(__file__).resolve().parents[2] / 'configs/run/flash_next_16gpu_2k_frozen_engram_bucketed_ga4_diagnostic.toml'

def test_env_is_opt_in_and_must_match_actual_threads():
    assert requested_diagnostic_threads({}) is None
    for value in ('', '0', '4', '16', 'bad'):
        with pytest.raises(ValueError):
            requested_diagnostic_threads({'QWEN_FLASH_DIAGNOSTIC_OMP_THREADS':value,'OMP_NUM_THREADS':value})
    with pytest.raises(ValueError):
        requested_diagnostic_threads({'QWEN_FLASH_DIAGNOSTIC_OMP_THREADS':'8','OMP_NUM_THREADS':'2'})
    assert requested_diagnostic_threads({'QWEN_FLASH_DIAGNOSTIC_OMP_THREADS':'8','OMP_NUM_THREADS':'8'})==8
    with pytest.raises(RuntimeError):
        verify_actual_threads(8, SimpleNamespace(get_num_threads=lambda:2))
    verify_actual_threads(8, SimpleNamespace(get_num_threads=lambda:8))

def test_cli_snapshot_binds_thread_count_and_checks_world(tmp_path,monkeypatch):
    init,proof,out=tmp_path/'init',tmp_path/'proof',tmp_path/'out'
    init.mkdir();proof.write_text('{}')
    monkeypatch.setattr(sys,'argv',['train','--config',str(CONFIG),'--out',str(out),'--init',str(init),
        '--import-proof',str(proof),'--no-checkpoint','--memory-diagnostic','--diagnostic-local-output',
        '--stop-after-step','60'])
    for k,v in {'RANK':'0','WORLD_SIZE':'16','LOCAL_RANK':'0','LOCAL_WORLD_SIZE':'8'}.items():monkeypatch.setenv(k,v)
    for k in ('QWEN_FLASH_MFU_WINDOW','QWEN_FLASH_MFU_SESSION','QWEN_FLASH_QSA_DENSE_IMPLICIT',
              'QWEN_FLASH_CE_CHUNK_TOKENS','QWEN_FLASH_DIAGNOSTIC_OMP_THREADS'):
        monkeypatch.delenv(k,raising=False)
    monkeypatch.setitem(sys.modules,'qwen_sft.megatron.flash_next.qsa_native',
                        SimpleNamespace(dense_implicit_enabled=lambda:False))
    snapshots=[]
    def snapshot(*_):
        value={'test':'snapshot'};snapshots.append(value);return value
    monkeypatch.setattr(train,'_run_snapshot',snapshot)
    def reached():raise RuntimeError('reached preflight')
    monkeypatch.setattr(train,'_verify_megatron',reached)
    with pytest.raises(RuntimeError,match='reached preflight'):train.main()
    assert 'flash_diagnostic_omp_threads' not in snapshots[-1]
    monkeypatch.setenv('QWEN_FLASH_DIAGNOSTIC_OMP_THREADS','8');monkeypatch.setenv('OMP_NUM_THREADS','8')
    monkeypatch.setattr(torch,'get_num_threads',lambda:8)
    with pytest.raises(RuntimeError,match='reached preflight'):train.main()
    assert snapshots[-1]['flash_diagnostic_omp_threads']==8
    monkeypatch.setattr(torch,'get_num_threads',lambda:2)
    with pytest.raises(RuntimeError,match='actual PyTorch intra-op threads'):train.main()
    monkeypatch.setattr(torch,'get_num_threads',lambda:8);monkeypatch.setenv('WORLD_SIZE','8')
    with pytest.raises(ValueError,match='WORLD16'):train.main()
    monkeypatch.setenv('WORLD_SIZE','16');sys.argv[-1]='12'
    with pytest.raises(ValueError,match='60-step local 2K GA4'):train.main()
