import sys
from pathlib import Path
from types import SimpleNamespace
import pytest
from qwen_sft import train
ROOT=Path(__file__).resolve().parents[2]
CONFIG=ROOT/'configs/run/flash_next_16gpu_2k_frozen_engram_bucketed_diagnostic.toml'

def test_snapshot_mode(monkeypatch,tmp_path):
 init=tmp_path/'init';init.mkdir();proof=tmp_path/'proof';proof.write_text('{}')
 monkeypatch.setattr(sys,'argv',['train','--config',str(CONFIG),'--out',str(tmp_path/'out'),'--init',str(init),'--import-proof',str(proof),'--no-checkpoint','--memory-diagnostic','--diagnostic-local-output','--stop-after-step','60'])
 for key,value in {'RANK':'0','WORLD_SIZE':'16','LOCAL_RANK':'0','LOCAL_WORLD_SIZE':'8','QWEN_FLASH_CE_CHUNK_TOKENS':'64'}.items():monkeypatch.setenv(key,value)
 for key in ('QWEN_FLASH_MFU_WINDOW','QWEN_FLASH_MFU_SESSION','QWEN_FLASH_QSA_DENSE_IMPLICIT','QWEN_FLASH_HEAD_RECOMPUTE'):monkeypatch.delenv(key,raising=False)
 monkeypatch.setitem(sys.modules,'qwen_sft.megatron.flash_next.qsa_native',SimpleNamespace(dense_implicit_enabled=lambda:False))
 snapshots=[]
 def snap(*_):
  a={'test':'snapshot'};snapshots.append(a);return a
 monkeypatch.setattr(train,'_run_snapshot',snap)
 def stop():raise RuntimeError('reached preflight')
 monkeypatch.setattr(train,'_verify_megatron',stop)
 with pytest.raises(RuntimeError,match='reached preflight'):train.main()
 assert 'flash_head_recompute' not in snapshots[-1]
 monkeypatch.setenv('QWEN_FLASH_HEAD_RECOMPUTE','1')
 with pytest.raises(RuntimeError,match='reached preflight'):train.main()
 assert snapshots[-1]['flash_head_recompute'] is True and snapshots[-1]['flash_chunked_ce_rows']==64


def test_guard():
 from qwen_sft.megatron.flash_next.head_recompute import head_recompute_enabled
 good=SimpleNamespace(model=SimpleNamespace(is_flash_next=True),parallel=SimpleNamespace(tp=1))
 diag=SimpleNamespace(local_output=True)
 assert not train._diagnostic_head_recompute(good,None,{},None)
 assert not train._diagnostic_head_recompute(good,None,{'QWEN_FLASH_HEAD_RECOMPUTE':'0'},None)
 assert train._diagnostic_head_recompute(good,diag,{'QWEN_FLASH_HEAD_RECOMPUTE':'1'},64)
 for d,ce in ((None,64),(SimpleNamespace(local_output=False),64),(diag,None),(diag,32)):
  with pytest.raises(ValueError):train._diagnostic_head_recompute(good,d,{'QWEN_FLASH_HEAD_RECOMPUTE':'1'},ce)
 for bad in (SimpleNamespace(model=SimpleNamespace(is_flash_next=False),parallel=good.parallel),
             SimpleNamespace(model=good.model,parallel=SimpleNamespace(tp=2))):
  with pytest.raises(ValueError):train._diagnostic_head_recompute(bad,diag,{'QWEN_FLASH_HEAD_RECOMPUTE':'1'},64)
 with pytest.raises(ValueError):head_recompute_enabled({'QWEN_FLASH_HEAD_RECOMPUTE':'bad'})


def test_observer_incomplete_duplicate():
 import torch
 from qwen_sft.megatron.flash_next.mfu_runtime import FlashRuntimeAudit
 a=FlashRuntimeAudit('/tmp',1,rank=0,world_size=1,dp_rank=0,dp_size=1,synchronize=lambda:None,clock=lambda:1.)
 a.begin(1);x=torch.ones(2,requires_grad=True)
 a.observe_head_part('main',x,x)
 with pytest.raises(ValueError,match='duplicate'):a.observe_head_part('main',x,x)
 with pytest.raises(ValueError,match='incomplete'):a.end()
 a.rows.append({})
 with pytest.raises(ValueError,match='mismatched'):a.observe_head_part('mtp',x,x)
