import torch
from qwen_sft.megatron.flash_next.qsa_loss import qsa_kl_loss

def compute(dtype,lengths,valid,mtp,dense,chunk=4):
 torch.manual_seed(2026);T=sum(lengths);iq=torch.randn(T,2,3,dtype=dtype).requires_grad_()
 ik=[torch.randn(n//4,3,dtype=dtype).requires_grad_() for n in valid]
 tq=torch.randn(T,4,4,dtype=dtype);tk=torch.randn(T,2,4,dtype=dtype)
 ids=[]
 for real in valid:
  width=real//4;pos=torch.arange(real);counts=(pos+1)//4
  d=torch.arange(width).expand(real,-1);ids.append(d.masked_fill(d>=counts[:,None],-1))
 kw=dict(valid_lengths=valid,block_size=4,budget_blocks=4,query_chunk=chunk,mtp=mtp)
 y=qsa_kl_loss(iq,ik,tq,tk,lengths,**kw,dense_implicit=dense,selected_block_ids=None if dense else ids)
 y.loss_sum.backward()
 return y,iq.grad,[x.grad for x in ik]

def test_dense_implicit_matches_explicit_and_rejects_unsafe_inputs(request):
    previous_threads = torch.get_num_threads()
    request.addfinalizer(lambda: torch.set_num_threads(previous_threads))
    torch.set_num_threads(1)
    for dtype in (torch.float32,torch.float64,torch.bfloat16):
     for lengths,valid in [([7],[7]),([15,12,4],[11,9,0]),([16],[16]),([4,5],[4,5]),([0,9],[0,9])]:
      for mtp in (False,True):
       a,ag,ak=compute(dtype,lengths,valid,mtp,False);b,bg,bk=compute(dtype,lengths,valid,mtp,True)
       assert a.valid_queries==b.valid_queries and a.pruned_queries==b.pruned_queries
       assert torch.equal(a.loss_sum,b.loss_sum),(dtype,lengths,valid,mtp,a.loss_sum,b.loss_sum)
       assert torch.equal(ag,bg),(dtype,lengths,valid,mtp,'iq')
       assert all(torch.equal(x,y) for x,y in zip(ak,bk)),(dtype,lengths,valid,mtp,'ik')
    # Explicit dense mode must reject any condition where top-k pruning can occur.
    a=torch.randn(20,2,3);q=torch.randn(20,4,4);k=torch.randn(20,2,4)
    for kw in ({'dense_implicit':True,'budget_blocks':4},
               {'dense_implicit':True,'budget_blocks':5,'record_selections':True},
               {'dense_implicit':True,'budget_blocks':5,'selected_block_ids':[torch.zeros(20,5,dtype=torch.long)]}):
     try:qsa_kl_loss(a,[torch.randn(5,3)],q,k,[20],**kw)
     except ValueError:pass
     else:raise AssertionError('unsafe dense mode accepted')



def test_dense_implicit_mode_is_fixed_and_snapshot_bound(monkeypatch):
    from pathlib import Path
    from qwen_sft.config import load_run_settings
    from qwen_sft.megatron.flash_next import qsa_native
    from qwen_sft.train import _run_snapshot
    import pytest

    config = Path(__file__).resolve().parents[2] / 'configs/run/flash_next_16gpu_2k_frozen_engram.toml'
    settings = load_run_settings(config)
    monkeypatch.delenv('QWEN_FLASH_QSA_DENSE_IMPLICIT', raising=False)
    monkeypatch.setattr(qsa_native, '_DENSE_MODE', None)
    normal = _run_snapshot(settings, 16)
    assert 'qsa_dense_implicit' not in normal
    monkeypatch.setenv('QWEN_FLASH_QSA_DENSE_IMPLICIT', '1')
    with pytest.raises(RuntimeError, match='cannot change'):
        _run_snapshot(settings, 16)
    qsa_native._DENSE_MODE = None  # Separate process simulation.
    fast = _run_snapshot(settings, 16)
    assert fast['qsa_dense_implicit'] is True and fast != normal
    monkeypatch.setenv('QWEN_FLASH_QSA_DENSE_IMPLICIT', 'invalid')
    qsa_native._DENSE_MODE = None
    with pytest.raises(ValueError, match='must be 0 or 1'):
        _run_snapshot(settings, 16)


def test_dense_implicit_rejects_non_diagnostic_training(monkeypatch):
    from pathlib import Path
    from types import SimpleNamespace
    import pytest
    from qwen_sft import train
    from qwen_sft.megatron.flash_next import qsa_native

    root = Path(__file__).resolve().parents[2]
    args = SimpleNamespace(config=root / 'configs/run/flash_next_16gpu_2k_frozen_engram.toml',
                           native_fault_diagnostics=False, out=Path('/tmp/qsa-candidate-guard-test'),
                           stop_after_save=None, stop_after_step=None, resume=None, no_checkpoint=False,
                           memory_diagnostic=False, diagnostic_local_output=False, init=None, import_proof=None,
                           validate_config=False, validate_world_size=None)
    monkeypatch.setenv('QWEN_FLASH_QSA_DENSE_IMPLICIT', '1')
    monkeypatch.setattr(qsa_native, '_DENSE_MODE', None)
    monkeypatch.setattr(train, 'parse_args', lambda: args)
    with pytest.raises(ValueError, match='node-local no-save diagnostic'):
        train.main()
