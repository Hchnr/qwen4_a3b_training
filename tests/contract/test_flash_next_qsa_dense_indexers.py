import os
import pytest


@pytest.mark.skipif(os.environ.get('QWEN_MEGATRON_CPU_CONTRACT') != '1', reason='requires pinned Megatron')
@pytest.mark.parametrize('dtype_name', ['fp32', 'bf16'])
def test_dense_sentinel_and_sparse_fallback_with_pinned_qsa(monkeypatch, request, dtype_name):
    """CPU contract: actual pinned QSAIndexer class and dense singleton; tiny shapes.

    Linear/norm modules and core attention are simple deterministic stand-ins;
    this is not full 180B or an actual FSDP/CUDA test.
    """
    import os,copy,torch
    from torch import nn
    from types import SimpleNamespace
    from unittest.mock import patch
    from megatron.core.transformer.transformer_config import TransformerConfig
    from megatron.bridge.models.qwen.qwen4_exp.modeling.qsa import QSAIndexer,QSAIndexerSubmodules,QSASelection,QSACoreAttention,_DENSE_QSA_SELECTION
    from megatron.bridge.models.qwen.qwen4_exp.modeling.qsa_selection import select_document_blocks
    from qwen_sft.megatron.flash_next import qsa_native
    monkeypatch.setenv('QWEN_FLASH_QSA_DENSE_IMPLICIT', '0')
    monkeypatch.setattr(qsa_native, '_DENSE_MODE', None)

    previous_threads = torch.get_num_threads()
    request.addfinalizer(lambda: torch.set_num_threads(previous_threads))
    torch.set_num_threads(1);torch.manual_seed(100)
    dtype=torch.bfloat16 if dtype_name=='bf16' else torch.float32
    class Linear(nn.Module):
     def __init__(self,input_size,output_size,**kw):super().__init__();self.weight=nn.Parameter(torch.randn(output_size,input_size)*.05)
     def forward(self,x):return torch.nn.functional.linear(x,self.weight),None
    class Norm(nn.Module):
     def __init__(self,config,hidden_size,eps=1e-6,**kw):super().__init__();self.weight=nn.Parameter(torch.ones(hidden_size));self.eps=eps
     def forward(self,x):return x*torch.rsqrt(x.float().square().mean(-1,keepdim=True)+self.eps).to(x.dtype)*self.weight
    class Core(nn.Module):
     def __init__(self):super().__init__();self.softmax_scale=.5
     def set_selection(self,selection):self.selection=selection
     def forward(self,q,k,v,attention_mask,**kw):return q*.125
    cfg=TransformerConfig(num_layers=1,hidden_size=8,num_attention_heads=2,use_cpu_initialization=True)
    for name,val in {'qsa_indexer_n_heads':2,'qsa_indexer_kv_heads':1,'qsa_indexer_head_dim':4,
                     'qsa_indexer_budget':16,'qsa_indexer_compress_ratio':4,'rotary_interleaved':False,
                     'apply_rotary_pos_emb_in_fp32':False,'apply_rope_fusion':False}.items():setattr(cfg,name,val)
    subs=QSAIndexerSubmodules(linear_qk=Linear,q_layernorm=Norm,k_layernorm=Norm)
    indices=nn.ModuleList([QSAIndexer(cfg,subs,i,SimpleNamespace()) for i in range(13)]).to(dtype).requires_grad_(True)
    assert all(type(x) is QSAIndexer and all(p.requires_grad for p in x.parameters()) for x in indices)
    T=20;lengths=(9,6,5);valid=(9,6,0);hidden=torch.randn(T,1,8).to(dtype);q=torch.randn(T,4,4).to(dtype);k=torch.randn(T,2,4).to(dtype);v=torch.randn(T,2,4).to(dtype);rope=torch.randn(T,1,1,2)
    packed=SimpleNamespace(qkv_format='thd',local_cp_size=None)

    def run(enabled,sel=_DENSE_QSA_SELECTION,token_budget=None):
     os.environ['QWEN_FLASH_QSA_DENSE_IMPLICIT']='1' if enabled else '0';qsa_native._DENSE_MODE=None
     models=copy.deepcopy(indices);outs=[];sums=[];queries=[]
     if token_budget is not None:
      for indexer in models:indexer.token_budget=token_budget
     for i,indexer in enumerate(models):
      z=qsa_native.qsa_core_with_aux(core_attention=Core(),indexer=indexer,selection=sel,
        hidden_states=hidden,rotary_pos_emb=rope,query=q,key=k,value=v,attention_mask=None,
        packed_seq_params=packed,segment_lengths=lengths,valid_lengths=valid,mtp=i==12,query_chunk=4)
      outs.append(z.attention_output);sums.append(z.kl_sum);queries.append((z.valid_queries,z.pruned_queries))
     torch.stack(sums).sum().backward()
     grad=[[p.grad.detach().clone() if p.grad is not None else None for p in model.parameters()] for model in models]
     return outs,sums,queries,grad

    a=run(False);b=run(True)
    assert a[2]==b[2] and len(a[1])==13
    for section in (0,1):
     assert all(torch.equal(x,y) for x,y in zip(a[section],b[section])),section
    for i,(ga,gb) in enumerate(zip(a[3],b[3])):
     assert len(ga)>0 and all(x is not None and y is not None and torch.equal(x,y) for x,y in zip(ga,gb)),i
     assert any(x.count_nonzero().item()>0 for x in ga),i
    # Actual native QSASelection bitset must fall back even if opt-in is enabled.
    docs=torch.repeat_interleave(torch.arange(len(lengths)),torch.tensor(lengths))
    positions=torch.cat([torch.arange(n) for n in lengths]);maxblocks=max(lengths)//4
    scores_q=torch.randn(T,2,4,dtype=dtype);pooled=torch.randn(len(lengths),maxblocks,4,dtype=dtype)
    block_valid=torch.arange(maxblocks)[None,:]<(torch.tensor(lengths)[:,None]//4)
    bits,all_selected=select_document_blocks(scores_q,pooled,block_valid,docs,positions,compress_ratio=4,block_topk=1)
    sparse=QSASelection(doc_ids=docs[None,:],positions=positions[None,:],selected_bits=bits.flatten(),
     bits_per_row=bits.shape[1],bits_per_row_t=torch.tensor(bits.shape[1]),compress_ratio=4,all_selected=all_selected)
    orig=qsa_native.qsa_kl_loss;flags=[]
    def observe_sparse(*args,**kwargs):flags.append(kwargs.get('dense_implicit'));return orig(*args,**kwargs)
    with patch.object(qsa_native,'qsa_kl_loss',observe_sparse):
     sa=run(False,sparse,4);sb=run(True,sparse,4)
    assert flags==[False]*26 and sa[2]==sb[2]
    assert all(torch.equal(x,y) for x,y in zip(sa[1],sb[1]))
    for ga,gb in zip(sa[3],sb[3]):
     assert all(x is not None and y is not None and torch.equal(x,y) for x,y in zip(ga,gb))

    # Fake same-named sentinel must use the original path, never the fast path.
    Fake=type('_DenseQSASelection',(),{});fake=Fake()
    orig=qsa_native.qsa_kl_loss;flags=[]
    def observe(*args,**kwargs):flags.append(kwargs.get('dense_implicit'));return orig(*args,**kwargs)
    with patch.object(qsa_native,'qsa_kl_loss',observe):
     c=run(True,fake)
    assert flags==[False]*13 and all(torch.equal(x,y) for x,y in zip(a[1],c[1]))
    # Invalid selection must not silently become dense.
    try:run(True,object())
    except ValueError:pass
    else:raise AssertionError('unknown selection did not fail closed')
    # Exercise the pinned QSACoreAttention for both true dense and true sparse
    # selection. Its dense child is a CPU SDPA stand-in; sparse uses pinned code.
    import torch.nn.functional as F
    class DenseCPU(nn.Module):
     def __init__(self,**kw):super().__init__()
     def forward(self,q,k,v,attention_mask,**kw):
      qq=q.transpose(0,1)[None];kk=k.transpose(0,1)[None];vv=v.transpose(0,1)[None]
      if qq.shape[1]!=kk.shape[1]:
       rep=qq.shape[1]//kk.shape[1];kk=kk.repeat_interleave(rep,1);vv=vv.repeat_interleave(rep,1)
      mask=torch.block_diag(*(torch.ones(n,n,dtype=torch.bool).tril() for n in lengths))
      return F.scaled_dot_product_attention(qq,kk,vv,attn_mask=mask,scale=.5).transpose(1,2).reshape(T,-1)
    cfg.attention_dropout=0.;cfg.qsa_force_sparse=False

    def run_real_core(enabled,selection,token_budget):
     os.environ['QWEN_FLASH_QSA_DENSE_IMPLICIT']='1' if enabled else '0';qsa_native._DENSE_MODE=None
     models=copy.deepcopy(indices);out=[]
     core=QSACoreAttention(cfg,1,None,'self',DenseCPU);core.sparse_backend='dense_masked'
     for i,idx in enumerate(models):
      idx.token_budget=token_budget
      out.append(qsa_native.qsa_core_with_aux(core_attention=core,indexer=idx,selection=selection,
       hidden_states=hidden,rotary_pos_emb=rope,query=q,key=k,value=v,attention_mask=None,
       packed_seq_params=packed,segment_lengths=lengths,valid_lengths=valid,mtp=i==12,query_chunk=4))
     torch.stack([z.kl_sum for z in out]).sum().backward()
     return out,[[p.grad.detach().clone() if p.grad is not None else None for p in idx.parameters()] for idx in models]
    for selection,budget in ((_DENSE_QSA_SELECTION,16),(sparse,4)):
     a,ag=run_real_core(False,selection,budget);b,bg=run_real_core(True,selection,budget)
     assert all(torch.equal(x.attention_output,y.attention_output) and torch.equal(x.kl_sum,y.kl_sum) for x,y in zip(a,b))
     assert all(torch.equal(x,y) for ga,gb in zip(ag,bg) for x,y in zip(ga,gb))

    # Existing singleton + insufficient budget must reject.
    small=copy.deepcopy(indices[0]);small.token_budget=4
    os.environ['QWEN_FLASH_QSA_DENSE_IMPLICIT']='1';qsa_native._DENSE_MODE=None
    try:qsa_native.qsa_core_with_aux(core_attention=Core(),indexer=small,selection=_DENSE_QSA_SELECTION,
     hidden_states=hidden,rotary_pos_emb=rope,query=q,key=k,value=v,attention_mask=None,
     packed_seq_params=packed,segment_lengths=lengths,valid_lengths=valid,query_chunk=4)
    except ValueError:pass
    else:raise AssertionError('invalid dense sentinel did not fail closed')
    # Once frozen, mode cannot change inside a process.
    os.environ['QWEN_FLASH_QSA_DENSE_IMPLICIT']='0'
    try:qsa_native.dense_implicit_enabled()
    except RuntimeError:pass
    else:raise AssertionError('mutable mode was accepted')
    print('PASS: pinned QSAIndexer and native dense singleton; 13 KL outputs and all indexer parameter grads bitwise; fake fallback and invalid sentinel reject')
