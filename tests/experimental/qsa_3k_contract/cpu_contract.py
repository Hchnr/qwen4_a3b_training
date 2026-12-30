"""CPU-only boundary and full 3K KL value/gradient contract; no MFU."""
from types import SimpleNamespace
import torch
from qwen_sft.megatron.flash_next.qsa_packed_shortcut import all_blocks_selected, bind_validated_offsets
from qwen_sft.megatron.flash_next.qsa_loss import qsa_kl_loss

torch.set_num_threads(2)
indexer = SimpleNamespace(compress_ratio=4, block_topk=512)
config = SimpleNamespace(qsa_force_sparse=False)
def eligible(lengths):
    offsets = torch.tensor([0, *torch.tensor(lengths).cumsum(0).tolist()], dtype=torch.int32)
    packed = SimpleNamespace(cu_seqlens_q=offsets, cu_seqlens_kv=offsets,
                             cu_seqlens_q_padded=None, cu_seqlens_kv_padded=None)
    bind_validated_offsets(packed, lengths)
    return all_blocks_selected(packed, lengths, indexer, config)
assert eligible((1101,843,612,516))
assert eligible((2051,1021))
assert not eligible((2052,1020))
assert not eligible((900, 2172))  # Oversize padding must not pass.
lengths=(1101,843,612,516); valid=(1101,843,612,0)
gen=torch.Generator().manual_seed(20261231)
x=torch.randn(sum(lengths),1,2,generator=gen,dtype=torch.float64)
keys=[torch.randn(n//4,2,generator=gen,dtype=torch.float64) for n in valid]
teacher_q=torch.randn(sum(lengths),1,2,generator=gen,dtype=torch.float64)
teacher_k=torch.randn(sum(lengths),1,2,generator=gen,dtype=torch.float64)
selected=[]
for n in valid:
    ids=torch.arange(n//4).expand(n,-1)
    visible=(torch.arange(n)+1)//4
    selected.append(ids.masked_fill(ids>=visible[:,None],-1))
for mtp in (False, True):
    def one(implicit):
        q=x.clone().requires_grad_()
        k=[t.clone().requires_grad_() for t in keys]
        out=qsa_kl_loss(q,k,teacher_q,teacher_k,lengths,valid_lengths=valid,
                        budget_blocks=512,query_chunk=64,mtp=mtp,
                        selected_block_ids=None if implicit else selected,dense_implicit=implicit)
        out.loss_sum.backward()
        return out,q.grad,[z.grad for z in k]
    a,aq,ak=one(False)
    b,bq,bk=one(True)
    assert torch.equal(a.loss_sum,b.loss_sum)
    assert torch.equal(aq,bq) and all(torch.equal(x,y) for x,y in zip(ak,bk))
    assert a.valid_queries==b.valid_queries and a.pruned_queries==b.pruned_queries==0
    print(f'mtp={mtp} loss={float(a.loss_sum.detach())} valid_queries={a.valid_queries} equal=bitwise')
print('CPU 3K shortcut eligibility and KL equal; no model, GPU, TE, or MFU claim')
