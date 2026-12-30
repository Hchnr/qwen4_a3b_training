"""Fail-closed 15-denominator contract for already verified 3K research packs.

Call only after the independent occurrence, tensor, image and segment audits.
These CPU counts do not verify model kernels, routing or distributed training.
"""
from qwen_sft.megatron.flash_next.update_batch import batch_loss_counts


def _vector(batches):
    total=[0]*15
    for batch in batches:
        counts=batch_loss_counts(batch)
        values=(counts.ce,counts.mtp,*counts.qsa)
        if len(values)!=15 or any(type(x) is not int or x<0 for x in values):
            raise ValueError('invalid denominator vector')
        total=[a+b for a,b in zip(total,values,strict=True)]
    return tuple(total)


def audit_denominators(source, aprime, b):
    """Compare A' vs B per rank, and each variant vs source across the node."""
    if any(type(group) not in (list,tuple) or len(group)!=8 for group in (source,aprime,b)):
        raise ValueError('invalid rank count')
    if (any(type(r) not in (list,tuple) or len(r)!=4 for r in source)
            or any(type(r) not in (list,tuple) or len(r)!=4 for r in aprime)
            or any(type(r) not in (list,tuple) or len(r)!=2 for r in b)):
        raise ValueError('invalid pack count')
    source_counts=[_vector(rank) for rank in source]
    a_counts=[_vector(rank) for rank in aprime]
    b_counts=[_vector(rank) for rank in b]
    return audit_count_vectors(source_counts,a_counts,b_counts)


def audit_count_vectors(source_counts,a_counts,b_counts):
    """Compare already computed per-rank totals without retaining tensors."""
    if any(type(group) not in (tuple,list) or len(group)!=8 for group in (source_counts,a_counts,b_counts)):
        raise ValueError('invalid rank count')
    if any(type(row) is not tuple or len(row)!=15 or any(type(v) is not int or v<0 for v in row)
           for group in (source_counts,a_counts,b_counts) for row in group):
        raise ValueError('invalid denominator vector')
    if a_counts!=b_counts:
        raise ValueError('rank denominator mismatch')
    source_sum=tuple(map(sum,zip(*source_counts,strict=True)))
    a_sum=tuple(map(sum,zip(*a_counts,strict=True)))
    b_sum=tuple(map(sum,zip(*b_counts,strict=True)))
    if source_sum!=a_sum or source_sum!=b_sum or source_sum[0]<=0:
        raise ValueError('node denominator mismatch')
    return {'rank_count':8,'source_packs':32,'aprime_packs':32,'b_packs':16,
            'ce_mtp_qsa13_equal':True}
