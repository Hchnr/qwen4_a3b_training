"""Fixed-gate CPU helpers for the future MFSDP native packing probe."""
from __future__ import annotations
import torch


def buffer_changes(*snapshots):
    """Record changed registered-buffer metadata without modifying snapshots."""
    keys=sorted(set().union(*(set(row) for row in snapshots)))
    return [{'name':name,'stages':[row.get(name) for row in snapshots]}
            for name in keys if len({repr(row.get(name)) for row in snapshots})>1]


def compare_tensor(name,reference,candidate,*,rtol,absolute_limit=None,absolute_floor=1e-7):
    a=reference.detach().cpu().double();b=candidate.detach().cpu().double()
    if a.shape!=b.shape or not bool(torch.isfinite(a).all() and torch.isfinite(b).all()):
        return {'name':name,'reason':'shape_or_nonfinite'}
    difference=a-b
    dmax=float(difference.abs().max()) if difference.numel() else 0.0
    amax=float(a.abs().max()) if a.numel() else 0.0
    denominator=float(torch.linalg.vector_norm(a))
    numerator=float(torch.linalg.vector_norm(difference))
    relative=0.0 if numerator==0 else (numerator/denominator if denominator else None)
    max_allowed=max(absolute_floor,rtol*amax) if absolute_limit is None else absolute_limit
    if relative is None or relative>rtol or dmax>max_allowed:
        return {'name':name,'max_abs':dmax,'max_allowed':max_allowed,'rel_l2':relative,'rtol':rtol}
    return None


def compare_valid_routes(name,originals,packed,sources,*,k=10):
    """Compare per-token routing and explicitly exclude only trailing padding."""
    if len(originals)!=len(sources) or packed.ndim!=2 or packed.dtype!=torch.bool:
        return [{'name':'router_shape:'+name}]
    failures=[]
    for index,(original,source) in enumerate(zip(originals,sources,strict=True)):
        if (original.ndim!=2 or original.dtype!=torch.bool
                or original.shape[1]!=packed.shape[1]
                or source.source_physical>original.shape[0]
                or source.target_end>packed.shape[0]
                or source.target_end-source.target_start!=source.source_physical):
            failures.append({'name':f'router_shape:{name}:{index}'});continue
        a=original[:source.source_physical]
        b=packed[source.target_start:source.target_end]
        if not bool((a.sum(dim=1)==k).all() and (b.sum(dim=1)==k).all()):
            failures.append({'name':f'router_not_top{k}:{name}:{index}'})
        if not torch.equal(a,b):failures.append({'name':f'router_exact:{name}:{index}'})
    return failures
