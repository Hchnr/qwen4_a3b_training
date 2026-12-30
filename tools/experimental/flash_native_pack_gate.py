"""Fixed-gate CPU helpers for the future MFSDP native packing probe."""
from __future__ import annotations
import torch


def buffer_changes(*snapshots):
    """Record changed registered-buffer metadata without modifying snapshots."""
    keys=sorted(set().union(*(set(row) for row in snapshots)))
    return [{'name':name,'stages':[row.get(name) for row in snapshots]}
            for name in keys if len({repr(row.get(name)) for row in snapshots})>1]


def warm_vision_rotary(vision,grid):
    """Call the real vision position method once and verify exact cached values."""
    rotary=vision.rotary_pos_emb;merge=vision.spatial_merge_size
    if (not isinstance(grid,torch.Tensor) or grid.ndim!=2 or grid.shape[1]!=3 or not grid.numel()
            or not bool((grid>0).all()) or type(merge) is not int or merge<1
            or bool((grid[:,1:]%merge!=0).any())):
        raise ValueError('invalid source vision grid for rotary initialization')
    if hasattr(rotary,'inv_freq') or 'inv_freq' in rotary._buffers:
        raise ValueError('vision rotary must start without its lazy cache')
    before=set(rotary._buffers)
    with torch.no_grad():result=vision.rot_pos_emb(grid)
    if (set(rotary._buffers)!=before|{'inv_freq'} or 'inv_freq' not in rotary._non_persistent_buffers_set
            or not isinstance(rotary.inv_freq,torch.Tensor) or rotary.inv_freq.dtype!=torch.float32
            or rotary.inv_freq.requires_grad or not isinstance(result,torch.Tensor)):
        raise ValueError('unexpected native vision rotary cache contract')
    dim=rotary.dim;device=rotary.inv_freq.device
    expected=1.0/(rotary.theta**(torch.arange(0,dim,2,dtype=torch.float,device=device)/dim))
    if not torch.equal(rotary.inv_freq,expected):
        raise ValueError('native vision rotary cache differs from theta/dim')
    rows=[]
    for frames,height,width in grid.detach().cpu().tolist():
        coords=[(row*merge+i,col*merge+j) for row in range(height//merge) for col in range(width//merge)
                for i in range(merge) for j in range(merge)]
        rows.extend(coords*frames)
    pos=torch.tensor(rows,device=device,dtype=torch.long)
    maximum=int(grid[:,1:].max().item())
    freq=torch.outer(torch.arange(maximum,device=device,dtype=torch.float32),expected)
    expected_output=freq[pos].flatten(1)
    if result.dtype!=torch.float32 or not torch.equal(result,expected_output):
        raise ValueError('native vision rotary output differs from actual grid positions')
    return {'max_hw':maximum,'patches':len(rows),'grid':grid.detach().cpu().tolist(),
            'output_shape':list(result.shape),'inv_freq':rotary.inv_freq}


def rng_fingerprint_changes(reference,candidate):
    """Identify changed CPU, CUDA and named tracker hashes without exposing state."""
    keys=sorted(set(reference['tracker'])|set(candidate['tracker']))
    return {'cpu':reference['cpu']!=candidate['cpu'],'cuda':reference['cuda']!=candidate['cuda'],
            'tracker':{key:reference['tracker'].get(key)!=candidate['tracker'].get(key) for key in keys}}


def small_tensor_record(value):
    """Exact compact CPU record for small diagnostic tensors, never thresholds."""
    value=value.detach().cpu().float()
    if value.numel()>64 or not bool(torch.isfinite(value).all()):
        raise ValueError('small tensor diagnostics require <=64 finite values')
    return {'shape':list(value.shape),'values':value.reshape(-1).tolist(),
            'l2':float(torch.linalg.vector_norm(value.double()))}


def small_tensor_difference(reference,candidate):
    a=reference.detach().cpu().double();b=candidate.detach().cpu().double()
    if a.shape!=b.shape or a.numel()>64 or not bool(torch.isfinite(a).all() and torch.isfinite(b).all()):
        raise ValueError('small tensor difference requires equal finite shapes, <=64 elements')
    diff=b-a;reference_l2=float(torch.linalg.vector_norm(a));diff_l2=float(torch.linalg.vector_norm(diff))
    return {'reference_l2':reference_l2,'difference_l2':diff_l2,
            'relative_l2':diff_l2/reference_l2 if reference_l2 else (0.0 if not diff_l2 else None),
            'max_abs':float(diff.abs().max()) if diff.numel() else 0.0,
            'signed_difference':diff.reshape(-1).tolist(),
            'opposite_sign_count':int(((a<0)&(b>0)|(a>0)&(b<0)).sum())}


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
