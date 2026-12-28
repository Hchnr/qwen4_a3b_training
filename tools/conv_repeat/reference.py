"""Fixed-order FP32 depthwise causal convolution oracle for diagnosis only."""
import torch


def deterministic_reference(x, w, dy, seq_ids):
    """Analytic SiLU backward, with every causal lag and reduction order fixed.

    x, dy: [1,S,D]; w: [D,4]; seq_ids: [1,S]. Returned y/dX/dW
    use input/weight dtypes; CPU FP64 exercise is supported for tests.
    """
    if (x.ndim != 3 or x.shape[0] != 1 or dy.shape != x.shape or w.shape != (x.shape[-1],4)
            or seq_ids.shape != x.shape[:2] or x.device != w.device or x.device != dy.device
            or seq_ids.device != x.device):
        raise ValueError('invalid packed depthwise convolution geometry')
    if x.dtype not in (torch.bfloat16, torch.float32, torch.float64) or w.dtype != x.dtype or dy.dtype != x.dtype:
        raise ValueError('expected matching floating input, weight and upstream-gradient types')
    dtype = torch.float64 if x.dtype == torch.float64 else torch.float32
    xx=x[0].to(dtype); ww=w.to(dtype); incoming=dy[0].to(dtype); ids=seq_ids[0]
    length=xx.shape[0]
    preactivation=torch.zeros_like(xx)
    for lag in range(4):
        if lag>=length: continue
        mask=(ids[lag:]==ids[:length-lag]).unsqueeze(1)
        preactivation[lag:].add_(xx[:length-lag] * ww[:,3-lag] * mask)
    sigmoid=torch.sigmoid(preactivation)
    result=(preactivation*sigmoid).to(x.dtype).unsqueeze(0)
    dz=incoming*sigmoid*(1+preactivation*(1-sigmoid))
    dx=torch.zeros_like(xx)
    dw=torch.zeros_like(ww)
    for lag in range(4):
        if lag>=length: continue
        mask=(ids[lag:]==ids[:length-lag]).unsqueeze(1)
        valid=dz[lag:] * mask
        dx[:length-lag].add_(valid * ww[:,3-lag])
        dw[:,3-lag]=(valid * xx[:length-lag]).sum(dim=0, dtype=dtype)
    return result, dx.to(x.dtype).unsqueeze(0), dw.to(w.dtype)
