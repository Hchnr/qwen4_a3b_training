"""Read-only nested module RNG observer for future guarded tiny tests.

The caller supplies a state reader; for GPU use it must explicitly read the
current rank's default CUDA generator. No hooks are installed by importing this
module. This records module intervals, not random operators or kernel internals.
Instrumentation perturbs scheduling and is unsuitable for MFU measurement.
"""
from __future__ import annotations

import hashlib
import threading

import torch


def fingerprint(value):
    if not isinstance(value,torch.Tensor) or value.dtype!=torch.uint8 or value.ndim!=1:
        raise ValueError('RNG state must be a one-dimensional byte tensor')
    return hashlib.sha256(value.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def attention_metadata(name,module,inputs,kwargs):
    """Capture only attention configuration and QKV/packed shapes, never values."""
    cls=type(module).__module__+'.'+type(module).__qualname__
    if (not cls.endswith('.TEDotProductAttention') and not name.endswith(
            ('.flash_attention','.fused_attention','.unfused_attention'))):return None
    dropout=getattr(module,'attention_dropout',None)
    if isinstance(dropout,torch.nn.Dropout):dropout=dropout.p
    if type(dropout) not in (int,float):dropout=None
    tensors=list(inputs[:3])
    if len(tensors)<3:
        tensors=[next((kwargs[key] for key in keys if key in kwargs),None) for keys in
                 (('query','query_layer','q'),('key','key_layer','k'),('value','value_layer','v'))]
    qkv=[{'shape':list(x.shape),'dtype':str(x.dtype),'device':str(x.device)}
         for x in tensors if isinstance(x,torch.Tensor)]
    packed=kwargs.get('packed_seq_params')
    def metadata_value(key):
        return getattr(packed,key,None) if packed is not None else kwargs.get(key)
    def offsets(value):
        if value is None:return None
        if not isinstance(value,torch.Tensor) or value.ndim!=1 or value.numel()>64:
            raise ValueError('unexpected attention packed offset shape')
        return value.detach().cpu().tolist()
    def integer(value):
        if value is None:return None
        if isinstance(value,torch.Tensor) and value.numel()==1:return int(value.item())
        return int(value)
    mask=kwargs.get('attn_mask_type',inputs[4] if len(inputs)>4 else None)
    return {'class':cls,'training':module.training,'attention_dropout':dropout,
            'qkv':qkv,'qkv_format':metadata_value('qkv_format') or kwargs.get('qkv_layout') or getattr(module,'qkv_format',None),
            'attn_mask_type':str(mask) if mask is not None else None,
            'cu_seqlens_q':offsets(metadata_value('cu_seqlens_q')),
            'cu_seqlens_kv':offsets(metadata_value('cu_seqlens_kv')),
            'max_seqlen_q':integer(metadata_value('max_seqlen_q')),'max_seqlen_kv':integer(metadata_value('max_seqlen_kv'))}


class RNGScopeObserver:
    """Attach selected modules and identify nested scopes with state changes."""
    def __init__(self,read_state,*,describe=None,limit=20000):
        if (not callable(read_state) or (describe is not None and not callable(describe))
                or type(limit) is not int or limit<1):
            raise ValueError('a state reader and positive event limit are required')
        self.read_state=read_state;self.describe=describe;self.limit=limit;self.events=[];self.stack=[];self.handles=[];self.owner=None

    def attach(self,modules):
        if self.handles or not modules or len({id(module) for module in modules.values()})!=len(modules):
            raise ValueError('observer requires unique named modules and a single attachment')
        if any(not isinstance(name,str) or not name or not isinstance(module,torch.nn.Module)
               for name,module in modules.items()):
            raise ValueError('invalid selected module')
        try:
            for name,module in modules.items():
                self.handles.append(module.register_forward_pre_hook(self._pre(name),prepend=True,with_kwargs=True))
                self.handles.append(module.register_forward_hook(self._post(name),always_call=True,with_kwargs=True))
        except BaseException:
            self.close();raise
        return self

    def _pre(self,name):
        def capture(module,inputs,kwargs):
            thread=threading.get_ident()
            if self.stack and self.owner!=thread:raise RuntimeError('concurrent module forwards are unsupported')
            if len(self.events)>=self.limit:raise RuntimeError('RNG event limit exceeded')
            self.owner=thread;index=len(self.events)
            self.events.append({'id':index,'parent':self.stack[-1] if self.stack else None,'name':name,
                                'before':fingerprint(self.read_state()),'after':None,'changed':None})
            if self.describe is not None:
                metadata=self.describe(name,module,inputs,kwargs)
                if metadata is not None:self.events[-1]['metadata']=metadata
            self.stack.append(index)
        return capture

    def _post(self,name):
        def capture(_module,_inputs,_kwargs,_output):
            if not self.stack or self.events[self.stack[-1]]['name']!=name:
                raise RuntimeError('RNG observer nesting differs')
            index=self.stack.pop();event=self.events[index]
            event['after']=fingerprint(self.read_state());event['changed']=event['before']!=event['after']
            if not self.stack:self.owner=None
        return capture

    def close(self):
        for handle in self.handles:handle.remove()
        self.handles=[]
        if self.stack:raise RuntimeError('observer closed with active forward scopes')

    def __enter__(self):return self
    def __exit__(self,*exc):self.close()
