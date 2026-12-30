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


class RNGScopeObserver:
    """Attach selected modules and identify nested scopes with state changes."""
    def __init__(self,read_state,*,limit=20000):
        if not callable(read_state) or type(limit) is not int or limit<1:
            raise ValueError('a state reader and positive event limit are required')
        self.read_state=read_state;self.limit=limit;self.events=[];self.stack=[];self.handles=[];self.owner=None

    def attach(self,modules):
        if self.handles or not modules or len({id(module) for module in modules.values()})!=len(modules):
            raise ValueError('observer requires unique named modules and a single attachment')
        if any(not isinstance(name,str) or not name or not isinstance(module,torch.nn.Module)
               for name,module in modules.items()):
            raise ValueError('invalid selected module')
        try:
            for name,module in modules.items():
                self.handles.append(module.register_forward_pre_hook(self._pre(name),prepend=True))
                self.handles.append(module.register_forward_hook(self._post(name),always_call=True))
        except BaseException:
            self.close();raise
        return self

    def _pre(self,name):
        def capture(_module,_inputs):
            thread=threading.get_ident()
            if self.stack and self.owner!=thread:raise RuntimeError('concurrent module forwards are unsupported')
            if len(self.events)>=self.limit:raise RuntimeError('RNG event limit exceeded')
            self.owner=thread;index=len(self.events)
            self.events.append({'id':index,'parent':self.stack[-1] if self.stack else None,'name':name,
                                'before':fingerprint(self.read_state()),'after':None,'changed':None})
            self.stack.append(index)
        return capture

    def _post(self,name):
        def capture(_module,_inputs,_output):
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
