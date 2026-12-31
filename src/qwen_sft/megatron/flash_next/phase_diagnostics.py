"""Opt-in host-side phase trace; no CUDA sync or added collective.

Diagnostic-only: hooks and wrappers alter overhead and must not be used for
an MFU comparison. Async collective return means enqueued, not device complete.
No tensor content, shapes, labels, source IDs, process addresses or paths are
written. Logs remain under the private node-local output directory.
"""
from contextlib import contextmanager,ExitStack
from contextvars import ContextVar
from functools import wraps
import inspect
import json
import os
from pathlib import Path
import re
import sys
import threading
import time

_sink=None
_phase=ContextVar('flash_research_phase',default='unknown')
_layer=ContextVar('flash_research_layer',default=None)
_OPS=('all_reduce','all_gather','all_gather_into_tensor','reduce_scatter_tensor',
      'all_to_all_single','broadcast')


def enabled():return _sink is not None


class PhaseSink:
    def __init__(self,out,rank,*,max_events=250000):
        # train.main creates the training directory asynchronously on local
        # rank zero. Its parent is exclusively created before torchrun starts,
        # so phase tracing must never depend on the training directory existing.
        out=Path(out)
        root=out.parent.resolve(strict=True)
        if (out.name!='training' or not root.is_relative_to('/tmp') or type(rank) is not int or not 0<=rank<16
                or type(max_events) is not int or not 1<=max_events<=250000):
            raise ValueError('phase trace output rejected')
        directory=root/'research_phase';directory.mkdir(mode=0o700,exist_ok=True)
        self.fd=os.open(directory/f'rank_{rank:05d}.jsonl',os.O_WRONLY|os.O_CREAT|os.O_EXCL|os.O_NOFOLLOW,0o600)
        self.rank=rank;self.max_events=max_events;self.count=0;self.lock=threading.Lock()

    def emit(self,event,*,layer=None,group=None,asynchronous=None,caller=None,tensor_bytes=None,dtype=None):
        if (not isinstance(event,str) or event not in _EVENTS or
                (layer is not None and (type(layer) is not int or not 0<=layer<=48)) or
                (group is not None and (type(group) is not tuple or any(type(x) is not int or not 0<=x<16 for x in group))) or
                (asynchronous is not None and type(asynchronous) is not bool) or
                (caller is not None and (not isinstance(caller,str) or not re.fullmatch(r'[A-Za-z0-9_.<>-]{1,100}:[A-Za-z0-9_.<>-]{1,100}:[0-9]{1,7}',caller))) or
                (tensor_bytes is not None and (type(tensor_bytes) is not int or tensor_bytes<0)) or
                (dtype is not None and (not isinstance(dtype,str) or not re.fullmatch(r'torch\.[A-Za-z0-9_]{1,32}',dtype)))):
            raise ValueError('phase trace event rejected')
        with self.lock:
            if self.count>=self.max_events:raise RuntimeError('phase trace event limit')
            self.count+=1
            value={'rank':self.rank,'seq':self.count,'monotonic_ns':time.monotonic_ns(),
                   'thread':threading.get_native_id(),'event':event,'phase':_phase.get(),
                   'layer':layer if layer is not None else _layer.get()}
            if group is not None:value['group_ranks']=group
            if asynchronous is not None:value['async_op']=asynchronous
            if caller is not None:value['caller']=caller
            if tensor_bytes is not None:value['tensor_bytes']=tensor_bytes
            if dtype is not None:value['dtype']=dtype
            data=(json.dumps(value,separators=(',',':'))+'\n').encode()
            if os.write(self.fd,data)!=len(data):raise RuntimeError('phase trace short write')

    def close(self):os.close(self.fd)


_EVENTS=frozenset({'forward.enter','forward.exit','forward.error','backward.enter','backward.exit','backward.error',
 'layer.forward.enter','layer.forward.exit','layer.backward.tensor',
 'qsa.indexer.enter','qsa.indexer.exit','qsa.indexer.skip','qsa.core.enter','qsa.core.exit',
 'qsa.selection.enter','qsa.selection.exit','qsa.attention.enter','qsa.attention.exit',
 'qsa.features.enter','qsa.features.exit','qsa.kl.enter','qsa.kl.exit',
 *(f'collective.{op}.{edge}' for op in _OPS for edge in ('enter','exit','error'))})


def mark(event,*,layer=None):
    sink=_sink
    if sink is not None:sink.emit(event,layer=layer)


@contextmanager
def qsa_layer(layer):
    token=_layer.set(layer if type(layer) is int and 0<=layer<=48 else None)
    try:yield
    finally:_layer.reset(token)


def _wrap_step(fn,label):
    @wraps(fn)
    def wrapped(*args,**kwargs):
        token=_phase.set(label);mark(label+'.enter')
        try:
            result=fn(*args,**kwargs)
        except BaseException:
            mark(label+'.error');raise
        else:
            mark(label+'.exit');return result
        finally:_phase.reset(token)
    return wrapped


def _wrap_collective(fn,name,dist):
    try:signature=inspect.signature(fn)
    except (TypeError,ValueError):signature=None
    @wraps(fn)
    def wrapped(*args,**kwargs):
        group=None;asynchronous=None
        try:
            bound=signature.bind_partial(*args,**kwargs).arguments if signature else kwargs
            pg=bound.get('group');asynchronous=bound.get('async_op')
            if type(asynchronous) is not bool:asynchronous=None
            if dist.is_initialized():
                members=(list(range(dist.get_world_size())) if pg is None else dist.get_process_group_ranks(pg))
                if len(members)<=16 and all(type(x) is int and 0<=x<16 for x in members):group=tuple(members)
        except Exception:pass
        caller=None;tensor_bytes=None;dtype=None
        try:
            frame=sys._getframe(1);code=frame.f_code
            candidate=f'{Path(code.co_filename).name}:{code.co_name}:{frame.f_lineno}'
            if re.fullmatch(r'[A-Za-z0-9_.<>-]{1,100}:[A-Za-z0-9_.<>-]{1,100}:[0-9]{1,7}',candidate):caller=candidate
            import torch
            tensor=args[0] if args else kwargs.get('tensor')
            if isinstance(tensor,torch.Tensor):
                tensor_bytes=tensor.numel()*tensor.element_size();dtype=str(tensor.dtype)
        except Exception:pass
        details={'group':group,'asynchronous':asynchronous,'caller':caller,'tensor_bytes':tensor_bytes,'dtype':dtype}
        _sink.emit(f'collective.{name}.enter',**details)
        try:result=fn(*args,**kwargs)
        except BaseException as exc:
            # Upstream sometimes catches collective failures and continues to a
            # second vote. Preserve the original exception before it is lost.
            try:
                from tools.flash_next_stage4_safe_diagnostics import write_private_traceback
                write_private_traceback(exc,'collective')
            except Exception:
                print('private collective traceback unavailable',file=sys.stderr,flush=True)
            _sink.emit(f'collective.{name}.error',**details);raise
        else:
            _sink.emit(f'collective.{name}.exit',**details);return result
    return wrapped


@contextmanager
def trace_session(out,rank,schedules,dist):
    from unittest.mock import patch
    global _sink
    if _sink is not None:raise RuntimeError('phase trace already active')
    sink=PhaseSink(out,rank);_sink=sink
    try:
        with ExitStack() as stack:
            for name,label in (('forward_step','forward'),('backward_step','backward')):
                stack.enter_context(patch.object(schedules,name,_wrap_step(getattr(schedules,name),label)))
            for name in _OPS:
                original=getattr(dist,name,None)
                if callable(original):stack.enter_context(patch.object(dist,name,_wrap_collective(original,name,dist)))
            yield sink
    finally:
        _sink=None;sink.close()


def register_layers(model):
    """Add diagnostic hooks to original 48 trunk layers and the MTP layer."""
    if _sink is None:return lambda:None
    from torch import Tensor
    layers=list(model.language_model.decoder.layers)+[model.mtp.decoder.layers[0]]
    if len(layers)!=49:raise ValueError('phase trace layer topology rejected')
    handles=[]
    for index,layer in enumerate(layers):
        def before(_module,_args,i=index):mark('layer.forward.enter',layer=i)
        def after(_module,_args,output,i=index):
            mark('layer.forward.exit',layer=i)
            values=output if isinstance(output,(tuple,list)) else (output,)
            tensor=next((v for v in values if isinstance(v,Tensor) and v.requires_grad),None)
            if tensor is not None:
                def backward(grad):mark('layer.backward.tensor',layer=i);return grad
                tensor.register_hook(backward)
        handles.extend((layer.register_forward_pre_hook(before),layer.register_forward_hook(after)))
    def remove():
        for handle in handles:handle.remove()
    return remove
