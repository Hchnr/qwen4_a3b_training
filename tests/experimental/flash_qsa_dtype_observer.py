"""Scoped metadata-only QSA observer for a single-process tiny-model probe."""
from contextlib import contextmanager
from contextvars import ContextVar
from functools import wraps

import torch


@contextmanager
def observe_qsa(attention_module, native_module, model, *, required_dense=None, capture=None):
    """Observe QSA boundaries. Optional diagnostic capture can synchronize/copy."""
    records = []
    names = {id(module): name for name, module in model.named_modules()
             if name.endswith('self_attention.indexer')}
    active = ContextVar('qsa_dtype_probe_active', default=None)
    original_core = attention_module.qsa_core_with_aux
    original_loss = native_module.qsa_kl_loss

    def meta(tensor):
        return {'dtype': str(tensor.dtype), 'device': str(tensor.device), 'shape': list(tensor.shape)}

    @wraps(original_loss)
    def loss(index_q, index_keys, teacher_q, teacher_k, *args, **kwargs):
        row = active.get()
        if row is None or 'index_q' in row:
            raise RuntimeError('QSA dtype observer lost call scope')
        row.update(index_q=meta(index_q), index_keys=[meta(t) for t in index_keys],
                   teacher_q=meta(teacher_q), teacher_k=meta(teacher_k),
                   kl_mtp=kwargs.get('mtp', False), kl_dense_implicit=kwargs.get('dense_implicit', False))
        if capture is not None:
            capture(row,index_q,index_keys,teacher_q,teacher_k,args,kwargs)
        return original_loss(index_q, index_keys, teacher_q, teacher_k, *args, **kwargs)

    @wraps(original_core)
    def core(*args, **kwargs):
        if args:
            raise RuntimeError('QSA dtype observer requires keyword-only core invocation')
        indexer, module = kwargs['indexer'], kwargs['core_attention']
        if required_dense is not None:
            if (kwargs['selection'] is not required_dense
                    or tuple(kwargs['segment_lengths']) != (701, 545, 802)
                    or tuple(kwargs['valid_lengths']) != (701, 545, 0)
                    or kwargs['query'].shape[0] != 2048
                    or getattr(indexer,'block_topk',None) != 512
                    or getattr(indexer,'compress_ratio',None) != 4):
                raise RuntimeError('actual QSA sentinel or 2K pack geometry mismatched')
        child = getattr(module, 'dense_core_attention', None)
        if child is None or not callable(getattr(child, 'register_forward_hook', None)):
            raise RuntimeError('QSA dtype observer requires the dense child hook')
        row = {'name': names.get(id(indexer)), 'mtp': bool(kwargs.get('mtp', False)),
               'selection_type': type(kwargs['selection']).__name__,
               'grad_enabled': torch.is_grad_enabled(),
               'dense_child_type': f'{type(child).__module__}.{type(child).__qualname__}',
               'configured_sparse_backend': str(getattr(module, 'sparse_backend', None)),
               'dense_child_calls': 0}
        if row['name'] is None:
            raise RuntimeError('QSA indexer name missing')
        def note_dense(_module, _args, _output):
            row['dense_child_calls'] += 1
        handle = child.register_forward_hook(note_dense)
        token = active.set(row)
        try:
            result = original_core(*args, **kwargs)
        finally:
            active.reset(token)
            handle.remove()
        if 'index_q' not in row:
            raise RuntimeError('QSA KL inputs were not observed')
        if required_dense is not None and (not row['kl_dense_implicit'] or row['dense_child_calls'] != 1):
            raise RuntimeError('actual dense implicit KL or dense-child path not observed')
        if required_dense is not None and any(meta['dtype'] != 'torch.bfloat16' for meta in
                (row['index_q'],*row['index_keys'],row['teacher_q'],row['teacher_k'])):
            raise RuntimeError('2K tiny BF16 QSA tensor dtype contract failed')
        row['observed_backend'] = 'DENSE_CHILD' if row['dense_child_calls'] == 1 else 'SPARSE_OR_UNKNOWN'
        records.append(row)
        return result

    native_module.qsa_kl_loss = loss
    attention_module.qsa_core_with_aux = core
    try:
        yield records
    finally:
        native_module.qsa_kl_loss = original_loss
        attention_module.qsa_core_with_aux = original_core
