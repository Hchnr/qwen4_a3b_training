"""Scoped metadata-only QSA observer for a single-process tiny-model probe."""
from contextlib import contextmanager
from contextvars import ContextVar
from functools import wraps

import torch


@contextmanager
def observe_qsa(attention_module, native_module, model, *, expected_arm):
    """Observe and assert QSA boundaries; hooks perturb scheduling."""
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
        return original_loss(index_q, index_keys, teacher_q, teacher_k, *args, **kwargs)

    @wraps(original_core)
    def core(*args, **kwargs):
        if args:
            raise RuntimeError('QSA dtype observer requires keyword-only core invocation')
        indexer, module = kwargs['indexer'], kwargs['core_attention']
        selected = kwargs['selection']
        expected_lengths = (1101, 843, 612, 516)
        if (tuple(kwargs['segment_lengths']) != expected_lengths
                or tuple(kwargs['valid_lengths']) != (1101, 843, 612, 0)
                or kwargs['query'].shape[0] != 3072
                or getattr(indexer, 'block_topk', None) != 512
                or getattr(indexer, 'compress_ratio', None) != 4):
            raise RuntimeError('3K packed QSA geometry mismatch')
        if expected_arm == 'A':
            if type(selected).__name__ != 'QSASelection' or not selected.all_selected:
                raise RuntimeError('baseline must execute native selector and select all blocks')
        elif expected_arm == 'B':
            if type(selected).__name__ != '_DenseQSASelection':
                raise RuntimeError('candidate must use dense sentinel')
        else:
            raise RuntimeError('invalid arm')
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
        if row['dense_child_calls'] != 1:
            raise RuntimeError('expected one dense child call')
        if row['kl_dense_implicit'] != (expected_arm == 'B'):
            raise RuntimeError('unexpected dense KL mode')
        if any(meta['dtype'] != 'torch.bfloat16' for meta in
                (row['index_q'], *row['index_keys'], row['teacher_q'], row['teacher_k'])):
            raise RuntimeError('BF16 QSA tensor dtype contract failed')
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
