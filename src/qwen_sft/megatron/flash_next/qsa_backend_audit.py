"""Low-overhead, fail-closed QSA dispatch evidence; never hardware FLOPs.

Only sampled forwards call this module. Labels describe control flow in one
verified source version, not the SDPA/TE/Flex GPU kernel actually launched.
"""
import hashlib
from functools import lru_cache
from pathlib import Path
from types import CodeType


_PINNED_QSA_SHA256 = 'b99ef4b07bc97232bbd4dd2cd5bcd99fb8b62c29f1227a3076f4f2c2ef406fab'


def _code_matches(actual, expected):
    """Compare execution-relevant code recursively; marshal bytes can differ by interning."""
    fields = ('co_argcount', 'co_posonlyargcount', 'co_kwonlyargcount', 'co_nlocals',
              'co_stacksize', 'co_flags', 'co_code', 'co_names', 'co_varnames',
              'co_freevars', 'co_cellvars', 'co_exceptiontable', 'co_linetable',
              'co_name', 'co_qualname', 'co_filename', 'co_firstlineno')
    if any(getattr(actual, f) != getattr(expected, f) for f in fields):
        return False
    if len(actual.co_consts) != len(expected.co_consts):
        return False
    for left, right in zip(actual.co_consts, expected.co_consts, strict=True):
        if isinstance(left, CodeType) and isinstance(right, CodeType):
            if not _code_matches(left, right):
                return False
        elif type(left) is not type(right) or left != right:
            return False
    return True


@lru_cache(maxsize=1)
def pinned_contract():
    """Bind inference to the inspected pinned file and unwrapped methods."""
    try:
        from megatron.bridge.models.qwen.qwen4_exp.modeling import qsa
        path = Path(qsa.__file__).resolve(strict=True)
        source = path.read_bytes()
        if hashlib.sha256(source).hexdigest() != _PINNED_QSA_SHA256:
            return None
        core = qsa.QSACoreAttention
        module_code = compile(source, str(path), 'exec', dont_inherit=True)
        classes = [c for c in module_code.co_consts if isinstance(c, CodeType) and c.co_name == 'QSACoreAttention']
        if len(classes) != 1:
            return None
        methods = []
        for name, line in (('forward', 707), ('_flex_forward', 641), ('_dense_masked_forward', 682)):
            function = getattr(core, name)
            code = function.__code__
            expected = [c for c in classes[0].co_consts if isinstance(c, CodeType) and c.co_name == name]
            if (len(expected) != 1 or Path(code.co_filename).resolve(strict=True) != path
                    or code.co_firstlineno != line or not _code_matches(code, expected[0])):
                return None
            methods.append(function)
        return core, qsa._DenseQSASelection, qsa.QSASelection, tuple(methods), tuple(x.__code__ for x in methods)
    except Exception:
        return None


def classify_control_flow(core, selection, query_rows, contract):
    """Classify a *returned* call without wrapping or modifying the core.

    A <=4096 Flex call can silently fall back to dense-masked on compilation
    failure. Such a return is intentionally unknown, not a Flex observation.
    """
    if contract is None or type(query_rows) is not int or query_rows <= 0:
        return 'unknown'
    core_type, dense_type, selection_type, methods, code_objects = contract
    if type(core) is not core_type:
        return 'unknown'
    try:
        from torch.nn.modules import module as module_hooks
        if (core._forward_pre_hooks or core._forward_hooks or module_hooks._global_forward_pre_hooks
                or module_hooks._global_forward_hooks or core._selection is not selection):
            return 'unknown'
    except (AttributeError, TypeError):
        return 'unknown'
    for name, function, code in zip(('forward', '_flex_forward', '_dense_masked_forward'), methods, code_objects, strict=True):
        if (getattr(getattr(core, name, None), '__func__', None) is not function
                or getattr(function, '__code__', None) is not code):
            return 'unknown'
    if methods[0].__globals__.get('_DenseQSASelection') is not dense_type:
        return 'unknown'
    force_sparse = getattr(getattr(core, 'config', None), 'qsa_force_sparse', None)
    if type(force_sparse) is not bool:
        return 'unknown'
    if type(selection) is dense_type:
        return 'dense_core_path' if not force_sparse else 'unknown'
    if type(selection) is not selection_type or type(getattr(selection, 'all_selected', None)) is not bool:
        return 'unknown'
    if selection.all_selected and not force_sparse:
        return 'dense_core_path'
    if getattr(core, 'sparse_backend', None) == 'dense_masked':
        return 'dense_masked_sdpa_path'
    if getattr(core, 'sparse_backend', None) != 'flex':
        return 'unknown'
    # In the pinned implementation Dynamo errors are re-raised for s>4096;
    # if the call returned, that specific silent fallback did not occur.
    return 'flex_path_returned' if query_rows > 4096 else 'unknown_flex_or_dense_fallback'


def observe_core(core, selection, query, key, value, segment_lengths, valid_lengths, *, mtp):
    """Record tensor shapes and input geometry without copying CUDA data."""
    lengths, valid = tuple(segment_lengths), tuple(valid_lengths)
    if (not lengths or len(lengths) != len(valid)
            or any(type(x) is not int or x < 0 for x in lengths + valid)
            or any(v > n for v, n in zip(valid, lengths))
            or any(getattr(t, 'ndim', None) != 3 for t in (query, key, value))
            or any(t.shape[0] != sum(lengths) for t in (query, key, value))
            or type(mtp) is not bool):
        return {'backend': 'unknown', 'geometry': None}
    physical, useful = sum(lengths), sum(valid)
    return {
        'backend': classify_control_flow(core, selection, int(query.shape[0]), pinned_contract()),
        'backend_evidence': 'pinned_python_control_flow_after_return_not_gpu_kernel_trace',
        'geometry': {'query_shape': list(query.shape), 'key_shape': list(key.shape),
                     'value_shape': list(value.shape), 'physical_rows': physical,
                     'nonpadding_input_rows': useful, 'padding_rows': physical - useful,
                     'mtp_positions_upper_bound_from_lengths': sum(max(0, n - 1) for n in valid) if mtp else None,
                     'causal_pairs_upper_bound_from_nonpadding_lengths': sum(n * (n + 1) // 2 for n in valid),
                     'causal_pairs_upper_bound_from_physical_lengths': sum(n * (n + 1) // 2 for n in lengths),
                     'actual_main_attention_pairs': None, 'executed_kernel_pairs': None},
    }
