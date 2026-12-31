"""Observe 3K QSA state before wrapping and check it again before each update.

This checks ordinary Python object and configuration drift. It is not a
security boundary or proof of executed attention, compiled kernels, offset
correctness, or optimizer gradients. Keep the referenced original model and
loader alive through wrapping and verify object preservation for the selected
FSDP implementation before relying on this observer.
"""
from .three_k_qsa_admission import ThreeKQSAObserved


class ThreeKQSAModelObserver:
    """Nonserializable process-local observer of 12 trunk + one MTP QSA."""

    def __init__(self, model, loader):
        self._model, self._loader = model, loader
        self._initial_refs = self._references()
        self._initial_settings = self._settings()
        self._validate_code_path(self._initial_settings.packed_shortcut)

    def __reduce__(self):
        raise RuntimeError('QSA observer is process local')

    __getstate__ = __reduce__

    def _references(self):
        from . import qsa_attention, qsa_native
        from .qsa_attention import FlashNextQSAAttention
        model = self._model
        try:
            language = model.language_model
            layers = tuple(language.decoder.layers)
            trunk = tuple((i, layer.self_attention) for i, layer in enumerate(layers)
                          if isinstance(getattr(layer, 'self_attention', None), FlashNextQSAAttention))
            mtp = model.mtp.decoder.layers[0].self_attention
            if (len(trunk) != 12 or len(model.mtp.decoder.layers) != 1
                    or not isinstance(mtp, FlashNextQSAAttention)
                    or tuple(i for i, _ in trunk) != tuple(language.flash_qsa_layer_indices)):
                raise ValueError('expected 12 trunk and one MTP QSA')
            attentions = tuple(a for _, a in trunk) + (mtp,)
            all_qsa = tuple(m for m in model.modules() if isinstance(m, FlashNextQSAAttention))
            if len(all_qsa) != 13 or {id(a) for a in all_qsa} != {id(a) for a in attentions}:
                raise ValueError('unexpected or duplicated QSA attention')
            if not model.mtp.decoder.qsa_auxiliary:
                raise ValueError('MTP QSA auxiliary must be enabled')
            refs = (model, model.model_config, language, model.mtp, model.mtp.decoder,
                    qsa_attention.qsa_attention_forward, qsa_attention.qsa_core_with_aux,
                    qsa_native.qsa_core_with_aux, qsa_native.dense_implicit_enabled,
                    *(item for attention in attentions
                      for item in (attention, attention.indexer, attention.core_attention, attention.config,
                                   attention.indexer.config, attention.core_attention.config)))
        except (AttributeError, IndexError, TypeError) as exc:
            raise ValueError('invalid Flash-Next QSA model structure') from exc
        return refs

    def _settings(self):
        from . import qsa_native
        from .qsa_attention import FlashNextQSAAttention
        model, loader = self._model, self._loader
        try:
            language, model_config = model.language_model, model.model_config
            trunk = tuple(layer.self_attention for layer in language.decoder.layers
                          if isinstance(getattr(layer, 'self_attention', None), FlashNextQSAAttention))
            attentions = trunk + (model.mtp.decoder.layers[0].self_attention,)
            flags = tuple(getattr(a, '_flash_qsa_packed_shortcut', False) for a in attentions)
            if (len(flags) != 13 or any(type(flag) is not bool for flag in flags)
                    or any(flag != flags[0] for flag in flags)
                    or type(getattr(model_config, 'qsa_packed_shortcut', False)) is not bool
                    or getattr(model_config, 'qsa_packed_shortcut', False) != flags[0]
                    or getattr(language, 'flash_qsa_packed_shortcut', False) != flags[0]):
                raise ValueError('QSA packed mode differs among model and layers')
            for attention in attentions:
                indexer, config = attention.indexer, attention.config
                params = tuple(indexer.parameters())
                geometry = (indexer.compress_ratio, indexer.token_budget, indexer.block_topk,
                            config.tensor_model_parallel_size, config.context_parallel_size)
                index_config, core_config = indexer.config, attention.core_attention.config
                if (not params or any(not p.requires_grad for p in params)
                        or any(type(value) is not int for value in geometry)
                        or geometry != (4, 2048, 512, 1, 1)
                        or config.qsa_force_sparse is not False
                        or config.sequence_parallel is not False
                        or type(index_config.tensor_model_parallel_size) is not int
                        or type(index_config.context_parallel_size) is not int
                        or index_config.tensor_model_parallel_size != 1
                        or index_config.context_parallel_size != 1
                        or core_config.qsa_force_sparse is not False):
                    raise ValueError('QSA indexer, trainability or topology drift')
            expected = {'A_prime': ((2048, 4),), 'B': ((3072, 2), (3072, 4))}.get(loader.variant)
            if (expected is None or type(loader.physical) is not int
                    or type(loader.grad_accumulation) is not int
                    or (loader.physical, loader.grad_accumulation) not in expected
                    or type(loader.dp_size) is not int or loader.dp_size != 16
                    or type(model_config.seq_length) is not int
                    or model_config.seq_length != loader.physical):
                raise ValueError('model or loader geometry mismatch')
            return ThreeKQSAObserved(
                packed_shortcut=flags[0], implicit_dense=qsa_native.dense_implicit_enabled(),
                compress_ratio=4, budget_tokens=2048, physical_tokens=model_config.seq_length,
                accumulation=loader.grad_accumulation, tp=1, cp=1, force_sparse=False)
        except (AttributeError, IndexError, TypeError) as exc:
            raise ValueError('invalid 3K QSA model settings') from exc

    @staticmethod
    def _validate_code_path(enabled):
        from . import qsa_attention
        if enabled and ('all_blocks_selected' not in qsa_attention.qsa_attention_forward.__code__.co_names
                        or not callable(getattr(qsa_attention, 'all_blocks_selected', None))):
            raise ValueError('packed QSA model implementation is not installed')

    def observe(self):
        """Read live model and loader; reject ordinary post-capture drift."""
        references = self._references()
        if len(references) != len(self._initial_refs) or any(
                current is not initial for current, initial in zip(references, self._initial_refs)):
            raise RuntimeError('3K QSA model object drift')
        current = self._settings()
        self._validate_code_path(current.packed_shortcut)
        if current != self._initial_settings:
            raise RuntimeError('3K QSA model settings drift')
        return current


def create_world16_model_observer(model, loader, *, device):
    """Construct locally, then reject WORLD if any rank could not observe."""
    from torch import distributed as dist
    from .three_k_qsa_admission import agree_model_state_world16
    try:
        observer = ThreeKQSAModelObserver(model, loader)
        observed = observer.observe()
    except Exception:
        observer, observed = None, None
    agree_model_state_world16(observed, group=dist.group.WORLD, device=device)
    return observer


def preflight_observed_update(session, observer, *, device):
    """Capture local drift as a collective failure, then abort every session."""
    from .three_k_qsa_admission import preflight_no_save_update
    try:
        observed = observer.observe()
    except Exception:
        observed = None
    return preflight_no_save_update(session, observed, device=device)


def preflight_observed_model(session, observer, *, device):
    """Synchronize live QSA observation for A-prime or B and abort on drift.

    Unlike the B-specific update preflight, this does not validate staged pack
    geometry. All ranks must call in the same order before model execution.
    """
    from torch import distributed as dist
    from .three_k_qsa_admission import agree_model_state_world16
    try:
        try:
            observed = observer.observe()
        except Exception:
            observed = None
        return agree_model_state_world16(observed, group=dist.group.WORLD, device=device)
    except Exception:
        session.abort()
        raise
