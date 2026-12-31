"""Structural CPU contract using the real QSA attention class; no FSDP/GPU."""
import os
import pickle
from types import SimpleNamespace

import torch
from torch import nn

from qwen_sft.megatron.flash_next import qsa_native
from qwen_sft.megatron.flash_next.qsa_attention import FlashNextQSAAttention
from qwen_sft.megatron.flash_next.three_k_qsa_model_observer import ThreeKQSAModelObserver


def attention():
    module = FlashNextQSAAttention.__new__(FlashNextQSAAttention)
    nn.Module.__init__(module)
    indexer = nn.Linear(1, 1, bias=False)
    indexer.compress_ratio, indexer.token_budget, indexer.block_topk = 4, 2048, 512
    module.indexer = indexer
    module.core_attention = nn.Identity()
    module.config = SimpleNamespace(qsa_force_sparse=False, tensor_model_parallel_size=1,
                                    context_parallel_size=1, sequence_parallel=False)
    module.indexer.config = module.config
    module.core_attention.config = module.config
    return module


def make(variant):
    model = nn.Module()
    model.model_config = SimpleNamespace(seq_length=3072 if variant == 'B' else 2048)
    model.language_model = nn.Module()
    model.language_model.decoder = nn.Module()
    model.language_model.decoder.layers = nn.ModuleList()
    for _ in range(12):
        layer = nn.Module()
        layer.self_attention = attention()
        model.language_model.decoder.layers.append(layer)
    model.language_model.flash_qsa_layer_indices = tuple(range(12))
    model.mtp = nn.Module()
    model.mtp.decoder = nn.Module()
    model.mtp.decoder.qsa_auxiliary = True
    layer = nn.Module()
    layer.self_attention = attention()
    model.mtp.decoder.layers = nn.ModuleList([layer])
    physical, ga = (3072, 2) if variant == 'B' else (2048, 4)
    loader = SimpleNamespace(variant=variant, physical=physical, grad_accumulation=ga, dp_size=16)
    return model, loader


def rejected(fn):
    try:
        fn()
    except (RuntimeError, ValueError):
        return
    raise AssertionError('expected fail-closed model observer')


def main():
    os.environ['QWEN_FLASH_QSA_DENSE_IMPLICIT'] = '0'
    qsa_native._DENSE_MODE = None
    for variant in ('A_prime', 'B'):
        model, loader = make(variant)
        observer = ThreeKQSAModelObserver(model, loader)
        observed = observer.observe()
        assert observed.packed_shortcut is False and observed.implicit_dense is False
        assert observed.physical_tokens == loader.physical and observed.accumulation == loader.grad_accumulation
        rejected(lambda: pickle.dumps(observer))
        # A wrapper retaining the exact model objects should not alter identity.
        wrapper = nn.Module()
        wrapper.add_module('module', model)
        assert observer.observe() == observed
        attention0 = model.language_model.decoder.layers[0].self_attention
        attention0.indexer.block_topk = 511
        rejected(observer.observe)
        attention0.indexer.block_topk = 512
        attention0.indexer.config.tensor_model_parallel_size = 2
        rejected(observer.observe)
        attention0.indexer.config.tensor_model_parallel_size = 1
        model.mtp.decoder.layers[0].self_attention._flash_qsa_packed_shortcut = True
        rejected(observer.observe)
        model.mtp.decoder.layers[0].self_attention._flash_qsa_packed_shortcut = False
        saved = model.language_model.decoder.layers[0].self_attention
        model.language_model.decoder.layers[0].self_attention = attention()
        rejected(observer.observe)
        model.language_model.decoder.layers[0].self_attention = saved
        loader.grad_accumulation += 1
        rejected(observer.observe)
        loader.grad_accumulation -= 1
        assert observer.observe() == observed
        os.environ['QWEN_FLASH_QSA_DENSE_IMPLICIT'] = '1'
        rejected(observer.observe)
        os.environ['QWEN_FLASH_QSA_DENSE_IMPLICIT'] = '0'
        assert observer.observe() == observed
        for layer in model.language_model.decoder.layers:
            layer.self_attention._flash_qsa_packed_shortcut = True
        model.mtp.decoder.layers[0].self_attention._flash_qsa_packed_shortcut = True
        model.model_config.qsa_packed_shortcut = True
        model.language_model.flash_qsa_packed_shortcut = True
        # The packed shortcut is now installed. A fresh observer must see all
        # thirteen consistent flags and reject a post-construction mode change.
        packed_observer = ThreeKQSAModelObserver(model, loader)
        assert packed_observer.observe().packed_shortcut is True
        model.mtp.decoder.layers[0].self_attention._flash_qsa_packed_shortcut = False
        rejected(packed_observer.observe)
    print('PASS real QSA class structural proxy: A-prime/B, drift, wrapper, 13 layers, implicit env')
    print('No real full model, FSDP wrapping, runtime dispatch, or MFU tested.')


if __name__ == '__main__':
    main()
