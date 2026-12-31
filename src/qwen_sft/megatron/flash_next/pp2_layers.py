"""Actual Qwen4-Exp hybrid layers with PP-aware global layer numbers."""

from megatron.bridge.models.qwen.qwen4_exp.modeling.model import Qwen4ExpTransformerLayer

from .qsa_layer import _FlashNextQSAForward


class PP2HybridLayer(Qwen4ExpTransformerLayer):
    """Use Core's already-offset number exactly once when selecting a spec.

    Pinned Qwen4ExpHybridLayer discards ``add_layer_offset=False`` supplied
    by HybridStack.  HyperConnectionTransformerLayer also does not accept
    that argument.  Select the global spec first, then pass a local number;
    TransformerLayer adds the stage offset exactly once.
    """

    def __init__(self, config, *, layer_specs, layer_number, pg_collection, name=None,
                 add_layer_offset=False, pp_layer_offset=None, is_mtp_layer=False, **kwargs):
        if (type(layer_number) is not int or layer_number < 1 or layer_number > len(layer_specs)
                or add_layer_offset is not False or is_mtp_layer or kwargs):
            raise ValueError('unexpected PP2 hybrid layer construction')
        if pp_layer_offset not in (0, 24):
            raise ValueError('unexpected PP2 global layer offset')
        if not (pp_layer_offset < layer_number <= pp_layer_offset + 24):
            raise ValueError('global layer does not belong to this PP2 stage')
        super().__init__(config=config, submodules=layer_specs[layer_number - 1].submodules,
                         layer_number=layer_number - pp_layer_offset,
                         pg_collection=pg_collection, name=name)


class PP2QSALayer(_FlashNextQSAForward, PP2HybridLayer):
    """Run actual QSA attention and preserve its explicit auxiliary loss."""
