"""Unregistered PP2 Flash-Next vision/language stage wrappers.

These wrappers are not a complete training integration.  In particular, the
caller must bind the stage-zero PLE owner, provide matching metadata to both
stages, adapt the schedule, and load stage-local weights before training.
"""

import torch
from megatron.bridge.models.qwen.qwen3.modeling.utils import reorganize_inputs
from megatron.bridge.models.qwen.qwen4_exp.modeling.vl_model import Qwen4ExpVLModel
from megatron.core.transformer.module import MegatronModule

from .pp2_language import pp2_language_forward
from .vl_model import FlashNextLanguageModel


class PP2LanguageModel(FlashNextLanguageModel):
    """A Core HybridModel stage that receives both pipeline tensors."""

    def set_input_tensor(self, input_tensor):
        values = input_tensor if isinstance(input_tensor, list) else [input_tensor]
        if self.flash_pp2_layout.stage == 0:
            if any(x is not None for x in values):
                raise ValueError('PP2 first stage cannot receive a pipeline tensor')
            self._flash_pp2_input = None
        else:
            if len(values) != 2 or not all(isinstance(x, torch.Tensor) for x in values):
                raise ValueError('PP2 final stage requires hidden and embedding tensors')
            self._flash_pp2_input = tuple(values)

    def forward(self, input_ids, position_ids, attention_mask, *, decoder_input=None, labels,
                packed_seq_params, flash_metadata, mtp=None):
        if self.flash_pp2_layout.stage == 0:
            hidden = None
        else:
            if decoder_input is not None or getattr(self, '_flash_pp2_input', None) is None:
                raise ValueError('PP2 final stage requires its scheduled pipeline input')
            hidden, decoder_input = self._flash_pp2_input
            self._flash_pp2_input = None
        return pp2_language_forward(self, input_ids, position_ids, attention_mask,
                                    decoder_input=decoder_input, labels=labels,
                                    packed_seq_params=packed_seq_params,
                                    flash_metadata=flash_metadata, mtp=mtp,
                                    boundary_hidden=hidden)


class PP2VisionStage(Qwen4ExpVLModel):
    """Stage 0 owns the actual vision encoder and input embedding."""

    def __init__(self, config, language_model, pg_collection):
        if language_model.flash_pp2_layout.stage != 0:
            raise ValueError('vision must be on PP2 stage 0')
        super().__init__(config, language_model, pg_collection)
        self.pre_process, self.post_process = True, False
        self.flash_pp2_ple_owner_unbound = True

    def forward(self, input_ids, position_ids=None, attention_mask=None, *, pixel_values=None,
                image_grid_thw=None, labels=None, packed_seq_params=None, flash_metadata=None):
        if self.flash_pp2_ple_owner_unbound:
            raise RuntimeError('PP2 stage-zero PLE owner has not been installed and verified')
        if (position_ids is None or position_ids.ndim != 3
                or pixel_values is None or image_grid_thw is None
                or not pixel_values.numel() or not image_grid_thw.numel()):
            raise ValueError('PP2 requires explicit mRoPE positions and non-empty visual input')
        cfg = self.model_config
        merge = cfg.vision_config['spatial_merge_size']
        vision_data, grid, vision_mask = reorganize_inputs(
            input_ids=input_ids, pixel_values=pixel_values, pixel_values_videos=None,
            image_grid_thw=image_grid_thw, video_grid_thw=None, image_input_mask=None,
            video_input_mask=None, image_token_id=cfg.image_token_id,
            video_token_id=cfg.video_token_id, square_merge_size=merge**2)
        embedding = self.language_model.embedding(input_ids=input_ids, position_ids=None)
        if vision_data is None or not vision_data.numel():
            raise ValueError('no visual features reached the PP2 vision model')
        visual, _ = self.vision_model(hidden_states=vision_data, grid_thw=grid)
        from .mfu_runtime import record_vision
        record_vision(vision_data, grid, visual)
        if int(vision_mask.sum().item()) != visual.shape[0] or visual.shape[0] == 0:
            raise ValueError('PP2 visual token count differs from encoder output')
        embedding = embedding.transpose(0, 1).clone()
        embedding[vision_mask] = visual.to(embedding.dtype)
        embedding = embedding.transpose(0, 1).contiguous()
        return self.language_model(input_ids, position_ids, attention_mask,
                                   decoder_input=embedding, labels=labels,
                                   packed_seq_params=packed_seq_params,
                                   flash_metadata=flash_metadata)


def mark_pp2_ple_owner_bound(model):
    """Admit forward only after installing the stage-local frozen host owner."""
    from megatron.bridge.models.qwen.qwen4_exp.modeling.ep_ngram_embedding import FrozenEPNgramEmbedding

    if not isinstance(model, PP2VisionStage) or not model.flash_pp2_ple_owner_unbound:
        raise ValueError('expected an unbound PP2 vision stage')
    embeddings = [x for x in model.modules() if isinstance(x, FrozenEPNgramEmbedding)]
    if (len(embeddings) != 1 or getattr(embeddings[0], '_qwen_sft_frozen_engram', False) is not True
            or not hasattr(embeddings[0], '_frozen_host_engram_owner')
            or embeddings[0].ep_group is not model.pg_collection.ep
            or embeddings[0].weight.device.type != 'cpu' or embeddings[0].weight.is_meta
            or embeddings[0].weight.requires_grad):
        raise ValueError('PP2 PLE owner is not a real stage-local frozen host table')
    model.flash_pp2_ple_owner_unbound = False


class PP2OutputStage(MegatronModule):
    """Stage 1 owns the actual Core decoder tail, shared head and MTP."""

    def __init__(self, language_model, mtp, pg_collection):
        if language_model.flash_pp2_layout.stage != 1 or mtp is None:
            raise ValueError('PP2 output stage requires stage 1 and its MTP')
        super().__init__(config=language_model.config)
        self.language_model = language_model
        self.mtp = mtp
        self.pg_collection = pg_collection
        self.pre_process, self.post_process = False, True
        self.model_type = language_model.model_type
        self.share_embeddings_and_output_weights = language_model.share_embeddings_and_output_weights

    def set_input_tensor(self, input_tensor):
        self.language_model.set_input_tensor(input_tensor)

    def shared_embedding_or_output_weight(self):
        return self.language_model.shared_embedding_or_output_weight()

    def forward(self, input_ids, position_ids=None, attention_mask=None, *, labels=None,
                packed_seq_params=None, flash_metadata=None):
        if position_ids is None:
            raise ValueError('PP2 final stage requires explicit shared mRoPE positions')
        return self.language_model(input_ids, position_ids, attention_mask, labels=labels,
                                   packed_seq_params=packed_seq_params,
                                   flash_metadata=flash_metadata, mtp=self.mtp)
