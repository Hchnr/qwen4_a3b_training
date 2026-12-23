"""Greedy generation from a native Qwen image-text prompt."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

from qwen_sft.assets import inspect_weights
from qwen_sft.sft.action_text import CHAT_END_ID
from qwen_sft.sft.conversation import PAD_ID, EncodedPrompt


_MODEL_ARCHITECTURES = {
    "qwen4_moe": ("Qwen4MoeForConditionalGeneration", "num_mtp_layers"),
    "qwen3_5": ("Qwen3_5ForConditionalGeneration", "mtp_num_hidden_layers"),
}


@dataclass(frozen=True)
class GeneratedAnswer:
    body: str
    end_token_id: int | None
    tokens: int
    finish_reason: str
    first_token_s: float | None
    total_s: float


class _TokenTiming:
    def __init__(self) -> None:
        self.start = time.perf_counter()
        self.prompt_received = False
        self.first_token_s: float | None = None

    def put(self, _):
        if not self.prompt_received:
            self.prompt_received = True
        elif self.first_token_s is None:
            self.first_token_s = time.perf_counter() - self.start

    def end(self):
        pass


class HFGenerator:
    def __init__(self, model, processor):
        self.model = model
        self.processor = processor

    @classmethod
    def from_pretrained(cls, checkpoint: Path, *, reference: Path, processor, device_map: str = "auto") -> HFGenerator:
        import torch
        import transformers

        checkpoint = checkpoint.resolve(strict=True)
        reference = reference.resolve(strict=True)
        source = inspect_weights(reference)
        loaded = source if checkpoint == reference else inspect_weights(checkpoint)
        source_params = {name: (item.dtype, item.shape) for name, item in source.items() if not name.startswith("mtp.")}
        loaded_params = {name: (item.dtype, item.shape) for name, item in loaded.items() if not name.startswith("mtp.")}
        if source_params != loaded_params:
            raise ValueError("HF checkpoint tensor names, shapes or dtypes differ from the official snapshot")
        if set(loaded) - source.keys():
            raise ValueError("HF checkpoint contains tensors absent from the official snapshot")

        options = {"local_files_only": True, "trust_remote_code": False}
        cfg = transformers.AutoConfig.from_pretrained(checkpoint, **options)
        source_cfg = cfg if checkpoint == reference else transformers.AutoConfig.from_pretrained(reference, **options)
        architecture = _MODEL_ARCHITECTURES.get(source_cfg.model_type)
        if (
            architecture is None or cfg.model_type != source_cfg.model_type
            or cfg.architectures != source_cfg.architectures or cfg.architectures != [architecture[0]]
            or not getattr(cfg, "vision_config", None) or getattr(cfg, "language_model_only", False)
        ):
            raise ValueError("evaluation checkpoint must match a supported reference Qwen vision-language architecture")
        model_class, mtp_layers = architecture
        setattr(cfg.text_config, mtp_layers, 0)
        model, loading = getattr(transformers, model_class).from_pretrained(
            checkpoint, config=cfg, local_files_only=True, use_safetensors=True, dtype=torch.bfloat16,
            device_map=device_map, output_loading_info=True, use_kernels=False,
        )
        unexpected = [name for name in loading.get("unexpected_keys", []) if not name.startswith("mtp.")]
        if unexpected or any(loading.get(key) for key in ("missing_keys", "mismatched_keys", "error_msgs")):
            raise RuntimeError("HF evaluation model did not load all expected language and vision weights")
        return cls(model.eval(), processor)

    def generate(self, prompt: EncodedPrompt, *, answer_tokens: int) -> GeneratedAnswer:
        import torch
        from transformers import GenerationConfig

        if type(answer_tokens) is not int or answer_tokens < 1:
            raise ValueError("answer_tokens must be a positive integer")
        device = self.model.get_input_embeddings().weight.device
        if device.type == "meta":
            raise RuntimeError("HF model input embedding is offloaded without an execution device")
        rows = [list(prompt.input_ids)]
        input_ids = torch.tensor(rows, dtype=torch.long, device=device)
        token_types = self.processor.create_mm_token_type_ids(rows)
        mm_types = torch.as_tensor(token_types, dtype=torch.int32, device=device)
        if mm_types.shape != input_ids.shape or int((mm_types == 1).sum()) != prompt.image_tokens:
            raise ValueError("HF visual token types disagree with native vision expansion")
        pixels = prompt.pixel_values.to(device)
        grid = prompt.image_grid_thw.to(device)
        timing = _TokenTiming()
        with torch.inference_mode():
            generated = self.model.generate(
                input_ids=input_ids,
                attention_mask=torch.ones_like(input_ids),
                mm_token_type_ids=mm_types,
                pixel_values=pixels,
                image_grid_thw=grid,
                generation_config=GenerationConfig(
                    do_sample=False, num_beams=1, use_cache=True, max_new_tokens=answer_tokens,
                    eos_token_id=CHAT_END_ID, pad_token_id=PAD_ID,
                ),
                streamer=timing,
            )
        tokens = generated[0].tolist()
        if tokens[:len(rows[0])] != rows[0]:
            raise RuntimeError("generated IDs do not start with the evaluated user prompt")
        tail = tokens[len(rows[0]):]
        total = time.perf_counter() - timing.start
        if CHAT_END_ID in tail:
            if tail[-1] != CHAT_END_ID or tail.count(CHAT_END_ID) != 1:
                raise RuntimeError("decoder continued generating after the action terminator")
            return GeneratedAnswer(
                self.processor.tokenizer.decode(tail[:-1]), CHAT_END_ID, len(tail), "eos", timing.first_token_s, total,
            )
        reason = "answer_budget" if len(tail) == answer_tokens else "unexpected_stop"
        return GeneratedAnswer(self.processor.tokenizer.decode(tail), None, len(tail), reason, timing.first_token_s, total)
