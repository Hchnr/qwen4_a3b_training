"""Keep the released CUA turn format while encoding it for the native Qwen4 model."""

from dataclasses import dataclass
from pathlib import Path
import re

from PIL import Image

from qwen_sft.assets import QWEN4_HF_REVISION, verify_model_assets
from qwen_sft.sft.collate import TokenBatch
from qwen_sft.sft.conversation import IMAGE_TOKEN_ID, VIDEO_TOKEN_ID, SequenceLengths

from .dialogue import DialogueEncoder, _Image, _read_dialogue


_LITERAL = "\ue000"
_LITERAL_MARKER = re.compile(_LITERAL + r"(\d+)\ue001")
_THINK_TAGS = frozenset({"<think>", "</think>"})


class DialogueTooLong(ValueError):
    """An otherwise valid Qwen4 dialogue exceeds the plan's shifted token cap."""

    def __init__(self, length: int, maximum: int):
        self.length = length
        super().__init__(f"Dialogue length {length} exceeds the {maximum} token budget")


@dataclass(frozen=True)
class _PreparedDialogue:
    ids: list[int]
    mask: list[bool]
    images: list[_Image]
    image_tokens: list[int]
    lengths: SequenceLengths
    action: bool


class Qwen4DialogueEncoder(DialogueEncoder):
    """Render the pinned release Jinja and send native, unexpanded IDs to the processor."""

    def __init__(self, processor, **kwargs):
        super().__init__(processor, **kwargs)
        specials = sorted(set(self.tokenizer.special_tokens) | {_LITERAL}, key=lambda token: (-len(token), token))
        self._literal_controls = re.compile("|".join(map(re.escape, specials)))

    @classmethod
    def from_pretrained(cls, hf_path: str | Path, *, revision: str = QWEN4_HF_REVISION,
                        template: Path, max_sequence_length: int = 32768, vision_token_budget: int = 512):
        from transformers import AutoProcessor

        if revision != QWEN4_HF_REVISION:
            raise ValueError("Expected the pinned Qwen4-35B-A3B dialogue model")
        model = Path(hf_path).resolve(strict=True)
        verify_model_assets(model, revision)
        processor = AutoProcessor.from_pretrained(model, trust_remote_code=True, local_files_only=True)
        return cls(processor, template=Path(template).read_text(encoding="utf-8"),
                   max_sequence_length=max_sequence_length, vision_token_budget=vision_token_budget)

    def _render(self, messages):
        from transformers.utils.chat_template_utils import render_jinja_template

        literals = []

        def protect(value, *, inline_reasoning=False):
            def replace(match):
                token = match[0]
                # In the published VQA format the assistant can carry reasoning inline.
                if inline_reasoning and token in _THINK_TAGS:
                    return token
                literals.append(token)
                return f"{_LITERAL}{len(literals) - 1}\ue001"
            return self._literal_controls.sub(replace, value)

        protected = []
        for message in messages:
            copy = dict(message)
            content = message["content"]
            inline_reasoning = (
                message["role"] == "assistant" and "reasoning_content" not in message
            )
            if isinstance(content, str):
                copy["content"] = protect(content, inline_reasoning=inline_reasoning and "</think>" in content)
            else:
                rendered_text = "".join(part["text"] for part in content if part["type"] == "text")
                inline_reasoning = inline_reasoning and "</think>" in rendered_text
                copy["content"] = [
                    {**part, "text": protect(part["text"], inline_reasoning=inline_reasoning)}
                    if part["type"] == "text" else part
                    for part in content
                ]
            if "reasoning_content" in message:
                copy["reasoning_content"] = protect(message["reasoning_content"])
            protected.append(copy)

        rendered, _ = render_jinja_template(
            conversations=[protected], chat_template=self.template,
            add_generation_prompt=False, enable_thinking=False,
        )
        text, = rendered
        ids = []
        offset = 0
        # Role/image controls emitted by the release template are native tokens.
        # Special-looking strings from dialogue content retain their literal bytes.
        for marker in _LITERAL_MARKER.finditer(text):
            ids.extend(self.tokenizer.tokenize_segment(text[offset:marker.start()], allow_special=True))
            ids.extend(self.tokenizer.tokenize_segment(literals[int(marker[1])], allow_special=False))
            offset = marker.end()
        ids.extend(self.tokenizer.tokenize_segment(text[offset:], allow_special=True))
        return text, ids, protected

    def _prepare(self, row, media_root, source):
        messages, flags, images, action = _read_dialogue(row, media_root, source)
        if images and not action:
            from transformers.models.qwen2_vl.image_processing_qwen2_vl import smart_resize

            size = self._vqa_image_size(len(images))
            sized = []
            for path in images:
                with Image.open(path) as image:
                    height, width = smart_resize(image.height, image.width, factor=32,
                                                 min_pixels=size["shortest_edge"], max_pixels=size["longest_edge"])
                if width * height > size["longest_edge"]:
                    raise ValueError("VQA image cannot fit its token budget")
                sized.append(_Image(path, width, height))
            images = sized
        text, raw_ids, protected = self._render(messages)
        mask = self._supervision(raw_ids, protected, flags, text)
        counts = [image.width * image.height // 32**2 for image in images]
        if any(count > self.vision_token_budget for count in counts):
            raise ValueError("Published image geometry exceeds the vision token budget")
        if raw_ids.count(IMAGE_TOKEN_ID) != len(counts) or VIDEO_TOKEN_ID in raw_ids:
            raise ValueError("Dialogue placeholders disagree with its published image references")
        if any(token == IMAGE_TOKEN_ID and keep for token, keep in zip(raw_ids, mask, strict=True)):
            raise ValueError("Dialogue attempted to supervise an image token")
        supervised = sum(mask)
        if not supervised:
            raise ValueError("Dialogue has no supervised output tokens")
        physical = len(raw_ids) - 1 + sum(counts) - len(counts)
        if physical > self.max_sequence_length:
            raise DialogueTooLong(physical, self.max_sequence_length)
        return _PreparedDialogue(
            raw_ids, mask, images, counts,
            SequenceLengths(physical - supervised, supervised, sum(counts), physical), action,
        )

    def measure(self, row: dict, *, media_root: Path, expected_source: str | None = None) -> SequenceLengths:
        return self._prepare(row, Path(media_root), expected_source).lengths

    def encode(self, row: dict, *, media_root: Path, expected_source: str | None = None) -> TokenBatch:
        import torch

        prepared = self._prepare(row, Path(media_root), expected_source)
        ids, expanded_mask = [], []
        expansion = iter(prepared.image_tokens)
        for token, keep in zip(prepared.ids, prepared.mask, strict=True):
            repetitions = next(expansion) if token == IMAGE_TOKEN_ID else 1
            ids.extend([token] * repetitions)
            expanded_mask.extend([keep] * repetitions)
        if prepared.images:
            image_kwargs = {"do_resize": False} if prepared.action else {
                "do_resize": True, "size": self._vqa_image_size(len(prepared.images)),
            }
            out = self.processor(input_ids=[prepared.ids],
                                 images=self._load_images(prepared.images, prepared.action),
                                 images_kwargs=image_kwargs, padding=False, truncation=False,
                                 return_tensors="pt")
            grid, pixels = out["image_grid_thw"], out["pixel_values"]
            expected = [[1, image.height // 16, image.width // 16] for image in prepared.images]
            if (grid.tolist() != expected or out["input_ids"].tolist() != [ids]
                    or pixels.shape != (sum(h * w for _, h, w in expected), 1536)):
                raise ValueError("Qwen4 processor disagrees with dialogue length, image geometry or order")
        else:
            grid = torch.empty((0, 3), dtype=torch.long)
            pixels = torch.empty((0, 1536), dtype=torch.float32)
        inputs = torch.tensor(ids, dtype=torch.long)
        mask = torch.tensor(expanded_mask[1:], dtype=torch.bool)
        return TokenBatch(inputs[:-1][None], inputs[1:].masked_fill(~mask, 0)[None],
                          mask.float()[None], pixels, grid, prepared.lengths)
