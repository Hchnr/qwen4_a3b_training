"""Native Qwen chat rendering, image features, and aligned supervision."""

from __future__ import annotations

from dataclasses import dataclass
from importlib import import_module
import json
import hashlib
import math
from pathlib import Path
from typing import TYPE_CHECKING, Protocol

import numpy as np
from PIL import Image

from qwen_sft.assets import DENSE_HF_REVISIONS, model_revision, model_spec, verify_model_assets

from .action_text import ActionChunk, CHAT_END_ID, FORMAT, encode_state

if TYPE_CHECKING:
    from torch import Tensor


IGNORE_INDEX = -100
IMAGE_TOKEN_ID = 248056
VISION_START_ID = 248053
VISION_END_ID = 248054
VIDEO_TOKEN_ID = 248057
PAD_ID = 248044
_IMAGE_FACTOR = 32
_TEMPLATE_KW = {"tools": [], "reasoning_effort": "off"}


class WindowInput(Protocol):
    image: np.ndarray
    command: str
    embodiment: str
    domain: str
    hz: float
    state: np.ndarray | None
    state_mask: np.ndarray | None


@dataclass(frozen=True)
class SequenceLengths:
    prompt: int
    answer: int
    image: int
    physical: int


@dataclass(frozen=True)
class EncodedPrompt:
    input_ids: tuple[int, ...]
    pixel_values: Tensor
    image_grid_thw: Tensor
    resized_hw: tuple[int, int]
    image_tokens: int


@dataclass(frozen=True)
class EncodedSFT:
    input_ids: tuple[int, ...]
    targets: tuple[int, ...]
    pixel_values: Tensor
    image_grid_thw: Tensor
    resized_hw: tuple[int, int]
    lengths: SequenceLengths


class SequenceBudgetError(ValueError):
    def __init__(self, code: str, lengths: SequenceLengths):
        self.code = code
        self.lengths = lengths
        super().__init__(f"{code}: {lengths}")


def _static_field(value: str, name: str) -> str:
    if not isinstance(value, str) or not value.strip() or not value.isprintable():
        raise ValueError(f"invalid static {name}")
    return value


def format_prompt(window: WindowInput, chunk: ActionChunk) -> str:
    """Render user-visible text from allowlisted window-start fields."""
    if not isinstance(window.command, str) or not window.command.strip():
        raise ValueError("window command must be nonempty")
    if not math.isfinite(window.hz) or window.hz <= 0:
        raise ValueError("window frequency must be finite and positive")
    command = json.dumps(window.command, ensure_ascii=False)
    for newline in ("\x85", "\u2028", "\u2029"):
        command = command.replace(newline, "\\u%04x" % ord(newline))
    embodiment = _static_field(window.embodiment, "embodiment")
    domain = _static_field(window.domain, "domain")
    state = encode_state(window.state, window.state_mask, numeric_scale=chunk.numeric_scale)
    return (
        f"format={FORMAT} scale={chunk.numeric_scale} time=us\n"
        f"command={command}\n"
        f"embodiment={embodiment}\n"
        f"domain={domain}\n"
        f"hz={window.hz:.6g} window_ms=2000\n"
        f"rows={chunk.request}\n"
        f"{state}"
    )


def _pil_rgb(image: np.ndarray) -> Image.Image:
    array = np.asarray(image)
    if array.ndim != 3 or array.shape[0] != 3 or array.dtype != np.uint8:
        raise ValueError("expected uint8 RGB image in CHW layout")
    if not array.shape[1] or not array.shape[2]:
        raise ValueError("empty RGB image")
    return Image.fromarray(np.ascontiguousarray(array.transpose(1, 2, 0)))


def _chat_messages(prompt: str, image: Image.Image | None) -> list[dict]:
    return [{"role": "user", "content": [{"type": "image", "image": image}, {"type": "text", "text": prompt}]}]


def _image_offset(ids: list[int]) -> int:
    if ids.count(IMAGE_TOKEN_ID) != 1 or ids.count(VISION_START_ID) != 1 or ids.count(VISION_END_ID) != 1:
        raise ValueError("expected one native image placeholder and balanced delimiters")
    offset = ids.index(IMAGE_TOKEN_ID)
    if not 0 < offset < len(ids) - 1 or (ids[offset - 1], ids[offset + 1]) != (VISION_START_ID, VISION_END_ID):
        raise ValueError("unexpected native image placeholder boundaries")
    if VIDEO_TOKEN_ID in ids:
        raise ValueError("unexpected video token in single-image input")
    return offset


class QwenSFTEncoder:
    """Encode Action58 prompts and answers through the pinned multimodal processor."""

    template_kwargs = _TEMPLATE_KW

    def __init__(
        self,
        processor,
        chat_encoder,
        *,
        vision_token_budget: int = 256,
        reserved_answer_tokens: int = 896,
        max_sequence_length: int = 2048,
    ):
        if vision_token_budget <= 0 or not 0 < reserved_answer_tokens < max_sequence_length:
            raise ValueError("invalid SFT budgets")
        self.processor = processor
        self.tokenizer = processor.tokenizer
        self.chat_encoder = chat_encoder
        self.vision_token_budget = vision_token_budget
        self.reserved_answer_tokens = reserved_answer_tokens
        self.max_sequence_length = max_sequence_length
        if (
            self.tokenizer.convert_tokens_to_ids("<|im_end|>") != CHAT_END_ID
            or self.tokenizer.eos_token_id != CHAT_END_ID
            or self.tokenizer.pad_token_id != PAD_ID
            or self.processor.image_token_id != IMAGE_TOKEN_ID
            or self.processor.vision_start_token_id != VISION_START_ID
            or self.processor.vision_end_token_id != VISION_END_ID
        ):
            raise ValueError("native token IDs differ from the pinned Action58 protocol")
        image_processor = self.processor.image_processor
        if (image_processor.patch_size, image_processor.merge_size, image_processor.temporal_patch_size) != (16, 2, 2):
            raise ValueError("native image geometry differs from the pinned Action58 protocol")
        pixel_budget = vision_token_budget * _IMAGE_FACTOR**2
        self.processor_kwargs = {
            "padding": False,
            "truncation": False,
            "images_kwargs": {
                "size": {
                    "shortest_edge": min(image_processor.size["shortest_edge"], pixel_budget),
                    "longest_edge": pixel_budget,
                },
            },
        }

    @classmethod
    def from_pretrained(cls, hf_path: str | Path, *, revision: str | None = None, **kwargs) -> QwenSFTEncoder:
        """Select the chat protocol of a validated local model snapshot."""
        from transformers import AutoProcessor

        directory = Path(hf_path).resolve(strict=True)
        revision = model_revision(directory) if revision is None else revision
        verify_model_assets(directory, revision)
        if revision in DENSE_HF_REVISIONS or model_spec(revision).key == "qwen38_flash_next":
            processor = AutoProcessor.from_pretrained(directory, trust_remote_code=False, local_files_only=True)
            return _DenseSFTEncoder(processor, None, **kwargs)
        processor = AutoProcessor.from_pretrained(directory, trust_remote_code=True, local_files_only=True)
        native_module = import_module(type(processor.tokenizer).__module__)
        return cls(processor, native_module.Qwen4ChatEncoder(processor.tokenizer), **kwargs)

    def _messages(self, window, chunk, image):
        return _chat_messages(format_prompt(window, chunk), image)

    def tokenize_text(self, text):
        return self.tokenizer.tokenize_segment(text, allow_special=False)

    def _render(self, messages, *, generation):
        return self.chat_encoder.render_tokens(messages, add_generation_prompt=generation, **self.template_kwargs)

    def _render_training(self, messages):
        return self.chat_encoder.render_tokens_and_labels(
            messages, add_generation_prompt=False, **self.template_kwargs
        )

    def _processed_visual(self, messages, ids: list[int], *, generation: bool) -> EncodedPrompt:
        offset = _image_offset(ids)
        native = self.processor.apply_chat_template(
            messages,
            add_generation_prompt=generation,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
            processor_kwargs=self.processor_kwargs,
            **self.template_kwargs,
        )
        grid = native["image_grid_thw"]
        if tuple(grid.shape) != (1, 3):
            raise ValueError("expected one native image grid")
        t, h, w = grid[0].tolist()
        if t != 1 or h <= 0 or w <= 0 or h % 2 or w % 2:
            raise ValueError("unexpected image patch grid")
        count = t * h * w // 4
        if count > self.vision_token_budget:
            raise ValueError(f"visual expansion {count} exceeds budget {self.vision_token_budget}")
        expanded = tuple(ids[:offset] + [IMAGE_TOKEN_ID] * count + ids[offset + 1 :])
        pixels = native["pixel_values"]
        if tuple(pixels.shape) != (t * h * w, 3 * 2 * 16**2):
            raise ValueError("image patches disagree with image grid")
        if native["input_ids"].tolist() != [list(expanded)] or not bool(native["attention_mask"].all()):
            raise ValueError("native processor and chat encoder disagree on image expansion")
        return EncodedPrompt(expanded, pixels, grid, (16 * h, 16 * w), count)

    def unexpanded_lengths(self, window: WindowInput, chunk: ActionChunk) -> tuple[int, int, int]:
        """Exact native text lengths before image expansion, plus state in isolation."""
        messages = self._messages(window, chunk, None)
        prompt_ids = self._render(messages, generation=True)
        answer_ids = self.tokenize_text(chunk.body)
        state = encode_state(window.state, window.state_mask, numeric_scale=chunk.numeric_scale)
        state_ids = self.tokenize_text(state)
        return len(prompt_ids), len(answer_ids) + 1, len(state_ids)

    def _check_budget(self, lengths: SequenceLengths) -> None:
        if lengths.prompt + self.reserved_answer_tokens > self.max_sequence_length:
            raise SequenceBudgetError("PROMPT_BUDGET", lengths)
        if lengths.answer > self.reserved_answer_tokens:
            raise SequenceBudgetError("ANSWER_BUDGET", lengths)
        if lengths.physical > self.max_sequence_length:
            raise SequenceBudgetError("SEQUENCE_BUDGET", lengths)

    def encode_prompt(self, window: WindowInput, chunk: ActionChunk, *, enforce_budget: bool = True) -> EncodedPrompt:
        messages = self._messages(window, chunk, _pil_rgb(window.image))
        ids = self._render(messages, generation=True)
        result = self._processed_visual(messages, ids, generation=True)
        if enforce_budget:
            self._check_budget(SequenceLengths(len(result.input_ids), 0, result.image_tokens, len(result.input_ids)))
        return result

    def encode(self, window: WindowInput, chunk: ActionChunk, *, enforce_budget: bool = True,
               _test_context: str = "") -> EncodedSFT:
        if not chunk.body:
            raise ValueError("SFT requires a nonempty action answer")
        messages = self._messages(window, chunk, _pil_rgb(window.image))
        if _test_context:
            messages[0]["content"][-1]["text"] += _test_context
        prefix = self._render(messages, generation=True)
        if enforce_budget:
            # A single placeholder is the smallest possible valid expansion.
            self._check_budget(SequenceLengths(len(prefix), 0, 1, len(prefix)))
        messages.append({"role": "assistant", "content": chunk.body})
        ids, native_targets = self._render_training(messages)
        offset = _image_offset(ids)
        answer = self.tokenize_text(chunk.body) + [CHAT_END_ID]
        targets = [IGNORE_INDEX] * len(prefix) + answer
        targets.extend([IGNORE_INDEX] * (len(ids) - len(targets)))
        if (ids[:len(prefix)] != prefix or ids[len(prefix):len(prefix) + len(answer)] != answer
                or (native_targets is not None and native_targets != targets)):
            raise ValueError("native training labels disagree with prompt prefix and canonical answer")
        if enforce_budget:
            self._check_budget(SequenceLengths(len(prefix), len(answer), 1, len(ids) - 1))
        visual = self._processed_visual(messages, ids, generation=False)
        expanded_targets = tuple(targets[:offset] + [IGNORE_INDEX] * visual.image_tokens + targets[offset + 1 :])
        lengths = SequenceLengths(
            len(prefix) + visual.image_tokens - 1, len(answer), visual.image_tokens, len(visual.input_ids) - 1
        )
        if enforce_budget:
            self._check_budget(lengths)
        return EncodedSFT(visual.input_ids, expanded_targets, visual.pixel_values, visual.image_grid_thw, visual.resized_hw, lengths)


class _DenseSFTEncoder(QwenSFTEncoder):
    template_kwargs = {"tools": [], "enable_thinking": False}

    def _messages(self, window, chunk, image):
        # The stock tokenizer recognizes control tokens even inside user content.
        # Escape their opening character before giving the text to the template.
        return _chat_messages(format_prompt(window, chunk).replace("<", "\\u003c"), image)

    def tokenize_text(self, text):
        return self.tokenizer.encode(text, add_special_tokens=False)

    def _render(self, messages, *, generation):
        prompt = self.processor.apply_chat_template(
            messages, add_generation_prompt=generation, tokenize=False, **self.template_kwargs
        )
        return self.tokenize_text(prompt)

    def _render_training(self, messages):
        return self._render(messages, generation=False), None

    def encode_single_4096(self, window: WindowInput, chunk: ActionChunk, *, key: str):
        """Build an explicitly augmented, single-document test example at 4096 inputs."""
        if self.max_sequence_length != 4096 or not isinstance(key, str) or not key:
            raise ValueError("single_4096 requires a 4096 budget and a nonempty window key")
        original = self.encode(window, chunk)
        if original.lengths.physical == 4096:
            return original, {"context_augmented": False, "context_version": None, "context_sha256": None}
        if original.lengths.physical > 4096:
            raise ValueError(f"window {key}: original input exceeds 4096")

        # Every candidate uses the actual chat template and tokenizer. The image
        # contribution is fixed by the already validated original visual grid.
        paragraphs = ("observe the scene", "consider the current state", "follow the instruction")
        offset = int(hashlib.sha256(key.encode()).hexdigest()[:8], 16) % len(paragraphs)
        prefix = "\ncontext: " + ". ".join(paragraphs[offset:] + paragraphs[:offset]) + "."
        visual_extra = original.lengths.image - 1

        def context(n):
            return prefix + " a" * n

        def physical(n):
            messages = self._messages(window, chunk, None)
            messages[0]["content"][-1]["text"] += context(n)
            prompt = self._render(messages, generation=True)
            return len(prompt) + visual_extra + original.lengths.physical - original.lengths.prompt

        low, high = 0, 8192
        if physical(low) > 4096 or physical(high) < 4096:
            raise ValueError(f"window {key}: cannot construct 4096-token context")
        while low < high:
            mid = (low + high) // 2
            if physical(mid) < 4096:
                low = mid + 1
            else:
                high = mid
        # Handle tokenizer boundary effects around the insertion point.
        n = low if physical(low) == 4096 else next(
            (n for n in range(max(0, low - 64), min(8192, low + 64) + 1) if physical(n) == 4096), None
        )
        if n is None:
            raise ValueError(f"window {key}: no exact 4096-token context")
        text = context(n)
        result = self.encode(window, chunk, enforce_budget=False, _test_context=text)
        if (result.lengths.physical != 4096 or result.lengths.answer != original.lengths.answer
                or result.lengths.answer > self.reserved_answer_tokens
                or result.lengths.image != original.lengths.image):
            raise ValueError(f"window {key}: augmented sample violates length or answer budgets")
        return result, {"context_augmented": True, "context_version": "single_4096_v1",
                        "context_sha256": hashlib.sha256(text.encode()).hexdigest()}
