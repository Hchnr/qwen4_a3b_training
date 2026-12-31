"""Encode externally published ActionTrace and Reasoning VQA conversations."""

from collections import defaultdict
from dataclasses import dataclass
from io import BytesIO
import json
import math
import os
from pathlib import Path

from PIL import Image

from qwen_sft.assets import QWEN38_HF_REVISION, verify_model_assets
from qwen_sft.sft.action_text import CHAT_END_ID
from qwen_sft.sft.collate import TokenBatch
from qwen_sft.sft.conversation import IMAGE_TOKEN_ID, PAD_ID, VIDEO_TOKEN_ID, SequenceLengths

from ._cosmos.media_decode import SupervisedVideoDecoder


@dataclass(frozen=True)
class _Image:
    path: Path
    width: int
    height: int
    timestamp: float | None = None
    jpeg_span: tuple[int, int] | None = None


def _local_file(root: Path, value) -> Path:
    if not isinstance(value, str) or not value or '://' in value:
        raise ValueError('Dialogue media must refer to a mounted local file')
    path = Path(value)
    if path.is_absolute():
        return path
    return (root / path).resolve()


def _action_image(ref: dict, root: Path) -> _Image:
    path = _local_file(root, ref.get('video'))
    width, height = ref.get('width'), ref.get('height')
    if (width, height) not in ((448, 320), (512, 288)):
        raise ValueError('Unsupported published ActionTrace image geometry')
    timestamp = ref.get('pts_s')
    if type(timestamp) not in (int, float) or not math.isfinite(timestamp) or timestamp < 0:
        raise ValueError('Invalid ActionTrace frame timestamp')
    if path.suffix.lower() == '.tar':
        offset, size = ref.get('offset'), ref.get('size')
        if (ref.get('storage') != 'indexed_jpeg_tar_v1' or type(offset) is not int or offset < 0
                or type(size) is not int or not 0 < size <= 16 * 1024 * 1024 or (width, height) != (448, 320)):
            raise ValueError('Invalid ActionTrace indexed JPEG reference')
        return _Image(path, width, height, jpeg_span=(offset, size))
    if path.suffix.lower() != '.mp4':
        raise ValueError('Unsupported ActionTrace media container')
    return _Image(path, width, height, timestamp=timestamp)


def _read_dialogue(row: dict, root: Path, expected_source: str | None):
    if row.get('type') != 'understanding' or not isinstance(row.get('id'), str) or not row['id']:
        raise ValueError('Expected an Understanding catalogue row with a dialogue ID')
    data = row.get('data')
    if isinstance(data, str):
        data = json.loads(data)
    if not isinstance(data, dict) or not isinstance(data.get('messages'), list) or not data['messages']:
        raise ValueError('Expected dialogue messages')
    messages = data['messages']
    roles, images = [], []
    for index, message in enumerate(messages):
        if not isinstance(message, dict) or message.get('role') not in {'system', 'user', 'assistant'}:
            raise ValueError('Unsupported dialogue message role')
        role, content = message['role'], message.get('content')
        roles.append(role)
        if role == 'system' and index:
            raise ValueError('The system message must come first')
        if message.get('tool_calls') or ('reasoning_content' in message and role != 'assistant'):
            raise ValueError('Unsupported dialogue message structure')
        if 'reasoning_content' in message and not isinstance(message['reasoning_content'], str):
            raise ValueError('Dialogue reasoning content must be text')
        if isinstance(content, str):
            has_text = bool(content.strip())
        elif isinstance(content, list):
            has_text = False
            for part in content:
                if not isinstance(part, dict):
                    raise ValueError('Expected dialogue content objects')
                kind = part.get('type')
                if kind == 'text' and isinstance(part.get('text'), str):
                    has_text |= bool(part['text'].strip())
                elif kind == 'image' and role == 'user' and isinstance(part.get('image'), str):
                    images.append(part['image'])
                else:
                    raise ValueError('Unsupported dialogue content or media kind')
        else:
            raise ValueError('Invalid dialogue message content')
        if role == 'assistant' and not has_text:
            raise ValueError('Assistant turn has no answer')
    turns = roles.count('assistant')
    if not turns or roles[-1] != 'assistant' or 'user' not in roles:
        raise ValueError('The dialogue must contain user input and end in an assistant turn')
    media = data.get('media')
    action = 'media' in data or 'media_format' in data
    if expected_source is not None and expected_source != ('action' if action else 'vqa'):
        raise ValueError('Dialogue media schema disagrees with its configured source')
    flags = data.get('assistant_loss', None if action else [True] * turns)
    if (not isinstance(flags, list) or len(flags) != turns or any(type(flag) is not bool for flag in flags)
            or not any(flags)):
        raise ValueError('Invalid per-assistant supervision flags')
    if action:
        if (data.get('media_format') != 'lhxk_video_v1' or not isinstance(media, list) or not media
                or any(not isinstance(ref, dict) for ref in media)
                or [ref.get('image_id') for ref in media] != images or roles != ['system'] + ['user', 'assistant'] * turns
                or not flags[-1] or flags != sorted(flags)):
            raise ValueError('Invalid ActionTrace frame order or dialogue supervision')
        return messages, flags, [_action_image(ref, root) for ref in media], True
    return messages, flags, [_local_file(root, path) for path in images], False


def _vq_resize(width: int, height: int, budget: int) -> tuple[int, int]:
    """Compute the Qwen vision-grid resize with Qwen's 32-pixel merge stride."""
    if min(width, height) < 1 or max(width, height) > 200 * min(width, height):
        raise ValueError('Invalid VQA source image aspect ratio')
    w = max(32, round(width / 32) * 32)
    h = max(32, round(height / 32) * 32)
    if w * h > budget * 32**2:
        scale = math.sqrt(width * height / (budget * 32**2))
        w = max(32, math.floor(width / (32 * scale)) * 32)
        h = max(32, math.floor(height / (32 * scale)) * 32)
    elif w * h < 4 * 32**2:
        scale = math.sqrt(4 * 32**2 / (width * height))
        w = max(32, math.ceil(width * scale / 32) * 32)
        h = max(32, math.ceil(height * scale / 32) * 32)
    if w * h > budget * 32**2:
        raise ValueError('VQA image cannot fit its token budget')
    return w, h


class DialogueEncoder:
    """Read and align one independently shifted Qwen3.8 dialogue at a time.

    The instance owns a lazy video helper. Use one instance per reader thread,
    and close it when the thread's loader is disposed.
    """

    def __init__(self, processor, *, template: str, max_sequence_length: int, vision_token_budget: int):
        if not template.strip() or max_sequence_length < 2 or vision_token_budget < 4:
            raise ValueError('Invalid dialogue template or token budgets')
        self.processor = processor
        self.tokenizer = processor.tokenizer
        self.template = template
        self.max_sequence_length = max_sequence_length
        self.vision_token_budget = vision_token_budget
        self._decoder = None
        self._start = self.tokenizer.convert_tokens_to_ids('<|im_start|>')
        visual = processor.image_processor
        if (self.tokenizer.eos_token_id, self.tokenizer.pad_token_id, processor.image_token_id,
                visual.patch_size, visual.merge_size, visual.temporal_patch_size) != (
                CHAT_END_ID, PAD_ID, IMAGE_TOKEN_ID, 16, 2, 2) or self._start in (None, CHAT_END_ID, PAD_ID):
            raise ValueError('Processor differs from the pinned Qwen3.8 dialogue protocol')

    @classmethod
    def from_pretrained(cls, hf_path: str | Path, *, revision: str = QWEN38_HF_REVISION,
                        template: Path, max_sequence_length: int = 32768, vision_token_budget: int = 512):
        from transformers import AutoProcessor

        if revision != QWEN38_HF_REVISION:
            raise ValueError('External dialogue training currently supports the pinned Qwen3.8-27B model')
        model = Path(hf_path).resolve(strict=True)
        verify_model_assets(model, revision)
        processor = AutoProcessor.from_pretrained(model, trust_remote_code=False, local_files_only=True)
        return cls(processor, template=Path(template).read_text(encoding='utf-8'),
                   max_sequence_length=max_sequence_length, vision_token_budget=vision_token_budget)

    def close(self) -> None:
        if self._decoder is not None:
            self._decoder.close()
            self._decoder = None

    def measure(self, row: dict, *, media_root: Path, expected_source: str | None = None) -> SequenceLengths:
        """Measure exact shifted lengths without materializing video frames or image patches."""
        _, _, _, _, lengths, _ = self._prepare(row, Path(media_root), expected_source)
        return lengths

    def _prepare(self, row, media_root, source):
        messages, flags, images, action = _read_dialogue(row, media_root, source)
        if not action and images:
            budget = min(self.vision_token_budget, int(self.max_sequence_length * 0.8) // len(images))
            if budget < 4:
                raise ValueError('Too many VQA images for the sequence budget')
            specs = []
            for path in images:
                with Image.open(path) as image:
                    specs.append(_Image(path, *_vq_resize(*image.size, budget)))
            images = specs
        text = self.tokenizer.apply_chat_template(messages, chat_template=self.template, tokenize=False,
                                                  add_generation_prompt=False, enable_thinking=False)
        ids = self.tokenizer.encode(text, add_special_tokens=False)
        mask = self._supervision(ids, messages, flags, text)
        counts = [image.width * image.height // 32**2 for image in images]
        if any(count > self.vision_token_budget for count in counts):
            raise ValueError('Published image geometry exceeds the vision token budget')
        if ids.count(IMAGE_TOKEN_ID) != len(counts) or VIDEO_TOKEN_ID in ids:
            raise ValueError('Dialogue placeholders disagree with its published image references')
        expanded, expanded_mask = [], []
        vision = iter(counts)
        for token, keep in zip(ids, mask, strict=True):
            repetitions = next(vision) if token == IMAGE_TOKEN_ID else 1
            if token == IMAGE_TOKEN_ID and keep:
                raise ValueError('Dialogue attempted to supervise an image token')
            expanded.extend([token] * repetitions)
            expanded_mask.extend([keep] * repetitions)
        physical = len(expanded) - 1
        if physical > self.max_sequence_length:
            raise ValueError(f'Dialogue length {physical} exceeds the {self.max_sequence_length} token budget')
        supervised = sum(expanded_mask)
        return text, expanded, expanded_mask, images, SequenceLengths(
            physical - supervised, supervised, sum(counts), physical
        ), action

    def _supervision(self, ids, messages, flags, text):
        # The release template keeps all assistant reasoning. Validate this per turn
        # so a model-default template cannot silently drop a supervised rationale.
        bodies = text.split('<|im_start|>')
        starts = [i for i, token in enumerate(ids) if token == self._start]
        ends = [i for i, token in enumerate(ids) if token == CHAT_END_ID]
        if (len(starts) != len(messages) or len(ends) != len(messages) or len(bodies) != len(messages) + 1
                or not starts or starts[0] != 0 or ends[-1] != len(ids) - 2):
            raise ValueError('Unexpected or truncated dialogue template boundaries')
        result = [False] * len(ids)
        turn = iter(flags)
        for i, (message, body, start, end) in enumerate(zip(messages, bodies[1:], starts, ends, strict=True)):
            role = message['role']
            header = self.tokenizer.encode(f'<|im_start|>{role}\n', add_special_tokens=False)
            first_target = start + len(header)
            if (ids[start:first_target] != header or first_target > end or (i and ends[i - 1] >= start)
                    or not body.startswith(f'{role}\n')):
                raise ValueError('Unexpected dialogue message header')
            if role == 'assistant':
                reasoning = message.get('reasoning_content')
                if reasoning is not None and not body.startswith(
                    f'assistant\n<think>\n{reasoning.strip()}\n</think>\n\n'
                ):
                    raise ValueError('The all-turns template did not retain assistant reasoning')
                if next(turn):
                    if first_target == end:
                        raise ValueError('Empty supervised assistant response')
                    result[first_target:end + 1] = [True] * (end + 1 - first_target)
        return result

    def _load_images(self, images: list[_Image], action: bool) -> list[Image.Image]:
        if not action:
            result = []
            for ref in images:
                with Image.open(ref.path) as image:
                    result.append(image.convert('RGB').resize((ref.width, ref.height), Image.Resampling.BICUBIC))
            return result
        groups = defaultdict(list)
        for index, ref in enumerate(images):
            groups[ref.path].append((index, ref))
        result = [None] * len(images)
        for path, group in groups.items():
            if path.suffix.lower() == '.tar':
                with path.open('rb') as archive:
                    cache = {}
                    for index, ref in group:
                        span = ref.jpeg_span
                        if span not in cache:
                            offset, size = span
                            data = os.pread(archive.fileno(), size, offset)
                            if len(data) != size:
                                raise ValueError('Short ActionTrace JPEG read')
                            with Image.open(BytesIO(data)) as image:
                                if image.size != (256, 256) or image.format != 'JPEG':
                                    raise ValueError('Invalid ActionTrace native TAR image')
                                cache[span] = image.convert('RGB').resize((448, 320), Image.Resampling.BILINEAR)
                        result[index] = cache[span]
                continue
            if self._decoder is None:
                self._decoder = SupervisedVideoDecoder(timeout_seconds=180, video_handle_cache_size=6,
                                                       reuse_seek_groups=True)
            timestamps = sorted({ref.timestamp for _, ref in group})
            frames, meta = self._decoder.decode(str(path), timestamps_sec=timestamps)
            if list(meta['requested_timestamps_sec']) != timestamps:
                raise ValueError('Decoded ActionTrace timestamps differ from the input references')
            decoded = {}
            for ts, pixels in zip(timestamps, frames, strict=True):
                image = Image.fromarray(pixels).convert('RGB')
                size = (512, 288) if image.width / image.height > 1.55 else (448, 320)
                decoded[ts] = image.resize(size, Image.Resampling.BILINEAR)
            for index, ref in group:
                image = decoded[ref.timestamp]
                if image.size != (ref.width, ref.height):
                    raise ValueError('Decoded ActionTrace frame disagrees with the published geometry')
                result[index] = image
        return result

    def encode(self, row: dict, *, media_root: Path, expected_source: str | None = None) -> TokenBatch:
        import torch

        text, ids, mask, refs, lengths, action = self._prepare(row, Path(media_root), expected_source)
        if refs:
            out = self.processor(text=[text], images=self._load_images(refs, action), do_resize=False,
                                 padding=False, truncation=False, return_tensors='pt')
            grid, pixels = out['image_grid_thw'], out['pixel_values']
            expected = [[1, ref.height // 16, ref.width // 16] for ref in refs]
            if (grid.tolist() != expected or out['input_ids'].tolist() != [ids]
                    or pixels.shape != (sum(h * w for _, h, w in expected), 1536)):
                raise ValueError('Native processor disagrees with dialogue length, image geometry or order')
        else:
            grid = torch.empty((0, 3), dtype=torch.long)
            pixels = torch.empty((0, 1536), dtype=torch.float32)
        inputs = torch.tensor(ids, dtype=torch.long)
        loss_mask = torch.tensor(mask[1:], dtype=torch.bool)
        return TokenBatch(inputs[:-1][None], inputs[1:].masked_fill(~loss_mask, 0)[None],
                          loss_mask.float()[None], pixels, grid, lengths)
