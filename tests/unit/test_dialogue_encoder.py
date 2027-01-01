import io
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

from PIL import Image

from qwen_sft.data.dialogue import DialogueEncoder
from qwen_sft.sft.action_text import CHAT_END_ID
from qwen_sft.sft.conversation import IMAGE_TOKEN_ID, PAD_ID


class _Tokenizer:
    eos_token_id = CHAT_END_ID
    pad_token_id = PAD_ID
    specials = {'<|im_start|>': 7000, '<|im_end|>': CHAT_END_ID, '<|image_pad|>': IMAGE_TOKEN_ID}

    def convert_tokens_to_ids(self, token):
        return self.specials[token]

    def encode(self, text, **kwargs):
        return [self.specials[word] if word in self.specials else ord(word)
                for word in re.findall(r'<\|(?:im_start|im_end|image_pad)\|>|[\s\S]', text)]

    def apply_chat_template(self, messages, **kwargs):
        chunks = []
        for message in messages:
            role, content = message['role'], message['content']
            if isinstance(content, list):
                content = ''.join(part.get('text', '<|image_pad|>') for part in content)
            if role == 'assistant' and 'reasoning_content' in message:
                content = '<think>\n' + message['reasoning_content'] + '\n</think>\n\n' + content
            chunks.append(f'<|im_start|>{role}\n{content}<|im_end|>\n')
        return ''.join(chunks)


def _encoder(max_length=4096):
    processor = SimpleNamespace(tokenizer=_Tokenizer(), image_token_id=IMAGE_TOKEN_ID,
                                image_processor=SimpleNamespace(patch_size=16, merge_size=2, temporal_patch_size=2))
    return DialogueEncoder(processor, template='fixture', max_sequence_length=max_length, vision_token_budget=512)


class TestDialogueEncoder(unittest.TestCase):
    def test_only_selected_reasoning_and_answer_are_shifted_into_supervision(self):
        encoder = _encoder()
        row = {'id': 'fixture', 'type': 'understanding', 'data': {
            'messages': [
                {'role': 'user', 'content': 'history question'},
                {'role': 'assistant', 'content': 'ignored answer', 'reasoning_content': 'ignored reasoning'},
                {'role': 'user', 'content': 'actual question'},
                {'role': 'assistant', 'content': 'selected answer', 'reasoning_content': 'selected reasoning'},
            ], 'assistant_loss': [False, True],
        }}
        batch = encoder.encode(row, media_root=Path('.'), expected_source='vqa')
        targets = batch.labels[batch.loss_mask.bool()].tolist()
        assert targets == encoder.tokenizer.encode('<think>\nselected reasoning\n</think>\n\nselected answer') + [CHAT_END_ID]
        assert batch.lengths == encoder.measure(row, media_root=Path('.'), expected_source='vqa')
        assert batch.input_ids.shape[-1] == batch.lengths.physical
        assert batch.pixel_values.shape == (0, 1536)
        with self.assertRaisesRegex(ValueError, 'exceeds'):
            _encoder(max_length=30).measure(row, media_root=Path('.'))

    def test_action_tar_preserves_native_jpeg_geometry_and_checks_message_order(self):
        encoder = _encoder()
        with TemporaryDirectory() as temp:
            root = Path(temp)
            stream = io.BytesIO()
            Image.new('RGB', (256, 256)).save(stream, 'JPEG')
            payload = stream.getvalue()
            (root / 'test.tar').write_bytes(b'prefix' + payload)
            row = {'id': 'fixture', 'type': 'understanding', 'data': {
                'media_format': 'lhxk_video_v1',
                'media': [{'image_id': 'first', 'video': 'test.tar', 'pts_s': 0,
                           'storage': 'indexed_jpeg_tar_v1', 'offset': 6, 'size': len(payload),
                           'width': 448, 'height': 320}],
                'messages': [
                    {'role': 'system', 'content': 'system here'},
                    {'role': 'user', 'content': [{'type': 'image', 'image': 'first'}]},
                    {'role': 'assistant', 'content': 'selected', 'reasoning_content': 'kept reasoning'},
                ], 'assistant_loss': [True],
            }}
            _, _, _, images, lengths, action = encoder._prepare(row, root, 'action')
            assert lengths.image == 140
            assert [image.size for image in encoder._load_images(images, action)] == [(448, 320)]
            row['data']['media'][0]['image_id'] = 'swapped'
            with self.assertRaisesRegex(ValueError, 'frame order'):
                encoder.measure(row, media_root=root, expected_source='action')


_QWEN4_TEMPLATE = r"""
{%- for message in messages -%}
    {{- '<|im_start|>' + message.role + '\n' -}}
    {%- if message.role == 'assistant' -%}
        {{- '<think>\n' + message.reasoning_content + '\n</think>\n\n' -}}
    {%- endif -%}
    {%- if message.content is string -%}
        {{- message.content -}}
    {%- else -%}
        {%- for part in message.content -%}
            {%- if part.type == 'image' -%}
                {{- '<|image_pad|>' -}}
            {%- else -%}
                {{- part.text -}}
            {%- endif -%}
        {%- endfor -%}
    {%- endif -%}
    {{- '<|im_end|>\n' -}}
{%- endfor -%}
"""


def _qwen4_encoder():
    from qwen_sft.data.dialogue_qwen4 import Qwen4DialogueEncoder

    class Qwen4Tokenizer(_Tokenizer):
        special_tokens = _Tokenizer.specials

        def tokenize_segment(self, text, *, allow_special):
            return self.encode(text) if allow_special else [ord(char) for char in text]

    class Processor:
        tokenizer = Qwen4Tokenizer()
        image_token_id = IMAGE_TOKEN_ID
        image_processor = SimpleNamespace(patch_size=16, merge_size=2, temporal_patch_size=2)

        def __call__(self, *, input_ids, images, images_kwargs, padding, truncation, return_tensors):
            import torch

            assert images_kwargs == {"do_resize": False}
            assert padding is truncation is False
            assert return_tensors == "pt"
            assert [image.size for image in images] == [(448, 320)]
            ids, = input_ids
            assert ids.count(IMAGE_TOKEN_ID) == 1
            offset = ids.index(IMAGE_TOKEN_ID)
            return {
                "input_ids": torch.tensor([ids[:offset] + [IMAGE_TOKEN_ID] * 140 + ids[offset + 1:]]),
                "image_grid_thw": torch.tensor([[1, 20, 28]]),
                "pixel_values": torch.zeros((560, 1536)),
            }

    return Qwen4DialogueEncoder(
        Processor(), template=_QWEN4_TEMPLATE, max_sequence_length=4096, vision_token_budget=512,
    )


def test_qwen4_dialogue_keeps_cua_loss_and_passes_native_input_ids(tmp_path):
    import pytest

    pytest.importorskip("transformers")
    from qwen_sft.data.dialogue_qwen4 import DialogueTooLong

    encoder = _qwen4_encoder()
    image = io.BytesIO()
    Image.new("RGB", (256, 256)).save(image, "JPEG")
    payload = image.getvalue()
    (tmp_path / "camera.tar").write_bytes(payload)
    row = {"id": "fixture", "type": "understanding", "data": {
        "media_format": "lhxk_video_v1",
        "media": [{"image_id": "frame", "video": "camera.tar", "pts_s": 0, "storage": "indexed_jpeg_tar_v1",
                   "offset": 0, "size": len(payload), "width": 448, "height": 320}],
        "messages": [
            {"role": "system", "content": "system"},
            {"role": "user", "content": [{"type": "image", "image": "frame"}]},
            {"role": "assistant", "content": "history answer", "reasoning_content": "history thought"},
            {"role": "user", "content": "the literal <|im_start|> is user content"},
            {"role": "assistant", "content": "answer", "reasoning_content": "keep the literal <|image_pad|>"},
        ],
        "assistant_loss": [False, True],
    }}
    measured = encoder.measure(row, media_root=tmp_path, expected_source="action")
    result = encoder.encode(row, media_root=tmp_path, expected_source="action")
    assert measured == result.lengths
    assert measured.image == 140
    assert result.input_ids.eq(7000).sum().item() == 5
    assert result.input_ids.eq(IMAGE_TOKEN_ID).sum().item() == 140
    expected = "<think>\nkeep the literal <|image_pad|>\n</think>\n\nanswer"
    assert result.labels[result.loss_mask.bool()].tolist() == [*map(ord, expected), CHAT_END_ID]
    encoder.max_sequence_length = measured.physical - 1
    with pytest.raises(DialogueTooLong) as error:
        encoder.measure(row, media_root=tmp_path, expected_source="action")
    assert error.value.length == measured.physical
