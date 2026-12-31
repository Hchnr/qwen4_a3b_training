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
