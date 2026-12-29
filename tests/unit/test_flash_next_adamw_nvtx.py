from contextlib import contextmanager
import pytest
import torch

from qwen_sft.megatron.flash_next.adamw_nvtx import AdamWAnnotations
from qwen_sft.megatron.flash_next.cpu_adamw_overlap import Bucket, Shard, _execute


class Runtime:
    def copy_to_cpu(self, bucket, staging):
        staging[:bucket.elements].copy_(bucket.shards[0].grad)
        return 1
    def wait_copy_to_cpu(self, event):
        assert event == 1
    def copy_to_device(self, bucket):
        bucket.shards[0].weight.copy_(bucket.shards[0].master)
    def finish(self):
        pass


def test_only_target_rank_emits_annotations_without_cuda():
    labels = []
    @contextmanager
    def scope(label):
        labels.append(('begin', label))
        try: yield
        finally: labels.append(('end', label))
    disabled = AdamWAnnotations(environ={'QWEN_FLASH_ADAMW_NVTX': '0'}, factory=scope)
    other = AdamWAnnotations(environ={'QWEN_FLASH_ADAMW_NVTX': '1',
                                       'QWEN_FLASH_ADAMW_NVTX_RANK': '15', 'RANK': '14'}, factory=scope)
    selected = AdamWAnnotations(environ={'QWEN_FLASH_ADAMW_NVTX': '1',
                                          'QWEN_FLASH_ADAMW_NVTX_RANK': '15', 'RANK': '15'}, factory=scope)
    for x in (disabled, other, selected):
        with x.span('cpu_adam', group=2, bucket=3): pass
    assert labels == [('begin', 'flash.adamw.cpu_adam group=2 bucket=3'),
                      ('end', 'flash.adamw.cpu_adam group=2 bucket=3')]
    for env in ({'QWEN_FLASH_ADAMW_NVTX': 'yes'}, {'QWEN_FLASH_ADAMW_NVTX': '1'},
                {'QWEN_FLASH_ADAMW_NVTX': '1', 'QWEN_FLASH_ADAMW_NVTX_RANK': '-1', 'RANK': '0'}):
        with pytest.raises(ValueError): AdamWAnnotations(environ=env, factory=scope)


def test_overlap_scopes_preserve_update_and_capture_enqueue_wait_and_drain():
    labels = []
    @contextmanager
    def scope(label):
        labels.append(label)
        yield
    annotation = AdamWAnnotations(environ={'QWEN_FLASH_ADAMW_NVTX': '1',
                                           'QWEN_FLASH_ADAMW_NVTX_RANK': '0', 'RANK': '0'}, factory=scope)
    outputs = []
    for annot in (AdamWAnnotations(environ={}), annotation):
        master = torch.tensor([1., 2.], requires_grad=True)
        weight = master.detach().bfloat16().clone()
        grad = torch.tensor([.1, .2]); opt = torch.optim.AdamW([master], lr=.01)
        bucket = Bucket(0, (Shard(weight, grad, master),))
        with torch.no_grad():
            _execute(opt, [bucket], [torch.empty(2), torch.empty(2)], Runtime(), annotations=annot)
        outputs.append((master.detach().clone(), weight.clone(), opt.state[master]['exp_avg'].clone()))
    for a, b in zip(outputs[0], outputs[1], strict=True): assert torch.equal(a, b)
    assert labels == ['flash.adamw.d2h_enqueue group=0 bucket=0',
                      'flash.adamw.d2h_wait group=0 bucket=0',
                      'flash.adamw.cpu_adam group=0 bucket=0',
                      'flash.adamw.h2d_enqueue group=0 bucket=0',
                      'flash.adamw.transfer_streams_final_drain']
