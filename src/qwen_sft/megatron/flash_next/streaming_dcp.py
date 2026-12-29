"""Experimental bounded-lifetime synchronous TORCH_SAVE DCP writer.

Explicit opt-in only. This is tied to the pinned PyTorch filesystem.py and
Megatron checkpointing.py byte hashes. It changes neither installed package;
all metadata planning and loading remain native. Async, alternate formats,
threaded writes, nonpersistent saves and non-fsdp_dtensor saves fail closed.
"""
from contextlib import contextmanager
import hashlib
import inspect
import os
from pathlib import Path
import queue
from io import UnsupportedOperation

import torch
import torch.distributed.checkpoint as dcp
import torch.distributed.checkpoint.filesystem as fs
from torch.futures import Future

_TORCH_FILESYSTEM_SHA256 = '19adfa635a84bc6d38c136738123d13e6763ae3ba0f4ab953ff1c38157cc3350'
_MEGATRON_CHECKPOINT_SHA256 = 'b3d8d67e1be3f72a9dc762e05e578c1b85b687f2ece1f901c91c877742c583f4'


def _sha256(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def _validate_pinned(checkpointing=None):
    if _sha256(fs.__file__) != _TORCH_FILESYSTEM_SHA256:
        raise RuntimeError('unsupported PyTorch DCP filesystem source')
    if list(inspect.signature(fs.FileSystemWriter._write_data).parameters) != ['self', 'planner', 'file_queue']:
        raise RuntimeError('unsupported PyTorch DCP writer signature')
    if dcp.FileSystemWriter is not fs.FileSystemWriter:
        raise RuntimeError('PyTorch DCP writer already replaced')
    if checkpointing is not None and _sha256(checkpointing.__file__) != _MEGATRON_CHECKPOINT_SHA256:
        raise RuntimeError('unsupported Megatron checkpointing source')


class StreamingFileSystemWriter(fs.FileSystemWriter):
    """One-thread native DCP FileSystemWriter without retaining written tensors."""
    def __init__(self, *args, **kwargs):
        _validate_pinned()
        super().__init__(*args, **kwargs)
        if (self.thread_count != 1 or not self.sync_files
                or self.serialization_format != fs.SerializationFormat.TORCH_SAVE):
            raise ValueError('streaming writer supports synchronous, fsynced, single-thread TORCH_SAVE only')

    def _write_data(self, planner, file_queue):
        results = []
        while True:
            try:
                file_name, storage_key, write_items = file_queue.get_nowait()
            except queue.Empty:
                break
            if torch.cuda.is_available() and self.per_thread_copy_ahead > 0:
                loader = fs._OverlappingCpuLoader(planner.resolve_data, inflight_threshhold=self.per_thread_copy_ahead)
            else:
                loader = fs._SerialCpuLoader(planner.resolve_data)
            tensors = [wi for wi in write_items if wi.type != fs.WriteItemType.BYTE_IO]
            for item in tensors:
                loader.add(fs._item_size(item), item)
            loader.start_loading()
            byte_items = [wi for wi in write_items if wi.type == fs.WriteItemType.BYTE_IO]
            with self.fs.create_stream(file_name, 'wb') as stream:
                for item in byte_items:
                    data = planner.resolve_data(item)
                    results.append(fs._write_item(self.transforms, stream, data, item, storage_key,
                                                  self.serialization_format))
                for tensor, item in loader.values():
                    if not tensor.is_cpu:
                        raise AssertionError('DCP staging tensor must be on CPU')
                    results.append(fs._write_item(self.transforms, stream, tensor, item, storage_key,
                                                  self.serialization_format))
                    # Unlike the pinned writer, do not keep a per-file dict of
                    # tensor references when the format is TORCH_SAVE.
                    del tensor
                try:
                    os.fsync(stream.fileno())
                except (AttributeError, UnsupportedOperation):
                    os.sync()
        future = Future()
        future.set_result(results)
        return future


class _Proxy:
    def __init__(self, original, **overrides):
        self._original, self._overrides = original, overrides

    def __getattr__(self, name):
        if name in self._overrides:
            return self._overrides[name]
        return getattr(self._original, name)


@contextmanager
def scoped_streaming_writer(checkpointing):
    """Override only Megatron checkpointing's torch name, for one sync save."""
    _validate_pinned(checkpointing)
    if checkpointing.torch is not torch:
        raise RuntimeError('Megatron checkpointing torch reference already replaced')
    local_checkpoint = _Proxy(dcp, FileSystemWriter=StreamingFileSystemWriter)
    local_distributed = _Proxy(torch.distributed, checkpoint=local_checkpoint)
    local_torch = _Proxy(torch, distributed=local_distributed)
    checkpointing.torch = local_torch
    try:
        yield
    finally:
        checkpointing.torch = torch


class StreamingCheckpointManager:
    """Native manager with a scoped writer override for synchronous save only."""
    def __init__(self, checkpoint_config):
        from megatron.training.checkpoint_manager import DefaultCheckpointManager
        if checkpoint_config.ckpt_format != 'fsdp_dtensor' or checkpoint_config.async_save:
            raise ValueError('streaming checkpoints require sync fsdp_dtensor')
        self.checkpoint_config = checkpoint_config
        self._native = DefaultCheckpointManager(checkpoint_config)

    def save(self, ctx):
        from megatron.training import checkpointing
        if ctx.non_persistent_ckpt or self.checkpoint_config.async_save:
            raise ValueError('streaming checkpoints require persistent synchronous save')
        with scoped_streaming_writer(checkpointing):
            return self._native.save(ctx)

    def load(self, ctx):
        return self._native.load(ctx)

    def finalize_async_saves(self, blocking=False, terminate=False):
        return self._native.finalize_async_saves(blocking=blocking, terminate=terminate)
