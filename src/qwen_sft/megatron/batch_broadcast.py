"""Deliver one prepared Action58 batch to all lanes of a tensor-parallel group."""

import torch
import torch.distributed as dist

from qwen_sft.data.loader import TransactionalLoader
from qwen_sft.sft.collate import TokenBatch


class TensorParallelBatchIterator:
    def __init__(self, loader: TransactionalLoader, group: dist.ProcessGroup):
        self.loader = loader
        self.group = group
        self.is_owner = dist.get_rank(group) == 0
        self.source = dist.get_global_rank(group, 0)
        self.device = (
            torch.device("cuda", torch.cuda.current_device())
            if dist.get_backend(group) == "nccl" else torch.device("cpu")
        )

    def __iter__(self):
        return self

    def __next__(self) -> TokenBatch:
        header = [None]
        error = None
        if self.is_owner:
            try:
                batch = next(self.loader)
                tensors = {
                    name: tensor.to(
                        device=self.device,
                        dtype=torch.bfloat16 if name == "pixel_values" else tensor.dtype,
                    ).contiguous()
                    for name, tensor in batch.as_dict().items()
                }
                header[0] = (
                    self.loader.pending[-1], batch.lengths, batch.segment_lengths, batch.logical_segment_lengths,
                    {name: (tensor.shape, tensor.dtype) for name, tensor in tensors.items()},
                )
            except StopIteration:
                pass
            except Exception as caught:
                error = caught
                header[0] = f"{type(caught).__name__}: {caught}"
        dist.broadcast_object_list(header, src=self.source, group=self.group, device=self.device)
        if header[0] is None:
            raise StopIteration
        if isinstance(header[0], str):
            self.loader.abort()
            if error is not None:
                raise error
            raise RuntimeError(f"Tensor-parallel batch owner failed: {header[0]}")

        record, lengths, segments, logical_segments, specs = header[0]
        if not self.is_owner:
            tensors = {
                name: torch.empty(shape, dtype=dtype, device=self.device)
                for name, (shape, dtype) in specs.items()
            }
        for tensor in tensors.values():
            if tensor.numel():
                dist.broadcast(tensor, src=self.source, group=self.group)
        if not self.is_owner:
            self.loader.stage_replica(record)
        return TokenBatch(**tensors, lengths=lengths, segment_lengths=segments, logical_segment_lengths=logical_segments)

    def save_state(self) -> dict:
        return self.loader.save_state()

    def restore_state(self, state: dict) -> None:
        self.loader.restore_state(state)
