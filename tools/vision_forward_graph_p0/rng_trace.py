"""Snapshot and compare observable RNG state for a disposable diagnostic.

RNG equality does not establish equivalence of opaque TE state or CUDA graphs.
"""

import hashlib

import torch


def _bytes_digest(value):
    if type(value) is not torch.Tensor or value.dtype != torch.uint8 or value.device.type != "cpu":
        raise RuntimeError("expected a CPU byte tensor containing a generator state")
    return hashlib.sha256(bytes(value.contiguous().tolist())).hexdigest()


def describe(cpu, cuda, tracker, *, seed, offset):
    if type(seed) is not int or (offset is not None and type(offset) is not int):
        raise ValueError("generator seed and offset must be integers")
    return {"cpu_sha256": _bytes_digest(cpu), "cuda_sha256": _bytes_digest(cuda),
            "tracker_sha256": {name: _bytes_digest(value) for name, value in sorted(tracker.items())},
            "cuda_seed": seed, "cuda_offset": offset}


def transition(before, after):
    delta = None
    if (before["cuda_seed"] == after["cuda_seed"] and before["cuda_offset"] is not None
            and after["cuda_offset"] is not None):
        delta = after["cuda_offset"] - before["cuda_offset"]
    return {"before": before, "after": after, "cuda_offset_delta": delta}


class CUDAState:
    """Snapshot/restore CPU RNG, one CUDA default generator and MCore tracker.

    Graph-safe tracker generators need separate lifetime handling; reject them
    rather than treating a live reference as a frozen snapshot.
    """

    def __init__(self, device):
        if torch.device(device).type != "cuda":
            raise ValueError("CUDA RNG diagnostic requires a CUDA device")
        self.device = torch.device(device)

    def take(self):
        from megatron.core.tensor_parallel.random import get_cuda_rng_tracker

        tracker = get_cuda_rng_tracker().get_states()
        if any(type(value) is not torch.Tensor or value.dtype != torch.uint8 or value.device.type != "cpu"
               for value in tracker.values()):
            raise RuntimeError("unsupported Megatron tracker RNG state; cannot snapshot safely")
        generator = torch.cuda.default_generators[self.device.index]
        return {"cpu": torch.get_rng_state().clone(), "cuda": torch.cuda.get_rng_state(self.device).clone(),
                "tracker": {name: value.clone() for name, value in tracker.items()},
                "seed": int(generator.initial_seed()), "offset": int(generator.get_offset())}

    def restore(self, snapshot):
        from megatron.core.tensor_parallel.random import get_cuda_rng_tracker

        torch.set_rng_state(snapshot["cpu"])
        torch.cuda.set_rng_state(snapshot["cuda"], self.device)
        get_cuda_rng_tracker().set_states({name: value.clone() for name, value in snapshot["tracker"].items()})
        restored = self.take()
        if self.describe(restored) != self.describe(snapshot):
            raise RuntimeError("failed to restore the observed RNG snapshot")

    @staticmethod
    def describe(snapshot):
        return describe(snapshot["cpu"], snapshot["cuda"], snapshot["tracker"],
                        seed=snapshot["seed"], offset=snapshot["offset"])
