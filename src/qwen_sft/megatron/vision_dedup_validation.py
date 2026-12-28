"""Validation-only, single-microbatch vision dedup prototype.

Not connected to any training recipe. Candidate GPU use is explicitly limited
by API to correctness validation until RNG, full-model and FSDP gates pass.
"""
from dataclasses import dataclass
import hashlib

import torch


@dataclass(frozen=True)
class VisionPlan:
    source_pixels: torch.Tensor
    source_grid: torch.Tensor
    pixel_version: int
    grid_version: int
    source_snapshot: bytes
    original_grids: tuple
    unique_grids: tuple
    unique_image_indices: tuple
    image_to_unique: tuple
    pixel_indices: tuple
    expand_indices: tuple
    merge: int
    pixel_meta: tuple
    grid_meta: tuple
    consumed: bool = False

    @property
    def duplicates(self):
        return len(self.unique_grids) != len(self.original_grids)

    def audit_geometry(self):
        self.validate_source()
        def totals(grids):
            return {"image_count": len(grids),
                    "patches": sum(t*h*w for t, h, w in grids),
                    "attention_pairs": sum(t*(h*w)**2 for t, h, w in grids),
                    "merged_tokens": sum(t*h*w for t, h, w in grids) // (self.merge*self.merge)}
        return {"original": totals(self.original_grids), "unique": totals(self.unique_grids),
                "original_grids": self.original_grids, "unique_grids": self.unique_grids,
                "unique_image_indices": self.unique_image_indices, "image_to_unique": self.image_to_unique}

    def validate_source(self):
        if self.consumed:
            raise RuntimeError("Vision plan cannot be reused across microbatches")
        if (_tensor_meta(self.source_pixels) != self.pixel_meta or _tensor_meta(self.source_grid) != self.grid_meta
                or self.source_pixels._version != self.pixel_version or self.source_grid._version != self.grid_version
                or tuple(map(tuple, self.source_grid.tolist())) != self.original_grids
                or _bytes(self.source_pixels) != self.source_snapshot):
            raise RuntimeError("Vision plan source changed after exact pixel validation")
        # Re-derive canonical mappings from verified bytes and THW; never trust
        # caller-accessible indices. Values are immutable tuples, not Tensors.
        canonical = build_plan(self.source_pixels, self.source_grid, merge=self.merge)
        fields = ('original_grids', 'unique_grids', 'unique_image_indices', 'image_to_unique',
                  'pixel_indices', 'expand_indices')
        if any(getattr(self, key) != getattr(canonical, key) for key in fields):
            raise RuntimeError("Vision plan canonical mapping changed")


def _tensor_meta(tensor):
    return (tensor.dtype, tensor.device, tuple(tensor.shape), tuple(tensor.stride()),
            tensor.storage_offset(), tensor.data_ptr(), tensor.untyped_storage().data_ptr(),
            tensor.layout, tensor.requires_grad, tensor.is_inference())


def _bytes(tensor):
    return tensor.detach().view(torch.uint8).numpy().tobytes()


def build_plan(pixels, grid, *, merge=2):
    """Exactly compare CPU pixel bytes + complete THW; scope is one call only."""
    if (not isinstance(pixels, torch.Tensor) or not isinstance(grid, torch.Tensor)
        or pixels.device.type != 'cpu' or grid.device.type != 'cpu'
        or pixels.is_inference() or grid.is_inference() or pixels.requires_grad or grid.requires_grad
        or pixels.ndim != 2 or grid.ndim != 2 or grid.shape[1] != 3
        or not pixels.is_contiguous() or not grid.is_contiguous()
        or pixels.dtype not in (torch.float32, torch.float16, torch.bfloat16)
        or grid.dtype not in (torch.int32, torch.int64)
        or type(merge) is not int or merge < 1):
        raise ValueError("Expected contiguous, non-grad CPU pixels and integer image THW grid")
    grids = tuple(map(tuple, grid.tolist()))
    if not grids or any(min(shape) < 1 or shape[1] % merge or shape[2] % merge for shape in grids):
        raise ValueError("Invalid or empty image grid")
    patch_sizes = [t*h*w for t, h, w in grids]
    if sum(patch_sizes) != pixels.shape[0]:
        raise ValueError("Image grid does not cover pixel rows exactly")
    snapshot = _bytes(pixels)
    view = memoryview(snapshot)
    row_bytes = pixels.shape[1] * pixels.element_size()
    buckets, originals, uniques = {}, [], []
    pixel_indices, unique_indices, expansion, image_to_unique = [], [], [], []
    patch_offset = merged_offset = 0
    for image, (shape, size) in enumerate(zip(grids, patch_sizes, strict=True)):
        first, last = patch_offset * row_bytes, (patch_offset + size) * row_bytes
        content = view[first:last]
        # Hash selects a bucket; byte equality, not the hash, establishes identity.
        key = (shape, hashlib.sha256(content).digest())
        candidates = buckets.get(key, [])
        canonical = next((item for item in candidates if content == item[0]), None)
        merged_size = size // (merge * merge)
        if canonical is None:
            canonical = (content, merged_offset, merged_size, len(uniques))
            buckets.setdefault(key, []).append(canonical)
            uniques.append(shape)
            unique_indices.append(image)
            pixel_indices.extend(range(patch_offset, patch_offset + size))
            merged_offset += merged_size
        if canonical[2] != merged_size:
            raise RuntimeError("Identical images must have identical merged-token counts")
        expansion.extend(range(canonical[1], canonical[1] + merged_size))
        image_to_unique.append(canonical[3])
        originals.append(shape)
        patch_offset += size
    return VisionPlan(pixels, grid, pixels._version, grid._version, snapshot, tuple(originals),
                      tuple(uniques), tuple(unique_indices), tuple(image_to_unique), tuple(pixel_indices),
                      tuple(expansion), merge, _tensor_meta(pixels), _tensor_meta(grid))


@dataclass(frozen=True)
class ValidatedTransfer:
    """Input copy constructed here, so CPU equality applies to the actual device bytes."""
    plan: VisionPlan
    pixels: torch.Tensor
    grid: torch.Tensor
    pixel_version: int
    grid_version: int
    pixel_meta: tuple
    grid_meta: tuple


def transfer_for_validation(plan, device):
    plan.validate_source()
    pixels = plan.source_pixels.to(device=device, dtype=torch.bfloat16, copy=True)
    grid = plan.source_grid.to(device=device, copy=True)
    return ValidatedTransfer(plan, pixels, grid, pixels._version, grid._version,
                             _tensor_meta(pixels), _tensor_meta(grid))


def validation_forward(vision, binding, *, validation_only=False):
    """Run unique images then reconstruct all embeddings; NEVER install in training."""
    if not validation_only:
        raise RuntimeError("Vision dedup is disabled outside explicit correctness validation")
    plan = binding.plan
    plan.validate_source()
    if (_tensor_meta(binding.pixels) != binding.pixel_meta or _tensor_meta(binding.grid) != binding.grid_meta
        or binding.pixels.dtype != torch.bfloat16 or binding.grid.dtype != plan.source_grid.dtype
        or binding.pixels._version != binding.pixel_version or binding.grid._version != binding.grid_version
        or binding.pixels.requires_grad or binding.grid.requires_grad
        or binding.pixels.device != binding.grid.device
        or not binding.pixels.is_contiguous() or not binding.grid.is_contiguous()):
        raise RuntimeError("Validated device inputs changed")
    # Validation deliberately synchronizes/copies raw inputs to prove that the
    # actual device bytes still equal the verified host-to-BF16 conversion.
    # This is NOT suitable for a throughput implementation.
    expected_pixels = plan.source_pixels.to(dtype=torch.bfloat16, copy=True)
    if (_bytes(binding.pixels.detach().cpu()) != _bytes(expected_pixels)
        or _bytes(binding.grid.detach().cpu()) != _bytes(plan.source_grid)
        or tuple(map(tuple, binding.grid.detach().cpu().tolist())) != plan.original_grids):
        raise RuntimeError("Actual device pixels/grid differ from the verified host input")
    cfg = vision.config
    required = ('hidden_dropout', 'attention_dropout', 'deepstack_visual_indexes', 'context_parallel_size')
    unsupported_stateful = any(isinstance(module, torch.nn.modules.batchnorm._BatchNorm)
                               or isinstance(module, torch.nn.modules.dropout._DropoutNd) and module.p != 0
                               for module in vision.modules())
    if (not all(hasattr(cfg, key) for key in required) or not vision.training or unsupported_stateful
        or cfg.hidden_dropout != 0 or cfg.attention_dropout != 0
        or tuple(cfg.deepstack_visual_indexes) or cfg.context_parallel_size != 1
        or vision.spatial_merge_size != plan.merge):
        raise ValueError("Vision dedup requires training, zero dropout, CP1 and no deepstack")
    # Each binding and all of its snapshots die with this microbatch.
    object.__setattr__(plan, 'consumed', True)
    if not plan.duplicates:
        return vision(hidden_states=binding.pixels, grid_thw=binding.grid)
    unique_pixels = binding.pixels.index_select(0, torch.tensor(plan.pixel_indices, dtype=torch.long, device=binding.pixels.device))
    unique_grid = binding.grid.index_select(0, torch.tensor(plan.unique_image_indices,
                                                            device=binding.grid.device, dtype=torch.long))
    from .vision_grid import attach_host_vision_grid
    unique_grid_cpu = plan.source_grid[list(plan.unique_image_indices)].clone()
    attach_host_vision_grid(unique_grid_cpu, unique_grid)
    output, deepstack = vision(hidden_states=unique_pixels, grid_thw=unique_grid)
    expected = sum(t*h*w for t, h, w in plan.unique_grids) // (plan.merge * plan.merge)
    if output.ndim != 2 or output.shape[0] != expected or not isinstance(deepstack, (tuple, list)) or deepstack:
        raise RuntimeError("Unexpected vision output or non-empty deepstack")
    # index_select backward accumulates all uses into each unique image's graph.
    return output.index_select(0, torch.tensor(plan.expand_indices, dtype=torch.long, device=output.device)), deepstack
