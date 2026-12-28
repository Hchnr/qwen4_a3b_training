"""Use the current Action58 CPU grid for Qwen3.5 vision position geometry."""

from functools import lru_cache, partial

import torch


def copy_vision_grid(host_grid, device):
    if host_grid.device.type != "cpu":
        raise ValueError("host_vision_grid needs the collator's CPU image grid")
    grid = host_grid.to(device=device, copy=True)
    return attach_host_vision_grid(host_grid, grid)


def attach_host_vision_grid(host_grid, grid):
    # Native reorganize_inputs passes this exact tensor through on image-only
    # batches. A new grid (e.g. an empty-image dummy) always takes the native path.
    if not host_grid.is_inference() and not grid.is_inference():
        grid._action58_host_vision_grid = (host_grid, host_grid._version, grid._version)
    return grid


def host_vision_grid(grid_thw):
    metadata = getattr(grid_thw, "_action58_host_vision_grid", None)
    if metadata is not None:
        host, host_version, device_version = metadata
        if host._version == host_version and grid_thw._version == device_version:
            return host
    return None


def _positions_from_host(native, grid_thw):
    host = host_vision_grid(grid_thw)
    return native(host if host is not None else grid_thw)


def enable_host_vision_grid(models, *, cache_geometry=False):
    model, = models
    vision = model.vision_model
    if cache_geometry:
        vision.fast_pos_embed_interpolate = partial(
            _cached_positions, vision, vision.fast_pos_embed_interpolate, rotary=False,
        )
        vision.rot_pos_emb = partial(_cached_positions, vision, vision.rot_pos_emb, rotary=True)
        return models
    # Both native methods use grid values only as geometric sizes. They select
    # the device for embedding lookups from the live weights / frequency table.
    vision.fast_pos_embed_interpolate = partial(_positions_from_host, vision.fast_pos_embed_interpolate)
    vision.rot_pos_emb = partial(_positions_from_host, vision.rot_pos_emb)
    return models


def _interpolation_axis(length, side):
    values = torch.linspace(0, side - 1, length, device="cpu")
    lower = values.long()
    fraction = values - lower
    return ((lower, 1 - fraction), ((lower + 1).clamp_max(side - 1), fraction))


@lru_cache(maxsize=8)
def _grid_plan(shapes, side, merge, dtype):
    """Cache only CPU indices and interpolation coefficients, never learned embeddings."""
    indices, weights, positions, permutation = [], [], [], []
    start = 0
    for frames, height, width in shapes:
        rows = _interpolation_axis(height, side)
        columns = _interpolation_axis(width, side)
        corners = [(r, c, wr, wc) for r, wr in rows for c, wc in columns]
        indices.append(torch.stack([(r[:, None] * side + c).flatten() for r, c, _, _ in corners]))
        weights.append(torch.stack([(wr[:, None] * wc).flatten() for _, _, wr, wc in corners]))
        # Bridge interpolates in image order, then groups each merge x merge tile.
        order = torch.arange(height * width, device="cpu").reshape(
            height // merge, merge, width // merge, merge,
        ).transpose(1, 2).flatten().repeat(frames)
        permutation.append(order + start)
        positions.append(torch.stack((order // width, order % width), dim=-1))
        start += height * width
    return (torch.cat(indices, dim=1), torch.cat(weights, dim=1).to(dtype),
            torch.cat(permutation), torch.cat(positions), max(max(h, w) for _, h, w in shapes))


def _cached_positions(vision, native, grid_thw, *, rotary):
    host = host_vision_grid(grid_thw)
    if host is None or not host.numel():
        return native(grid_thw)
    shapes = tuple(map(tuple, host.tolist()))
    weight = vision.pos_embed.weight
    indices, coefficients, order, coordinates, max_hw = _grid_plan(
        shapes, vision.num_grid_per_side, vision.spatial_merge_size, weight.dtype,
    )
    if rotary:
        table = vision.rotary_pos_emb(max_hw)
        return table[coordinates.to(table.device, non_blocking=True)].flatten(1)
    # Keep the original gather and addition order for both BF16 rounding and
    # embedding gradients, even when several images share an identical grid.
    corners = vision.pos_embed(indices.to(weight.device, non_blocking=True))
    weighted = corners * coefficients.to(weight.device, non_blocking=True).unsqueeze(-1)
    interpolated = weighted[0] + weighted[1] + weighted[2] + weighted[3]
    return interpolated.index_select(0, order.to(weight.device, non_blocking=True))
