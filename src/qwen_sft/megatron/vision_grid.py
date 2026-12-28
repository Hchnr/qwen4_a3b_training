"""Use the current Action58 CPU grid for Qwen3.5 vision position geometry."""

from functools import partial


def copy_vision_grid(host_grid, device):
    if host_grid.device.type != "cpu":
        raise ValueError("host_vision_grid needs the collator's CPU image grid")
    grid = host_grid.to(device=device, copy=True)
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


def enable_host_vision_grid(models):
    model, = models
    vision = model.vision_model
    # Both native methods use grid values only as geometric sizes. They select
    # the device for embedding lookups from the live weights / frequency table.
    vision.fast_pos_embed_interpolate = partial(_positions_from_host, vision.fast_pos_embed_interpolate)
    vision.rot_pos_emb = partial(_positions_from_host, vision.rot_pos_emb)
    return models
