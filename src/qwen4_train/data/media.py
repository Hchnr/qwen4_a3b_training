"""Select and audit the causal RGB observation from the released camera clocks."""

from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from ._cosmos.media_decode import MediaDecodeError, SupervisedVideoDecoder
from ._cosmos.media_timeline import MediaTimeline, episode_views
from ._cosmos.zarr_tar_video import ZarrTarVideoDecoder
from .catalogs import resolve_path
from .errors import CatalogSchemaError

CLOCK_EPSILON_S = 1e-9


@dataclass(frozen=True)
class FrameWithClock:
    image: np.ndarray
    layout: tuple
    valid: tuple[bool, ...]
    clocks: tuple[dict, ...]
    boxes: tuple


def view_layout(episode: dict):
    """Use the original camera priority, aspect-ratio families and canvas sizes."""
    expanded = episode_views(episode)
    views = {v["role"]: v for v in expanded}
    if len(views) != len(expanded):
        raise CatalogSchemaError("duplicate camera roles")
    for role, view in views.items():
        if episode["view_mapping"].get(role) != view["source_key"]:
            raise CatalogSchemaError(f"view_mapping disagrees with video_views: {role}")
    aux = [v for v in expanded if v["role"].startswith("auxiliary_")]
    primary = views.get("main") or (aux[0] if aux else None)
    selected = ([primary] if primary is not None else []) + [
        views[r] for r in ("left_wrist", "right_wrist") if r in views and views[r] is not primary
    ]
    selected += [v for v in aux if v not in selected]
    selected = selected[:3]
    if not selected:
        raise CatalogSchemaError("Action128 episode has no camera")
    ratio = selected[0]["width"] / selected[0]["height"]
    family = min(range(3), key=lambda i: abs(math.log(ratio / (16 / 9, 3 / 2, 4 / 3)[i])))
    sizes = (
        ((848, 480), (640, 720), (752, 640)),
        ((720, 480), (640, 848), (640, 640)),
        ((640, 480), (640, 960), (640, 720)),
    )
    width, height = sizes[family][len(selected) - 1]
    boundary = round(height * 2 / 3)
    boxes = {
        1: ((0, 0, width, height),),
        2: ((0, 0, width, height // 2), (0, height // 2, width, height)),
        3: ((0, 0, width, boundary), (0, boundary, width // 2, height), (width // 2, boundary, width, height)),
    }[len(selected)]
    positions = {1: ("full",), 2: ("top", "bottom"), 3: ("top", "bottom_left", "bottom_right")}[len(selected)]
    layout = tuple(
        (view["role"], position, x1 - x0, y1 - y0)
        for view, position, (x0, y0, x1, y1) in zip(selected, positions, boxes, strict=True)
    )
    return selected, boxes, width, height, layout


def _black_seams(image, boxes):
    if len(boxes) > 1:
        boundary = boxes[0][3]
        image[:, boundary - 2:boundary + 2, :] = 0
    if len(boxes) == 3:
        middle = boxes[1][2]
        image[:, boundary:, middle - 2:middle + 2] = 0


def backend(view: dict) -> str:
    path = view["path"]
    if view.get("storage") == "indexed_jpeg_tar_v1":
        return "indexed_jpeg_tar_v1"
    if view.get("container_format") == "mcap" or path.endswith(".mcap"):
        return "mcap"
    if view.get("container_format") in {"zarr", "zarr_v3", "zarr.tar"} or (".zarr" in path and view.get("stream_key")):
        return "zarr"
    if path.endswith(".zarr.tar"):
        return "zarr_tar_head_rgb_v1"
    return "pyav"


class FirstFrameReader:
    """Reuse the original bounded decoders and keep the verified first frame only."""

    def __init__(self):
        self.timeline = MediaTimeline()
        self._decoders = {}
        self.zarr_tar = ZarrTarVideoDecoder()

    def close(self):
        for decoder in self._decoders.values():
            decoder.close()
        self._decoders.clear()
        self.zarr_tar.close()

    def _decoder(self, spec):
        options = spec.decode_timeout_seconds, spec.video_decode_threads, spec.reuse_seek_groups
        if options not in self._decoders:
            self._decoders[options] = SupervisedVideoDecoder(
                timeout_seconds=options[0],
                video_decode_threads=options[1],
                reuse_seek_groups=options[2],
            )
        return self._decoders[options]

    def decode_first_frame(self, spec, episode, rows, t0, *, end, policy) -> FrameWithClock:
        from torch import from_numpy
        from ._cosmos.camera_resize import copy_resized_camera

        selected, boxes, width, height, layout = view_layout(episode)
        canvas = np.zeros((3, height, width), dtype=np.uint8)
        valid = []
        clocks = []
        causal = policy == "causal_first"
        if causal:
            times = np.asarray([t0], dtype=np.float64)
        else:
            fps = min(30.0, *(float(view["fps"]) for view in selected))
            count = 4 * math.ceil(math.ceil(2 * fps - 1e-8) / 4) + 1
            grid = t0 + np.arange(count) / fps
            times = np.minimum(grid, grid[grid < end - 1e-8][-1])
        for view, (x0, y0, x1, y1) in zip(selected, boxes, strict=True):
            kind = backend(view)
            clock = {"role": view["role"], "backend": kind, "published_query_s": t0}
            try:
                clock["path"] = str(resolve_path(spec.root, view["path"]))
                path = Path(clock["path"])
                if not path.exists():
                    raise FileNotFoundError(f"{view['path']} resolves to absent path {path}")
                query, indexes, mapping = self.timeline.resolve(spec.root, episode, view, times, rows, causal=causal)
                clock.update(
                    mapping_rule=mapping["mapping_rule"],
                    selected_row_s=mapping["selected_row_timestamps_sec"][0],
                    source_query_s=mapping["source_timestamps_sec"][0],
                    media_query_s=float(query[0]),
                    media_frame_index=None if indexes is None else int(indexes[0]),
                )
                actual, pts, actual_index = self._read_pixels(
                    spec, view, path, kind, query, indexes, causal, (y1 - y0, x1 - x0),
                    canvas[:, y0:y1, x0:x1], copy_resized_camera, from_numpy,
                )
                if actual is None or not math.isfinite(actual):
                    raise MediaDecodeError("decoder supplied no verified frame clock")
                # A frozen timeline can quantize the original mapped source query.
                # Every decoder timestamp must satisfy both clocks for causal mode.
                origin = float(view.get("source_clock_origin_s", 0.0))
                if causal and (
                    actual > float(query[0]) + CLOCK_EPSILON_S
                    or actual + origin > clock["source_query_s"] + CLOCK_EPSILON_S
                ):
                    raise MediaDecodeError("decoder supplied a future frame")
                clock.update(
                    actual_media_s=float(actual),
                    actual_frame_index=actual_index,
                    actual_pts=pts,
                    media_delta_s=float(actual) + origin - clock["source_query_s"],
                    verified=True,
                )
                valid.append(True)
            except (CatalogSchemaError, MediaDecodeError, OSError, ValueError, KeyError) as error:
                canvas[:, y0:y1, x0:x1] = 0
                clock.update(verified=False, error=f"{type(error).__name__}: {error}")
                valid.append(False)
            clocks.append(clock)
        _black_seams(canvas, boxes)
        return FrameWithClock(canvas, layout, tuple(valid), tuple(clocks), boxes)

    def _read_pixels(
        self, spec, view, path, kind, query, indexes, causal, output, destination, resize, from_numpy,
    ):
        timestamps = query.tolist()
        index_list = None if indexes is None else indexes.tolist()
        decoder = self._decoder(spec)
        if kind == "indexed_jpeg_tar_v1":
            frames, result = decoder.decode_jpeg(
                spec.root, {**view, "path": str(path)}, timestamps_sec=timestamps, causal=causal,
            )
        elif kind in {"mcap", "zarr"}:
            frames, result = decoder.decode(
                str(path), timestamps_sec=timestamps, causal=causal, native_view=view,
                source_frame_indexes=index_list, camera_output_size=list(output),
            )
        elif kind == "zarr_tar_head_rgb_v1":
            frames, result = self.zarr_tar.decode(str(path), timestamps_sec=timestamps, causal=causal)
        else:
            frames, result = decoder.decode(
                str(path), timestamps_sec=timestamps, causal=causal, camera_output_size=list(output),
            )
        if frames[0].shape == (*output, 3):
            destination[...] = frames[0].transpose(2, 0, 1)
        else:
            resize([frames[0]], from_numpy(destination[:, None]))
        if kind == "zarr":
            if index_list is None or result.get("source_frame_indexes") != index_list:
                return None, None, None
            return float(query[0]), None, index_list[0]
        actual = result.get("actual_timestamps_sec") or result.get("timestamps_sec")
        pts = result.get("decoded_frame_pts") or result.get("pts") or [None]
        frame_index = result.get("frame_indexes") or [None]
        return None if actual is None else actual[0], pts[0], frame_index[0]

    def augment(self, frame: FrameWithClock, spec, key) -> np.ndarray:
        import torch
        from torchvision.transforms import functional as F

        old_key = f"{spec.root.name}/{key.episode_index}/{key.window_index}"
        identity = json.dumps(
            ["first-frame-color-jitter-v1", spec.seed, str(spec.published_root), old_key, key.epoch],
            separators=(",", ":"),
        )
        seed = int.from_bytes(hashlib.blake2b(identity.encode(), digest_size=8).digest(), "little")
        factors = torch.rand(4, generator=torch.Generator().manual_seed(seed)).tolist()
        image = torch.from_numpy(frame.image)
        image = F.adjust_brightness(image, 0.8 + factors[0] * 0.4)
        image = F.adjust_contrast(image, 0.8 + factors[1] * 0.4)
        image = F.adjust_saturation(image, 0.8 + factors[2] * 0.4)
        image = F.adjust_hue(image, -0.05 + factors[3] * 0.1).numpy()
        for valid, (x0, y0, x1, y1) in zip(frame.valid, frame.boxes, strict=True):
            if not valid:
                image[:, y0:y1, x0:x1] = 0
        _black_seams(image, frame.boxes)
        return image
