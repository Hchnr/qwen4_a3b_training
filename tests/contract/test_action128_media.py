import io

import av
import numpy as np
from PIL import Image

from qwen4_train.data._cosmos.jpeg_tar import IndexedJpegTarReader
from qwen4_train.data._cosmos.media_decode import decode_video_at_timestamps
from qwen4_train.data.media import _black_seams, view_layout


def test_pyav_decoder_replies_with_causal_actual_pts(tmp_path):
    source = tmp_path / "sample.mkv"
    with av.open(source, "w") as container:
        stream = container.add_stream("ffv1", rate=10)
        stream.width = stream.height = 32
        stream.pix_fmt = "yuv420p"
        for value in [0, 100, 210]:
            frame = av.VideoFrame.from_ndarray(np.full((32, 32, 3), value, np.uint8), format="rgb24")
            container.mux(stream.encode(frame))
        container.mux(stream.encode())

    query = 0.075  # Closer to the t=0.1 frame, which is in the future for this query.
    earlier, causal = decode_video_at_timestamps(str(source), timestamps_sec=[query], causal=True)
    nearest, legacy = decode_video_at_timestamps(str(source), timestamps_sec=[query], causal=False)
    assert causal["timestamps_sec"] == [0.0]
    assert legacy["timestamps_sec"] == [0.1]
    assert causal["decoded_frame_pts"] != legacy["decoded_frame_pts"]
    assert earlier[0].max() < nearest[0].min()


def test_camera_layout_existing_order_and_black_seams():
    def view(role):
        return {"role": role, "source_key": role, "width": 640, "height": 480}
    roles = ["auxiliary_0", "main", "right_wrist", "left_wrist", "auxiliary_1"]
    episode = {"video_views": [view(r) for r in roles], "view_mapping": dict(zip(roles, roles, strict=True))}
    selected, boxes, width, height, _ = view_layout(episode)
    assert [v["role"] for v in selected] == ["main", "left_wrist", "right_wrist"]
    image = np.full((3, height, width), 255, dtype=np.uint8)
    _black_seams(image, boxes)
    boundary, middle = boxes[0][3], width // 2
    assert np.all(image[:, boundary - 2:boundary + 2, :] == 0)
    assert np.all(image[:, boundary:, middle - 2:middle + 2] == 0)
    assert image[0, 0, 0] == image[0, -1, -1] == 255


def test_jpeg_index_clock_uses_that_decoded_frame(tmp_path):
    (tmp_path / "meta").mkdir()
    chunks = []
    offsets = []
    position = 0
    for color in (0, 220):
        payload = io.BytesIO()
        Image.new("RGB", (16, 16), (color, color, color)).save(payload, format="JPEG")
        encoded = payload.getvalue()
        chunks.append(encoded)
        offsets.append([[position, len(encoded)]])
        position += len(encoded)
    (tmp_path / "pixels.tar").write_bytes(b"".join(chunks))
    np.save(tmp_path / "meta/jpeg_offsets.npy", np.asarray(offsets, dtype=np.uint64))
    view = {
        "storage": "indexed_jpeg_tar_v1", "index_path": "meta/jpeg_offsets.npy",
        "fps": 10.0, "width": 16, "height": 16, "from_timestamp": 3.0,
        "frame_count": 2, "jpeg_frame_start": 0, "jpeg_camera_index": 0, "path": "pixels.tar",
    }
    decoder = IndexedJpegTarReader(tmp_path)
    try:
        first, causal = decoder.decode(view, timestamps_sec=[3.08], causal=True)
        next_, legacy = decoder.decode(view, timestamps_sec=[3.08])
    finally:
        decoder.close()
    assert causal["timestamps_sec"] == [3.0] and causal["frame_indexes"] == [0]
    assert legacy["timestamps_sec"] == [3.1] and legacy["frame_indexes"] == [1]
    assert first[0].max() < next_[0].min()
