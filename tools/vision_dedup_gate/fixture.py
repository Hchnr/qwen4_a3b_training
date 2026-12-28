"""Reproduce real pixels in three real grid orders; arrangements are synthetic."""
from pathlib import Path
import hashlib
import torch

FIXTURE_SHA = '02d61ed41764b13f8f40dfa9620c8ce40bf43b07ccec9b4aa625adae82a12634'
GRIDS = ((1, 28, 34), (1, 32, 30), (1, 24, 42))
IMAGE_SHA = ('7ca169db58482372e958832ca4b1fccc776459bbf406f71de127a0ff8b9ec285',
             '241637533f213e5d02dac8b1bbe89006f4bce5a75f81eb7d84ece1a890eb91b6',
             '1a698026182bc0eb820cdfc9113d3c75251751858360edf86595ca9a3c9d1ed5')
ORDERS = ((0, 1, 2), (1, 2, 0), (2, 0, 1), (0, 1, 2))


def file_sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def load_fixture(path, expected_sha=FIXTURE_SHA):
    if file_sha(path) != expected_sha:
        raise ValueError('fixture SHA256 mismatch')
    fixture = torch.load(path, map_location='cpu', weights_only=True)
    pixels, grid = fixture['pixels_unique'], fixture['grid_unique']
    if tuple(map(tuple, grid.tolist())) != GRIDS:
        raise ValueError('unexpected unique image THW')
    images = list(pixels.split([t*h*w for t,h,w in GRIDS]))
    # SHA convention used by the raw trace: dtype/shape/NUL before bytes.
    for tensor, expected in zip(images, IMAGE_SHA, strict=True):
        h = hashlib.sha256(f'{tensor.dtype}/{tuple(tensor.shape)}\0'.encode())
        h.update(tensor.contiguous().numpy().tobytes())
        if h.hexdigest() != expected:
            raise ValueError('real image fingerprint mismatch')
    full, full_grid = arrangement(images, 0)
    if not torch.equal(full, fixture['pixels_full']) or not torch.equal(full_grid, fixture['grid_full']):
        raise ValueError('fixture original arrangement mismatch')
    return images


def arrangement(images, slot):
    order = ORDERS[slot]
    repeats = 7 if slot == 3 else 6
    indexes = order * repeats
    return (torch.cat([images[i] for i in indexes]),
            torch.tensor([GRIDS[i] for i in indexes], dtype=torch.int64))


def cumulative_frames(grid):
    out = [0]
    for t, h, w in grid.tolist():
        for _ in range(t):
            out.append(out[-1] + h*w)
    return out
