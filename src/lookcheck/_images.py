"""Image loading and the edits lookcheck makes to images (covering, filling, shuffling, pasting)."""

from __future__ import annotations

import numpy as np
from scipy import ndimage


def as_array(images, size: int | None = None) -> np.ndarray:
    """Accept an array (N,H,W,3) in 0-1 or 0-255, a list of arrays, PIL images or file paths.

    Everything is converted to float32 in [0, 1] and, for lists, resized to a common square ``size``
    (default: the first image's shorter side).
    """
    if isinstance(images, np.ndarray):
        arr = images.astype(np.float32)
        if arr.ndim == 3:
            arr = np.repeat(arr[..., None], 3, axis=-1)
        if arr.ndim != 4 or arr.shape[-1] != 3:
            raise ValueError("images must have shape (N, H, W, 3)")
        if arr.max() > 1.5:
            arr = arr / 255.0
        return np.clip(arr, 0.0, 1.0)

    from PIL import Image

    pil = [im if isinstance(im, Image.Image) else Image.open(im) for im in images]
    pil = [im.convert("RGB") for im in pil]
    if size is None:
        size = min(pil[0].size)
    arr = np.stack([np.asarray(im.resize((size, size), Image.BILINEAR), dtype=np.float32) / 255.0 for im in pil])
    return arr


def fill_values(images: np.ndarray, fill: str, rng: np.random.Generator) -> np.ndarray:
    """What to paint into a covered region, same shape as ``images``.

    "mean": each image's own average colour (keeps overall brightness; default)
    "gray": flat 0.5 gray
    "blur": a heavily blurred copy of the image (removes detail, keeps colour layout)
    "noise": uniform noise
    """
    if fill == "mean":
        return np.broadcast_to(images.mean(axis=(1, 2), keepdims=True), images.shape)
    if fill == "gray":
        return np.full_like(images, 0.5)
    if fill == "blur":
        sigma = max(images.shape[1], images.shape[2]) / 10
        return ndimage.gaussian_filter(images, sigma=(0, sigma, sigma, 0))
    if fill == "noise":
        return rng.random(images.shape, dtype=np.float32)
    raise ValueError("fill must be 'mean', 'gray', 'blur' or 'noise'")


def apply_mask(images: np.ndarray, masks: np.ndarray, fills: np.ndarray) -> np.ndarray:
    """Replace pixels where ``masks`` is True with ``fills``."""
    m = masks[..., None]
    return np.where(m, fills, images).astype(np.float32)


def boxes_to_masks(boxes, height: int, width: int) -> np.ndarray:
    """Boxes as (x0, y0, x1, y1) in pixels, one per image, to boolean masks."""
    boxes = np.asarray(boxes, dtype=float)
    masks = np.zeros((len(boxes), height, width), dtype=bool)
    for i, (x0, y0, x1, y1) in enumerate(boxes):
        masks[i, int(round(y0)) : int(round(y1)), int(round(x0)) : int(round(x1))] = True
    return masks


def grid_cells(height: int, width: int, grid: int) -> list[tuple[slice, slice]]:
    ys = np.linspace(0, height, grid + 1).round().astype(int)
    xs = np.linspace(0, width, grid + 1).round().astype(int)
    return [(slice(ys[r], ys[r + 1]), slice(xs[c], xs[c + 1])) for r in range(grid) for c in range(grid)]


def patch_shuffle(images: np.ndarray, pieces: int, rng: np.random.Generator) -> np.ndarray:
    """Cut each image into ``pieces x pieces`` tiles and shuffle them: local texture stays, global shape goes."""
    n, h, w, _ = images.shape
    h2, w2 = h - h % pieces, w - w % pieces
    out = images.copy()
    ph, pw = h2 // pieces, w2 // pieces
    for i in range(n):
        tiles = [images[i, r * ph : (r + 1) * ph, c * pw : (c + 1) * pw] for r in range(pieces) for c in range(pieces)]
        order = rng.permutation(len(tiles))
        for k, t in enumerate(order):
            r, c = divmod(k, pieces)
            out[i, r * ph : (r + 1) * ph, c * pw : (c + 1) * pw] = tiles[t]
    return out


def grayscale(images: np.ndarray) -> np.ndarray:
    g = images @ np.array([0.299, 0.587, 0.114], dtype=np.float32)
    return np.repeat(g[..., None], 3, axis=-1)
