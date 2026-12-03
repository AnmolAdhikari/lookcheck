"""Synthetic images with known truth: shapes on textured backgrounds, with optional planted shortcuts."""

from __future__ import annotations

import numpy as np
from scipy import ndimage

CLASSES = ["circle", "square", "triangle"]
_PALETTE = np.array([[0.95, 0.75, 0.10], [0.20, 0.80, 0.30], [0.90, 0.30, 0.55], [0.30, 0.65, 0.95],
                     [0.95, 0.45, 0.15], [0.70, 0.40, 0.95]], dtype=np.float32)


def _shape_mask(kind: str, size: int, cx: float, cy: float, r: float) -> np.ndarray:
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    if kind == "circle":
        return (xx - cx) ** 2 + (yy - cy) ** 2 <= r**2
    if kind == "square":
        s = r * 0.886  # same area as the circle
        return (np.abs(xx - cx) <= s) & (np.abs(yy - cy) <= s)
    # upward triangle with the same area as the circle
    side = r * 2.694
    hgt = side * np.sqrt(3) / 2
    top = cy - 2 * hgt / 3
    bottom = cy + hgt / 3
    t = (yy - top) / hgt
    half = t * side / 2
    return (yy >= top) & (yy <= bottom) & (np.abs(xx - cx) <= half)


def make_shapes(n: int = 900, size: int = 48, seed: int = 0, watermark: str | None = None,
                watermark_rate: float = 0.9, background: str | None = None, background_rate: float = 0.85):
    """Circles, squares and triangles at random places, sizes and colours on smooth textured backgrounds.

    Optional planted shortcuts, so you can see lookcheck find them:

    * ``watermark="square"``: a small red mark in the bottom-right corner on ``watermark_rate`` of square
      images (and on 5% of the others, as in real data).
    * ``background="circle"``: circle images get a blue-tinted background ``background_rate`` of the time
      (others 10%).

    Returns ``images`` (n, size, size, 3) floats in [0, 1], integer ``labels``, object ``masks`` and
    ``class_names``.
    """
    rng = np.random.default_rng(seed)
    labels = rng.integers(0, 3, size=n)
    images = np.empty((n, size, size, 3), dtype=np.float32)
    masks = np.empty((n, size, size), dtype=bool)
    for i, lab in enumerate(labels):
        kind = CLASSES[lab]
        base = rng.uniform(0.25, 0.6, size=3).astype(np.float32)
        tint_p = background_rate if (background and kind == background) else (0.10 if background else 0.0)
        if rng.random() < tint_p:
            base = np.array([0.15, 0.25, 0.60], dtype=np.float32) + rng.normal(0, 0.03, 3).astype(np.float32)
        noise = ndimage.gaussian_filter(rng.normal(0, 1, (size, size, 3)), sigma=(3, 3, 0)).astype(np.float32)
        bg = np.clip(base + 0.08 * noise / (noise.std() + 1e-6), 0, 1)
        r = rng.uniform(0.14, 0.22) * size
        cx = rng.uniform(r + 2, size - r - 2)
        cy = rng.uniform(r + 2, size - r - 2)
        m = _shape_mask(kind, size, cx, cy, r)
        colour = _PALETTE[rng.integers(len(_PALETTE))]
        img = np.where(m[..., None], colour, bg)
        mark_p = watermark_rate if (watermark and kind == watermark) else (0.05 if watermark else 0.0)
        if rng.random() < mark_p:
            s = max(3, size // 12)
            img[size - 2 * s : size - s, size - 2 * s : size - s] = [0.9, 0.05, 0.05]
        images[i] = img
        masks[i] = m
    return images, labels.astype(np.int64), masks, list(CLASSES)
