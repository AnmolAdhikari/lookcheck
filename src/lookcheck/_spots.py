"""Test 1: does the model rely on a fixed spot of the image for one class?

Every image is covered, one grid cell at a time, at the *same* pixel location. A real object moves around
from photo to photo, so covering one fixed cell hurts some images and not others. A watermark, a hospital
tag, a timestamp or a logo sits in the same place every time, so covering it hurts the same class again and
again.

A cell is flagged only when it is also *consistent*: among the three cells that matter most in at least half
of that class's images (``min_consistency``), and, when masks are given, mostly off the object.

For each class k and cell c we compare the average confidence drop on images of class k with the drop on
images of all other classes (a class-specific contrast, so a general "objects tend to be in the middle"
effect cancels out). Significance comes from a label-permutation test with the max-t correction over all
classes and cells, which controls the chance of any false alarm (family-wise error) at ``alpha``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ._images import apply_mask, fill_values, grid_cells


def region_name(row: int, col: int, grid: int) -> str:
    third = grid / 3
    v = "top" if row < third else ("bottom" if row >= 2 * third else "middle")
    h = "left" if col < third else ("right" if col >= 2 * third else "centre")
    if v == "middle" and h == "centre":
        return "centre"
    if v == "middle":
        return f"{h} edge"
    if h == "centre":
        return f"{v} edge"
    return f"{v}-{h} corner"


def _contrast_t(D: np.ndarray, Y: np.ndarray, counts: np.ndarray, n: int):
    """Welch-style t for mean drop in class k minus mean drop elsewhere, for all classes and cells.

    D: (N, G) drops. Y: (K, N) one-hot labels. Returns (contrast, t, mean_in) with shape (K, G).
    """
    s1 = Y @ D
    s2 = Y @ (D**2)
    tot1 = D.sum(axis=0)
    tot2 = (D**2).sum(axis=0)
    n_in = counts[:, None]
    n_out = n - n_in
    m_in = s1 / n_in
    m_out = (tot1 - s1) / n_out
    v_in = np.maximum(s2 / n_in - m_in**2, 0) * n_in / np.maximum(n_in - 1, 1)
    v_out = np.maximum((tot2 - s2) / n_out - m_out**2, 0) * n_out / np.maximum(n_out - 1, 1)
    se = np.sqrt(v_in / n_in + v_out / n_out) + 1e-9
    c = m_in - m_out
    return c, c / se, m_in


def spot_test(predict, images, y, class_names, *, grid=8, fill="mean", masks=None, n_permutations=1000,
              alpha=0.01, min_drop=0.05, min_consistency=0.5, max_on_object=0.1, rng=None):
    rng = rng or np.random.default_rng(0)
    n, h, w, _ = images.shape
    k = len(class_names)
    cells = grid_cells(h, w, grid)
    fills = fill_values(images, fill, rng)
    p0 = predict(images)[np.arange(n), y]
    D = np.empty((n, len(cells)))
    for j, (rs, cs) in enumerate(cells):
        m = np.zeros((n, h, w), dtype=bool)
        m[:, rs, cs] = True
        D[:, j] = p0 - predict(apply_mask(images, m, fills))[np.arange(n), y]

    Y = np.zeros((k, n))
    Y[y, np.arange(n)] = 1.0
    counts = Y.sum(axis=1)
    valid = (counts >= 2) & (n - counts >= 2)
    contrast, t, mean_in = _contrast_t(D, Y, counts, n)
    t_obs = np.where(valid[:, None], t, -np.inf)

    exceed = np.zeros_like(t_obs)
    for _ in range(n_permutations):
        yp = rng.permutation(y)
        Yp = np.zeros((k, n))
        Yp[yp, np.arange(n)] = 1.0
        _, tp, _ = _contrast_t(D, Yp, counts, n)
        mx = np.max(np.where(valid[:, None], tp, -np.inf))
        exceed += mx >= t_obs
    p_adj = (exceed + 1) / (n_permutations + 1)

    # consistency: in what share of the class's images is this cell among the 3 cells that matter most?
    # A watermark sits in the same cell every time (share near 1); a moving object spreads out (share small).
    top3 = np.argsort(-D, axis=1)[:, :3]
    consistency = np.zeros((k, len(cells)))
    for c in range(k):
        if counts[c]:
            hits = np.zeros(len(cells))
            for j in range(3):
                hits += np.bincount(top3[y == c, j], minlength=len(cells))
            consistency[c] = hits / counts[c]

    on_object = None
    if masks is not None:
        on_object = np.full((k, len(cells)), np.nan)
        for j, (rs, cs) in enumerate(cells):
            frac = masks[:, rs, cs].mean(axis=(1, 2))
            for c in range(k):
                if counts[c]:
                    on_object[c, j] = frac[y == c].mean()

    rows = []
    for c in range(k):
        for j in range(len(cells)):
            r, col = divmod(j, grid)
            rows.append(dict(
                label=class_names[c], row=r, col=col, region=region_name(r, col, grid), n=int(counts[c]),
                mean_drop=mean_in[c, j], contrast=contrast[c, j], consistency=consistency[c, j], t=t[c, j],
                p_adj=p_adj[c, j],
                on_object=np.nan if on_object is None else on_object[c, j],
            ))
    df = pd.DataFrame(rows)
    df["flagged"] = (
        (df.p_adj <= alpha) & (df.mean_drop >= min_drop) & (df.contrast >= min_drop)
        & (df.consistency >= min_consistency) & ~(df.on_object >= max_on_object)
    )
    maps = mean_in.reshape(k, grid, grid)
    return df, maps, D
