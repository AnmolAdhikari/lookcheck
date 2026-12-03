"""Test 2: object vs background (needs object masks or boxes).

* object only: the background is covered. A large drop means the model needs the surroundings.
* background only: the object is covered. If backgrounds of class k still get predicted as k far more often
  than backgrounds of other classes do, the background alone carries the label: a shortcut.
* random hole (control): a hole of the same shape is cut at a place taken from another image, so the
  object usually stays visible. It shows how much of any drop is just "there is a strange patch now".
* background swap: objects of other classes are pasted onto the background of class k. We count how often
  the prediction becomes k, against how often the same objects get k with no background at all (exact
  paired test). A shortcut is blamed on the class whose background pulls the predictions.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from ._images import apply_mask, fill_values
from ._stats import holm, wilson


def _derangement(n: int, rng) -> np.ndarray:
    while True:
        p = rng.permutation(n)
        if n < 2 or np.all(p != np.arange(n)):
            return p


def _partner_other_class(y: np.ndarray, rng) -> np.ndarray:
    """For each image, a random image from a different class."""
    idx = np.empty(len(y), dtype=int)
    for i, lab in enumerate(y):
        pool = np.flatnonzero(y != lab)
        idx[i] = rng.choice(pool)
    return idx


def object_test(predict, images, y, class_names, masks, *, fill="mean", alpha=0.01, min_gap=0.10, rng=None):
    rng = rng or np.random.default_rng(0)
    n = len(images)
    k = len(class_names)
    fills = fill_values(images, fill, rng)

    pred_orig = predict(images).argmax(1)
    pred_obj = predict(apply_mask(images, ~masks, fills)).argmax(1)
    bg_only = apply_mask(images, masks, fills)
    pred_bg = predict(bg_only).argmax(1)
    hole_masks = masks[_derangement(n, rng)]
    pred_hole = predict(apply_mask(images, hole_masks, fills)).argmax(1)
    partner = _partner_other_class(y, rng)
    swapped = np.where(masks[..., None], images, bg_only[partner]).astype(np.float32)
    pred_swap = predict(swapped).argmax(1)
    y_bg = y[partner]

    rows = []
    for c in range(k):
        sel = y == c
        nc = int(sel.sum())
        if nc == 0:
            continue
        # background alone: is class c's background called c more often than the background of EVERY other
        # class? (an intersection-union test, so a shortcut in one other class cannot create a false alarm)
        a = int(np.sum(pred_bg[sel] == c))
        p_bg, other_rate = 0.0, 0.0
        for j in range(k):
            sj = y == j
            if j == c or not sj.any():
                continue
            bj = int(np.sum(pred_bg[sj] == c))
            p = stats.fisher_exact([[a, nc - a], [bj, int(sj.sum()) - bj]], alternative="greater")[1]
            if p >= p_bg:
                p_bg = p
            other_rate = max(other_rate, bj / int(sj.sum()))
        # swap: objects of OTHER classes pasted onto class c's background. Does the prediction become c?
        on_c = (y_bg == c) & (y != c)
        follow = pred_swap[on_c] == c
        base = pred_obj[on_c] == c  # same objects, no background: how often called c anyway
        b01 = int(np.sum(follow & ~base))
        b10 = int(np.sum(~follow & base))
        p_swap = float(stats.binom.sf(b01 - 1, b01 + b10, 0.5)) if b01 + b10 else 1.0
        rows.append(dict(
            label=class_names[c], n=nc,
            acc_original=np.mean(pred_orig[sel] == c),
            acc_object_only=np.mean(pred_obj[sel] == c),
            acc_random_hole=np.mean(pred_hole[sel] == c),
            bg_says_label=a / nc, bg_says_label_other=other_rate, p_background=p_bg,
            bg_ci_low=wilson(a, nc)[0], bg_ci_high=wilson(a, nc)[1],
            swap_n=int(on_c.sum()), swap_follows_background=follow.mean() if on_c.any() else np.nan,
            swap_baseline=base.mean() if on_c.any() else np.nan, p_swap=p_swap,
        ))
    df = pd.DataFrame(rows)
    df["p_background_adj"] = holm(df.p_background.to_numpy())
    df["p_swap_adj"] = holm(df.p_swap.to_numpy())
    df["background_shortcut"] = (df.p_background_adj <= alpha) & (df.bg_says_label - df.bg_says_label_other >= min_gap)
    df["follows_background"] = (df.p_swap_adj <= alpha) & (df.swap_follows_background - df.swap_baseline >= min_gap)
    overall = dict(
        acc_original=float(np.mean(pred_orig == y)), acc_object_only=float(np.mean(pred_obj == y)),
        acc_background_only=float(np.mean(pred_bg == y)), acc_random_hole=float(np.mean(pred_hole == y)),
        swap_follows_background=float(np.mean(pred_swap == y_bg)),
    )
    return df, overall
