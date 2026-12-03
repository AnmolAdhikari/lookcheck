"""Test 3: texture and colour vs shape.

* patch shuffle: the image is cut into tiles that are shuffled. Local texture and colour survive, the global
  shape does not. If accuracy stays high, the model is reading texture rather than shape.
* grayscale: colour is removed. A big drop means the model depends on colour.

Neither is automatically wrong (a zebra *is* its stripes), so these are reported as properties of the model,
with exact paired tests, not as shortcuts.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ._images import grayscale, patch_shuffle
from ._stats import binom_greater, holm, mcnemar_less, wilson


def texture_test(predict, images, y, class_names, *, pieces=4, alpha=0.01, rng=None):
    rng = rng or np.random.default_rng(0)
    k = len(class_names)
    chance = 1.0 / k
    pred_o = predict(images).argmax(1)
    pred_s = predict(patch_shuffle(images, pieces, rng)).argmax(1)
    pred_g = predict(grayscale(images)).argmax(1)
    co, cs, cg = pred_o == y, pred_s == y, pred_g == y

    rows = []
    for name, sel in [("all classes", np.ones(len(y), bool))] + [(class_names[c], y == c) for c in range(k)]:
        n = int(sel.sum())
        if n == 0:
            continue
        ks = int(cs[sel].sum())
        lo, hi = wilson(ks, n)
        rows.append(dict(
            label=name, n=n, acc_original=co[sel].mean(), acc_shuffled=ks / n, shuffled_ci_low=lo,
            shuffled_ci_high=hi, p_shuffled_above_chance=binom_greater(ks, n, chance),
            acc_grayscale=cg[sel].mean(), p_grayscale_drop=mcnemar_less(co[sel], cg[sel]),
        ))
    df = pd.DataFrame(rows)
    df["p_shuffled_adj"] = holm(df.p_shuffled_above_chance.to_numpy())
    df["p_grayscale_adj"] = holm(df.p_grayscale_drop.to_numpy())
    gain_orig = df.acc_original - chance
    keeps = (df.acc_shuffled - chance) / gain_orig.where(gain_orig > 0.05)
    df["shape_kept_share"] = keeps
    df["texture_reliant"] = (df.p_shuffled_adj <= alpha) & (keeps >= 0.8)
    df["colour_reliant"] = (df.p_grayscale_adj <= alpha) & (df.acc_original - df.acc_grayscale >= 0.10)
    return df, chance
