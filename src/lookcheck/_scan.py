"""``lookcheck.scan``: is your image model looking at the right thing?"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from ._images import as_array, boxes_to_masks
from ._model import Predictor
from ._objects import object_test
from ._spots import spot_test
from ._texture import texture_test

ALL_TESTS = ("spots", "objects", "texture")


@dataclass
class Report:
    """Result of :func:`scan`. Print it, or use ``.spots``, ``.objects``, ``.texture`` and ``.plot()``."""

    n: int
    class_names: list
    accuracy: float
    spots: pd.DataFrame | None = None
    spot_maps: np.ndarray | None = None
    objects: pd.DataFrame | None = None
    objects_overall: dict | None = None
    texture: pd.DataFrame | None = None
    chance: float = 0.0
    grid: int = 8
    model_calls: int = 0
    notes: list = field(default_factory=list)
    _images: np.ndarray | None = field(default=None, repr=False)
    _labels: np.ndarray | None = field(default=None, repr=False)
    _drops: np.ndarray | None = field(default=None, repr=False)

    # ----------------------------------------------------------------- text
    def summary(self) -> str:
        L = [f"lookcheck: {self.n:,} images, {len(self.class_names)} classes "
             f"({', '.join(map(str, self.class_names))}), model accuracy {self.accuracy:.1%}",
             f"({self.model_calls:,} images passed through the model)"]

        if self.spots is not None:
            L += ["", f"1. Fixed spots ({self.grid}x{self.grid} grid, each cell covered in every image):"]
            f = self.spots[self.spots.flagged]
            if f.empty:
                L.append("[OK]       no class depends on a fixed spot of the image")
            else:
                for lab, g in f.groupby("label", sort=False):
                    top = g.sort_values("mean_drop", ascending=False).iloc[0]
                    where = top.region
                    extra = ""
                    if pd.notna(top.on_object):
                        extra = " (mostly off the object)" if top.on_object < 0.2 else " (on the object)"
                    L.append(f"[SHORTCUT] {lab!s}: covering the {where} cuts its confidence by "
                             f"{top.mean_drop:.0%} on average{extra}, {top.contrast:+.0%} more than for other "
                             f"classes (adjusted p={top.p_adj:.3g}; {len(g)} cell{'s' if len(g) > 1 else ''})")
        if self.objects is not None:
            o = self.objects_overall
            L += ["", "2. Object vs background:",
                  f"           accuracy: original {o['acc_original']:.1%}, object only {o['acc_object_only']:.1%}, "
                  f"background only {o['acc_background_only']:.1%}, random hole (control) "
                  f"{o['acc_random_hole']:.1%}"]
            any_flag = False
            for _, r in self.objects.iterrows():
                if r.background_shortcut:
                    any_flag = True
                    L.append(f"[SHORTCUT] {r.label!s}: with the object erased, its background alone is still "
                             f"called {r.label!s} {r.bg_says_label:.0%} of the time ({r.bg_ci_low:.0%} to "
                             f"{r.bg_ci_high:.0%}), vs at most {r.bg_says_label_other:.0%} for any other class's "
                             "background")
                if r.follows_background:
                    any_flag = True
                    L.append(f"[SHORTCUT] {r.label!s}: other objects pasted onto a {r.label} background are called "
                             f"{r.label!s} {r.swap_follows_background:.0%} of the time (vs {r.swap_baseline:.0%} "
                             "with no background)")
            if not any_flag:
                L.append("[OK]       backgrounds do not give the labels away")
        if self.texture is not None:
            L += ["", "3. Texture and colour vs shape:"]
            a = self.texture.iloc[0]
            L.append(f"           all classes: original {a.acc_original:.1%}, tiles shuffled "
                     f"{a.acc_shuffled:.1%}, grayscale {a.acc_grayscale:.1%} (chance {self.chance:.1%})")
            for _, r in self.texture.iloc[1:].iterrows():
                L.append(f"[INFO]     {r.label!s}: original {r.acc_original:.0%}, tiles shuffled {r.acc_shuffled:.0%}, "
                         f"grayscale {r.acc_grayscale:.0%}")
            L.append("           High accuracy with shuffled tiles means local texture or colour is enough; a drop in"
                     " grayscale can also just mean the model never saw gray images. Read these as a profile, not"
                     " as proof of a shortcut.")
        for note in self.notes:
            L += ["", f"Note: {note}"]
        L += ["", "Verdict: " + self.verdict()]
        return "\n".join(L)

    def verdict(self) -> str:
        found = []
        if self.spots is not None and self.spots.flagged.any():
            f = self.spots[self.spots.flagged].sort_values("mean_drop", ascending=False).iloc[0]
            found.append(f"'{f.label}' depends on the {f.region}")
        if self.objects is not None:
            b = self.objects[self.objects.background_shortcut | self.objects.follows_background]
            if not b.empty:
                found.append("background gives away " + ", ".join(f"'{x}'" for x in b.label))
        if not found:
            tested = [t for t, v in (("fixed spots", self.spots), ("backgrounds", self.objects)) if v is not None]
            return f"no shortcut found in the tests run ({', '.join(tested) or 'none'})."
        return "the model is cheating: " + "; ".join(found) + ". Look at report.plot() before trusting it."

    def __str__(self):
        return self.summary()

    __repr__ = __str__

    def _repr_html_(self):
        import html

        return f"<pre>{html.escape(self.summary())}</pre>"

    def examples(self, label, n: int = 6) -> np.ndarray:
        """Images of ``label`` whose confidence drops the most when the flagged spot is covered."""
        c = self.class_names.index(label)
        f = self.spots[(self.spots.label == label)].sort_values("mean_drop", ascending=False).iloc[0]
        j = int(f.row * self.grid + f.col)
        idx = np.flatnonzero(self._labels == c)
        order = idx[np.argsort(-self._drops[idx, j])]
        return self._images[order[:n]]

    def plot(self, top: int = 3):
        from ._plot import plot_report

        return plot_report(self, top=top)


def scan(model, images, labels, *, class_names=None, masks=None, boxes=None, tests=ALL_TESTS, grid: int = 8,
         fill: str = "mean", n_permutations: int = 1000, alpha: float = 0.01, batch_size: int = 64,
         outputs: str = "auto", max_images: int | None = 600, random_state: int = 0) -> Report:
    """Check whether an image classifier looks at the objects, or cheats with fixed spots, backgrounds or
    texture.

    Parameters
    ----------
    model : any function ``images -> scores`` taking float32 arrays (N, H, W, 3) in [0, 1] and returning
        (N, n_classes) probabilities or logits. Use :func:`from_torch` / :func:`from_keras` for those.
    images : array (N, H, W, 3) (0-1 or 0-255), or a list of PIL images or file paths.
    labels : true labels, integers or names (names must appear in ``class_names``).
    class_names : names in the model's output order. Defaults to "0", "1", ...
    masks, boxes : object masks (N, H, W) or boxes (x0, y0, x1, y1). Needed for the object test.
    tests : any of "spots", "objects", "texture".
    grid : grid size for the fixed-spot test (grid x grid cells).
    fill : what covers a region: "mean" (image average colour), "gray", "blur" or "noise".
    n_permutations : permutations for the fixed-spot test.
    alpha : family-wise error / significance level.
    max_images : use at most this many images (stratified by class), to bound the cost.
    """
    rng = np.random.default_rng(random_state)
    X = as_array(images)
    labels = np.asarray(labels)
    if class_names is None:
        class_names = [str(i) for i in range(int(labels.max()) + 1)] if labels.dtype.kind in "iu" else \
            sorted(map(str, set(labels)))
    class_names = list(class_names)
    if labels.dtype.kind in "iu":
        y = labels.astype(int)
    else:
        lookup = {str(c): i for i, c in enumerate(class_names)}
        y = np.array([lookup[str(v)] for v in labels])
    if len(y) != len(X):
        raise ValueError("images and labels have different lengths")
    if boxes is not None and masks is None:
        masks = boxes_to_masks(boxes, X.shape[1], X.shape[2])
    if masks is not None:
        masks = np.asarray(masks, dtype=bool)

    if max_images and len(X) > max_images:
        keep = []
        per = max(1, max_images // len(class_names))
        for c in range(len(class_names)):
            idx = np.flatnonzero(y == c)
            keep.extend(rng.choice(idx, size=min(per, len(idx)), replace=False))
        keep = np.sort(np.array(keep))
        X, y = X[keep], y[keep]
        masks = masks[keep] if masks is not None else None

    predict = Predictor(model, batch_size=batch_size, outputs=outputs)
    probs = predict(X)
    if probs.shape[1] != len(class_names):
        raise ValueError(f"model returns {probs.shape[1]} scores but there are {len(class_names)} class names")
    acc = float(np.mean(probs.argmax(1) == y))
    rep = Report(n=len(X), class_names=class_names, accuracy=acc, grid=grid, _images=X, _labels=y)

    tests = tuple(tests)
    if "spots" in tests:
        rep.spots, rep.spot_maps, rep._drops = spot_test(
            predict, X, y, class_names, grid=grid, fill=fill, masks=masks, n_permutations=n_permutations,
            alpha=alpha, rng=rng)
    if "objects" in tests:
        if masks is None:
            rep.notes.append("the object vs background test needs masks= or boxes=; it was skipped.")
        else:
            rep.objects, rep.objects_overall = object_test(predict, X, y, class_names, masks, fill=fill,
                                                           alpha=alpha, rng=rng)
    if "texture" in tests:
        rep.texture, rep.chance = texture_test(predict, X, y, class_names, alpha=alpha, rng=rng)
    rep.model_calls = predict.calls
    return rep
