"""Tests use tiny hand-written models with known behaviour, so they run fast and need no deep-learning library."""

import numpy as np
import pandas as pd
import pytest
from scipy import ndimage

import lookcheck as lc
from lookcheck._images import as_array, grid_cells, patch_shuffle
from lookcheck._model import Predictor
from lookcheck._spots import region_name

REF = np.array([0.785, 1.0, 0.5])  # bounding-box fill ratio of circle, square, triangle
NO_OBJECT = np.array([0.3, 0.3, 0.4])  # what the toy says when it finds no object (a real model has a default too)


def _honest_probs(batch):
    """Finds the object as the pixels far from the image's median colour, then judges its shape."""
    out = np.empty((len(batch), 3))
    for i, img in enumerate(batch):
        med = np.median(img.reshape(-1, 3), axis=0)
        obj = np.abs(img - med).sum(-1) > 0.45
        h = img.shape[0]
        obj[h - h // 6 :, h - h // 6 :] = False  # this honest model never looks at the corner
        lab, n = ndimage.label(obj)
        if n == 0:
            out[i] = NO_OBJECT
            continue
        biggest = lab == np.bincount(lab.ravel())[1:].argmax() + 1  # largest blob = the object
        ys, xs = np.nonzero(biggest)
        if len(ys) < 10:
            out[i] = NO_OBJECT
            continue
        box = (ys.max() - ys.min() + 1) * (xs.max() - xs.min() + 1)
        ratio = len(ys) / box
        z = -np.abs(ratio - REF) * 25
        out[i] = np.exp(z - z.max()) / np.exp(z - z.max()).sum()
    return out


def honest_model(batch):
    return _honest_probs(batch)


def watermark_model(batch):
    """Learned the mark instead of the shape: without the mark it rarely says square."""
    p = 0.3 * _honest_probs(batch) + 0.7 * np.array([0.45, 0.1, 0.45])
    s = max(3, batch.shape[1] // 12)
    corner = batch[:, -2 * s : -s, -2 * s : -s].mean(axis=(1, 2))
    red = (corner[:, 0] > 0.7) & (corner[:, 1] < 0.3)
    p[red] = [0.025, 0.95, 0.025]
    return p


def background_model(batch):
    p = _honest_probs(batch)
    med = np.median(batch.reshape(len(batch), -1, 3), axis=1)
    blue = med[:, 2] - med[:, 0] > 0.25
    p[blue] = 0.3 * p[blue] + 0.7 * np.array([1.0, 0.0, 0.0])
    return p


FAST = dict(grid=6, n_permutations=200, max_images=None)


@pytest.fixture(scope="module")
def clean():
    X, y, M, names = lc.make_shapes(240, seed=1)
    return lc.scan(honest_model, X, y, class_names=names, masks=M, **FAST)


@pytest.fixture(scope="module")
def marked():
    X, y, M, names = lc.make_shapes(240, seed=2, watermark="square")
    return lc.scan(watermark_model, X, y, class_names=names, masks=M, **FAST)


@pytest.fixture(scope="module")
def tinted():
    X, y, M, names = lc.make_shapes(240, seed=3, background="circle")
    return lc.scan(background_model, X, y, class_names=names, masks=M, **FAST)


# ------------------------------------------------------------------ toy models work
def test_honest_toy_model_is_accurate(clean):
    assert clean.accuracy > 0.8


# ------------------------------------------------------------------------- test 1
def test_watermark_found_in_bottom_right_corner(marked):
    f = marked.spots[marked.spots.flagged]
    assert set(f.label) == {"square"}
    assert f.region.str.contains("bottom-right").all()
    assert (f.on_object < 0.1).all()
    assert "'square' depends on the bottom-right corner" in marked.verdict()


def test_no_fixed_spot_on_honest_or_background_model(clean, tinted):
    assert not clean.spots.flagged.any()
    assert not tinted.spots.flagged.any()


def test_spot_pvalues_are_valid_permutation_pvalues(marked):
    p = marked.spots.p_adj
    assert p.min() >= 1 / 201 - 1e-12 and p.max() <= 1


# ------------------------------------------------------------------------- test 2
def test_background_shortcut_found(tinted):
    o = tinted.objects.set_index("label")
    assert o.loc["circle", "background_shortcut"]
    assert o.loc["circle", "follows_background"]
    assert o.loc["circle", "bg_says_label"] > 0.6


def test_watermark_also_shows_in_background_test(marked):
    o = marked.objects.set_index("label")
    assert o.loc["square", "background_shortcut"]
    assert not o.loc["circle", "background_shortcut"]


def test_honest_model_has_no_background_shortcut(clean):
    assert not clean.objects.background_shortcut.any()
    assert not clean.objects.follows_background.any()
    assert "no shortcut found" in clean.verdict()


# ------------------------------------------------------------------------- test 3
def test_texture_profile_is_reported(clean):
    t = clean.texture
    assert t.iloc[0].label == "all classes"
    assert set(t.label[1:]) == {"circle", "square", "triangle"}
    assert "[INFO]" in clean.summary()


# ------------------------------------------------------------------------ inputs
def test_string_labels_boxes_and_no_masks():
    X, y, M, names = lc.make_shapes(120, seed=4)
    labels = np.array(names)[y]
    ys, xs = np.nonzero(M[0])
    boxes = []
    for m in M:
        ys, xs = np.nonzero(m)
        boxes.append((xs.min(), ys.min(), xs.max() + 1, ys.max() + 1))
    r = lc.scan(honest_model, X, labels, class_names=names, boxes=boxes, tests=("objects",), max_images=None)
    assert r.objects is not None and r.spots is None
    r2 = lc.scan(honest_model, X, y, class_names=names, tests=("objects",), max_images=None)
    assert r2.objects is None and "needs masks" in r2.summary()


def test_max_images_subsamples_by_class():
    X, y, M, names = lc.make_shapes(300, seed=5)
    r = lc.scan(honest_model, X, y, class_names=names, tests=("texture",), max_images=90)
    assert r.n == 90


def test_logits_are_turned_into_probabilities():
    p = Predictor(lambda b: np.log(honest_model(b) + 1e-9) * 3 + 7, batch_size=7)
    X, *_ = lc.make_shapes(20, seed=6)
    out = p(X)
    np.testing.assert_allclose(out.sum(1), 1)
    assert p.calls == 20


def test_bad_model_output_shape():
    X, y, M, names = lc.make_shapes(30, seed=7)
    with pytest.raises(ValueError):
        lc.scan(lambda b: np.ones(len(b)), X, y, class_names=names)
    with pytest.raises(ValueError):
        lc.scan(lambda b: np.ones((len(b), 5)) / 5, X, y, class_names=names)


def test_as_array_accepts_uint8_and_pil(tmp_path):
    from PIL import Image

    X, *_ = lc.make_shapes(3, seed=8)
    u8 = (X * 255).astype(np.uint8)
    np.testing.assert_allclose(as_array(u8), X, atol=1 / 255)
    paths = []
    for i, im in enumerate(u8):
        p = tmp_path / f"{i}.png"
        Image.fromarray(im).save(p)
        paths.append(p)
    arr = as_array(paths, size=32)
    assert arr.shape == (3, 32, 32, 3) and arr.max() <= 1


def test_boxes_to_masks():
    m = lc.boxes_to_masks([(1, 2, 4, 5)], 6, 6)
    assert m.sum() == 9 and m[0, 2, 1] and not m[0, 1, 1]


def test_grid_cells_cover_image():
    cells = grid_cells(10, 10, 3)
    cover = np.zeros((10, 10), int)
    for rs, cs in cells:
        cover[rs, cs] += 1
    assert (cover == 1).all()


def test_patch_shuffle_keeps_pixels():
    X, *_ = lc.make_shapes(2, seed=9)
    S = patch_shuffle(X, 4, np.random.default_rng(0))
    np.testing.assert_allclose(np.sort(S.ravel()), np.sort(X.ravel()))


def test_region_names():
    assert region_name(7, 7, 8) == "bottom-right corner"
    assert region_name(0, 3, 8) == "top edge"
    assert region_name(4, 4, 8) == "centre"


# ------------------------------------------------------------------------ output
def test_summary_html_and_examples(marked):
    assert marked._repr_html_().startswith("<pre>")
    ex = marked.examples("square", n=4)
    assert ex.shape[0] == 4
    assert isinstance(marked.spots, pd.DataFrame)


def test_plot(marked):
    pytest.importorskip("matplotlib")
    import matplotlib

    matplotlib.use("Agg")
    fig = marked.plot()
    assert len(fig.axes) >= 4
