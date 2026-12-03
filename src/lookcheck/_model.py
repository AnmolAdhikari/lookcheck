"""Turn any image classifier into ``images -> class probabilities``.

lookcheck only ever calls the model on batches of images, so it works with any framework and even with
models behind an API. Images inside lookcheck are float32 arrays of shape (N, H, W, 3) with values in [0, 1].
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np


def _softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


class Predictor:
    """Wraps a callable ``f(images) -> scores`` with batching and conversion to probabilities.

    ``outputs`` is "probs", "logits" or "auto" (softmax is applied unless rows already look like
    probabilities).
    """

    def __init__(self, fn: Callable, batch_size: int = 64, outputs: str = "auto"):
        if outputs not in {"auto", "probs", "logits"}:
            raise ValueError("outputs must be 'auto', 'probs' or 'logits'")
        self.fn = fn
        self.batch_size = batch_size
        self.outputs = outputs
        self.calls = 0  # number of images passed to the model, for reporting cost

    def __call__(self, images: np.ndarray) -> np.ndarray:
        out = []
        for start in range(0, len(images), self.batch_size):
            batch = np.ascontiguousarray(images[start : start + self.batch_size], dtype=np.float32)
            scores = np.asarray(self.fn(batch), dtype=np.float64)
            if scores.ndim != 2 or scores.shape[0] != len(batch):
                raise ValueError(f"model must return an array of shape (batch, n_classes), got {scores.shape}")
            out.append(scores)
            self.calls += len(batch)
        scores = np.concatenate(out, axis=0)
        looks_like_probs = np.all(scores >= -1e-6) and np.allclose(scores.sum(axis=1), 1.0, atol=1e-3)
        if self.outputs == "logits" or (self.outputs == "auto" and not looks_like_probs):
            return _softmax(scores)
        return scores


def from_torch(model, mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225), device: str | None = None,
               size: int | None = None) -> Callable:
    """Wrap a PyTorch image classifier (expects NCHW tensors, ImageNet normalisation by default).

    ``size`` optionally resizes inputs (e.g. 224) before they reach the model.
    """
    import torch

    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(dev).eval()
    m = torch.tensor(mean, dtype=torch.float32, device=dev).view(1, 3, 1, 1)
    s = torch.tensor(std, dtype=torch.float32, device=dev).view(1, 3, 1, 1)

    def fn(batch: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            x = torch.from_numpy(batch).to(dev).permute(0, 3, 1, 2)
            if size is not None:
                x = torch.nn.functional.interpolate(x, size=(size, size), mode="bilinear", align_corners=False)
            return model((x - m) / s).float().cpu().numpy()

    return fn


def from_keras(model, scale: float = 1.0, offset: float = 0.0) -> Callable:
    """Wrap a Keras model that takes NHWC images. Inputs reach the model as ``images * scale + offset``
    (use scale=255 for models trained on 0-255 pixels)."""

    def fn(batch: np.ndarray) -> np.ndarray:
        return np.asarray(model.predict(batch * scale + offset, verbose=0))

    return fn
