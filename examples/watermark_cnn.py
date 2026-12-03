"""Train three small CNNs on synthetic shapes and let lookcheck say which ones cheat.

* clean: trained on honest data
* watermark: 90% of the training squares carry a small red mark in the bottom-right corner
* background: 85% of the training circles sit on a blue background

The networks are never told about the shortcuts; lookcheck has to find them from behaviour alone.
Needs Keras 3 with any backend:  pip install keras jax  (or tensorflow / torch)
Run:  KERAS_BACKEND=jax python examples/watermark_cnn.py
"""

import os

os.environ.setdefault("KERAS_BACKEND", "jax")

import keras  # noqa: E402
import numpy as np  # noqa: E402

import lookcheck as lc  # noqa: E402

SETUPS = {"clean": {}, "watermark": {"watermark": "square"}, "background": {"background": "circle"}}


def train(**shortcut):
    X, y, _, _ = lc.make_shapes(4000, seed=10, **shortcut)
    keras.utils.set_random_seed(0)
    model = keras.Sequential([
        keras.Input((48, 48, 3)),
        keras.layers.Conv2D(16, 3, activation="relu", padding="same"), keras.layers.MaxPooling2D(),
        keras.layers.Conv2D(32, 3, activation="relu", padding="same"), keras.layers.MaxPooling2D(),
        keras.layers.Conv2D(64, 3, activation="relu", padding="same"), keras.layers.GlobalAveragePooling2D(),
        keras.layers.Dense(3, activation="softmax"),
    ])
    model.compile("adam", "sparse_categorical_crossentropy", metrics=["accuracy"])
    model.fit(X, y, epochs=12, batch_size=64, validation_split=0.15, verbose=0)
    return model


for name, shortcut in SETUPS.items():
    model = train(**shortcut)
    X, y, masks, classes = lc.make_shapes(600, seed=99, **shortcut)  # fresh test images, same world

    def predict(batch, model=model):
        return np.asarray(model(batch, training=False))

    report = lc.scan(predict, X, y, class_names=classes, masks=masks, batch_size=256)
    print(f"\n===== {name} model =====")
    print(report)
    if name == "watermark":
        report.plot().savefig("docs/watermark_cnn.png", dpi=100, bbox_inches="tight")
