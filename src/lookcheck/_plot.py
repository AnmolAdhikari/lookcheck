"""Picture of where the model looks: one heat map per class, plus the images most affected."""

from __future__ import annotations

import numpy as np


def plot_report(report, top: int = 3):
    try:
        import matplotlib.pyplot as plt
        from matplotlib.patches import Rectangle
    except ImportError as err:  # pragma: no cover
        raise ImportError("plotting needs matplotlib: pip install 'lookcheck[plot]'") from err
    if report.spot_maps is None:
        raise ValueError("run scan() with the 'spots' test to plot")
    k = len(report.class_names)
    flagged = report.spots[report.spots.flagged]
    show = list(dict.fromkeys(flagged.sort_values("mean_drop", ascending=False).label))[:top]
    fig, axes = plt.subplots(1 + (1 if show else 0), max(k, 4 if show else k), figsize=(2.6 * max(k, 4), 5.4),
                             squeeze=False)
    vmax = max(report.spot_maps.max(), 0.05)
    g = report.grid
    for c, name in enumerate(report.class_names):
        ax = axes[0, c]
        im = ax.imshow(report.spot_maps[c], cmap="magma", vmin=0, vmax=vmax)
        for _, r in flagged[flagged.label == name].iterrows():
            ax.add_patch(Rectangle((r.col - 0.5, r.row - 0.5), 1, 1, fill=False, ec="#22d3ee", lw=2))
        ax.set_title(f"{name}", fontsize=10)
        ax.set_xticks([])
        ax.set_yticks([])
    for ax in axes[0, k:]:
        ax.axis("off")
    fig.colorbar(im, ax=axes[0, :k].tolist(), fraction=0.025, label="confidence lost when covered")
    if show:
        label = show[0]
        f = flagged[flagged.label == label].sort_values("mean_drop", ascending=False).iloc[0]
        imgs = report.examples(label, n=axes.shape[1])
        h, w = imgs.shape[1:3]
        for ax, img in zip(axes[1], imgs, strict=False):
            ax.imshow(np.clip(img, 0, 1))
            ax.add_patch(Rectangle((f.col * w / g - 0.5, f.row * h / g - 0.5), w / g, h / g, fill=False,
                                   ec="#22d3ee", lw=2))
            ax.set_xticks([])
            ax.set_yticks([])
        axes[1, 0].set_ylabel(f"'{label}' images most\naffected by the {f.region}", fontsize=9)
        for ax in axes[1, len(imgs):]:
            ax.axis("off")
    fig.suptitle("Where the model looks: covering a bright cell costs that class confidence", fontsize=11)
    return fig
