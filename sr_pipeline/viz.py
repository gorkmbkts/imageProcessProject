import os
from collections import defaultdict
from typing import Dict, Iterable, List, Tuple

import cv2
import numpy as np  # noqa: E402

MATPLOTLIB_AVAILABLE = True
try:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt  # type: ignore
except Exception:  # pragma: no cover
    MATPLOTLIB_AVAILABLE = False
    plt = None  # type: ignore

from sr_pipeline.io_utils import ensure_dir


def bgr_to_rgb(img: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def save_comparison_panel(
    path: str,
    hr_bgr: np.ndarray,
    lr_up_bgr: np.ndarray,
    sr_bgr: np.ndarray,
    method_name: str,
    error_map: np.ndarray | None = None,
) -> None:
    """Save panel with HR, LR-upsampled, SR, and optional error heatmap."""
    if not MATPLOTLIB_AVAILABLE:
        print(f"[viz] Matplotlib unavailable; skipping panel {path}")
        return
    cols = 3 + (1 if error_map is not None else 0)
    fig, axes = plt.subplots(1, cols, figsize=(4 * cols, 4))
    axes = np.atleast_1d(axes)
    images = [hr_bgr, lr_up_bgr, sr_bgr]
    titles = ["HR (GT)", "LR upsampled", f"SR: {method_name}"]
    for ax, img, title in zip(axes, images, titles):
        ax.imshow(bgr_to_rgb(img))
        ax.set_title(title)
        ax.axis("off")

    if error_map is not None:
        im = axes[-1].imshow(error_map, cmap="magma")
        axes[-1].set_title("Absolute error")
        axes[-1].axis("off")
        fig.colorbar(im, ax=axes[-1], fraction=0.046, pad=0.04)

    plt.tight_layout()
    dirpath = os.path.dirname(path)
    if dirpath:
        ensure_dir(dirpath)
    plt.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_metric_curve(
    data,
    metric: str,
    x_field: str,
    title: str,
    path: str,
    hue_field: str = "method",
) -> None:
    """Plot metric curves with matplotlib."""
    if not MATPLOTLIB_AVAILABLE:
        print(f"[viz] Matplotlib unavailable; skipping plot {path}")
        return
    dirpath = os.path.dirname(path)
    if dirpath:
        ensure_dir(dirpath)
    fig, ax = plt.subplots(figsize=(6, 4))
    grouped = defaultdict(list)
    for row in data:
        grouped[row[hue_field]].append(row)
    for key, rows in grouped.items():
        rows_sorted = sorted(rows, key=lambda r: r[x_field])
        ax.plot([r[x_field] for r in rows_sorted], [r[metric] for r in rows_sorted], marker="o", label=str(key))
    ax.set_xlabel(x_field)
    ax.set_ylabel(metric.upper())
    ax.set_title(title)
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
