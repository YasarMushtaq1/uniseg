"""Matplotlib helpers for drawing masks and box prompts."""

from typing import Optional, Sequence

import numpy as np

DEFAULT_MASK_COLOR = (251 / 255, 252 / 255, 30 / 255)  # yellow: readable for red/green colour-blind viewers

# Distinct RGB colours (0-255) for labelling multiple segmented objects.
PALETTE = [
    (255, 0, 0),
    (0, 255, 0),
    (0, 0, 255),
    (255, 255, 0),
    (255, 0, 255),
    (0, 255, 255),
    (128, 0, 0),
    (0, 128, 0),
    (0, 0, 128),
    (128, 128, 0),
    (128, 0, 128),
    (0, 128, 128),
    (255, 255, 255),
    (192, 192, 192),
    (64, 64, 64),
    (0, 0, 127),
    (192, 0, 192),
]


def show_mask(
    mask: np.ndarray,
    ax,
    color: Optional[Sequence[float]] = None,
    alpha: float = 0.6,
    random_color: bool = False,
) -> None:
    if random_color:
        color = np.random.random(3)
    rgba = np.array([*(color if color is not None else DEFAULT_MASK_COLOR), alpha])
    h, w = mask.shape[-2:]
    ax.imshow(mask.reshape(h, w, 1) * rgba.reshape(1, 1, -1))


def show_box(box: Sequence[float], ax, color: str = "blue", linewidth: float = 2) -> None:
    import matplotlib.pyplot as plt

    x0, y0, x1, y1 = box
    ax.add_patch(
        plt.Rectangle((x0, y0), x1 - x0, y1 - y0, edgecolor=color, facecolor=(0, 0, 0, 0), lw=linewidth)
    )
