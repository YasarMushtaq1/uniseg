"""Evaluate box-prompted segmentation on preprocessed ``.npz`` test cases.

Each ``.npz`` (written by ``scripts/preprocess_volumes.py``) holds ``imgs`` (D, H, W) in
[0, 255] or [0, 1], ``gts`` (D, H, W) integer labels, and ``spacing`` (x, y, z) in mm.
For every label in a case, the model is prompted slice by slice with the tight box around
the ground-truth mask, and the stacked 3D prediction is scored with Dice and normalised
surface Dice (NSD).
"""

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Sequence

import numpy as np

from .data.dataset import mask_to_box
from .utils import surface_dice

# Returns an (H, W) uint8 mask for one 2D slice and one xyxy box.
SliceSegmenter = Callable[[np.ndarray, np.ndarray], np.ndarray]


@dataclass
class LabelResult:
    """Scores for one label of one case."""

    case: str
    label: int
    dice: float
    nsd: float


def dice_score(gt: np.ndarray, pred: np.ndarray) -> float:
    """Dice coefficient of two binary masks. Returns 1.0 when both are empty."""
    gt, pred = gt.astype(bool), pred.astype(bool)
    total = gt.sum() + pred.sum()
    if total == 0:
        return 1.0
    return float(2.0 * np.logical_and(gt, pred).sum() / total)


def nsd_score(gt: np.ndarray, pred: np.ndarray, spacing: Sequence[float], tolerance_mm: float = 2.0) -> float:
    """Normalised surface Dice of two binary 3D masks at ``tolerance_mm``."""
    gt, pred = gt.astype(bool), pred.astype(bool)
    if not gt.any() and not pred.any():
        return 1.0
    if not gt.any() or not pred.any():
        return 0.0
    distances = surface_dice.compute_surface_distances(gt, pred, spacing)
    return float(surface_dice.compute_surface_dice_at_tolerance(distances, tolerance_mm))


def segment_volume(
    image: np.ndarray, gt_mask: np.ndarray, segment: SliceSegmenter, box_jitter: int = 0
) -> np.ndarray:
    """Segment one structure through a volume, prompting each slice that contains it."""
    pred = np.zeros_like(gt_mask, dtype=np.uint8)
    for z in np.unique(np.nonzero(gt_mask)[0]):
        box = mask_to_box(gt_mask[z], jitter=box_jitter)
        pred[z] = segment(image[z], box)
    return pred


def evaluate_case(
    npz_path: Path, segment: SliceSegmenter, tolerance_mm: float = 2.0, box_jitter: int = 0
) -> List[LabelResult]:
    """Score every foreground label in one ``.npz`` case."""
    data = np.load(npz_path, allow_pickle=True)
    image, labels = data["imgs"], data["gts"]
    # stored as (x, y, z); arrays are indexed (z, y, x)
    spacing = tuple(float(s) for s in data["spacing"])[::-1]
    results = []
    for label in (int(v) for v in np.unique(labels) if v != 0):
        gt = np.uint8(labels == label)
        pred = segment_volume(image, gt, segment, box_jitter)
        results.append(
            LabelResult(
                npz_path.stem, label, dice_score(gt, pred), nsd_score(gt, pred, spacing, tolerance_mm)
            )
        )
    return results


def summarize(results: Iterable[LabelResult]) -> Dict[str, Dict[str, float]]:
    """Mean and standard deviation of Dice and NSD, per label and over all labels."""
    rows = [asdict(r) for r in results]
    groups: Dict[str, List[dict]] = {"all": rows}
    for row in rows:
        groups.setdefault(f"label_{row['label']}", []).append(row)
    summary = {}
    for name, items in groups.items():
        dice = np.array([r["dice"] for r in items])
        nsd = np.array([r["nsd"] for r in items])
        summary[name] = {
            "n": len(items),
            "dice_mean": float(dice.mean()) if len(items) else float("nan"),
            "dice_std": float(dice.std()) if len(items) else float("nan"),
            "nsd_mean": float(nsd.mean()) if len(items) else float("nan"),
            "nsd_std": float(nsd.std()) if len(items) else float("nan"),
        }
    return summary
