"""Evaluate box-prompted segmentation on ``.npz`` test cases.

Two layouts are supported:

* one ``.npz`` per case holding ``imgs``, ``gts`` and ``spacing`` (written by
  ``scripts/preprocess_volumes.py``);
* separate ``imgs/<case>.npz`` and ``gts/<case>.npz`` folders.

``imgs`` is a 3D volume (D, H, W) or a 2D image (H, W) / (H, W, 3); ``gts`` has the same
spatial shape with integer labels; ``spacing`` is (x, y, z) in mm (3D only). For every label,
the model is prompted slice by slice with the tight box around the ground-truth mask, and
the prediction is scored with Dice and normalised surface Dice (NSD): in mm for volumes,
in pixels for 2D images.
"""

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
from scipy import ndimage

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
    """Normalised surface Dice of two binary masks at ``tolerance_mm``.

    3D masks use the surface-element implementation in ``utils.surface_dice``; 2D masks use
    boundary pixels (``spacing`` and ``tolerance_mm`` are then in pixels if spacing is 1).
    """
    gt, pred = gt.astype(bool), pred.astype(bool)
    if not gt.any() and not pred.any():
        return 1.0
    if not gt.any() or not pred.any():
        return 0.0
    if gt.ndim == 3:
        distances = surface_dice.compute_surface_distances(gt, pred, spacing)
        return float(surface_dice.compute_surface_dice_at_tolerance(distances, tolerance_mm))
    return _boundary_nsd(gt, pred, spacing, tolerance_mm)


def _boundary_nsd(gt: np.ndarray, pred: np.ndarray, spacing: Sequence[float], tolerance: float) -> float:
    """Share of boundary pixels of each mask that lie within ``tolerance`` of the other mask's boundary."""

    def border(mask: np.ndarray) -> np.ndarray:
        return mask & ~ndimage.binary_erosion(mask, border_value=0)

    gt_border, pred_border = border(gt), border(pred)
    dist_to_gt = ndimage.distance_transform_edt(~gt_border, sampling=spacing)
    dist_to_pred = ndimage.distance_transform_edt(~pred_border, sampling=spacing)
    agree = (dist_to_pred[gt_border] <= tolerance).sum() + (dist_to_gt[pred_border] <= tolerance).sum()
    return float(agree / (gt_border.sum() + pred_border.sum()))


def segment_volume(
    image: np.ndarray, gt_mask: np.ndarray, segment: SliceSegmenter, box_jitter: int = 0
) -> np.ndarray:
    """Segment one structure through a volume, prompting each slice that contains it."""
    pred = np.zeros_like(gt_mask, dtype=np.uint8)
    for z in np.unique(np.nonzero(gt_mask)[0]):
        box = mask_to_box(gt_mask[z], jitter=box_jitter)
        pred[z] = segment(image[z], box)
    return pred


def load_case(
    path: Path, gts_dir: Optional[Path] = None
) -> Tuple[np.ndarray, np.ndarray, Tuple[float, ...], bool]:
    """Load one case as ``(image[D, H, W(, 3)], labels[D, H, W], spacing (z, y, x), is_2d)``.

    2D images get a leading slice axis of length 1 and unit spacing.
    """
    data = np.load(path, allow_pickle=True)
    image = data["imgs"]
    labels = np.load(gts_dir / path.name, allow_pickle=True)["gts"] if gts_dir else data["gts"]
    is_2d = labels.ndim == 2
    if is_2d:
        return image[None], labels[None], (1.0, 1.0, 1.0), True
    # stored as (x, y, z); arrays are indexed (z, y, x)
    spacing = tuple(float(v) for v in data["spacing"])[::-1]
    return image, labels, spacing, False


def evaluate_case(
    npz_path: Path,
    segment: SliceSegmenter,
    tolerance_mm: float = 2.0,
    box_jitter: int = 0,
    gts_dir: Optional[Path] = None,
) -> List[LabelResult]:
    """Score every foreground label in one case."""
    image, labels, spacing, is_2d = load_case(npz_path, gts_dir)
    results = []
    for label in (int(v) for v in np.unique(labels) if v != 0):
        gt = np.uint8(labels == label)
        pred = segment_volume(image, gt, segment, box_jitter)
        if is_2d:
            nsd = nsd_score(gt[0], pred[0], spacing[1:], tolerance_mm)
        else:
            nsd = nsd_score(gt, pred, spacing, tolerance_mm)
        results.append(LabelResult(npz_path.stem, label, dice_score(gt, pred), nsd))
    return results


def summarize(results: Iterable[LabelResult], group_by: str = "label") -> Dict[str, Dict[str, float]]:
    """Mean and standard deviation of Dice and NSD over all results and per group.

    ``group_by="label"`` suits datasets where a label id means the same structure in every
    case; ``group_by="case"`` suits mixed collections such as one case per modality.
    """
    if group_by not in ("label", "case"):
        raise ValueError(f"group_by must be 'label' or 'case', not {group_by!r}")
    rows = [asdict(r) for r in results]
    groups: Dict[str, List[dict]] = {"all": rows}
    for row in rows:
        key = f"label_{row['label']}" if group_by == "label" else row["case"]
        groups.setdefault(key, []).append(row)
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
