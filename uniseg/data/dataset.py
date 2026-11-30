"""Dataset of preprocessed 2D slices stored as ``imgs/*.npy`` and ``gts/*.npy``."""

import random
from pathlib import Path
from typing import List, Tuple, Union

import numpy as np
import torch
from torch.utils.data import Dataset


def mask_to_box(mask: np.ndarray, jitter: int = 0, rng: random.Random = random) -> np.ndarray:
    """Tight xyxy bounding box around a binary mask, randomly enlarged by up to ``jitter`` px."""
    ys, xs = np.nonzero(mask)
    height, width = mask.shape
    x_min = max(0, int(xs.min()) - rng.randint(0, jitter))
    x_max = min(width, int(xs.max()) + rng.randint(0, jitter))
    y_min = max(0, int(ys.min()) - rng.randint(0, jitter))
    y_max = min(height, int(ys.max()) + rng.randint(0, jitter))
    return np.array([x_min, y_min, x_max, y_max], dtype=np.float32)


class SliceDataset(Dataset):
    """Each item is one image with one randomly chosen organ and a jittered box prompt.

    Returns ``(image[3, H, W] float, mask[1, H, W] long, box[4] float, name)``.
    """

    def __init__(self, root: Union[str, Path], box_jitter: int = 20):
        root = Path(root)
        self.image_dir = root / "imgs"
        self.mask_dir = root / "gts"
        self.box_jitter = box_jitter
        self.mask_files: List[Path] = [
            path
            for path in sorted(self.mask_dir.rglob("*.npy"))
            if (self.image_dir / path.name).is_file()
        ]
        if not self.mask_files:
            raise FileNotFoundError(f"No matching imgs/ and gts/ .npy pairs found under {root}")

    def __len__(self) -> int:
        return len(self.mask_files)

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, str]:
        mask_path = self.mask_files[index]
        image = np.load(self.image_dir / mask_path.name, mmap_mode="r", allow_pickle=True)
        labels = np.load(mask_path, mmap_mode="r", allow_pickle=True)

        if image.min() < 0.0 or image.max() > 1.0:
            raise ValueError(f"{mask_path.name}: image must be normalized to [0, 1]")

        label_ids = np.unique(labels)
        label_ids = label_ids[label_ids != 0]
        if label_ids.size == 0:
            raise ValueError(f"{mask_path.name}: mask has no foreground label")
        mask = np.uint8(labels == random.choice(label_ids.tolist()))
        box = mask_to_box(mask, self.box_jitter)

        return (
            torch.from_numpy(np.ascontiguousarray(image.transpose(2, 0, 1))).float(),
            torch.from_numpy(mask[None]).long(),
            torch.from_numpy(box),
            mask_path.name,
        )
