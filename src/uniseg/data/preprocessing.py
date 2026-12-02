"""Image/volume preprocessing shared by training data preparation and inference."""

from typing import Optional, Sequence, Tuple

import numpy as np
import torch
from skimage import transform

from ..modeling.builder import IMAGE_SIZE


# --------------------------------------------------------------------------- 2D images
def to_rgb(image: np.ndarray) -> np.ndarray:
    """Return an (H, W, 3) array from a grey, RGB or RGBA image."""
    if image.ndim == 2:
        return np.repeat(image[:, :, None], 3, axis=-1)
    if image.shape[-1] > 3:
        return image[:, :, :3]
    return image


def min_max_normalize(array: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    array = array.astype(np.float32)
    return (array - array.min()) / max(float(array.max() - array.min()), eps)


def resize_image(image: np.ndarray, size: int = IMAGE_SIZE) -> np.ndarray:
    """Bicubic resize of an (H, W, C) image to (size, size, C) keeping the intensity range."""
    return transform.resize(
        image, (size, size), order=3, preserve_range=True, mode="constant", anti_aliasing=True
    )


def binarize_mask(mask: np.ndarray, threshold: int = 127) -> np.ndarray:
    """Collapse an RGB(A) or grey mask to a 0/1 ``uint8`` label map (any channel > ``threshold``)."""
    if mask.ndim == 3:
        mask = mask[..., :3].max(axis=-1)
    return np.uint8(mask > threshold)


def resize_mask(mask: np.ndarray, size: int = IMAGE_SIZE) -> np.ndarray:
    """Nearest-neighbour resize of a label map."""
    resized = transform.resize(
        mask, (size, size), order=0, preserve_range=True, mode="constant", anti_aliasing=False
    )
    return resized.astype(np.uint8)


def prepare_image(image: np.ndarray, device: torch.device) -> torch.Tensor:
    """Convert an arbitrary-size image into the (1, 3, 1024, 1024) [0, 1] network input."""
    rgb = to_rgb(image)
    resized = resize_image(rgb)
    if rgb.dtype == np.uint8:
        # bicubic interpolation can overshoot; clip instead of letting uint8 wrap around
        resized = np.clip(resized, 0, 255).astype(np.uint8)
    normalized = min_max_normalize(resized)
    return torch.from_numpy(normalized).permute(2, 0, 1).unsqueeze(0).to(device)


def scale_boxes(boxes: np.ndarray, height: int, width: int, size: int = IMAGE_SIZE) -> np.ndarray:
    """Map (N, 4) xyxy boxes from original pixel coordinates to the model input grid."""
    boxes = np.asarray(boxes, dtype=np.float32).reshape(-1, 4)
    return boxes / np.array([width, height, width, height], dtype=np.float32) * size


# --------------------------------------------------------------------------- 3D volumes
def window_ct(volume: np.ndarray, level: float = 40, width: float = 400) -> np.ndarray:
    """Clip a CT volume to a window and rescale to uint8 [0, 255]."""
    lower, upper = level - width / 2, level + width / 2
    clipped = np.clip(volume, lower, upper)
    return np.uint8(min_max_normalize(clipped) * 255.0)


def normalize_mr(volume: np.ndarray, percentiles: Tuple[float, float] = (0.5, 99.5)) -> np.ndarray:
    """Percentile-clip non-zero voxels of an MR (or other) volume and rescale to uint8."""
    foreground = volume[volume > 0]
    lower, upper = np.percentile(foreground, percentiles[0]), np.percentile(foreground, percentiles[1])
    clipped = np.clip(volume, lower, upper)
    out = min_max_normalize(clipped) * 255.0
    out[volume == 0] = 0
    return np.uint8(out)


def clean_label_volume(
    labels: np.ndarray,
    remove_ids: Sequence[int] = (),
    instance_id: Optional[int] = None,
    min_voxels_3d: int = 1000,
    min_pixels_2d: int = 100,
) -> np.ndarray:
    """Drop unwanted labels, optionally split one label into instances, and remove tiny objects."""
    import cc3d  # optional dependency, only needed for volume preprocessing

    labels = np.uint8(labels)
    for label_id in remove_ids:
        labels[labels == label_id] = 0

    if instance_id is not None:
        binary = np.uint8(labels == instance_id)
        labels[binary > 0] = 0
        instances = cc3d.connected_components(binary, connectivity=26)
        labels[instances > 0] = instances[instances > 0] + labels.max() + 1

    labels = cc3d.dust(labels, threshold=min_voxels_3d, connectivity=26, in_place=True)
    for z in range(labels.shape[0]):
        labels[z] = cc3d.dust(labels[z], threshold=min_pixels_2d, connectivity=8, in_place=True)
    return labels
