"""High-level box-prompted inference API."""

from pathlib import Path
from typing import Optional, Sequence, Union

import numpy as np
import torch
import torch.nn.functional as F

from .data.preprocessing import prepare_image, scale_boxes
from .modeling import build_model, decode_masks


def default_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class UniSegPredictor:
    """Embed an image once, then segment any number of box prompts on it.

    Example::

        predictor = UniSegPredictor.from_checkpoint("work_dir/UniSeg/uniseg_vit_b.pth")
        predictor.set_image(image)                 # (H, W) or (H, W, 3) array
        mask = predictor.predict([95, 255, 190, 350])  # (H, W) uint8
    """

    def __init__(self, model: torch.nn.Module, device: Optional[torch.device] = None):
        self.device = device or default_device()
        self.model = model.to(self.device).eval()
        self._embedding: Optional[torch.Tensor] = None
        self._size: Optional[tuple] = None

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint: Union[str, Path],
        model_type: str = "vit_b",
        device: Optional[Union[str, torch.device]] = None,
    ) -> "UniSegPredictor":
        device = torch.device(device) if device is not None else None
        return cls(build_model(model_type, checkpoint=checkpoint), device)

    @property
    def has_image(self) -> bool:
        return self._embedding is not None

    @torch.no_grad()
    def set_image(self, image: np.ndarray) -> None:
        self._size = image.shape[:2]
        self._embedding = self.model.image_encoder(prepare_image(image, self.device))

    @torch.no_grad()
    def predict(self, boxes: Union[Sequence[float], np.ndarray], threshold: float = 0.5) -> np.ndarray:
        """Segment one (4,) or several (N, 4) xyxy boxes given in original pixel coordinates.

        Returns an (H, W) mask for a single box, or (N, H, W) for several.
        """
        if self._embedding is None:
            raise RuntimeError("Call set_image() before predict().")
        boxes = np.asarray(boxes, dtype=np.float32)
        single = boxes.ndim == 1
        height, width = self._size
        boxes_1024 = scale_boxes(boxes, height, width)

        embeddings = self._embedding.expand(len(boxes_1024), -1, -1, -1)
        logits = decode_masks(self.model, embeddings, boxes_1024)
        probs = F.interpolate(
            torch.sigmoid(logits), size=(height, width), mode="bilinear", align_corners=False
        )
        masks = (probs[:, 0] > threshold).cpu().numpy().astype(np.uint8)
        return masks[0] if single else masks
