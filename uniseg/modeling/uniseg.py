"""UniSeg: box-prompted segmentation network used for training and inference."""

from typing import Tuple, Union

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from .sam import Sam

BoxLike = Union[np.ndarray, torch.Tensor]


def encode_box_prompt(
    prompt_encoder: nn.Module, boxes: BoxLike, device: torch.device
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Embed (B, 4) or (B, 1, 4) boxes given in 1024x1024 input coordinates."""
    boxes = torch.as_tensor(boxes, dtype=torch.float32, device=device)
    if boxes.ndim == 2:
        boxes = boxes[:, None, :]
    return prompt_encoder(points=None, boxes=boxes, masks=None)


def decode_masks(model: nn.Module, image_embeddings: torch.Tensor, boxes: BoxLike) -> torch.Tensor:
    """Run prompt encoder + mask decoder and return low-resolution mask logits (B, 1, 256, 256)."""
    sparse, dense = encode_box_prompt(model.prompt_encoder, boxes, image_embeddings.device)
    logits, _ = model.mask_decoder(
        image_embeddings=image_embeddings,
        image_pe=model.prompt_encoder.get_dense_pe(),
        sparse_prompt_embeddings=sparse,
        dense_prompt_embeddings=dense,
        multimask_output=False,
    )
    return logits


class UniSeg(nn.Module):
    """Trainable wrapper: image encoder and mask decoder are tuned, prompt encoder is frozen.

    Submodule names match the backbone checkpoint layout, so state dicts are interchangeable
    with :func:`uniseg.modeling.build_model` (see ``uniseg.utils.checkpoint``).
    """

    def __init__(self, backbone: Sam, freeze_prompt_encoder: bool = True):
        super().__init__()
        self.image_encoder = backbone.image_encoder
        self.mask_decoder = backbone.mask_decoder
        self.prompt_encoder = backbone.prompt_encoder
        self.freeze_prompt_encoder = freeze_prompt_encoder
        if freeze_prompt_encoder:
            self.prompt_encoder.requires_grad_(False)

    def trainable_parameters(self):
        return [p for p in self.parameters() if p.requires_grad]

    def forward(self, image: torch.Tensor, boxes: BoxLike) -> torch.Tensor:
        """Return full-resolution mask logits with the same spatial size as ``image``."""
        embeddings = self.image_encoder(image)
        with torch.set_grad_enabled(not self.freeze_prompt_encoder and torch.is_grad_enabled()):
            sparse, dense = encode_box_prompt(self.prompt_encoder, boxes, image.device)
        logits, _ = self.mask_decoder(
            image_embeddings=embeddings,
            image_pe=self.prompt_encoder.get_dense_pe(),
            sparse_prompt_embeddings=sparse,
            dense_prompt_embeddings=dense,
            multimask_output=False,
        )
        return F.interpolate(logits, size=image.shape[-2:], mode="bilinear", align_corners=False)
