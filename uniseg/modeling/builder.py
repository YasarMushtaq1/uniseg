"""Factory functions that assemble the ViT backbone, prompt encoder and mask decoder."""

from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Callable, Dict, Optional, Sequence, Union
import urllib.request

import torch

from .image_encoder import ImageEncoderViT
from .mask_decoder import MaskDecoder
from .prompt_encoder import PromptEncoder
from .sam import Sam
from .transformer import TwoWayTransformer

IMAGE_SIZE = 1024
PATCH_SIZE = 16
PROMPT_EMBED_DIM = 256
PIXEL_MEAN = (123.675, 116.28, 103.53)
PIXEL_STD = (58.395, 57.12, 57.375)

_PRETRAINED_URL_ROOT = "https://dl.fbaipublicfiles.com/segment_anything/"


@dataclass(frozen=True)
class BackboneSpec:
    embed_dim: int
    depth: int
    num_heads: int
    global_attn_indexes: Sequence[int]
    pretrained_file: str


BACKBONES: Dict[str, BackboneSpec] = {
    "vit_b": BackboneSpec(768, 12, 12, (2, 5, 8, 11), "sam_vit_b_01ec64.pth"),
    "vit_l": BackboneSpec(1024, 24, 16, (5, 11, 17, 23), "sam_vit_l_0b3195.pth"),
    "vit_h": BackboneSpec(1280, 32, 16, (7, 15, 23, 31), "sam_vit_h_4b8939.pth"),
}

PathLike = Union[str, Path]


def build_model(model_type: str = "vit_b", checkpoint: Optional[PathLike] = None) -> Sam:
    """Build a segmentation model of the given backbone size and optionally load weights."""
    if model_type not in BACKBONES:
        raise ValueError(f"Unknown model_type '{model_type}'. Choose from {list(BACKBONES)}.")
    spec = BACKBONES[model_type]
    embedding_size = IMAGE_SIZE // PATCH_SIZE

    model = Sam(
        image_encoder=ImageEncoderViT(
            depth=spec.depth,
            embed_dim=spec.embed_dim,
            img_size=IMAGE_SIZE,
            mlp_ratio=4,
            norm_layer=partial(torch.nn.LayerNorm, eps=1e-6),
            num_heads=spec.num_heads,
            patch_size=PATCH_SIZE,
            qkv_bias=True,
            use_rel_pos=True,
            global_attn_indexes=spec.global_attn_indexes,
            window_size=14,
            out_chans=PROMPT_EMBED_DIM,
        ),
        prompt_encoder=PromptEncoder(
            embed_dim=PROMPT_EMBED_DIM,
            image_embedding_size=(embedding_size, embedding_size),
            input_image_size=(IMAGE_SIZE, IMAGE_SIZE),
            mask_in_chans=16,
        ),
        mask_decoder=MaskDecoder(
            num_multimask_outputs=3,
            transformer=TwoWayTransformer(
                depth=2,
                embedding_dim=PROMPT_EMBED_DIM,
                mlp_dim=2048,
                num_heads=8,
            ),
            transformer_dim=PROMPT_EMBED_DIM,
            iou_head_depth=3,
            iou_head_hidden_dim=256,
        ),
        pixel_mean=list(PIXEL_MEAN),
        pixel_std=list(PIXEL_STD),
    )
    model.eval()

    if checkpoint is not None:
        checkpoint = Path(checkpoint)
        if not checkpoint.exists() and checkpoint.name == spec.pretrained_file:
            _maybe_download(checkpoint)
        state_dict = torch.load(checkpoint, map_location="cpu")
        model.load_state_dict(state_dict)
    return model


def _maybe_download(target: Path) -> None:
    answer = input(f"{target.name} not found. Download the pretrained backbone? [y]/n: ")
    if answer.strip().lower() not in ("", "y", "yes"):
        raise FileNotFoundError(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {target.name} ...")
    urllib.request.urlretrieve(_PRETRAINED_URL_ROOT + target.name, target)
    print(f"Saved to {target}")


# Registry kept as a callable-per-backbone mapping for scripts and notebooks.
model_registry: Dict[str, Callable[..., Sam]] = {
    name: partial(build_model, name) for name in BACKBONES
}
model_registry["default"] = model_registry["vit_h"]
