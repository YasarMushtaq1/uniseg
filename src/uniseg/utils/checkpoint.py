"""Saving/loading training state and exporting inference weights."""

from pathlib import Path
from typing import Any, Dict, Optional, Union

import torch
from torch import nn

PathLike = Union[str, Path]


def _strip_module_prefix(state_dict: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    """Remove the ``module.`` prefix that DistributedDataParallel adds to parameter names."""
    return {k[len("module.") :] if k.startswith("module.") else k: v for k, v in state_dict.items()}


def save_training_state(
    path: PathLike,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    **extra: Any,
) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {"model": model.state_dict(), "optimizer": optimizer.state_dict(), "epoch": epoch, **extra}, path
    )


def load_training_state(
    path: PathLike,
    model: nn.Module,
    optimizer: Optional[torch.optim.Optimizer] = None,
    device: Union[str, torch.device] = "cpu",
) -> Dict[str, Any]:
    state = torch.load(path, map_location=device)
    model.load_state_dict(_strip_module_prefix(state["model"]))
    if optimizer is not None and "optimizer" in state:
        optimizer.load_state_dict(state["optimizer"])
    return state


def export_inference_weights(training_checkpoint: PathLike, output_path: PathLike) -> Path:
    """Convert a training checkpoint (single- or multi-GPU) into a plain model state dict.

    The result can be passed directly to ``uniseg.build_model(checkpoint=...)``.
    Parameters not covered by the training checkpoint (none for the standard model) are
    reported so mismatches are visible instead of silently ignored.
    """
    from ..modeling import build_model

    state = torch.load(training_checkpoint, map_location="cpu")
    weights = _strip_module_prefix(state.get("model", state))

    # infer backbone size from the encoder embedding width
    width = weights["image_encoder.patch_embed.proj.weight"].shape[0]
    model_type = {768: "vit_b", 1024: "vit_l", 1280: "vit_h"}[width]
    reference = build_model(model_type).state_dict()
    missing = sorted(set(reference) - set(weights))
    if missing:
        raise KeyError(f"Checkpoint is missing {len(missing)} parameters, e.g. {missing[:3]}")

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({k: weights[k] for k in reference}, output_path)
    return output_path
