"""UniSeg: promptable segmentation for medical images."""

from .inference import UniSegPredictor
from .modeling import UniSeg, build_model, model_registry

__version__ = "1.0.0"

__all__ = ["UniSeg", "UniSegPredictor", "build_model", "model_registry"]
