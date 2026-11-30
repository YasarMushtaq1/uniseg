"""UniSeg: promptable segmentation for medical images."""

from .modeling import UniSeg, build_model, model_registry
from .inference import UniSegPredictor

__version__ = "0.1.0"

__all__ = ["UniSeg", "UniSegPredictor", "build_model", "model_registry"]
