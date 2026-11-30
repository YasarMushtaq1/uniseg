"""Load YAML/JSON experiment configs and merge them with command-line overrides."""

import json
from pathlib import Path
from typing import Any, Dict, Union

PathLike = Union[str, Path]


def load_config(path: PathLike) -> Dict[str, Any]:
    """Read a ``.yaml``/``.yml`` or ``.json`` file into a flat dict.

    Keys may use either ``snake_case`` or ``kebab-case``; they are normalised to snake_case.
    """
    path = Path(path)
    text = path.read_text()
    if path.suffix in {".yaml", ".yml"}:
        import yaml

        data = yaml.safe_load(text) or {}
    elif path.suffix == ".json":
        data = json.loads(text)
    else:
        raise ValueError(f"Unsupported config format: {path.suffix} (use .yaml or .json)")
    if not isinstance(data, dict):
        raise ValueError(f"{path} must contain a mapping at the top level")
    return {str(key).replace("-", "_"): value for key, value in data.items()}
