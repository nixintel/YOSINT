import os
from pathlib import Path

WEIGHTS_DIR = Path(os.environ.get("YOSINT_WEIGHTS_DIR", "/opt/yosint/weights"))

DEFAULT_DETECT = "yolo26n.pt"
DEFAULT_OBB = "yolo26n-obb.pt"
DEFAULT_CLS = "yolo26n-cls.pt"


def bundled(name: str) -> Path:
    """Path to a weight file baked into the worker image at build time."""
    return WEIGHTS_DIR / name
