"""CPU / GPU selection.

The *build* decides which torch is installed (CPU wheels or CUDA wheels, see Dockerfile.worker).
At runtime, YOSINT_DEVICE picks the device:
  auto    -> cuda:0 if torch can see a GPU, else cpu   (default)
  cpu     -> always CPU
  cuda:N  -> that GPU, falling back to CPU with a warning if it is not available
"""

from __future__ import annotations

import logging
import os
import platform
import time

log = logging.getLogger(__name__)


def resolve_device(pref: str | None = None) -> str:
    import torch

    pref = (pref or os.environ.get("YOSINT_DEVICE", "auto")).strip().lower()
    if pref == "cpu":
        return "cpu"
    if pref.isdigit():
        pref = f"cuda:{pref}"
    if pref == "auto":
        return "cuda:0" if torch.cuda.is_available() else "cpu"
    if pref.startswith("cuda"):
        idx = int(pref.split(":", 1)[1]) if ":" in pref else 0
        if torch.cuda.is_available() and idx < torch.cuda.device_count():
            return f"cuda:{idx}"
        log.warning("YOSINT_DEVICE=%s requested but no such CUDA device; falling back to CPU", pref)
        return "cpu"
    log.warning("Unknown YOSINT_DEVICE=%r; using auto", pref)
    return resolve_device("auto")


def use_half(device: str) -> bool:
    """FP16 only helps (and only works reliably) on CUDA."""
    return device.startswith("cuda")


def precision_kwargs(device: str) -> dict:
    """Ultralytics >= 8.4 replaced `half=True` with `quantize=16`. CPU stays FP32 (no argument)."""
    return {"quantize": 16} if use_half(device) else {}


def device_report() -> dict:
    import cv2
    import torch
    import ultralytics

    device = resolve_device()
    gpus = []
    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            p = torch.cuda.get_device_properties(i)
            gpus.append({"index": i, "name": p.name, "memory_gb": round(p.total_memory / 1024**3, 1)})
    return {
        "device": device,
        "requested": os.environ.get("YOSINT_DEVICE", "auto"),
        "build": os.environ.get("YOSINT_BUILD_DEVICE", "unknown"),
        "cuda_available": torch.cuda.is_available(),
        "cuda_version": str(torch.version.cuda) if torch.version.cuda else None,
        "gpus": gpus,
        "cpu_count": os.cpu_count(),
        "torch": str(torch.__version__),
        "ultralytics": str(ultralytics.__version__),
        "opencv": str(cv2.__version__),
        "python": platform.python_version(),
    }


def benchmark_fps(weights: str, device: str, imgsz: int = 640, runs: int = 20) -> float:
    """Rough inferences/second on a synthetic frame. Used to estimate job ETAs."""
    import numpy as np
    from ultralytics import YOLO

    model = YOLO(weights)
    frame = (np.random.default_rng(0).random((imgsz, imgsz, 3)) * 255).astype("uint8")
    kw = dict(imgsz=imgsz, device=device, verbose=False, **precision_kwargs(device))
    for _ in range(3):
        model.predict(frame, **kw)
    t0 = time.perf_counter()
    for _ in range(runs):
        model.predict(frame, **kw)
    return round(runs / (time.perf_counter() - t0), 1)
