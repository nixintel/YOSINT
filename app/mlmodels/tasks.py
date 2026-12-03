"""Worker-side tasks: these import ultralytics, so they only run in the worker container."""

import hashlib
import logging
from pathlib import Path

from celery import shared_task

log = logging.getLogger(__name__)

BUNDLED = {
    "yolo26n.pt": "YOLO26n · COCO (80 everyday classes)",
    "yolo26n-obb.pt": "YOLO26n-OBB · DOTA (aerial / satellite)",
    "yolo26n-cls.pt": "YOLO26n-cls · ImageNet (used for similarity)",
}


def _inspect(path: str) -> tuple[str, dict]:
    from ultralytics import YOLO

    m = YOLO(path)
    names = {str(int(k)): str(v) for k, v in dict(m.names).items()}
    return str(m.task or ""), names


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


@shared_task(name="mlmodels.register_bundled")
def register_bundled():
    from vision.weights import bundled

    from .models import MLModel

    for fname, title in BUNDLED.items():
        path = bundled(fname)
        if not path.is_file():
            log.warning("Bundled weights missing: %s", path)
            continue
        task, names = _inspect(str(path))
        MLModel.objects.update_or_create(
            bundled_name=fname,
            defaults=dict(name=title, original_name=fname, task=task, class_names=names, status=MLModel.READY,
                          scope=MLModel.GLOBAL, sha256=_sha256(path), size_bytes=path.stat().st_size, error=""),
        )


@shared_task(name="mlmodels.validate_upload")
def validate_upload(model_id: str):
    """Load an uploaded .pt with ultralytics to read its task and class names. Bad files are removed."""
    from .models import MLModel

    m = MLModel.objects.get(pk=model_id)
    path = Path(m.worker_path())
    try:
        task, names = _inspect(str(path))
        if not names:
            raise ValueError("The weights contain no class names.")
        m.task, m.class_names, m.status, m.error = task, names, MLModel.READY, ""
    except Exception as exc:
        log.exception("Model %s failed validation", model_id)
        m.status, m.error = MLModel.FAILED, f"Not a usable YOLO model: {exc}"[:2000]
        path.unlink(missing_ok=True)
    m.save()
