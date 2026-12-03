import hashlib
import uuid
from pathlib import Path

from django.conf import settings

from .models import MLModel

MAX_MODEL_BYTES = 1024 * 1024 * 1024  # 1 GB


class ModelRejected(Exception):
    pass


def can_upload_models(user) -> bool:
    from sitesettings.models import SiteSettings

    return user.is_staff or SiteSettings.load().allow_user_model_uploads


def ingest_model(uploaded_file, user, name: str = "", description: str = "", scope: str | None = None) -> MLModel:
    original = Path(uploaded_file.name or "model.pt").name[:255]
    if not original.lower().endswith(".pt"):
        raise ModelRejected("Only PyTorch .pt weight files are accepted.")
    if uploaded_file.size > MAX_MODEL_BYTES:
        raise ModelRejected("Model file is larger than 1 GB.")
    model_id = uuid.uuid4()
    rel = Path("models") / f"{model_id}.pt"
    dest = Path(settings.MEDIA_ROOT) / rel
    dest.parent.mkdir(parents=True, exist_ok=True)
    h = hashlib.sha256()
    first = b""
    size = 0
    with open(dest, "wb") as out:
        for chunk in uploaded_file.chunks():
            if not first:
                first = chunk[:4]
            size += len(chunk)
            h.update(chunk)
            out.write(chunk)
    if first != b"PK\x03\x04":  # torch.save() writes a zip archive
        dest.unlink(missing_ok=True)
        raise ModelRejected("This does not look like a PyTorch .pt file.")
    if scope not in (MLModel.GLOBAL, MLModel.USER) or not user.is_staff:
        scope = MLModel.GLOBAL if user.is_staff else MLModel.USER
    m = MLModel.objects.create(
        id=model_id, name=(name or Path(original).stem)[:200], description=description, file=str(rel),
        original_name=original, sha256=h.hexdigest(), size_bytes=size, scope=scope, owner=user,
    )
    from .tasks import validate_upload

    validate_upload.delay(str(m.id))
    return m


def delete_model(m: MLModel):
    if m.file:
        (Path(settings.MEDIA_ROOT) / m.file.name).unlink(missing_ok=True)
    m.delete()
