import hashlib
import shutil
import uuid
from pathlib import Path

from django.conf import settings
from django.db import transaction

from sitesettings.models import SiteSettings

from .models import MediaAsset
from .validation import Limits, UploadRejected, validate_file


def limits_from_settings(site: SiteSettings | None = None) -> Limits:
    site = site or SiteSettings.load()
    return Limits(
        image_exts=site.image_ext_list,
        video_exts=site.video_ext_list,
        max_bytes=site.max_upload_mb * 1024 * 1024,
        max_video_seconds=site.max_video_seconds,
        max_image_megapixels=site.max_image_megapixels,
    )


def ingest_upload(project, uploaded_file, user, limits: Limits | None = None) -> MediaAsset:
    """Stream an upload to a temp file (hashing as we go), validate it, then move it into place.

    Raises UploadRejected with a user-facing message if the file is not acceptable.
    """
    limits = limits or limits_from_settings()
    if uploaded_file.size and uploaded_file.size > limits.max_bytes:
        raise UploadRejected(
            f"File is {uploaded_file.size / 1024**2:.0f} MB; the limit is {limits.max_bytes / 1024**2:.0f} MB."
        )
    tmp_dir = Path(settings.UPLOAD_TMP_DIR)
    tmp_dir.mkdir(parents=True, exist_ok=True)
    tmp_path = tmp_dir / f"{uuid.uuid4().hex}.part"
    h = hashlib.sha256()
    size = 0
    try:
        with open(tmp_path, "wb") as out:
            for chunk in uploaded_file.chunks():
                size += len(chunk)
                if size > limits.max_bytes:
                    raise UploadRejected(f"File exceeds the {limits.max_bytes / 1024**2:.0f} MB limit.")
                h.update(chunk)
                out.write(chunk)
        original_name = Path(uploaded_file.name or "upload").name[:255]
        return _store(project, tmp_path, original_name, size, h.hexdigest(), user, limits)
    finally:
        tmp_path.unlink(missing_ok=True)


def ingest_path(project, path: Path, original_name: str, user, limits: Limits | None = None,
                source: dict | None = None) -> MediaAsset:
    """Add a file that is already on disk (a video downloaded from a URL) exactly as if it had been uploaded.
    The file is moved into place. `source` (where it came from) is kept in the asset's metadata."""
    limits = limits or limits_from_settings()
    path = Path(path)
    h = hashlib.sha256()
    size = 0
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            size += len(chunk)
            h.update(chunk)
    return _store(project, path, Path(original_name or "download").name[:255], size, h.hexdigest(), user, limits,
                  source=source)


def _store(project, tmp_path: Path, original_name: str, size: int, sha256: str, user, limits: Limits,
           source: dict | None = None) -> MediaAsset:
    v = validate_file(tmp_path, original_name, size, limits)
    metadata = {**v.metadata, "source": source} if source else v.metadata
    asset_id = uuid.uuid4()
    rel = Path("uploads") / str(project.id) / f"{asset_id}.{v.ext}"
    dest = Path(settings.MEDIA_ROOT) / rel
    dest.parent.mkdir(parents=True, exist_ok=True)
    with transaction.atomic():
        asset = MediaAsset.objects.create(
            id=asset_id, project=project, file=str(rel), original_name=original_name,
            kind=v.kind, ext=v.ext, mime=v.mime, size_bytes=size, sha256=sha256,
            width=v.width, height=v.height, duration_s=v.duration_s, fps=v.fps,
            frame_count=v.frame_count, metadata=metadata, uploaded_by=user,
        )
        shutil.move(str(tmp_path), dest)
    if v.ext in ("tif", "tiff"):
        _make_preview(asset, dest)
    project.save(update_fields=["updated_at"])
    return asset


def delete_asset(asset: MediaAsset):
    path = Path(settings.MEDIA_ROOT) / asset.file.name
    asset.delete()
    path.unlink(missing_ok=True)
    (Path(settings.MEDIA_ROOT) / asset.preview_rel).unlink(missing_ok=True)


PREVIEW_EDGE = 2048


def _make_preview(asset: MediaAsset, path: Path):
    """Browsers cannot show TIFF: save a JPEG preview (long edge 2048 px). Never fails the upload."""
    import logging

    from PIL import Image

    from vision import geo

    try:
        rgb = geo.read_rgb(path, None, PREVIEW_EDGE)
        Image.fromarray(rgb).save(Path(settings.MEDIA_ROOT) / asset.preview_rel, "JPEG", quality=85)
    except Exception:
        logging.getLogger(__name__).exception("Preview failed for %s", asset.pk)
        return
    asset.metadata = {**(asset.metadata or {}), "preview": True}
    asset.save(update_fields=["metadata"])
