"""Camera rules shared by the web views, the API and the streams service."""

from __future__ import annotations

import time
from datetime import timedelta

from django.core.cache import cache
from django.utils import timezone

from core.crypto import SecretError
from mlmodels.models import MLModel
from sitesettings.models import SiteSettings

from .models import Camera

HEARTBEAT_KEY = "yosint:streams:heartbeat"
USB_DEVICES_KEY = "yosint:streams:usb_devices"
HEARTBEAT_TTL = 60


class CameraRejected(Exception):
    pass


def streams_service_alive() -> bool:
    """True if the streams supervisor checked in within the last minute."""
    t = cache.get(HEARTBEAT_KEY)
    return bool(t) and time.time() - float(t) < HEARTBEAT_TTL


def beat() -> None:
    cache.set(HEARTBEAT_KEY, time.time(), HEARTBEAT_TTL * 2)


def _peak_key(camera_id) -> str:
    return f"yosint:camera:{camera_id}:motion_peak"


def set_motion_peak(camera_id, pct: float) -> None:
    """Largest movement in the last minute (% of the zone), for tuning the threshold. Lives in the cache only:
    it changes every few seconds and means nothing once the camera stops."""
    cache.set(_peak_key(camera_id), float(pct), 30)


def motion_peak(camera_id) -> float | None:
    return cache.get(_peak_key(camera_id))


def publish_usb_devices(devices: list[dict]) -> None:
    """From the streams service, which is the only container that can see webcams."""
    cache.set(USB_DEVICES_KEY, devices, 120)


def usb_devices() -> list[dict] | None:
    """Webcams the streams service can see, or None if it hasn't reported (not running)."""
    return cache.get(USB_DEVICES_KEY)


def usb_conflict(camera: Camera) -> Camera | None:
    """Another enabled camera on the same webcam: a device can only be opened by one at a time."""
    if camera.kind != Camera.USB:
        return None
    return Camera.objects.filter(kind=Camera.USB, url=camera.url, enabled=True).exclude(pk=camera.pk).first()


def check_allowed() -> SiteSettings:
    site = SiteSettings.load()
    if not site.allow_cameras:
        raise CameraRejected("Live cameras are turned off on this server. An admin can turn them on in "
                             "Global settings.")
    return site


def set_enabled(camera: Camera, enabled: bool) -> Camera:
    if enabled:
        site = check_allowed()
        running = Camera.objects.filter(enabled=True).exclude(pk=camera.pk).count()
        if running >= site.max_cameras:
            raise CameraRejected(f"This server runs at most {site.max_cameras} camera(s) at once and that many are "
                                 "already on. Turn one off first, or ask an admin to raise the limit.")
        if camera.kind == Camera.USB:
            if not site.allow_usb_cameras:
                raise CameraRejected("USB cameras are turned off on this server. An admin can turn them on in "
                                     "Global settings.")
            other = usb_conflict(camera)
            if other is not None:
                raise CameraRejected(f"'{other.name}' is already using {camera.url}. A webcam can only feed one "
                                     "camera at a time: turn that one off first.")
        if camera.needs_model and (not camera.model or camera.model.status != MLModel.READY):
            raise CameraRejected("The camera's model isn't ready. Edit the camera and choose another model.")
        try:
            camera.get_secrets()
        except SecretError as exc:
            raise CameraRejected(str(exc))
    Camera.objects.filter(pk=camera.pk).update(enabled=enabled, updated_at=timezone.now(),
                                               **({} if enabled else {"state": Camera.STOPPED}))
    camera.refresh_from_db()
    return camera


def test_connection(url: str, username: str, password: str, query: str, headers_text: str):
    """Grab one frame now. Returns vision.probe.ProbeResult (errors already redacted). For a YouTube/Twitch page,
    asks the site for its live stream first; the result's `title` is the stream's title."""
    from vision.probe import OTHER, ProbeResult, headers_blob, probe, with_credentials
    from vision.sites import SiteError, resolve, site_of

    if site_of(url):
        try:
            r = resolve(url)
        except SiteError as exc:
            return ProbeResult(False, kind=exc.kind, error=str(exc))
        result = probe(r.url, r.headers, timeout_s=30)
        if not result.ok and result.kind == OTHER:
            result.error = "The site gave a stream address, but no picture could be read from it."
        result.title = r.title
        return result

    full = with_credentials(url, username, password, query)
    return probe(full, headers_blob(headers_text), timeout_s=25, secrets=(password, query, username))


def purge_old_events(now=None) -> int:
    days = SiteSettings.load().camera_retention_days
    if not days:
        return 0
    from .models import CameraEvent

    old = CameraEvent.objects.filter(started_at__lt=(now or timezone.now()) - timedelta(days=days))
    n = 0
    for ev in old.iterator():  # one by one so post_delete removes each event's files
        ev.delete()
        n += 1
    return n
