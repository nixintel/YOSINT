from django.conf import settings


def site_settings(request):
    ctx = {"YOSINT_VERSION": settings.YOSINT_VERSION}
    user = getattr(request, "user", None)
    if user is not None and user.is_authenticated and user.is_staff:
        ctx["ytdlp_notice"] = _ytdlp_notice()
    return ctx


def _ytdlp_notice():
    """Staff banner: a newer yt-dlp is out. Reads the cache only, never GitHub, so pages stay fast."""
    try:
        from cameras.ytdlp_update import status

        from .models import SiteSettings

        if not SiteSettings.load().allow_cameras:
            return None
        st = status()
        return st if st["update_available"] and not st["installing"] else None
    except Exception:  # a banner must never break a page
        return None
