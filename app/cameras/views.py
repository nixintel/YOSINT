import base64

from django.contrib import messages
from django.contrib.admin.views.decorators import staff_member_required
from django.contrib.auth.decorators import login_required
from django.core.paginator import Paginator
from django.db.models import Count, Q
from django.http import Http404, JsonResponse
from django.shortcuts import redirect, render
from django.urls import reverse
from django.utils import timezone
from django.views.decorators.http import require_POST

from core.crypto import SecretError
from core.files import serve_file
from projects.access import get_project, projects_for
from sitesettings.models import SiteSettings
from vision.probe import UrlError, check_url, split_credentials
from vision.sites import check_page_url, site_of
from vision.usb import is_device_path

from .access import cameras_for, events_for, get_camera, get_event
from .forms import CameraForm
from .models import Camera, CameraEvent
from .services import (CameraRejected, check_allowed, motion_peak, set_enabled, streams_service_alive,
                       test_connection, usb_devices)

EVENTS_PER_PAGE = 24


def _form_context(form, project, camera=None):
    ctx = {"form": form, "project": project, "camera": camera, "model_classes": form.model_classes,
           "secret_flags": camera.secret_flags() if camera else {}}
    if form.user.is_staff and SiteSettings.load().allow_usb_cameras:  # offer the webcams the server can see
        ctx["usb_allowed"], ctx["usb_devices"] = True, usb_devices()
    return ctx


@login_required
def camera_create(request, project_pk):
    project = get_project(request.user, project_pk, write=True)
    try:
        check_allowed()
    except CameraRejected as exc:
        messages.error(request, str(exc))
        return redirect(reverse("projects:detail", args=[project.pk]) + "#cameras")
    form = CameraForm(request.user, request.POST or None)
    if request.method == "POST" and form.is_valid():
        cam = form.save(Camera(project=project, created_by=request.user))
        messages.success(request, f"Camera '{cam.name}' added. Turn it on when you're ready.")
        return redirect("cameras:detail", pk=cam.pk)
    return render(request, "cameras/form.html", _form_context(form, project))


@login_required
def camera_edit(request, pk):
    cam = get_camera(request.user, pk, write=True)
    form = CameraForm(request.user, request.POST or None, camera=cam)
    if request.method == "POST" and form.is_valid():
        form.save(cam)
        messages.success(request, "Camera saved." + (" It restarts with the new settings in a few seconds."
                                                     if cam.enabled else ""))
        return redirect("cameras:detail", pk=cam.pk)
    return render(request, "cameras/form.html", _form_context(form, cam.project, cam))


@login_required
def camera_detail(request, pk):
    cam = get_camera(request.user, pk)
    events = cam.events.prefetch_related("tags")
    show = request.GET.get("show", "all")
    if show == "new":
        events = events.filter(acknowledged_at__isnull=True)
    page = Paginator(events, EVENTS_PER_PAGE).get_page(request.GET.get("page"))
    return render(request, "cameras/detail.html", {
        "camera": cam, "project": cam.project, "page": page, "show": show,
        "can_edit": cam.project.can_edit(request.user), "secret_flags": cam.secret_flags(),
        "unread": cam.events.filter(acknowledged_at__isnull=True).count(),
        "streams_alive": streams_service_alive(), "site": SiteSettings.load(),
        "latest_event": cam.events.values_list("id", flat=True).first(),
    })


@login_required
def camera_status(request, pk):
    """Small JSON for the camera page to poll: state, rates, error, newest alert."""
    cam = get_camera(request.user, pk)
    latest = cam.events.values_list("id", flat=True).first()
    return JsonResponse({
        "state": cam.display_state, "label": cam.display_state_label, "error": cam.last_error,
        "fps_in": cam.fps_in, "fps_analysed": cam.fps_analysed,
        "last_frame_at": cam.last_frame_at.isoformat() if cam.last_frame_at else None,
        "latest_event": str(latest) if latest else None, "streams_alive": streams_service_alive(),
        "motion_peak_pct": motion_peak(cam.pk) if cam.is_motion and cam.display_state == "live" else None,
    })


@login_required
@require_POST
def camera_toggle(request, pk):
    cam = get_camera(request.user, pk, write=True)
    want = request.POST.get("enabled") == "1"
    try:
        set_enabled(cam, want)
        messages.success(request, f"'{cam.name}' is " + ("on: it connects within a few seconds." if want else "off."))
    except CameraRejected as exc:
        messages.error(request, str(exc))
    return redirect(request.POST.get("next") or reverse("cameras:detail", args=[cam.pk]))


@login_required
@require_POST
def camera_delete(request, pk):
    cam = get_camera(request.user, pk, write=True)
    project_pk = cam.project_id
    name = cam.name
    cam.delete()
    messages.success(request, f"Deleted the camera '{name}' and its alerts.")
    return redirect(reverse("projects:detail", args=[project_pk]) + "#cameras")


@login_required
def camera_preview(request, pk):
    """The latest analysed frame. Authenticated like every other file; never cached."""
    cam = get_camera(request.user, pk)
    if not cam.enabled or not cam.preview_path.is_file():
        raise Http404
    resp = serve_file(request, cam.preview_path, content_type="image/jpeg")
    resp["Cache-Control"] = "no-store"
    return resp


def _usb_test(path: str) -> dict:
    """Only the streams container can see webcams, so report what it sees instead of grabbing a frame."""
    devices = usb_devices()
    if devices is None:
        return {"ok": False, "error": "The streams service isn't running, so YOSINT can't see any webcams yet."}
    dev = next((d for d in devices if d["path"] == path), None)
    if dev is None:
        seen = ", ".join(d["path"] for d in devices) or "none"
        return {"ok": False, "error": f"The streams service can't see {path} (webcams it can see: {seen}). On "
                                      "Linux, run ./setup.sh --usb and restart."}
    if not dev["readable"]:
        return {"ok": False, "error": f"{path} is there but can't be opened (permission denied). Run "
                                      "./setup.sh --usb again and restart."}
    return {"ok": True, "title": dev["name"],
            "message": f"Found \u201c{dev['name']}\u201d on the server. Save and turn the camera on to see its "
                       "picture: only the streams service can open the webcam."}


@login_required
@require_POST
def connection_test(request, project_pk):
    """Try the URL and login in the form right now and return a frame. Blank secret fields fall back to the
    camera's saved ones when editing."""
    project = get_project(request.user, project_pk, write=True)
    try:
        check_allowed()
        raw = request.POST.get("url", "")
        if is_device_path(raw.strip()):
            return JsonResponse(_usb_test(raw.strip()))
        if site_of(raw):  # YouTube/Twitch: public, so no login to merge in below
            url, url_user, url_pw = check_page_url(raw), "", ""
        else:
            url, url_user, url_pw = split_credentials(raw)
            url = check_url(url)
    except (CameraRejected, UrlError) as exc:
        return JsonResponse({"ok": False, "error": str(exc)})
    saved = {}
    cam_id = request.POST.get("camera_id")
    if cam_id and not request.POST.get("clear_secrets") and not site_of(url):
        cam = get_camera(request.user, cam_id, write=True)
        if cam.project_id != project.pk:
            raise Http404
        try:
            saved = cam.get_secrets()
        except SecretError:
            saved = {}
    username = request.POST.get("username") or url_user
    password = request.POST.get("password") or url_pw or saved.get("password", "")
    query = request.POST.get("query_token") or saved.get("query", "")
    headers = request.POST.get("headers") or saved.get("headers", "")
    try:
        result = test_connection(url, username, password, query, headers)
    except UrlError as exc:
        return JsonResponse({"ok": False, "error": str(exc)})
    if not result.ok:
        return JsonResponse({"ok": False, "kind": result.kind, "error": result.error})
    return JsonResponse({"ok": True, "title": result.title,
                         "image": "data:image/jpeg;base64," + base64.b64encode(result.jpeg).decode()})


# --- alerts ------------------------------------------------------------------------------------------------

@login_required
def event_detail(request, pk):
    ev = get_event(request.user, pk)
    nav = ev.camera.events
    return render(request, "cameras/event.html", {
        "event": ev, "camera": ev.camera, "project": ev.project, "can_edit": ev.project.can_edit(request.user),
        "newer": nav.filter(started_at__gt=ev.started_at).order_by("started_at").first(),
        "older": nav.filter(started_at__lt=ev.started_at).order_by("-started_at").first(),
    })


@login_required
def event_file(request, pk, name):
    ev = get_event(request.user, pk)
    if name not in ev.file_names:
        raise Http404
    path = ev.output_dir / name
    if not path.is_file():
        raise Http404
    download = f"{ev.camera.name}_{ev.started_at:%Y%m%d-%H%M%S}_{name}" if request.GET.get("download") else None
    resp = serve_file(request, path, download_name=download)
    resp["Cache-Control"] = "private, max-age=3600"
    return resp


def _back(request, fallback):
    nxt = request.POST.get("next", "")
    return redirect(nxt if nxt.startswith("/") and not nxt.startswith("//") else fallback)


@login_required
@require_POST
def event_ack(request, pk):
    ev = get_event(request.user, pk, write=True)
    if request.POST.get("undo"):
        CameraEvent.objects.filter(pk=ev.pk).update(acknowledged_at=None, acknowledged_by=None)
    else:
        CameraEvent.objects.filter(pk=ev.pk).update(acknowledged_at=timezone.now(), acknowledged_by=request.user)
    if request.headers.get("X-Requested-With"):
        return JsonResponse({"ok": True})
    return _back(request, reverse("cameras:event", args=[ev.pk]))


@login_required
@require_POST
def event_delete(request, pk):
    ev = get_event(request.user, pk, write=True)
    cam_pk = ev.camera_id
    ev.delete()
    messages.success(request, "Alert deleted.")
    return redirect("cameras:detail", pk=cam_pk)


@login_required
def alerts(request, project_pk=None):
    """Alerts newest first, in one project or (without project_pk) in every project the user can see.
    Filterable by camera, class and seen/new."""
    project = get_project(request.user, project_pk) if project_pk else None
    base = project.camera_events.all() if project else events_for(request.user)
    events = base.select_related("camera", "project").prefetch_related("tags")
    cam_id, cls, show = request.GET.get("camera", ""), request.GET.get("class", ""), request.GET.get("show", "new")
    if cam_id:
        events = events.filter(camera_id=cam_id) if _is_uuid(cam_id) else events.none()
    if cls:
        events = events.filter(class_names__contains=[cls])
    if show == "new":
        events = events.filter(acknowledged_at__isnull=True)
    page = Paginator(events, EVENTS_PER_PAGE).get_page(request.GET.get("page"))
    editable = {}
    for ev in page.object_list:  # read-only projects get no "mark as seen" button
        if ev.project_id not in editable:
            editable[ev.project_id] = ev.project.can_edit(request.user)
        ev.can_edit = editable[ev.project_id]
    classes = sorted({c for names in base.values_list("class_names", flat=True)[:5000] for c in names})
    return render(request, "cameras/alerts.html", {
        "project": project, "page": page, "classes": classes,
        "cameras": project.cameras.all() if project else cameras_for(request.user).select_related("project"),
        "f_camera": cam_id, "f_class": cls, "show": show,
        # site-wide, "mark as seen" only touches projects the user can edit (see alerts_ack_all)
        "can_edit": project.can_edit(request.user) if project else True,
        "unread": base.filter(acknowledged_at__isnull=True).count(),
    })


@login_required
@require_POST
def alerts_ack_all(request, project_pk=None):
    if project_pk:
        project = get_project(request.user, project_pk, write=True)
        qs = project.camera_events.filter(acknowledged_at__isnull=True)
        back = reverse("cameras:alerts", args=[project.pk])
    else:
        editable = [p.pk for p in projects_for(request.user) if p.can_edit(request.user)]
        qs = events_for(request.user).filter(acknowledged_at__isnull=True, project_id__in=editable)
        back = reverse("cameras:alerts-all")
    cam_id = request.POST.get("camera", "")
    if cam_id and _is_uuid(cam_id):
        qs = qs.filter(camera_id=cam_id)
    n = qs.update(acknowledged_at=timezone.now(), acknowledged_by=request.user)
    messages.success(request, f"Marked {n} alert(s) as seen.")
    return _back(request, back)


def _is_uuid(v: str) -> bool:
    import uuid

    try:
        uuid.UUID(v)
        return True
    except ValueError:
        return False


def project_cameras(project):
    """Cameras for the project page, each with its count of unseen alerts."""
    return project.cameras.annotate(
        unread=Count("events", filter=Q(events__acknowledged_at__isnull=True))).select_related("model")


# --- yt-dlp updates (staff) --------------------------------------------------------------------------------

def _back_to_settings(request):
    nxt = request.POST.get("next", "")
    return redirect(nxt if nxt.startswith("/") and not nxt.startswith("//") else reverse("sitesettings:edit") + "#ytdlp")


@staff_member_required
@require_POST
def ytdlp_check(request):
    from .ytdlp_update import check_latest

    info = check_latest(force=True)
    if info.get("error"):
        messages.error(request, info["error"])
    else:
        messages.success(request, f"The latest yt-dlp on GitHub is {info['version']}.")
    return _back_to_settings(request)


@staff_member_required
@require_POST
def ytdlp_update(request):
    from .ytdlp_update import UpdateError, install

    try:
        version = install()
    except UpdateError as exc:
        messages.error(request, f"yt-dlp wasn't updated: {exc}")
    except Exception as exc:  # network errors and the like
        messages.error(request, f"yt-dlp wasn't updated: {exc.__class__.__name__}: {exc}"[:300])
    else:
        messages.success(request, f"yt-dlp {version} is installed. YouTube and Twitch cameras switch to it within a "
                                  "few seconds.")
    return _back_to_settings(request)
