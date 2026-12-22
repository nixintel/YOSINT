"""Camera settings form. Secrets (password, token, headers) are write-only: blank keeps what is saved."""

from django import forms
from django.core.validators import MaxValueValidator, MinValueValidator

from core.crypto import SecretError
from jobs.schemas import IMGSZ_MAX, IMGSZ_MIN, IMGSZ_STEP
from jobs.services import detect_models_for
from mlmodels.models import MLModel
from vision.probe import UrlError, check_url, parse_headers, split_credentials
from vision.sites import check_page_url, site_of
from vision.usb import is_device_path

from .models import Camera


def _num(field, lo, hi, **kw):
    return field(validators=[MinValueValidator(lo), MaxValueValidator(hi)], min_value=lo, max_value=hi, **kw)


class CameraForm(forms.Form):
    name = forms.CharField(max_length=200)
    url = forms.CharField(max_length=1000, label="Stream URL",
                          help_text="rtsp://, rtsps://, http:// or https://, or the page of a YouTube or Twitch live "
                                    "stream. If you paste a URL with user:password@ in it, the login is moved into "
                                    "the fields below and not stored in the URL.")
    username = forms.CharField(max_length=200, required=False)
    password = forms.CharField(max_length=500, required=False, widget=forms.PasswordInput(render_value=False))
    query_token = forms.CharField(
        max_length=1000, required=False, label="Secret URL parameters", widget=forms.PasswordInput(render_value=False),
        help_text="For cameras that take a token in the URL, e.g. token=abc123. Added when connecting, kept out of "
                  "the saved URL.")
    headers = forms.CharField(
        required=False, label="Extra HTTP headers", widget=forms.Textarea(attrs={"rows": 2}),
        help_text="HTTP(S) streams only. One 'Name: value' per line, e.g. Authorization: Bearer …")
    clear_secrets = forms.BooleanField(required=False, label="Forget the saved password, URL parameters and headers")

    # not required: a client that doesn't know about movement alerts gets the defaults (see clean())
    trigger = forms.ChoiceField(choices=Camera.TRIGGERS, initial=Camera.OBJECTS, widget=forms.RadioSelect,
                                label="Alert when", required=False)
    motion_method = forms.ChoiceField(choices=Camera.MOTION_METHODS, initial="mog2", label="Motion detection",
                                      required=False)
    motion_area_pct = _num(forms.FloatField, 0.005, 50, initial=0.5, label="Smallest movement (% of the zone)",
                           required=False)
    motion_still_s = _num(forms.IntegerField, 0, 3600, initial=10, label="Still for (s) before the next alert",
                          required=False)
    motion_require_object = forms.BooleanField(required=False,
                                               label="Only alert if the model also sees one of the chosen classes")
    model_id = forms.ChoiceField(label="Model", required=False)
    classes = forms.MultipleChoiceField(required=False, label="Alert on these classes")
    conf = _num(forms.FloatField, 0.05, 0.95, initial=0.4, label="Confidence threshold")
    imgsz = _num(forms.IntegerField, IMGSZ_MIN, IMGSZ_MAX, initial=640, label="Image size (px)")
    sample_fps = _num(forms.FloatField, 0.2, 10, initial=2.0, label="Frames analysed per second")
    min_hits = _num(forms.IntegerField, 1, 20, initial=3, label="Seen in at least")
    window = _num(forms.IntegerField, 1, 20, initial=5, label="of the last N analysed frames")
    cooldown_s = _num(forms.IntegerField, 0, 86400, initial=60, label="Quiet time after an alert (s)")
    pre_s = _num(forms.IntegerField, 0, 30, initial=5, label="Clip: seconds before")
    post_s = _num(forms.IntegerField, 0, 60, initial=5, label="Clip: seconds after")
    zone_left = _num(forms.FloatField, 0, 1, initial=0, required=False)
    zone_top = _num(forms.FloatField, 0, 1, initial=0, required=False)
    zone_right = _num(forms.FloatField, 0, 1, initial=1, required=False)
    zone_bottom = _num(forms.FloatField, 0, 1, initial=1, required=False)

    def __init__(self, user, *args, camera: Camera | None = None, **kwargs):
        self.user = user
        self.camera = camera
        if camera is not None and "initial" not in kwargs:
            z = camera.zone_or_full
            kwargs["initial"] = {
                "name": camera.name, "url": camera.url, "username": camera.username,
                "model_id": str(camera.model_id or ""), "classes": [str(c) for c in camera.classes],
                "conf": camera.conf, "imgsz": camera.imgsz, "sample_fps": camera.sample_fps,
                "min_hits": camera.min_hits, "window": camera.window, "cooldown_s": camera.cooldown_s,
                "pre_s": camera.pre_s, "post_s": camera.post_s, "trigger": camera.trigger,
                "motion_method": camera.motion_method, "motion_area_pct": camera.motion_area_pct,
                "motion_still_s": camera.motion_still_s, "motion_require_object": camera.motion_require_object,
                "zone_left": z[0], "zone_top": z[1], "zone_right": z[2], "zone_bottom": z[3],
            }
        super().__init__(*args, **kwargs)
        self.models = list(detect_models_for(user))
        if camera is not None and camera.model and camera.model not in self.models:
            self.models.append(camera.model)  # keep a model the editor can't see (e.g. someone else's upload)
        self.fields["model_id"].choices = [("", "None (movement alerts only)")] + [
            (str(m.pk), m.name) for m in self.models]
        if not self.initial.get("model_id") and camera is None:
            default = MLModel.default_for("detect")
            self.initial["model_id"] = str(default.pk) if default else ""
        self.fields["classes"].choices = sorted(
            {(str(cid), name) for m in self.models for cid, name in m.class_choices()}, key=lambda kv: int(kv[0]))

    @property
    def model_classes(self) -> dict:
        return {str(m.pk): m.class_choices() for m in self.models}

    def clean_url(self):
        raw = self.cleaned_data["url"]
        self._url_user = self._url_password = ""
        if is_device_path(raw.strip()):  # a webcam on this server
            self.kind = Camera.USB
            raw = raw.strip()
            unchanged = self.camera is not None and self.camera.kind == Camera.USB and self.camera.url == raw
            if not unchanged:  # project editors may still tune an existing USB camera's alerts
                from sitesettings.models import SiteSettings

                if not (self.user.is_staff and SiteSettings.load().allow_usb_cameras):
                    raise forms.ValidationError(
                        "Only staff can connect a webcam on the server, and only when USB cameras are turned on "
                        "in Global settings.")
            return raw
        if site_of(raw):  # a YouTube/Twitch page: resolved to its stream each time the camera connects
            self.kind = Camera.SITE
            try:
                return check_page_url(raw)
            except UrlError as exc:
                raise forms.ValidationError(str(exc))
        self.kind = Camera.URL
        clean, user, password = split_credentials(raw)
        try:
            clean = check_url(clean)
        except UrlError as exc:
            raise forms.ValidationError(str(exc))
        self._url_user, self._url_password = user, password
        return clean

    def clean_headers(self):
        text = self.cleaned_data.get("headers", "")
        try:
            parse_headers(text)
        except UrlError as exc:
            raise forms.ValidationError(str(exc))
        return text.strip()

    def clean_imgsz(self):
        v = self.cleaned_data["imgsz"]
        return min(max(round(v / IMGSZ_STEP) * IMGSZ_STEP, IMGSZ_MIN), IMGSZ_MAX)

    def clean(self):
        data = super().clean()
        data["kind"] = getattr(self, "kind", Camera.URL)
        if data["kind"] in (Camera.SITE, Camera.USB):  # a login, token or headers would never be sent
            for k in ("username", "password", "query_token", "headers"):
                data[k] = ""
        # credentials pasted into the URL fill the login fields (the fields win if both are given)
        if getattr(self, "_url_user", "") and not data.get("username"):
            data["username"] = self._url_user
        if getattr(self, "_url_password", "") and not data.get("password"):
            data["password"] = self._url_password

        for k in ("trigger", "motion_method", "motion_area_pct", "motion_still_s"):
            if data.get(k) in (None, "") and k not in self.errors:
                data[k] = self.fields[k].initial
        motion = data.get("trigger") == Camera.MOTION
        model = next((m for m in self.models if str(m.pk) == data.get("model_id")), None)
        data["model"] = model
        if not motion:
            data["motion_require_object"] = False
        if model is None:
            data["classes"] = []
            if data.get("model_id"):
                self.add_error("model_id", "Choose a model that is ready.")
            elif not motion:
                self.add_error("model_id", "Alerting on objects needs a model. To alert on any movement without "
                                           "one, choose \"Movement in a still scene\".")
            elif data.get("motion_require_object"):
                self.add_error("model_id", "Choose the model that should confirm the movement.")
        else:
            valid = {int(k) for k in model.class_names}
            classes = sorted({int(c) for c in data.get("classes") or []})
            bad = [c for c in classes if c not in valid]
            if bad:
                self.add_error("classes", f"Not classes of '{model.name}': {bad}")
            data["classes"] = classes

        if data.get("min_hits") and data.get("window") and data["min_hits"] > data["window"]:
            self.add_error("min_hits", "Can't be more than the number of frames it is counted over.")

        z = [data.get(k) for k in ("zone_left", "zone_top", "zone_right", "zone_bottom")]
        z = [0.0 if v is None and i < 2 else 1.0 if v is None else float(v) for i, v in enumerate(z)]
        if z[2] - z[0] < 0.01 or z[3] - z[1] < 0.01:
            self.add_error("zone_right", "The watch zone is too small, or its edges are the wrong way round.")
        data["zone"] = None if z == [0.0, 0.0, 1.0, 1.0] else [round(v, 4) for v in z]
        return data

    def merged_secrets(self) -> dict:
        """The secrets to save: what's stored, updated by any field that was filled in."""
        data = self.cleaned_data
        current = {}
        if data.get("kind") in (Camera.SITE, Camera.USB):
            return current
        if self.camera is not None and not data.get("clear_secrets"):
            try:
                current = self.camera.get_secrets()
            except SecretError:
                current = {}
        for key, field in (("password", "password"), ("query", "query_token"), ("headers", "headers")):
            if data.get(field):
                current[key] = data[field]
        return current

    def save(self, camera: Camera) -> Camera:
        d = self.cleaned_data
        camera.name, camera.url, camera.username = d["name"], d["url"], d.get("username", "")
        camera.kind = d.get("kind", Camera.URL)
        camera.set_secrets(self.merged_secrets())
        camera.model = d["model"]
        camera.classes = d["classes"]
        for k in ("conf", "imgsz", "sample_fps", "min_hits", "window", "cooldown_s", "pre_s", "post_s", "zone",
                  "trigger", "motion_method", "motion_area_pct", "motion_still_s", "motion_require_object"):
            setattr(camera, k, d[k])
        camera.save()
        return camera
