"""Camera connection helpers shared by the web container ("Test connection") and the streams service.

No Django and no OpenCV imports: the web image has ffmpeg but not cv2.
"""

from __future__ import annotations

import ipaddress
import re
import subprocess
from dataclasses import dataclass
from urllib.parse import quote, unquote, urlsplit, urlunsplit

ALLOWED_SCHEMES = ("rtsp", "rtsps", "http", "https")
# Protocols ffmpeg may use for a camera. Notably no file:, concat:, pipe: or data:, so a stream (or an HLS
# playlist it points to) can never make the server read its own files.
PROTOCOL_WHITELIST = "rtsp,rtsps,rtp,srtp,udp,tcp,tls,http,https,httpproxy,crypto,hls"
TIMEOUT_US = 10_000_000  # ffmpeg socket timeout, microseconds

_HEADER_NAME = re.compile(r"^[A-Za-z0-9!#$%&'*+.^_`|~-]+$")
_USERINFO = re.compile(r"(?i)\b([a-z][a-z0-9+.-]*://)[^/@\s]*@")
_SECRET_PARAM = re.compile(
    r"(?i)([?&;](?:token|access_token|auth|authkey|key|apikey|api_key|password|passwd|pass|pwd|pw|sig|signature|"
    r"secret|session|sessionid|jwt)=)[^&\s'\"]*")


class UrlError(ValueError):
    pass


# --- URLs and credentials ----------------------------------------------------------------------------------

def split_credentials(url: str) -> tuple[str, str, str]:
    """'rtsp://user:p%40ss@cam:554/x' -> ('rtsp://cam:554/x', 'user', 'p@ss')."""
    parts = urlsplit(url.strip())
    if "@" not in parts.netloc:
        return url.strip(), "", ""
    userinfo, hostport = parts.netloc.rsplit("@", 1)
    user, _, password = userinfo.partition(":")
    clean = urlunsplit((parts.scheme, hostport, parts.path, parts.query, parts.fragment))
    return clean, unquote(user), unquote(password)


def check_url(url: str, max_len: int = 1000) -> str:
    """Validate a camera URL (without credentials) and return it tidied. Raises UrlError. max_len: the saved
    field's size; resolved YouTube stream URLs (never saved) are longer."""
    url = (url or "").strip()
    if not url:
        raise UrlError("Enter the camera's stream URL.")
    if len(url) > max_len or any(c.isspace() for c in url):
        raise UrlError("That doesn't look like a URL (it is too long or contains spaces).")
    parts = urlsplit(url)
    scheme = parts.scheme.lower()
    if scheme not in ALLOWED_SCHEMES:
        raise UrlError(f"Use an {', '.join(s + '://' for s in ALLOWED_SCHEMES)} URL.")
    try:
        host = parts.hostname
        _ = parts.port  # raises ValueError on a bad port
    except ValueError as exc:
        raise UrlError("The port in that URL isn't valid.") from exc
    if not host:
        raise UrlError("The URL needs a host name or IP address.")
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        ip = None
        if host.lower() in ("localhost", "metadata.google.internal") or host.lower().endswith(".localhost"):
            raise UrlError("That host isn't allowed: it would point at the YOSINT server itself.")
    if ip is not None and (ip.is_loopback or ip.is_link_local or ip.is_unspecified or ip.is_multicast):
        # loopback = the streams container itself; link-local includes cloud metadata (169.254.169.254)
        raise UrlError("That address isn't allowed: it would point at the YOSINT server itself or its cloud "
                       "metadata service.")
    return urlunsplit((scheme, parts.netloc, parts.path or ("/" if scheme.startswith("http") else ""),
                       parts.query, ""))


def with_credentials(url: str, username: str = "", password: str = "", query: str = "") -> str:
    """Build the URL actually given to ffmpeg. Only ever held in memory, never stored or logged."""
    parts = urlsplit(url)
    hostport = parts.netloc.rsplit("@", 1)[-1]
    userinfo = ""
    if username:
        userinfo = quote(username, safe="") + (":" + quote(password, safe="") if password else "") + "@"
    q = parts.query
    if query:
        q = (q + "&" if q else "") + query.lstrip("?&")
    return urlunsplit((parts.scheme, userinfo + hostport, parts.path, q, parts.fragment))


def parse_headers(text: str) -> list[tuple[str, str]]:
    """'Name: value' per line -> [(name, value)]. Raises UrlError on a malformed line."""
    out = []
    for n, line in enumerate((text or "").replace("\r", "").split("\n"), 1):
        if not line.strip():
            continue
        name, sep, value = line.partition(":")
        name, value = name.strip(), value.strip()
        if not sep or not _HEADER_NAME.match(name) or not value:
            raise UrlError(f"Header line {n} should look like 'Name: value'.")
        out.append((name, value))
    if len(out) > 20:
        raise UrlError("At most 20 headers.")
    return out


def headers_blob(text: str) -> str:
    """Headers in the CRLF-separated form ffmpeg's -headers option expects."""
    return "".join(f"{k}: {v}\r\n" for k, v in parse_headers(text))


def redact(text: str, secrets=()) -> str:
    """Remove credentials from error text: user:pass@ in URLs, token-like query values and known secrets."""
    text = _USERINFO.sub(r"\1***@", str(text or ""))
    text = _SECRET_PARAM.sub(r"\1***", text)
    for s in secrets:
        if s and len(s) >= 3:
            for form in {s, quote(s, safe="")}:
                text = text.replace(form, "***")
    return text


# --- Probing -----------------------------------------------------------------------------------------------

def ffmpeg_input_args(url: str, headers: str = "") -> list[str]:
    """ffmpeg input options for a camera: TCP for RTSP (UDP loses packets through NAT/Docker), timeouts so a dead
    camera fails instead of hanging, and the protocol whitelist."""
    scheme = urlsplit(url).scheme.lower()
    args = ["-nostdin", "-hide_banner", "-loglevel", "error", "-protocol_whitelist", PROTOCOL_WHITELIST]
    if scheme in ("rtsp", "rtsps"):
        args += ["-rtsp_transport", "tcp", "-timeout", str(TIMEOUT_US)]
    else:
        args += ["-rw_timeout", str(TIMEOUT_US)]
        if headers:
            args += ["-headers", headers]
    return args


AUTH, REFUSED, UNREACHABLE, TIMEOUT, NOT_FOUND, NOT_VIDEO, OTHER = (
    "auth", "refused", "unreachable", "timeout", "not_found", "not_video", "other")


def classify(stderr: str) -> tuple[str, str]:
    """ffmpeg error output -> (kind, a sentence a user can act on)."""
    s = (stderr or "").lower()
    if "401" in s or "unauthorized" in s or "403" in s or "forbidden" in s:
        return AUTH, "The camera rejected the username or password (401/403). Check the login details."
    if "connection refused" in s:
        return REFUSED, "Connection refused: the host answered but nothing is listening on that port."
    if any(k in s for k in ("no route to host", "network is unreachable", "name or service not known",
                            "failed to resolve", "temporary failure in name resolution", "could not resolve",
                            "host is unreachable")):
        return UNREACHABLE, "Could not reach the host. Check the address, and that the server can reach that network."
    if "timed out" in s or "timeout" in s:
        return TIMEOUT, "The camera didn't answer in time."
    if "404" in s or "not found" in s:
        return NOT_FOUND, "The server answered but there is no stream at that path (404). Check the URL's path."
    if "invalid data found" in s or "could not find codec" in s or "does not contain any stream" in s:
        return NOT_VIDEO, "That URL doesn't return a video stream ffmpeg can read."
    if "not on whitelist" in s:
        return OTHER, "The stream tried to use a protocol that isn't allowed."
    first = next((line.strip() for line in (stderr or "").splitlines() if line.strip()), "")
    return OTHER, f"Could not read the stream: {first[:300]}" if first else "Could not read the stream."


@dataclass
class ProbeResult:
    ok: bool
    jpeg: bytes = b""
    kind: str = ""
    error: str = ""
    title: str = ""  # YouTube/Twitch: the stream's title


def probe(url: str, headers: str = "", timeout_s: float = 25.0, secrets=()) -> ProbeResult:
    """Grab one frame as JPEG with ffmpeg. `url` may contain credentials; errors are redacted."""
    cmd = ["ffmpeg", *ffmpeg_input_args(url, headers), "-i", url, "-frames:v", "1", "-an",
           "-vf", "scale='min(1280,iw)':-2", "-f", "image2pipe", "-c:v", "mjpeg", "-q:v", "4", "pipe:1"]
    try:
        proc = subprocess.run(cmd, capture_output=True, timeout=timeout_s)
    except subprocess.TimeoutExpired:
        return ProbeResult(False, kind=TIMEOUT, error="The camera didn't send a picture in time.")
    except FileNotFoundError:
        return ProbeResult(False, kind=OTHER, error="ffmpeg is not installed on this server.")
    if proc.returncode == 0 and proc.stdout[:2] == b"\xff\xd8":
        return ProbeResult(True, jpeg=proc.stdout)
    kind, msg = classify(proc.stderr.decode("utf-8", "replace"))
    return ProbeResult(False, kind=kind, error=redact(msg, secrets))
