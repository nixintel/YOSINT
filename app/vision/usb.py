"""USB webcams on a Linux host, passed into the streams container as /dev/videoN (see ./setup.sh --usb).

Webcams are found by asking each /dev/video* node what it is (the V4L2 VIDIOC_QUERYCAP ioctl), not by opening a
capture: that is instant, works while another process is streaming from the device, and tells a real camera
(capture node) from the metadata node most webcams also create. No Django, no OpenCV.
"""

from __future__ import annotations

import glob
import os
import re
import struct

DEVICE_RE = re.compile(r"^/dev/video(\d{1,3})$")

# struct v4l2_capability: driver[16] card[32] bus_info[32] version capabilities device_caps reserved[3]
_CAP_FORMAT = "16s32s32sIII3I"
_CAP_SIZE = struct.calcsize(_CAP_FORMAT)               # 104 bytes
VIDIOC_QUERYCAP = (2 << 30) | (_CAP_SIZE << 16) | (ord("V") << 8) | 0  # _IOR('V', 0, struct v4l2_capability)
V4L2_CAP_VIDEO_CAPTURE = 0x00000001
V4L2_CAP_DEVICE_CAPS = 0x80000000


def is_device_path(path: str) -> bool:
    return bool(DEVICE_RE.match(path or ""))


def parse_capability(raw: bytes) -> dict:
    """Decode a v4l2_capability struct."""
    driver, card, bus, _version, caps, device_caps, *_ = struct.unpack(_CAP_FORMAT, raw[:_CAP_SIZE])
    own = device_caps if caps & V4L2_CAP_DEVICE_CAPS else caps  # what this node does, not the whole device
    text = lambda b: b.split(b"\0", 1)[0].decode("utf-8", "replace").strip()  # noqa: E731
    return {"name": text(card) or "Webcam", "driver": text(driver), "bus": text(bus),
            "capture": bool(own & V4L2_CAP_VIDEO_CAPTURE)}


def query(path: str) -> dict | None:
    """Ask one device node what it is. None if it can't be opened (gone, or no permission)."""
    import fcntl

    try:
        fd = os.open(path, os.O_RDWR | os.O_NONBLOCK)
    except OSError:
        try:
            fd = os.open(path, os.O_RDONLY | os.O_NONBLOCK)
        except OSError:
            return None
    try:
        buf = bytearray(_CAP_SIZE)
        fcntl.ioctl(fd, VIDIOC_QUERYCAP, buf, True)
        return parse_capability(bytes(buf))
    except OSError:
        return None
    finally:
        os.close(fd)


def list_devices(pattern: str = "/dev/video*", query_fn=query) -> list[dict]:
    """Webcams this container can see: [{"path", "name", "bus", "readable"}], capture nodes only. A node that
    exists but can't be opened is listed with readable=False, so the UI can say "permission denied"."""
    out = []
    paths = sorted(glob.glob(pattern), key=lambda p: int(DEVICE_RE.match(p).group(1)) if DEVICE_RE.match(p) else 1e9)
    for path in paths:
        if not is_device_path(path):
            continue
        info = query_fn(path)
        if info is None:
            out.append({"path": path, "name": "", "bus": "", "readable": False})
        elif info["capture"]:
            out.append({"path": path, "name": info["name"], "bus": info["bus"], "readable": True})
    return out
