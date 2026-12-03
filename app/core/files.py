"""Serve a private file with HTTP Range support, so browser <video> seeking/scrubbing works."""

import mimetypes
import os
import re

from django.http import FileResponse, HttpResponse, StreamingHttpResponse

_RANGE_RE = re.compile(r"bytes=(\d*)-(\d*)$")


def _iter_range(path, start, length, chunk=64 * 1024):
    with open(path, "rb") as fh:
        fh.seek(start)
        remaining = length
        while remaining > 0:
            data = fh.read(min(chunk, remaining))
            if not data:
                break
            remaining -= len(data)
            yield data


def serve_file(request, path, content_type=None, download_name=None):
    size = os.path.getsize(path)
    content_type = content_type or mimetypes.guess_type(str(path))[0] or "application/octet-stream"
    m = _RANGE_RE.match(request.headers.get("Range", "").strip())
    if m and (m.group(1) or m.group(2)):
        if m.group(1):
            start = int(m.group(1))
            end = int(m.group(2)) if m.group(2) else size - 1
        else:  # suffix range: last N bytes
            start = max(0, size - int(m.group(2)))
            end = size - 1
        end = min(end, size - 1)
        if start > end or start >= size:
            resp = HttpResponse(status=416)
            resp["Content-Range"] = f"bytes */{size}"
            return resp
        length = end - start + 1
        resp = StreamingHttpResponse(_iter_range(path, start, length), status=206, content_type=content_type)
        resp["Content-Length"] = str(length)
        resp["Content-Range"] = f"bytes {start}-{end}/{size}"
    else:
        resp = FileResponse(open(path, "rb"), content_type=content_type)
        resp["Content-Length"] = str(size)
    resp["Accept-Ranges"] = "bytes"
    resp["X-Content-Type-Options"] = "nosniff"
    if download_name:
        resp["Content-Disposition"] = f'attachment; filename="{download_name}"'
    return resp
