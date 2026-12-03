from __future__ import annotations

import shutil
import subprocess
from pathlib import Path


def transcode_h264(src: Path, dst: Path, crf: int = 23) -> None:
    """OpenCV writes mp4v, which browsers can't play. Re-encode to H.264 + faststart."""
    if not shutil.which("ffmpeg"):
        shutil.move(str(src), str(dst))
        return
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-i", str(src), "-c:v", "libx264", "-preset", "veryfast", "-crf", str(crf),
         "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-an", str(dst)],
        check=True, timeout=3600,
    )
    src.unlink(missing_ok=True)
