#!/usr/bin/env bash
# Relay a webcam on this Mac into YOSINT.
#
# Docker Desktop can't pass a USB webcam into its containers. This starts YOSINT's small RTSP relay (the
# "mediamtx" service, reachable from this computer only) and streams the webcam to it with ffmpeg. In YOSINT,
# add a camera with the URL  rtsp://mediamtx:8554/webcam  (or /<path> with --path).
# On Linux you don't need this: use ./setup.sh --usb, which passes the webcam straight into YOSINT.
#
# Needs ffmpeg:  brew install ffmpeg
# The first run asks for camera permission for your terminal (System Settings > Privacy & Security > Camera).
#
# Usage: tools/webcam-relay.sh --list
#        tools/webcam-relay.sh [--device N] [--path webcam] [--size 1280x720] [--fps 30]
set -euo pipefail
cd "$(dirname "$0")/.."

device=0; path=webcam; size=""; fps=30; list=0
while [ $# -gt 0 ]; do
  case "$1" in
    --device) device="$2"; shift 2 ;;
    --path) path="$2"; shift 2 ;;
    --size) size="$2"; shift 2 ;;
    --fps) fps="$2"; shift 2 ;;
    --list) list=1; shift ;;
    *) echo "Unknown option: $1"; exit 1 ;;
  esac
done
command -v ffmpeg >/dev/null || { echo "ffmpeg isn't installed: brew install ffmpeg"; exit 1; }
[[ "$path" =~ ^[A-Za-z0-9_-]{1,64}$ ]] || { echo "--path may only contain letters, digits, '-' and '_'."; exit 1; }
[[ "$device" =~ ^[0-9]+$ ]] || { echo "--device is the number shown by --list."; exit 1; }

if [ "$list" = 1 ]; then
  # AVFoundation prints its devices on stderr; video devices come first, numbered [0], [1], ...
  ffmpeg -hide_banner -f avfoundation -list_devices true -i "" 2>&1 | sed -n '/video devices/,/audio devices/p' | grep '\[[0-9]' || true
  exit 0
fi

docker compose --profile relay up -d mediamtx
sleep 2

in=(-f avfoundation -framerate "$fps")
[ -n "$size" ] && in+=(-video_size "$size")
in+=(-i "${device}:none")

echo
echo "Relaying webcam ${device}. In YOSINT, add a camera with the URL:"
echo "  rtsp://mediamtx:8554/${path}"
echo "Press Ctrl+C to stop."
echo
exec ffmpeg -hide_banner -loglevel warning "${in[@]}" -an -c:v libx264 -preset veryfast -tune zerolatency \
  -pix_fmt yuv420p -g 30 -f rtsp -rtsp_transport tcp "rtsp://127.0.0.1:8554/${path}"
