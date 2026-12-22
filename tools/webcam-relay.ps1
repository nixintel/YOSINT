<#
.SYNOPSIS
  Relay a webcam on this Windows PC into YOSINT.

.DESCRIPTION
  Docker Desktop can't pass a USB webcam into its containers. This script starts YOSINT's small RTSP relay
  (the "mediamtx" service, reachable from this PC only) and streams the webcam to it with ffmpeg. In YOSINT,
  add a camera with the URL  rtsp://mediamtx:8554/webcam  (or /<Path> if you change -Path).

  Needs ffmpeg on this PC:  winget install Gyan.FFmpeg   (then open a new terminal)
  Stop with Ctrl+C. The camera in YOSINT shows an error until the relay runs again, then reconnects by itself.

.EXAMPLE
  .\tools\webcam-relay.ps1 -List
  .\tools\webcam-relay.ps1                         # the first webcam found
  .\tools\webcam-relay.ps1 -Device "USB Camera" -Size 1280x720 -Fps 15
#>
param(
  [string]$Device = "",       # webcam name as listed by -List (default: the first one)
  [string]$Path = "webcam",   # relay path: rtsp://mediamtx:8554/<Path>
  [string]$Size = "",         # e.g. 1280x720 (default: the webcam's own)
  [int]$Fps = 0,              # e.g. 15 (default: the webcam's own)
  [switch]$List
)
$ErrorActionPreference = "Stop"

if (-not (Get-Command ffmpeg -ErrorAction SilentlyContinue)) {
  Write-Host "ffmpeg isn't installed (or not on PATH). Install it with:" -ForegroundColor Yellow
  Write-Host "  winget install Gyan.FFmpeg"
  Write-Host "then open a new terminal and run this script again."
  exit 1
}
if ($Path -notmatch '^[A-Za-z0-9_-]{1,64}$') { throw "-Path may only contain letters, digits, '-' and '_'." }

# ffmpeg lists DirectShow devices on stderr as:  [dshow @ ...] "Name" (video)
$out = & ffmpeg -hide_banner -list_devices true -f dshow -i dummy 2>&1 | ForEach-Object { "$_" }
$cams = @($out | Where-Object { $_ -match '"(.+)" \(video\)' } | ForEach-Object { [regex]::Match($_, '"(.+)" \(video\)').Groups[1].Value })
if ($List) {
  if ($cams.Count -eq 0) { Write-Host "No webcams found." } else { Write-Host "Webcams:"; $cams | ForEach-Object { Write-Host "  $_" } }
  exit 0
}
if ($cams.Count -eq 0) { Write-Host "No webcams found. Is one plugged in, and not blocked in Windows privacy settings?" -ForegroundColor Yellow; exit 1 }
if (-not $Device) { $Device = $cams[0] }
elseif ($cams -notcontains $Device) { Write-Host "No webcam called '$Device'. Webcams: $($cams -join ', ')" -ForegroundColor Yellow; exit 1 }

# Start the relay (idempotent). Run from the repo root so Compose finds docker-compose.yml and .env.
Push-Location (Split-Path $PSScriptRoot -Parent)
try { docker compose --profile relay up -d mediamtx | Out-Host } finally { Pop-Location }
if ($LASTEXITCODE -ne 0) { throw "Couldn't start the relay. Is Docker Desktop running?" }
Start-Sleep -Seconds 2

$in = @("-f", "dshow", "-rtbufsize", "64M")
if ($Size) { $in += @("-video_size", $Size) }
if ($Fps -gt 0) { $in += @("-framerate", "$Fps") }
$in += @("-i", "video=$Device")

Write-Host ""
Write-Host "Relaying '$Device'. In YOSINT, add a camera with the URL:" -ForegroundColor Green
Write-Host "  rtsp://mediamtx:8554/$Path" -ForegroundColor Green
Write-Host "Press Ctrl+C to stop."
Write-Host ""
# H.264 at low latency: what every camera pipeline expects. A keyframe every 2 s so YOSINT connects quickly.
& ffmpeg -hide_banner -loglevel warning @in -an -c:v libx264 -preset veryfast -tune zerolatency `
  -pix_fmt yuv420p -g 30 -f rtsp -rtsp_transport tcp "rtsp://127.0.0.1:8554/$Path"
