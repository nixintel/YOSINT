# YOSINT

**YOSINT**  is self-hosted web tool for OSINT image and video analysis. It is designed to work with Ultralytics' [YOLO26](https://docs.ultralytics.com/models/yolo26). I made it with the intention of helping analysts with a lot of common image and video processing tasks. For example:

- Automatically detecting people and objects in video footage and extracting stills for further analysis.
- Generate an interactive, annotated timeline of video footage
- Select single areas of video footage to monitor for objects and movement.
- Generate clean or annotated keyframes
- Fast keyframes mode. This is designed to catch movement and scene changes on long, static footage (e.g. from security cameras) to get to points of interest much more quickly.
- Grouping similar objects and saving clips into organised collections
- Creation of panoramas from drone or rotating camera footage etc.
- Detection of objects on the ground from satellite photos (e.g. planes, ships)
- Batch mode for comparing multiple satellite images at once (e.g. to track changes over time)
- Tasks and artifacts can be tagged and exported. The database is searchable.
- Add videos from links (X, TikTok, Telegram, YouTube and the other sites [yt-dlp](https://github.com/yt-dlp/yt-dlp) supports), with where and when each one was downloaded kept alongside the file.
- Live cameras: connect IP cameras (RTSP/HTTP), YouTube or Twitch live streams, or USB webcams to a project and get an alert, with a snapshot and a short clip, when a chosen object appears or something moves in an otherwise still scene.

By default YOSINT uses YOLO26n as its base model for normal images/video, and the Yolo26n-OBB DOTA model for aerial/satellite photos. You can add your own models to the project by uploading the relevant `.pt` file. These nano models are very lightweight and will work with CPUs where GPUs are not available, although larger models combined with more capable GPUs will deliver better results.

Every image and video is different, and there are many thresholds and parameters than can be fine tuned to get the best results for any given footage. This can be done directly via the UI without needing to adjust the underlying Python code.

## Screenshots

A few screenshots showing YOSINT's capabilities.

Object detection in a video, with confidence levels.

![Street video frame with numbered boxes around people and cars, each labelled with its confidence score](docs/images/1.png)

Interactive timeline showing when an object appeared in video and how long it was present for.

![Timeline of a 35-second video with bars showing when each person, car and bus was visible, and a chart of how many were visible at once](docs/images/2.png)

Isolating part of a video clip to check for movement over time. Useful when reviewing long footage and you need to check a entry/exit point for signs of movement etc.

![CCTV footage of a shop with a yellow watch zone drawn around the entrance area](docs/images/3.png)

Detection of objects (planes in this case) in aerial and satellite photos.

![Satellite image of an airfield with rotated red boxes around 30 detected planes](docs/images/4.png)

Batch mode allows comparison of up to 5 satellite images simultaneously e.g. for tracking changes and movements over time. The limit of 5 can be overridden in the Admin panel.

![Batch of three satellite images of the same airfield, with plane counts for each](docs/images/5.png)

Similar objects in videos can be automatically grouped and extracted for later analysis. The similarity threshold can be altered by the user for optimal results.

![Look-alike groups of cut-outs from shop CCTV, each group showing the same person in several frames](docs/images/6.png)

Panorama photo stitched together from drone footage.

![Panoramic composite photo of march in a city](docs/images/7.png)

## Stack

YOSINT is build around a Django framework so it is easy to handle multiple users/groups and authentication etc. By default you will be the admin user. Redis/Celery are used for caching, queues, and workers. Postgres is used for the DB. YOSINT is fully dockerised so can be deployed on any system that supports Docker.

It also has an API for integration into your other projects. Docs are at `/api/docs`

## Requirements

I designed this to be as lightweight as possible from the outset. You can run YOSINT in a virtual machine with a lightweight nano model that will only utilise the CPU. It still performs more than adequately but doesn't handle long video quite as well and might miss some objects, especially with lower quality images.

If you have a GPU you can use larger models and will have much better results. You can decide whether to install the CPU-only version or the GPU version during initial installation. 

You will need:

- Docker with Docker Compose v2
- About 10 GB of free disk space (CPU build) or 20 GB (GPU build)
- For GPU only: an NVIDIA GPU, plus
  - Linux: the NVIDIA driver and the [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/)
  - Windows: Docker Desktop with the WSL2 backend and a current NVIDIA driver

No GPU is needed. The CPU build works on any machine or VM, with some loss in performance.

## CPU or GPU

| | CPU (default) | GPU |
| --- | --- | --- |
| Works on | Any machine or VM | NVIDIA GPUs only |
| Worker image | ~3 GB (CPU-only PyTorch) | ~13 GB (CUDA PyTorch includes the CUDA libraries) |
| Speed (yolo26n, 640 px) | ~36 inferences/s on 32 cores; expect 5–15 on a 4-vCPU VM | ~108 inferences/s on an RTX 4080 SUPER |

## Install

```bash
git clone https://github.com/nixintel/YOSINT.git
cd YOSINT
```

Then run the setup script.

### Linux / macOS

```bash
./setup.sh
```

### Windows (PowerShell)

```powershell
powershell -ExecutionPolicy Bypass -File .\setup.ps1
```

The script asks:

- **CPU or GPU?** Choose CPU unless the machine has an NVIDIA GPU.
- The admin username, email and password. Leave the password blank to have one generated. The values you choose are saved in `.env`.
- The port (default 8000). If something else already uses 8000, pick another such as 8080. The script rejects ports that are already in use and ports that browsers block, such as 6000.

It then builds and starts everything. The first build downloads PyTorch and can take a while. The GPU version of PyTorch is approx 13GB in size so the initial download can take some time but fortunately this is a one-time process.

When it finishes, open <http://localhost:8000> (or the port you chose, e.g. <http://localhost:8080>) and log in with the admin account using the random password that was saved to your `.env` file. From another machine, use the server's IP address instead of `localhost`.

## Start, stop and update

```bash
docker compose up -d      # start
docker compose down       # stop
git pull && docker compose up -d --build   # update
```

To switch between CPU and GPU later, run the setup script again with `--cpu` or `--gpu` (on Windows, `-Device cpu` or `-Device gpu`). Your data and settings are kept.

## Adding videos from links

Next to the upload box, **Or add videos from links** downloads videos from X, TikTok, Telegram, Instagram, YouTube, Reddit, a direct `.mp4` link and the [other sites yt-dlp supports](https://github.com/yt-dlp/yt-dlp/blob/master/supportedsites.md). Paste up to 10 links, one per line. Each one downloads in the background, then goes through the same checks and limits as an upload. To get under the length limit, give a **From** and **To** time to download only part of a long video.

The file's page shows where it came from: the link, the site, who posted it and when, the time it was downloaded and the yt-dlp version used. Project exports include the same details (`manifest.json` and `files/files.csv`).

This is off by default, for the same reason as live cameras: the server downloads from whatever links your users enter. An admin can turn it on in **Global settings** (**Allow adding videos from links**). Links must point at public websites; addresses on the server's own network are refused. Videos that need a login (private, members-only or age-restricted ones, and currently all of Vimeo) can't be downloaded: download them yourself and upload the file.

## Live cameras

Live cameras are off by default, because the server opens connections to whatever URLs your users enter. An admin can turn them on in **Global settings**, which also sets how many cameras can run at once. Each camera runs YOLO continuously, so a CPU-only machine will manage one or two.

Then add a camera from a project's page. It can alert on:

- **Objects**: the model sees one of the classes you choose (e.g. person, car). Each tracked object alerts once.
- **Movement**: something moves in an otherwise still picture. The model is optional here: it can label what moved, or be required to confirm it. Draw a watch zone to leave out trees, water and anything else that moves on its own.

Alerts appear in the **Alerts** page with a snapshot and a clip, and as a badge, sound and desktop notification in the browser (desktop notifications need `localhost` or HTTPS).

### Camera sources

| Source | Camera URL | Notes |
| --- | --- | --- |
| IP camera / NVR | `rtsp://192.168.1.20:554/stream1`, `http://cam.local/video.mjpg` | If the camera needs a login, enter it in the form. It is stored encrypted and never shown again. |
| YouTube / Twitch live stream | `https://www.youtube.com/@channel/live`, `https://www.twitch.tv/name` | Live streams only, 10–30 s behind real time. Uses [yt-dlp](https://github.com/yt-dlp/yt-dlp); admins can update it from Global settings when the sites change. |
| USB webcam, Linux | `/dev/video0` | Run `./setup.sh --usb` to pass the webcams into YOSINT, then turn on **Allow USB cameras** in Global settings. Only admins can add these. |
| USB webcam, Windows / macOS | `rtsp://mediamtx:8554/webcam` | Docker Desktop can't pass webcams into containers, so run `tools\webcam-relay.ps1` (Windows) or `tools/webcam-relay.sh` (macOS) while you need it. Both need ffmpeg on your computer (`winget install Gyan.FFmpeg` or `brew install ffmpeg`). |

## Next Steps

There are some additional features I still want to add to this and some things that need some optimisation, including UI improvements. I'll get around to writing a more detailed blog post on this one day too. A few things on my to do list include integrating SigLIPv2 for pre-analysis sorting of large image collections and improved notetaking/labelling options.

## Licence note

Ultralytics is AGPL-3.0. If you distribute YOSINT or run it as a network service, its source must be AGPL-compatible.
