# YOSINT

A self-hosted web toolkit for OSINT image and video analysis with YOLO26. Many users can share one server, with logins and projects.

> **Status:** Done so far:
> - deployment, logins, projects and upload checks
> - image/video object detection, with tracking and uploadable models
> - an interactive timeline of the objects detected in a video
>
> Still to come: video keyframes, panoramas, satellite (OBB) analysis, tags and search, and project export.

## Quick start

You need Docker with Docker Compose v2.

**Linux / macOS**
```bash
./setup.sh
```
**Windows (PowerShell)**
```powershell
.\setup.ps1
```

The setup script asks one question: **CPU or GPU?** It then creates `.env` with random secrets and your admin account, builds the images and starts everything. Open <http://localhost:8000> and log in.

After that, start and stop YOSINT with `docker compose up -d` and `docker compose down`.

## CPU or GPU

| | CPU (default) | GPU |
|---|---|---|
| Works on | Any machine or VM | NVIDIA GPUs only |
| Host needs | Docker | NVIDIA driver + [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/) (Linux), or Docker Desktop with WSL2 (Windows) |
| Worker image | ~3 GB (CPU-only PyTorch) | ~13 GB (CUDA PyTorch includes the CUDA libraries) |
| Speed (yolo26n, 640 px) | ~36 inferences/s on 32 cores; expect 5–15 on a 4-vCPU VM | ~108 inferences/s on an RTX 4080 SUPER |

The choice is made once, when the image is built. To switch later, run `./setup.sh --gpu` or `./setup.sh --cpu` again. Your data and secrets are kept.

At runtime, `YOSINT_DEVICE` in `.env` controls which device is used:
- `auto` (default): use the GPU if the worker can see one, otherwise the CPU.
- `cpu`: always use the CPU.
- `cuda:0`: use that GPU, falling back to the CPU if it isn't available.

The **System status** page shows which device each worker is really using, along with its benchmark speed.

## Supported files

- Images: jpg, jpeg, png, bmp, webp, tif, tiff
- Videos: mp4, mov, m4v, avi, mkv, webm

Every upload is checked three times: the extension must be on the allowed list, the file's real content must match the extension, and the file must open properly. Uploads must also be within the size and video-length limits (default **5 minutes**). Admins can change the limits, or narrow the list of file types, on the **Global settings** page.

## Architecture

| Service | What it does |
|---|---|
| `web` | Django + Django Ninja: the web pages, the REST API (`/api/docs`) and the admin site. Has no PyTorch. |
| `worker` | Celery worker with Ultralytics, OpenCV and PyTorch. Runs one job at a time and queues the rest. |
| `db` | Postgres 16 with pgvector |
| `redis` | Job queue and cache |

Uploaded files are kept on the `data` volume. They are only ever served through permission-checked views.

## Development

```bash
docker compose run --rm --no-deps web python manage.py test tests
```

## Licence note

Ultralytics is AGPL-3.0. If you distribute YOSINT or run it as a network service, its source must be AGPL-compatible.
