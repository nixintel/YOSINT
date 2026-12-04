# YOSINT

A self-hosted web tool for OSINT image and video analysis with YOLO26.

## Requirements

- Docker with Docker Compose v2
- About 10 GB of free disk space (CPU build) or 20 GB (GPU build)
- For GPU only: an NVIDIA GPU, plus
  - Linux: the NVIDIA driver and the [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/)
  - Windows: Docker Desktop with the WSL2 backend and a current NVIDIA driver

No GPU is needed. The CPU build works on any machine or VM.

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
- The admin username, email and password. Leave the password blank to have one generated; it is printed at the end and saved in `.env`.
- The port (default 8000).

It then builds and starts everything. The first build downloads PyTorch and can take a while.

When it finishes, open <http://localhost:8000> and log in with the admin account. From another machine, use the server's IP address instead of `localhost`.

## Start, stop and update

```bash
docker compose up -d      # start
docker compose down       # stop
git pull && docker compose up -d --build   # update
```

To switch between CPU and GPU later, run the setup script again with `--cpu` or `--gpu` (on Windows, `-Device cpu` or `-Device gpu`). Your data and settings are kept.

## Licence note

Ultralytics is AGPL-3.0. If you distribute YOSINT or run it as a network service, its source must be AGPL-compatible.
