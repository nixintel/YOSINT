#!/usr/bin/env bash
# YOSINT one-time setup: choose CPU or GPU, generate .env, build and start.
# Usage: ./setup.sh            (interactive)
#        ./setup.sh --cpu|--gpu [--no-start]
set -euo pipefail
cd "$(dirname "$0")"

choice=""; start=1
for a in "$@"; do
  case "$a" in
    --cpu) choice=cpu ;;
    --gpu) choice=gpu ;;
    --no-start) start=0 ;;
    *) echo "Unknown option: $a"; exit 1 ;;
  esac
done

rand() { head -c 32 /dev/urandom | od -An -tx1 | tr -d ' \n'; }

command -v docker >/dev/null || { echo "Docker is not installed. See https://docs.docker.com/engine/install/"; exit 1; }
docker compose version >/dev/null 2>&1 || { echo "Docker Compose v2 plugin is required."; exit 1; }

has_gpu=0
if command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi -L >/dev/null 2>&1; then
  has_gpu=1
  echo "NVIDIA GPU detected:"; nvidia-smi -L | sed 's/^/  /'
else
  echo "No NVIDIA GPU detected (this is normal on most VMs)."
fi

if [ -z "$choice" ]; then
  default=1; [ "$has_gpu" = 1 ] && default=2
  echo
  echo "How should YOSINT run inference?"
  echo "  1) CPU  - works everywhere, smaller download (recommended for VMs)"
  echo "  2) GPU  - NVIDIA only; needs the NVIDIA Container Toolkit"
  read -r -p "Choose [${default}]: " ans
  ans=${ans:-$default}
  case "$ans" in 1) choice=cpu ;; 2) choice=gpu ;; *) echo "Invalid choice"; exit 1 ;; esac
fi

if [ "$choice" = gpu ]; then
  compose_file="docker-compose.yml:docker-compose.gpu.yml"
  [ "$has_gpu" = 1 ] || echo "WARNING: GPU build chosen but nvidia-smi was not found. The worker will fall back to CPU."
  docker info 2>/dev/null | grep -qi nvidia || echo "NOTE: Docker does not list an nvidia runtime. If the GPU is not used, install the NVIDIA Container Toolkit."
else
  compose_file="docker-compose.yml"
fi

if [ -f .env ]; then
  echo "Existing .env found: keeping secrets, switching build to ${choice}."
  if grep -q '^COMPOSE_FILE=' .env; then
    sed -i.bak "s#^COMPOSE_FILE=.*#COMPOSE_FILE=${compose_file}#" .env && rm -f .env.bak
  else
    printf 'COMPOSE_PATH_SEPARATOR=:\nCOMPOSE_FILE=%s\n' "$compose_file" >> .env
  fi
else
  read -r -p "Admin username [admin]: " admin_user; admin_user=${admin_user:-admin}
  read -r -p "Admin email [admin@example.com]: " admin_email; admin_email=${admin_email:-admin@example.com}
  read -r -s -p "Admin password (blank = generate): " admin_pw; echo
  generated=0
  if [ -z "$admin_pw" ]; then admin_pw=$(rand | cut -c1-16); generated=1; fi
  read -r -p "Port [8000]: " port; port=${port:-8000}
  cat > .env <<ENV
COMPOSE_PATH_SEPARATOR=:
COMPOSE_FILE=${compose_file}
YOSINT_PORT=${port}
YOSINT_DEVICE=auto
DJANGO_SECRET_KEY=$(rand)
DJANGO_DEBUG=0
DJANGO_ALLOWED_HOSTS=*
DJANGO_CSRF_TRUSTED_ORIGINS=http://localhost:${port},http://127.0.0.1:${port}
POSTGRES_DB=yosint
POSTGRES_USER=yosint
POSTGRES_PASSWORD=$(rand)
POSTGRES_HOST=db
REDIS_URL=redis://redis:6379/0
YOSINT_ADMIN_USER=${admin_user}
YOSINT_ADMIN_EMAIL=${admin_email}
YOSINT_ADMIN_PASSWORD=${admin_pw}
ENV
  chmod 600 .env
  [ "$generated" = 1 ] && echo "Generated admin password: ${admin_pw}  (also stored in .env)"
fi

echo "Building (${choice}). The first build downloads PyTorch and YOLO weights; this can take a while..."
docker compose build
if [ "$start" = 1 ]; then
  docker compose up -d
  port=$(grep '^YOSINT_PORT=' .env | cut -d= -f2)
  echo
  echo "YOSINT is starting at http://localhost:${port:-8000}"
  echo "Check the System status page to confirm the worker device."
fi
