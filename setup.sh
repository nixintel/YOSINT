#!/usr/bin/env bash
# YOSINT one-time setup: choose CPU or GPU, generate .env, build and start.
# Usage: ./setup.sh            (interactive)
#        ./setup.sh --cpu|--gpu [--usb] [--no-start]
#   --usb  pass this machine's USB webcams (/dev/video*) into the streams service (Linux only)
set -euo pipefail
cd "$(dirname "$0")"

choice=""; start=1; usb=0
for a in "$@"; do
  case "$a" in
    --cpu) choice=cpu ;;
    --gpu) choice=gpu ;;
    --no-start) start=0 ;;
    --usb) usb=1 ;;
    *) echo "Unknown option: $a"; exit 1 ;;
  esac
done

rand() { head -c 32 /dev/urandom | od -An -tx1 | tr -d ' \n'; }

# Ports that Chrome, Edge and Firefox refuse to open (ERR_UNSAFE_PORT), per the Fetch spec.
UNSAFE_PORTS=" 1 7 9 11 13 15 17 19 20 21 22 23 25 37 42 43 53 69 77 79 87 95 101 102 103 104 109 110 111 113 115 117 119 123 135 137 139 143 161 179 389 427 465 512 513 514 515 526 530 531 532 540 548 554 556 563 587 601 636 989 990 993 995 1719 1720 1723 2049 3659 4045 4190 5060 5061 6000 6566 6665 6666 6667 6668 6669 6679 6697 10080 "

# Returns 0 if the port is usable; prints the reason and returns 1 if not.
check_port() {
  local p=$1
  if ! [[ "$p" =~ ^[0-9]+$ ]] || [ "$p" -lt 1 ] || [ "$p" -gt 65535 ]; then
    echo "  '$p' is not a valid port (1-65535)."; return 1
  fi
  case "$UNSAFE_PORTS" in *" $p "*)
    echo "  Port $p is blocked by web browsers (ERR_UNSAFE_PORT). Choose another, e.g. 8080."; return 1 ;;
  esac
  if (exec 3<>"/dev/tcp/127.0.0.1/$p") 2>/dev/null; then
    echo "  Port $p is already in use on this machine. Choose another."; return 1
  fi
  return 0
}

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

# USB webcams: Docker only shows a container the devices it is given, with the host's group IDs. Write an
# override listing them; it stays in COMPOSE_FILE on later runs while the file exists.
if [ "$usb" = 1 ]; then
  devs=$(ls /dev/video* 2>/dev/null || true)
  if [ -z "$devs" ]; then
    echo "No /dev/video* devices found: plug the webcam in and run ./setup.sh --usb again."
    echo "(Windows/macOS: Docker Desktop can't pass webcams in. Use tools/webcam-relay instead.)"
    exit 1
  fi
  {
    echo "# Written by ./setup.sh --usb: this host's webcams for the streams service. Re-run it after adding"
    echo "# a webcam; delete this file and re-run ./setup.sh to stop passing them in."
    echo "services:"
    echo "  streams:"
    echo "    devices:"
    for d in $devs; do echo "      - ${d}:${d}"; done
    echo "    group_add:"
    for g in $(stat -c %g $devs | sort -u); do echo "      - \"${g}\""; done
  } > docker-compose.usb.yml
  echo "USB webcams passed to the streams service:"; for d in $devs; do echo "  $d"; done
  echo "Turn on 'Allow USB cameras' in Global settings, then add a camera with the URL /dev/videoN."
fi
[ -f docker-compose.usb.yml ] && compose_file="${compose_file}:docker-compose.usb.yml"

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
  while :; do
    read -r -p "Port [8000]: " port; port=${port:-8000}
    check_port "$port" && break
  done
  cat > .env <<ENV
COMPOSE_PATH_SEPARATOR=:
COMPOSE_FILE=${compose_file}
YOSINT_PORT=${port}
YOSINT_DEVICE=auto
DJANGO_SECRET_KEY=$(rand)
YOSINT_FIELD_KEY=$(rand)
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
