#!/usr/bin/env bash
set -euo pipefail

cat <<'BANNER'
============================================================
  ____  _             _         _ _ _      ____                  _
 | __ )(_) __ _ _   _| | __ _  (_) | |_   | __ )  ___ _ __   ___| |__
 |  _ \| |/ _` | | | | |/ _` | | | | __|  |  _ \ / _ \ '_ \ / __| '_ \
 | |_) | | (_| | |_| | | (_| | | | | |_   | |_) |  __/ | | | (__| | | |
 |____/|_|\__,_|\__,_|_|\__,_| |_|_|\__|  |____/ \___|_| |_|\___|_| |_|

 Out-of-the-Box Bias Auditing UI
============================================================
BANNER

if ! command -v docker >/dev/null 2>&1; then
  echo "[ERROR] Docker is not installed. Please install Docker Desktop or Docker Engine first."
  exit 1
fi

if ! docker info >/dev/null 2>&1; then
  echo "[ERROR] Docker daemon is not running. Please start Docker and retry."
  exit 1
fi

if ! docker compose version >/dev/null 2>&1; then
  echo "[ERROR] docker compose is not available. Please install Docker Compose v2."
  exit 1
fi

echo "[INFO] Docker is ready. Building and launching BiasAudit-Bench UI..."
echo "[INFO] Open this URL in your browser after startup: http://localhost:7860"

docker compose up --build
