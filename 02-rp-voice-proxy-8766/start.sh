#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

HOST="${RP_HOST:-127.0.0.1}"
PORT="${RP_PORT:-8766}"

echo "=== RP Voice Proxy ==="

# 1. Find Python 3.10+
PY_BIN=""
for cand in python3.12 python3.11 python3.10 python3; do
  if command -v "$cand" >/dev/null 2>&1; then
    PY_BIN="$cand"
    break
  fi
done

if [ -z "$PY_BIN" ]; then
  echo "[ERROR] Python 3.10+ not found. Please install Python 3 first."
  exit 1
fi

# 2. Check optional ffmpeg
if ! command -v ffmpeg >/dev/null 2>&1; then
  echo "[WARN] ffmpeg not found. Basic playback works, but hall reverb & audio conversion are disabled."
  echo "       macOS: brew install ffmpeg   |   Linux: sudo apt install ffmpeg"
fi

# 3. Create venv & install deps
if [ ! -d ".venv" ]; then
  echo "[1/3] Creating virtual environment (.venv) with $PY_BIN..."
  "$PY_BIN" -m venv .venv
fi

echo "[2/3] Checking Python dependencies..."
.venv/bin/pip install -q --upgrade pip
.venv/bin/pip install -q -r requirements.txt

if [ ! -f ".env" ] && [ -f ".env.example" ]; then
  cp .env.example .env
  echo "[INFO] Created .env from .env.example (you can also enter your API key in the web UI)."
fi

URL="http://${HOST}:${PORT}"
echo "[3/3] Starting RP Voice Proxy at ${URL} ..."

# Open browser after server comes up (macOS / Linux)
(
  sleep 1.5
  if command -v open >/dev/null 2>&1; then
    open "$URL" >/dev/null 2>&1 || true
  elif command -v xdg-open >/dev/null 2>&1; then
    xdg-open "$URL" >/dev/null 2>&1 || true
  fi
) &

exec .venv/bin/uvicorn backend.main:app --host "$HOST" --port "$PORT"
