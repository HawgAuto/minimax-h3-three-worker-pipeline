#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
ENV_FILE="${MINIMAX_H3_ENV_FILE:-/etc/minimax-h3-three-worker.env}"
PORT="${1:-9396}"

if [[ -r "$ENV_FILE" ]]; then
  set -a
  # shellcheck disable=SC1090
  source "$ENV_FILE"
  set +a
fi

: "${MINIMAX_H3_PYTHON:?set MINIMAX_H3_PYTHON in $ENV_FILE or the environment}"
export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
cd "$REPO_ROOT"
exec "$MINIMAX_H3_PYTHON" -m uvicorn coordinator.app:app \
  --host 127.0.0.1 \
  --port "$PORT" \
  --timeout-keep-alive 30 \
  --workers 1
