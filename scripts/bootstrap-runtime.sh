#!/usr/bin/env bash
set -euo pipefail

COMFY_REVISION="14b05228cef127ce529bc0c08660770d4af3e9a8"
GGUF_REVISION="6ea2651e7df66d7585f6ffee804b20e92fb38b8a"
REPO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
RUNTIME_ROOT="${MINIMAX_H3_RUNTIME_ROOT:-${XDG_DATA_HOME:-$HOME/.local/share}/minimax-h3-runtime}"
COMFY_ROOT="${MINIMAX_H3_COMFY_ROOT:-$RUNTIME_ROOT/ComfyUI}"
VENV="${MINIMAX_H3_PYTHON:-$RUNTIME_ROOT/.venv/bin/python}"
VENV_DIR="$(dirname -- "$(dirname -- "$VENV")")"
PYTORCH_INDEX_URL="${PYTORCH_INDEX_URL:-https://download.pytorch.org/whl/cu128}"
TORCH_VERSION="${TORCH_VERSION:-2.11.0}"
TORCHVISION_VERSION="${TORCHVISION_VERSION:-0.26.0}"
TORCHAUDIO_VERSION="${TORCHAUDIO_VERSION:-2.11.0}"
export CUDA_VISIBLE_DEVICES="${MINIMAX_H3_CUDA_VISIBLE_DEVICES:-0}"

for command in git python3 ffmpeg nvidia-smi; do
  command -v "$command" >/dev/null || { printf 'missing required command: %s\n' "$command" >&2; exit 1; }
done

mkdir -p "$RUNTIME_ROOT"

if [[ ! -d "$COMFY_ROOT/.git" ]]; then
  git clone https://github.com/Comfy-Org/ComfyUI.git "$COMFY_ROOT"
fi
git -C "$COMFY_ROOT" fetch --tags --force origin
git -C "$COMFY_ROOT" checkout --detach "$COMFY_REVISION"

if [[ ! -x "$VENV" ]]; then
  python3 -m venv "$VENV_DIR"
fi
"$VENV" -m pip install --upgrade pip wheel setuptools
"$VENV" -m pip install --index-url "$PYTORCH_INDEX_URL" \
  "torch==$TORCH_VERSION" \
  "torchvision==$TORCHVISION_VERSION" \
  "torchaudio==$TORCHAUDIO_VERSION"
"$VENV" -m pip install -r "$COMFY_ROOT/requirements.txt"
"$VENV" -m pip install -r "$REPO_ROOT/requirements-controller.txt"

GGUF_ROOT="$COMFY_ROOT/custom_nodes/ComfyUI-GGUF"
if [[ ! -d "$GGUF_ROOT/.git" ]]; then
  git clone https://github.com/city96/ComfyUI-GGUF.git "$GGUF_ROOT"
fi
git -C "$GGUF_ROOT" fetch --tags --force origin
git -C "$GGUF_ROOT" checkout --detach "$GGUF_REVISION"
"$VENV" -m pip install -r "$GGUF_ROOT/requirements.txt"

NODE_TARGET="$COMFY_ROOT/custom_nodes/MiniMaxH3-Staged"
if [[ -e "$NODE_TARGET" && ! -L "$NODE_TARGET" ]]; then
  printf 'refusing to replace non-symlink custom node path: %s\n' "$NODE_TARGET" >&2
  exit 1
fi
rm -f "$NODE_TARGET"
ln -s "$REPO_ROOT/comfyui_nodes/minimax_h3_staged" "$NODE_TARGET"

"$VENV" - <<'PY'
import torch
print("torch", torch.__version__)
print("cuda_available", torch.cuda.is_available())
if not torch.cuda.is_available():
    raise SystemExit("CUDA is not available in the installed PyTorch runtime")
print("visible_device_0", torch.cuda.get_device_name(0))
PY

printf 'runtime ready\nComfyUI: %s\nPython: %s\n' "$COMFY_ROOT" "$VENV"
