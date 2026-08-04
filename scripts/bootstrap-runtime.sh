#!/usr/bin/env bash
set -euo pipefail

COMFY_REVISION="14b05228cef127ce529bc0c08660770d4af3e9a8"
GGUF_REVISION="6ea2651e7df66d7585f6ffee804b20e92fb38b8a"
REPO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
RUNTIME_ROOT="${MINIMAX_H3_RUNTIME_ROOT:-${XDG_DATA_HOME:-$HOME/.local/share}/minimax-h3-runtime}"
COMFY_ROOT="${MINIMAX_H3_COMFY_ROOT:-$RUNTIME_ROOT/ComfyUI}"
VENV="${MINIMAX_H3_PYTHON:-$RUNTIME_ROOT/.venv/bin/python}"
SAMPLER_VENV="${MINIMAX_H3_SAMPLER_PYTHON:-$RUNTIME_ROOT/.venv-cu130/bin/python}"
VENV_ROOT="$(dirname -- "$(dirname -- "$VENV")")"
SAMPLER_VENV_ROOT="$(dirname -- "$(dirname -- "$SAMPLER_VENV")")"
PYTORCH_INDEX_URL="${PYTORCH_INDEX_URL:-https://download.pytorch.org/whl/cu128}"
SAMPLER_PYTORCH_INDEX_URL="${SAMPLER_PYTORCH_INDEX_URL:-https://download.pytorch.org/whl/cu130}"
TORCH_VERSION="${TORCH_VERSION:-2.11.0}"
TORCHVISION_VERSION="${TORCHVISION_VERSION:-0.26.0}"
TORCHAUDIO_VERSION="${TORCHAUDIO_VERSION:-2.11.0}"
SAMPLER_TORCH_VERSION="${SAMPLER_TORCH_VERSION:-2.11.0}"
SAMPLER_TORCHVISION_VERSION="${SAMPLER_TORCHVISION_VERSION:-0.26.0}"
SAMPLER_TORCHAUDIO_VERSION="${SAMPLER_TORCHAUDIO_VERSION:-2.11.0}"
COMFY_KITCHEN_VERSION="${COMFY_KITCHEN_VERSION:-0.2.26}"
EXPECTED_SAMPLER_CUDA="${EXPECTED_SAMPLER_CUDA:-13.0}"
export CUDA_VISIBLE_DEVICES="${MINIMAX_H3_CUDA_VISIBLE_DEVICES:-0}"

for command in git python3 ffmpeg nvidia-smi realpath; do
  command -v "$command" >/dev/null || { printf 'missing required command: %s\n' "$command" >&2; exit 1; }
done

CANONICAL_VENV_ROOT="$(realpath -m -- "$VENV_ROOT")"
CANONICAL_SAMPLER_VENV_ROOT="$(realpath -m -- "$SAMPLER_VENV_ROOT")"
if [[ "$CANONICAL_SAMPLER_VENV_ROOT" == "$CANONICAL_VENV_ROOT" ]]; then
  printf 'MINIMAX_H3_PYTHON and MINIMAX_H3_SAMPLER_PYTHON resolve to the same virtual environment: %s\n' \
    "$CANONICAL_VENV_ROOT" >&2
  exit 1
fi

mkdir -p "$RUNTIME_ROOT"

if [[ ! -d "$COMFY_ROOT/.git" ]]; then
  git clone https://github.com/Comfy-Org/ComfyUI.git "$COMFY_ROOT"
fi
git -C "$COMFY_ROOT" fetch --tags --force origin
git -C "$COMFY_ROOT" checkout --detach "$COMFY_REVISION"

GGUF_ROOT="$COMFY_ROOT/custom_nodes/ComfyUI-GGUF"
if [[ ! -d "$GGUF_ROOT/.git" ]]; then
  git clone https://github.com/city96/ComfyUI-GGUF.git "$GGUF_ROOT"
fi
git -C "$GGUF_ROOT" fetch --tags --force origin
git -C "$GGUF_ROOT" checkout --detach "$GGUF_REVISION"

install_runtime() {
  local python_path="$1"
  local index_url="$2"
  local torch_version="$3"
  local torchvision_version="$4"
  local torchaudio_version="$5"
  local venv_dir
  venv_dir="$(dirname -- "$(dirname -- "$python_path")")"

  if [[ ! -x "$python_path" ]]; then
    python3 -m venv "$venv_dir"
  fi
  "$python_path" -m pip install --upgrade pip wheel setuptools
  "$python_path" -m pip install --index-url "$index_url" \
    "torch==$torch_version" \
    "torchvision==$torchvision_version" \
    "torchaudio==$torchaudio_version"
  "$python_path" -m pip install -r "$COMFY_ROOT/requirements.txt"
  "$python_path" -m pip install -r "$GGUF_ROOT/requirements.txt"
  "$python_path" -m pip install -r "$REPO_ROOT/requirements-controller.txt"
}

install_runtime "$VENV" "$PYTORCH_INDEX_URL" \
  "$TORCH_VERSION" "$TORCHVISION_VERSION" "$TORCHAUDIO_VERSION"
install_runtime "$SAMPLER_VENV" "$SAMPLER_PYTORCH_INDEX_URL" \
  "$SAMPLER_TORCH_VERSION" "$SAMPLER_TORCHVISION_VERSION" "$SAMPLER_TORCHAUDIO_VERSION"
# ComfyUI pins comfy-kitchen as a general dependency; make the sampler backend
# pin explicit here so backend-specific upgrades cannot drift into the base venv.
"$SAMPLER_VENV" -m pip install "comfy-kitchen==$COMFY_KITCHEN_VERSION"

NODE_TARGET="$COMFY_ROOT/custom_nodes/MiniMaxH3-Staged"
if [[ -e "$NODE_TARGET" && ! -L "$NODE_TARGET" ]]; then
  printf 'refusing to replace non-symlink custom node path: %s\n' "$NODE_TARGET" >&2
  exit 1
fi
rm -f "$NODE_TARGET"
ln -s "$REPO_ROOT/comfyui_nodes/minimax_h3_staged" "$NODE_TARGET"

"$VENV" - <<'PY'
import torch
print("base_torch", torch.__version__)
print("base_cuda_available", torch.cuda.is_available())
if not torch.cuda.is_available():
    raise SystemExit("CUDA is not available in the base PyTorch runtime")
print("base_visible_device_0", torch.cuda.get_device_name(0))
PY

"$SAMPLER_VENV" "$REPO_ROOT/scripts/verify-sampler-runtime.py" \
  --expected-cuda "$EXPECTED_SAMPLER_CUDA" \
  --verify-torch-record

printf 'runtime ready\nComfyUI: %s\nBase Python: %s\nSampler Python: %s\n' \
  "$COMFY_ROOT" "$VENV" "$SAMPLER_VENV"
