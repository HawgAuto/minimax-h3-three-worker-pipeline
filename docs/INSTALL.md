# Installation

This guide builds a clean runtime without assuming a username, hostname, port allocation, existing model router, or fixed GPU index.

## Requirements

- Linux with an NVIDIA R580-series or newer driver for the validated cu130 sampler backend.
- One 24 GB-class GPU for the default INT8 FL2VA DiT configuration.
- Python 3.12 with `venv` support.
- Git, FFmpeg/ffprobe, curl, and `nvidia-smi`.
- Enough storage for approximately 42 GB of active model assets, two Python venvs, handoffs, and outputs.
- Host-memory headroom for the stage admission thresholds.

Example Debian/Ubuntu packages:

```bash
sudo apt-get update
sudo apt-get install -y git python3 python3-venv ffmpeg curl
```

## 1. Clone this repository

```bash
git clone https://github.com/HawgAuto/minimax-h3-three-worker-pipeline.git
cd minimax-h3-three-worker-pipeline
```

## 2. Choose paths and GPU

Copy the generic template:

```bash
sudo install -m 0644 examples/minimax-h3.env.example /etc/minimax-h3-three-worker.env
sudoedit /etc/minimax-h3-three-worker.env
```

For a multi-GPU host, obtain stable UUIDs:

```bash
nvidia-smi -L
```

Set `MINIMAX_H3_CUDA_VISIBLE_DEVICES` to the intended GPU UUID. The default `0` is convenient for a single-GPU host but is not the safest binding for a multi-GPU server.

Create writable runtime/data/model directories matching the environment file. The examples use `/opt` and `/var/lib`; choose any appropriate locations.

## 3. Bootstrap the pinned ComfyUI runtime

Load the environment and run:

```bash
set -a
source /etc/minimax-h3-three-worker.env
set +a
./scripts/bootstrap-runtime.sh
```

The script:

1. Clones ComfyUI and checks out the pinned revision.
2. Creates a base cu128 Python virtual environment for the coordinator, encoder, keyframes, and decoder.
3. Creates a separate cu130 Python virtual environment for the DiT sampler.
4. Installs the pinned PyTorch families, comfy-kitchen, and ComfyUI/controller dependencies.
5. Clones ComfyUI-GGUF at its pinned revision.
6. Links the staged custom nodes into `custom_nodes/MiniMaxH3-Staged`.
7. Runs a fail-closed sampler-runtime verifier.

`PYTORCH_INDEX_URL` defaults to the CUDA 12.8 wheel index for the base environment. `SAMPLER_PYTORCH_INDEX_URL` defaults to CUDA 13.0. The bootstrap pins `torch==2.11.0`, `torchvision==0.26.0`, `torchaudio==2.11.0`, and sampler `comfy-kitchen==0.2.26`. Override each index and its corresponding version variables together if the target driver requires another supported set.

The second venv is not another service or persistent GPU worker. It is selected only as `worker_command[0]` for the fresh sampler child. The bootstrap canonicalizes both venv root directories and refuses aliases to the same environment before installing packages. If the target host needs CUDA driver compatibility libraries, set `MINIMAX_H3_SAMPLER_LD_LIBRARY_PATH` to the appropriate colon-separated paths; leave it empty otherwise.

Re-run the verifier at any time:

```bash
"$MINIMAX_H3_SAMPLER_PYTHON" scripts/verify-sampler-runtime.py \
  --expected-cuda "$EXPECTED_SAMPLER_CUDA" \
  --verify-torch-record
```

Do not update ComfyUI, ComfyUI-GGUF, or this node package independently without rerunning tests. The joint audio/video latent structure is a version-sensitive boundary.

## 4. Download model assets

The code does not redistribute model weights. Review and accept the applicable model license before downloading.

Install the Hugging Face CLI if needed:

```bash
uv tool install huggingface_hub
```

With `MINIMAX_H3_ASSET_ROOT` loaded from the environment file:

```bash
mkdir -p "$MINIMAX_H3_ASSET_ROOT/text_encoders" "$MINIMAX_H3_ASSET_ROOT/vae"

hf download Abiray/Minimax-H3-nvfp4-INT4-INT8-Convrot \
  MiniMax_H3_FL2VA_pruned_int8_convrot.safetensors \
  --revision 8934a2f90cb410a3b430ecce81c1791cd92377ff \
  --local-dir "$MINIMAX_H3_ASSET_ROOT"

hf download Abiray/MiniMax-H3-GGUF \
  text_encoders/qwen3vl_32b_minimax_h3-Q4_K_M.gguf \
  --revision d455f3ef499c708e2dc14366027a485533fe60c9 \
  --local-dir "$MINIMAX_H3_ASSET_ROOT"

hf download Abiray/MiniMax-H3-GGUF \
  vae/minimax_h3_video_vae_fp16.safetensors \
  vae/minimax_h3_audio_vae_fp32.safetensors \
  --revision d455f3ef499c708e2dc14366027a485533fe60c9 \
  --local-dir "$MINIMAX_H3_ASSET_ROOT"
```

Optional benchmark candidate:

```bash
hf download Abiray/Minimax-H3-nvfp4-INT4-INT8-Convrot \
  text_encoders/qwen3vl_32b_minimax_h3_int4_convrot.safetensors \
  --revision 8934a2f90cb410a3b430ecce81c1791cd92377ff \
  --local-dir "$MINIMAX_H3_ASSET_ROOT"
```

## 5. Verify assets

```bash
"$MINIMAX_H3_PYTHON" scripts/verify-assets.py
```

The verifier checks exact byte counts and SHA-256 values. Only after all required files pass does it create `verification.json` and `.download-complete-fl2va-hybrid`, which the coordinator requires. The optional ConvRot encoder may be absent.

Never manufacture these marker files manually. They are admission evidence, not download-completion cosmetics.

## 6. Select the encoder

Q4_K_M is the default. To select the optional ConvRot encoder, either set:

```bash
MINIMAX_H3_ENCODER=convrot
```

or place this in the configured encoder-selection file:

```json
{"schema":1,"selected":"convrot"}
```

Benchmark complete isolated encoder stages on the target host before switching. Validate output tensor signatures and finite values in addition to wall time.

## 7. Direct coordinator smoke test

```bash
./scripts/run-coordinator.sh 9396
```

From another shell:

```bash
curl -fsS http://127.0.0.1:9396/health | python3 -m json.tool
```

A healthy response must show:

- `ok: true`
- all required assets present
- the intended CUDA selector
- no active worker while idle

Do not use multiple Uvicorn workers.

## 8. Install services (optional)

The service templates use the dedicated account `minimax-h3`. Either create that account and grant it read access to the repository/runtime/models plus write access to the data directory, or replace `User=` and `Group=` with an existing restricted service account. Set `MINIMAX_H3_PROJECT_ROOT` in the environment file to the cloned repository path.

Then install the units:

```bash
sudo install -m 0644 examples/minimax-h3-coordinator.service /etc/systemd/system/
sudo install -m 0644 examples/minimax-h3-studio.service /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable --now minimax-h3-coordinator.service minimax-h3-studio.service
```

The direct coordinator service is appropriate for a dedicated GPU. For an on-demand shared GPU, use llama-swap and do not enable the direct coordinator service at the same time.

## 9. Install behind llama-swap (optional)

Merge the model entry and group from `examples/llama-swap.yaml` into your own roster. Do not replace unrelated models or groups. Point the command at `scripts/run-coordinator.sh` and keep the coordinator proxy loopback-only.

The stage workers exit after every stage. The router TTL controls only how long the lightweight coordinator remains alive after a request.

## 10. Studio

Configure:

- `LLAMA_SWAP_API`
- `MINIMAX_API`
- `MINIMAX_MODEL`
- `MINIMAX_H3_DATA_ROOT`

The supplied Studio lifecycle controls assume llama-swap. `MINIMAX_API` may point directly at the coordinator for generation, but router status and unload controls require `LLAMA_SWAP_API`. For a direct-only deployment, use the coordinator API or adapt those two controls.

## 11. Hermes

Follow `docs/HERMES.md`. Hermes continues to expose its existing native `video_generate` tool; the included adapter only registers this local backend with the native provider registry.
