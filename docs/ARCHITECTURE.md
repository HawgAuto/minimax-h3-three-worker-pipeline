# Architecture and invariants

## Design goal

The goal is bounded model residency, not merely an unload request. The controller must prove that each stage's process has exited before the next stage can begin.

## Stage lifecycle

### 1. Text encoder

The worker loads either the Q4_K_M GGUF encoder through `CLIPLoaderGGUF` or the optional ConvRot encoder through `CLIPLoader`. It creates MiniMax H3 conditioning and writes:

- `conditioning.safetensors` — CPU, dense, contiguous tensors only.
- `conditioning.json` — schema, bundle identity, tensor inventory, tree structure, metadata, and SHA-256.

The coordinator verifies both files and terminates the entire worker process group.

### Optional keyframe worker

If first and/or last images are supplied, a separate VAE-only process loads the conditioning bundle, encodes the keyframes, updates the conditioning, rewrites the verified bundle, and exits. This prevents the video VAE from sharing a process with the text encoder or DiT.

### 2. DiT sampler

The recommended deployment launches this worker with the separately pinned cu130 interpreter. The coordinator, encoder, optional keyframe process, and decoder continue to use the base cu128 interpreter. Both environments execute the same pinned ComfyUI tree and custom nodes; only the child interpreter, CUDA library path, and compiler-cache roots differ.

The sampler loads only:

- INT8 ConvRot FL2VA DiT.
- Verified conditioning bundle.
- Empty joint audio/video latent.
- Scheduler, noise, guider, sampler, and staged latent writer.

It writes `latent.safetensors` plus `latent.json`. The handoff serializer preserves ComfyUI's `NestedTensor` shape by recording a typed tree and storing each leaf tensor independently. The process exits before decode.

### 3. Decoder and mux

The decoder loads only:

- Verified joint audio/video latent.
- Video VAE.
- Audio VAE.
- ComfyUI video creation/save nodes.

It writes an H.264/AAC MP4. The coordinator resolves the output under the configured output root, rejects traversal, and runs `ffprobe`. A result without both audio and video streams fails.

## Isolation mechanism

Every stage is a new `subprocess.Popen` call with:

- A fresh process session/process group.
- An explicit, restricted `CUDA_VISIBLE_DEVICES`.
- Loopback-only ComfyUI listener.
- Stage-specific workflow and loader whitelist.
- Dedicated log file.
- Telemetry polling.
- A stage-selected Python interpreter.
- Sampler-only CUDA library and compiler-cache environment variables.

Cleanup sends `SIGTERM` to the process group, waits, then sends `SIGKILL` if required. Starting a stage first calls the same cleanup routine, so a stale child cannot overlap the next worker.

The second venv does not weaken process isolation or add an always-running service. The cu130 sampler process exits at the same boundary as the original single-runtime sampler.

## GPU containment

Set `MINIMAX_H3_CUDA_VISIBLE_DEVICES` to a GPU UUID from `nvidia-smi -L` when the host has more than one NVIDIA GPU. The worker receives that value as `CUDA_VISIBLE_DEVICES` and ComfyUI is told to use logical CUDA device `0`. Because only the selected physical device is visible inside the child, ComfyUI cannot enumerate or select another NVIDIA GPU.

An index is supported but is less stable than a UUID when device enumeration changes.

## Host-memory policy

Every worker is launched with:

```text
--cache-none
--disable-pinned-memory
--disable-async-offload
```

The encoder also uses:

```text
--gpu-only
--enable-dynamic-vram
```

Sampler, decoder, and keyframe workers use DynamicVRAM, fast-disk paging, and a stage-specific VRAM reserve.

Immediately before each child starts, the coordinator reads `MemAvailable`. If the configured threshold is not met, the request fails before model load. The defaults are intentionally conservative and must be treated as starting points, not universal capacity guarantees.

## Concurrency

- `_generation_lock` permits one complete generation at a time.
- `_process_lock` serializes child start/stop transitions.
- A child cannot survive into the next stage under normal controller operation.
- Multiple Uvicorn workers must not be used. Run exactly one coordinator process; scaling it horizontally would create independent locks and break the serial-residency invariant.

## Handoff format

The staged node package accepts tensors, `NestedTensor`, lists, tuples, dictionaries with string keys, and JSON scalar values. Unsupported Python objects fail closed.

Tensor files are written to temporary paths and atomically renamed. The manifest is written only after the final tensor file exists and its SHA-256 has been calculated. Readers verify schema, kind, bundle ID, hash, and tensor inventory before reconstructing the object tree.

The format is an internal compatibility boundary, not a stable public interchange standard. Pin ComfyUI and this repository together.

## Failure behavior

If any step fails:

1. State changes to `failed` with the error.
2. Telemetry collection stops.
3. The complete worker process group is terminated.
4. No next stage is started.
5. Handoffs are retained on failure for diagnosis; successful handoffs are removed unless `MINIMAX_H3_KEEP_HANDOFFS=1`.

## Trust boundary

The service is intended for loopback or a trusted network. It has no authentication, quota, or tenant isolation. The output endpoint serves generated MP4 files beneath one configured root. See `SECURITY.md` before exposing it through a reverse proxy.
