# Dedicated cu130 sampler runtime

## Recommendation

Use a second Python virtual environment for the DiT sampler while keeping the coordinator, Q4_K_M encoder, optional keyframe VAE, and decoder in the base environment. This does **not** add another service, model copy, ComfyUI checkout, router, or persistent GPU worker. It changes only the interpreter and environment selected for the fresh sampler child process.

```text
coordinator (base Python)
  -> encoder (base/cu128 Python) -> process exits
  -> sampler (dedicated/cu130 Python) -> process exits
  -> decoder (base/cu128 Python) -> process exits
```

The base runtime remains an immediate rollback path.

## Validated sampler pins

| Component | Version |
|---|---|
| Python | 3.12.3 |
| PyTorch | 2.11.0+cu130 |
| torchvision | 0.26.0+cu130 |
| torchaudio | 2.11.0+cu130 |
| Triton | 3.6.0 |
| comfy-kitchen | 0.2.26 |

The production-qualified path used comfy-kitchen's CUDA backend without SageAttention or forecasting. The validated cu130 backend requires an NVIDIA R580-series or newer driver; verify the actual installed driver against the selected CUDA/PyTorch/comfy-kitchen requirements before rollout.

## Empirical results

Matched 20-step, 107-frame sampler:

| Backend | Sampler wall | Exactness/quality disposition |
|---|---:|---|
| cu128 eager | 335.869 s | control |
| cu128 Triton | 168.068 s | bit-identical to eager |
| cu130 comfy-kitchen CUDA | 149.526 s | non-approximate; independent semantic gate 6/6 |

Matched 20-step, 192-frame sampler (23,131 packed tokens):

| Backend | Sampler wall | Exactness/quality disposition |
|---|---:|---|
| cu128 eager | 681.371 s | control |
| cu128 Triton | 384.251 s | bit-identical to eager |
| cu130 comfy-kitchen CUDA | 352.260 s | non-approximate; semantic gate passed |

The cu130 path follows a different floating-point trajectory from cu128 but does not introduce an approximate attention or denoising algorithm. Six adversarial prompt classes passed final semantic review. Approximate SageAttention and SageAttention-plus-forecasting experiments each passed only 5/6 and are intentionally not enabled by this repository.

A real routed 832x480, 107-frame production canary measured:

- 180.580 s coordinator end to end
- 12.564 s encoder
- 145.607 s cu130 sampler
- 22.266 s decoder/mux
- HTTP 200 through the shared router
- H.264 at 24 fps plus 32 kHz stereo AAC
- 4.458333 s media duration
- zero worker swap
- all stage workers exited

Treat these measurements as one validated 24 GB Ampere deployment, not universal vendor claims. Reproduce them on the target host with unchanged resolution, frame count, steps, sampler, scheduler, model revision, and offload flags.

## Configuration

The example environment selects two interpreters:

```bash
MINIMAX_H3_PYTHON=/opt/minimax-h3-runtime/.venv/bin/python
MINIMAX_H3_SAMPLER_PYTHON=/opt/minimax-h3-runtime/.venv-cu130/bin/python
```

If the sampler needs driver compatibility libraries, set a host-appropriate colon-separated value:

```bash
MINIMAX_H3_SAMPLER_LD_LIBRARY_PATH=/path/to/cuda/compat:/path/to/cuda/lib
```

Do not put that path into the global service environment unless every stage requires it. The coordinator prepends it only for the sampler and deduplicates inherited entries.

Sampler compiler caches are also isolated:

```bash
MINIMAX_H3_SAMPLER_TRITON_CACHE_DIR=/var/lib/minimax-h3-three-worker/cache/triton-cu130
MINIMAX_H3_SAMPLER_TORCHINDUCTOR_CACHE_DIR=/var/lib/minimax-h3-three-worker/cache/inductor-cu130
```

Run the bootstrap after loading the environment file. It creates both venvs, installs the cu128 and cu130 PyTorch families, pins comfy-kitchen, and runs the fail-closed sampler verifier.

Manual verification:

```bash
"$MINIMAX_H3_SAMPLER_PYTHON" scripts/verify-sampler-runtime.py \
  --expected-cuda 13.0 \
  --verify-torch-record
```

The verifier checks imports, CUDA availability and visible-device identity, compute capability reporting, comfy-kitchen CUDA-backend availability, and optionally the installed Torch header against the wheel's RECORD.

## Runtime evidence

During a canary, inspect `/state`. The sampler stage's `worker_command[0]` must equal `MINIMAX_H3_SAMPLER_PYTHON`; encoder, keyframe, and decoder commands must use `MINIMAX_H3_PYTHON`. Also verify the sampler PID on the selected GPU and confirm `worker_exited: true` for every stage.

The sampler log should identify:

- the expected `torch` cu130 build;
- the pinned comfy-kitchen version;
- comfy-kitchen CUDA as available;
- the selected 24 GB-class GPU.

## Rollback

Set the sampler interpreter to the base runtime and restart only the coordinator/router child after confirming no generation is active:

```bash
MINIMAX_H3_SAMPLER_PYTHON=/opt/minimax-h3-runtime/.venv/bin/python
```

The coordinator will then use the original environment for all stages and omit the dedicated sampler library/cache overrides. The bootstrap intentionally rejects identical base and sampler venv paths so it cannot overwrite the base package family; rollback does not require rerunning bootstrap. Keep both venvs until the replacement has passed a real routed generation, full FFmpeg decode, worker-exit checks, and restoration of the previous shared-GPU occupant.

## Optional lossless tuning knobs

The coordinator supports several opt-in throughput controls that preserve exactness and process isolation:

- **Reuse the cu130 venv on encoder, keyframe, and decoder stages:** Set `MINIMAX_H3_ENCODER_PYTHON`, `MINIMAX_H3_KEYFRAMES_PYTHON`, and/or `MINIMAX_H3_DECODER_PYTHON` to `MINIMAX_H3_SAMPLER_PYTHON`. Any stage pointed at the dedicated cu130 runtime automatically receives `MINIMAX_H3_SAMPLER_LD_LIBRARY_PATH` and the isolated Triton/Inductor cache paths so `comfy-kitchen` CUDA kernels are active instead of disabled on cu128. If you enable `cu130` for the encoder, re-benchmark `INT4 ConvRot` vs `Q4_K_M` on that runtime (the earlier cu128 comparison ran `convrot` with the CUDA backend disabled).
- **Tighter sampler VRAM reserve on dedicated 24 GB GPUs:** The pruned INT8 ConvRot DiT stages ~20.0 GB. On a dedicated 24 GB card (especially behind a PCIe Gen3 x4 / Thunderbolt eGPU link), lowering `MINIMAX_H3_SAMPLER_RESERVE_VRAM` from `2.0` to `1.0` keeps more DiT blocks resident and reduces synchronous DynamicVRAM paging.
- **Faster worker polling and in-process NVML telemetry:** `MINIMAX_H3_POLL_INTERVAL` defaults to `0.15` seconds (previously `1.0` s) across worker startup and workflow history polling, trimming ~3–6 s of idle sleep per video. When `nvidia-ml-py` (`pynvml`) is installed, GPU telemetry queries NVML in-process instead of forking `nvidia-smi` every 0.75 s (falling back to `nvidia-smi` automatically if NVML is unavailable).
- **cuDNN autotuning (`MINIMAX_H3_FAST_FLAGS=autotune`):** Passes `--fast autotune` to ComfyUI workers (`torch.backends.cudnn.benchmark = True`), helping the video/audio VAE convolutions.
- **Exact FlashAttention-2 (`MINIMAX_H3_USE_FLASH_ATTENTION=1`):** Passes `--use-flash-attention` to the sampler worker once a matching `flash-attn` build is installed in the sampler venv. Unlike approximate INT8 attention, FlashAttention-2 is exact BF16/FP16.
- **Experimental `torch.compile` (`MINIMAX_H3_TORCH_COMPILE=1`):** Inserts ComfyUI's `TorchCompileModel` node (`MINIMAX_H3_TORCH_COMPILE_BACKEND=inductor`) backed by the persistent `MINIMAX_H3_SAMPLER_TORCHINDUCTOR_CACHE_DIR`. Note that ComfyUI's `TorchCompileModel` calls `model.clone(disable_dynamic=True)`, so test VRAM fit at your target frame count before enabling in production.
