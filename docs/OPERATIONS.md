# Operations and troubleshooting

## Normal lifecycle

1. The coordinator starts without loading model weights.
2. A generation request acquires the global generation lock.
3. The encoder worker starts in the base runtime, writes conditioning, and exits.
4. An optional keyframe worker starts and exits.
5. The DiT worker starts in the dedicated cu130 runtime, writes a joint audio/video latent, and exits.
6. The decoder worker starts in the base runtime, creates the MP4, and exits.
7. The coordinator validates the media and returns the result.

At idle, no ComfyUI stage process should exist.

## Health and state

```bash
curl -fsS http://127.0.0.1:9396/health | python3 -m json.tool
curl -fsS http://127.0.0.1:9396/state | python3 -m json.tool
```

During a generation, state includes the worker PID, stage, command, log path, and last stage metrics. A completed stage should report `worker_exited: true`.

For the recommended split runtime, `worker_command[0]` must equal `MINIMAX_H3_SAMPLER_PYTHON` only during the sampler stage. Encoder, keyframe, and decoder commands must use `MINIMAX_H3_PYTHON`.

## Verify GPU containment

Use the same GPU selector configured for the service:

```bash
nvidia-smi -L
nvidia-smi --query-compute-apps=pid,gpu_uuid,used_memory --format=csv
```

Compare the worker PID in `/state` with the selected GPU UUID. If the host has multiple NVIDIA devices, prefer UUID binding over an index.

The child process is started with a restricted `CUDA_VISIBLE_DEVICES`; inside ComfyUI the selected device is logical device `0`.

## Verify process release

After each completed stage:

```bash
pgrep -af 'ComfyUI/main.py' || true
```

A stage process should exist only while its workflow is running. If one persists after the coordinator reports an idle/completed state, stop the coordinator and inspect the stage log before accepting more work.

## Stop the active worker

```bash
curl -fsS -X POST http://127.0.0.1:9396/free | python3 -m json.tool
```

This terminates only the currently supervised stage process group. If the coordinator itself is managed by llama-swap, use the router's model unload endpoint to stop the coordinator.

## Memory admission failures

A message such as:

```text
H3 sampler deferred: MemAvailable ... is below the ... fail-closed threshold
```

means the next worker did not start. This is intentional. Inspect:

```bash
free -h
cat /proc/meminfo | grep MemAvailable
nvidia-smi
```

Do not lower thresholds merely to make the error disappear. First measure peak worker RSS/HWM, swap, page cache, and competing workloads. If the host uses shared system memory for another accelerator, `MemAvailable` is more useful than nominal installed RAM.

## Asset failure

If `/health` reports incomplete assets:

```bash
set -a; source /etc/minimax-h3-three-worker.env; set +a
"$MINIMAX_H3_PYTHON" scripts/verify-assets.py
```

Do not rely on filenames alone. The verifier checks bytes and SHA-256 at pinned revisions.

## Worker startup failure

Open the log path reported in `/state`. Common causes:

- The pinned ComfyUI or ComfyUI-GGUF revision was not checked out.
- `MiniMaxH3-Staged` is not linked under `custom_nodes`.
- CUDA PyTorch cannot initialize with the installed NVIDIA driver.
- The configured GPU selector is invalid.
- Another process already uses the internal ComfyUI port.
- A required asset symlink could not be created.

Check:

```bash
"$MINIMAX_H3_PYTHON" -c 'import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))'
"$MINIMAX_H3_SAMPLER_PYTHON" scripts/verify-sampler-runtime.py --expected-cuda "$EXPECTED_SAMPLER_CUDA" --verify-torch-record
git -C "$MINIMAX_H3_COMFY_ROOT" rev-parse HEAD
git -C "$MINIMAX_H3_COMFY_ROOT/custom_nodes/ComfyUI-GGUF" rev-parse HEAD
```

## Handoff verification failure

A SHA-256 or inventory mismatch stops the pipeline. Preserve the job directory by setting `MINIMAX_H3_KEEP_HANDOFFS=1`, reproduce once, and inspect the manifest. Do not bypass verification to continue a render; a corrupted latent or conditioning bundle is not a safe input to the next stage.

## No MP4 or missing audio

The decoder result must resolve beneath the output directory and `ffprobe` must report both stream types. Inspect the decoder log and then:

```bash
ffprobe -v error -show_streams -show_format -of json /path/to/output.mp4
ffmpeg -v error -i /path/to/output.mp4 -f null -
```

The second command performs a complete decode check.

## Throughput expectations

Three-process isolation trades startup and disk-I/O overhead for bounded residency and deterministic release. The DiT stage normally dominates wall time. Keep comparisons like-for-like across resolution, frame count, steps, scheduler, sampler, quantization, CUDA/PyTorch versions, and offload flags.

The validated cu130 sampler lane is documented in `CU130-SAMPLER.md`. Do not promote approximate attention or forecasting solely from stream-valid output; use adversarial semantic-action gates in addition to codec and audio checks.

## Updating dependencies

Treat any ComfyUI, ComfyUI-GGUF, PyTorch, or model-asset change as an integration change:

1. Create an isolated runtime copy.
2. Run all tests.
3. Execute a low-resolution full generation.
4. Confirm all worker PIDs exit.
5. Validate both audio and video streams.
6. Record peak host/GPU memory and swap.
7. Only then update revision pins in the repository.

To roll the sampler back without changing workflows or handoffs, set `MINIMAX_H3_SAMPLER_PYTHON` to the base `MINIMAX_H3_PYTHON` path and restart the coordinator only after confirming no generation is active.

## Router coexistence

When using llama-swap, put all large occupants of the same physical GPU in one swap group. Keep this repository's example isolated from your existing roster and merge only the H3 entry. A health poll should not start a heavyweight stage; it wakes only the coordinator.

## Logs and data retention

Runtime state can contain prompts, uploaded keyframes, generated media, paths, and telemetry. Set retention appropriate to your environment. The repository ignores `input/`, `outputs/`, `handoffs/`, `logs/`, `temp/`, and `state.json`; never commit them.

### Host GPU persistence mode

Because each request spawns 3–4 short-lived ComfyUI worker processes, keeping NVIDIA persistence mode enabled on the host (`sudo nvidia-smi -pm 1` or removing `--no-persistence-mode` from `nvidia-persistenced.service`) avoids repeated driver state teardown and re-initialization between stages.
