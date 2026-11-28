from __future__ import annotations

import asyncio
import base64
import binascii
import hashlib
import io
import json
import logging
import os
import random
import shutil
import signal
import subprocess
import sys
import threading
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import httpx
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field
from PIL import Image, UnidentifiedImageError

DATA_ROOT = Path(
    os.getenv(
        "MINIMAX_H3_DATA_ROOT",
        str(Path.home() / ".local/share/minimax-h3-three-worker"),
    )
).expanduser().resolve()
RUNTIME_ROOT = Path(os.getenv("MINIMAX_H3_RUNTIME_ROOT", "/opt/minimax-h3-runtime")).expanduser().resolve()
COMFY_ROOT = Path(os.getenv("MINIMAX_H3_COMFY_ROOT", str(RUNTIME_ROOT / "ComfyUI"))).expanduser().resolve()
PYTHON = Path(os.getenv("MINIMAX_H3_PYTHON", sys.executable)).expanduser().absolute()
_sampler_python = os.getenv(
    "MINIMAX_H3_SAMPLER_PYTHON", str(RUNTIME_ROOT / ".venv-cu130/bin/python")
).strip()
SAMPLER_PYTHON = Path(_sampler_python or str(PYTHON)).expanduser().absolute()
SAMPLER_LIBRARY_PATH = os.getenv("MINIMAX_H3_SAMPLER_LD_LIBRARY_PATH", "").strip()
SAMPLER_TRITON_CACHE_DIR = Path(
    os.getenv("MINIMAX_H3_SAMPLER_TRITON_CACHE_DIR", str(DATA_ROOT / "cache/triton-sampler"))
).expanduser().resolve()
SAMPLER_TORCHINDUCTOR_CACHE_DIR = Path(
    os.getenv("MINIMAX_H3_SAMPLER_TORCHINDUCTOR_CACHE_DIR", str(DATA_ROOT / "cache/inductor-sampler"))
).expanduser().resolve()
ASSET_ROOT = Path(os.getenv("MINIMAX_H3_ASSET_ROOT", "/opt/minimax-h3-models")).expanduser().resolve()
GPU_SELECTOR = os.getenv("MINIMAX_H3_CUDA_VISIBLE_DEVICES", "0").strip() or "0"
ROOT = DATA_ROOT
INPUT_DIR = DATA_ROOT / "input"
OUTPUT_DIR = DATA_ROOT / "outputs"
TEMP_DIR = DATA_ROOT / "temp"
LOG_DIR = DATA_ROOT / "logs"
HANDOFF_DIR = DATA_ROOT / "handoffs"
STATE_FILE = DATA_ROOT / "state.json"
ENCODER_SELECTION_FILE = Path(
    os.getenv("MINIMAX_H3_ENCODER_SELECTION_FILE", str(DATA_ROOT / "encoder-selection.json"))
).expanduser().resolve()
COMFY_PORT = int(os.getenv("MINIMAX_H3_COMFY_PORT", "9497"))
MODEL_ID = "minimax-h3-fl2va"
MODEL_REVISION = "8934a2f90cb410a3b430ecce81c1791cd92377ff"
Q4_ENCODER_REVISION = "d455f3ef499c708e2dc14366027a485533fe60c9"
CONVROT_ENCODER_REVISION = MODEL_REVISION
COMFY_REVISION = "14b05228cef127ce529bc0c08660770d4af3e9a8"
COMFY_GGUF_REVISION = "6ea2651e7df66d7585f6ffee804b20e92fb38b8a"
STAGED_NODE_SCHEMA = 1
MODEL_FILE = "minimax_h3_fl2va_pruned_int8_convrot.safetensors"
Q4_TEXT_ENCODER_FILE = "qwen3vl_32b_minimax_h3-Q4_K_M.gguf"
CONVROT_TEXT_ENCODER_FILE = "qwen3vl_32b_minimax_h3_int4_convrot.safetensors"
VIDEO_VAE_FILE = "minimax_h3_video_vae_fp16.safetensors"
AUDIO_VAE_FILE = "minimax_h3_audio_vae_fp32.safetensors"
MAX_PIXELS = 768 * 1344
MAX_IMAGE_BYTES = int(os.getenv("MINIMAX_H3_MAX_IMAGE_BYTES", str(50 * 1024 * 1024)))
MAX_REFERENCE_PIXELS = int(os.getenv("MINIMAX_H3_MAX_REFERENCE_PIXELS", str(64 * 1024 * 1024)))
GENERATION_TIMEOUT = float(os.getenv("MINIMAX_H3_GENERATION_TIMEOUT", "10800"))
STARTUP_TIMEOUT = float(os.getenv("MINIMAX_H3_STARTUP_TIMEOUT", "180"))

EXPECTED_ASSETS = {
    MODEL_FILE: 20_970_379_688,
    Q4_TEXT_ENCODER_FILE: 14_576_977_960,
    CONVROT_TEXT_ENCODER_FILE: 14_952_506_709,
    VIDEO_VAE_FILE: 5_207_808_557,
    AUDIO_VAE_FILE: 605_254_869,
}
ASSET_SHA256 = {
    MODEL_FILE: "f07a54277ca85b59e5243a924fb5c54d79768f820fc4155c1b614b6f613e9dbf",
    Q4_TEXT_ENCODER_FILE: "ccfaa8d786cafce211cb4cd3ab69b64a5240f124eb237d62c0178e58d3ba5121",
    CONVROT_TEXT_ENCODER_FILE: "f0af0c74d56f615b72a1c7c745a5fb4e218b1c73f08f5031b25148e5479d100a",
    VIDEO_VAE_FILE: "88539d729fd7e9f9de765498428cd8e9152b8420317ec0e7542a362fffb7e0e1",
    AUDIO_VAE_FILE: "83043bf3afccf4cab4d7e114f6e04607e9687bef16930a2f6088d721a893d3c4",
}

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("minimax-h3-api")

_worker_process: subprocess.Popen[bytes] | None = None
_worker_log_handle = None
_worker_stage: str | None = None
_process_lock = threading.RLock()
_generation_lock = threading.Lock()
_asset_hash_lock = threading.Lock()
_asset_hash_cache: dict[str, dict[str, Any]] = {}


class VideoGenerationRequest(BaseModel):
    model: str = MODEL_ID
    prompt: str = Field(min_length=1, max_length=50_000)
    size: str = "832x480"
    duration: float = Field(default=4.0, ge=4.0, le=15.0)
    steps: int = Field(default=20, ge=1, le=80)
    seed: int = -1
    scheduler: str = "simple"
    sampler: str = "res_multistep"
    shift_video: float = Field(default=12.0, gt=0.0, le=100.0)
    shift_audio: float = Field(default=3.0, gt=0.0, le=100.0)
    filename_prefix: str = "minimax_h3"
    first_image_b64: str | None = None
    last_image_b64: str | None = None


def _asset_map() -> dict[str, Path]:
    return {
        MODEL_FILE: ASSET_ROOT / "MiniMax_H3_FL2VA_pruned_int8_convrot.safetensors",
        Q4_TEXT_ENCODER_FILE: ASSET_ROOT / "text_encoders/qwen3vl_32b_minimax_h3-Q4_K_M.gguf",
        CONVROT_TEXT_ENCODER_FILE: ASSET_ROOT / "text_encoders/qwen3vl_32b_minimax_h3_int4_convrot.safetensors",
        VIDEO_VAE_FILE: ASSET_ROOT / "vae/minimax_h3_video_vae_fp16.safetensors",
        AUDIO_VAE_FILE: ASSET_ROOT / "vae/minimax_h3_audio_vae_fp32.safetensors",
    }


def _sha256_path(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _refresh_asset_hash_cache() -> dict[str, dict[str, Any]]:
    global _asset_hash_cache
    refreshed: dict[str, dict[str, Any]] = {}
    with _asset_hash_lock:
        for name, path in _asset_map().items():
            if not path.is_file():
                refreshed[name] = {"ok": False, "error": "missing"}
                continue
            try:
                before = path.stat()
                actual_sha256 = _sha256_path(path)
                after = path.stat()
                stable = (
                    before.st_size == after.st_size
                    and before.st_mtime_ns == after.st_mtime_ns
                )
                refreshed[name] = {
                    "ok": stable and actual_sha256 == ASSET_SHA256[name],
                    "actual_sha256": actual_sha256,
                    "size": after.st_size,
                    "mtime_ns": after.st_mtime_ns,
                    "stable_during_hash": stable,
                }
            except OSError as exc:
                refreshed[name] = {"ok": False, "error": str(exc)}
        _asset_hash_cache = refreshed
        return dict(refreshed)


def _asset_status() -> dict[str, Any]:
    if not _asset_hash_cache:
        _refresh_asset_hash_cache()
    marker = ASSET_ROOT / ".download-complete-fl2va-hybrid"
    verification = ASSET_ROOT / "verification.json"
    try:
        verification_data = json.loads(verification.read_text())
        manifest_files = verification_data.get("files", {})
        if not isinstance(manifest_files, dict):
            manifest_files = {}
    except (OSError, json.JSONDecodeError, AttributeError):
        verification_data = {}
        manifest_files = {}

    files: dict[str, Any] = {}
    required_names = {MODEL_FILE, Q4_TEXT_ENCODER_FILE, VIDEO_VAE_FILE, AUDIO_VAE_FILE}
    required_ok = marker.is_file() and verification.is_file() and verification_data.get("ok") is True
    for name, path in _asset_map().items():
        stat = path.stat() if path.is_file() else None
        size = stat.st_size if stat else None
        size_ok = size == EXPECTED_ASSETS[name]
        relative = path.relative_to(ASSET_ROOT).as_posix()
        record = manifest_files.get(name) or manifest_files.get(relative) or {}
        if not isinstance(record, dict):
            record = {}
        hash_record = _asset_hash_cache.get(name) or {}
        direct_hash_ok = (
            hash_record.get("ok") is True
            and stat is not None
            and hash_record.get("size") == stat.st_size
            and hash_record.get("mtime_ns") == stat.st_mtime_ns
            and hash_record.get("actual_sha256") == ASSET_SHA256[name]
        )
        recorded_mtime = record.get("mtime_ns")
        verification_ok = (
            record.get("ok") is True
            and record.get("actual_bytes", record.get("actual_size")) == EXPECTED_ASSETS[name]
            and record.get("actual_sha256") == ASSET_SHA256[name]
            and record.get("relative", relative) == relative
            and (recorded_mtime is None or (stat is not None and recorded_mtime == stat.st_mtime_ns))
        )
        if name in required_names:
            required_ok = required_ok and size_ok and verification_ok and direct_hash_ok
        files[name] = {
            "path": str(path),
            "required": name in required_names,
            "expected_bytes": EXPECTED_ASSETS[name],
            "actual_bytes": size,
            "expected_sha256": ASSET_SHA256[name],
            "actual_sha256": hash_record.get("actual_sha256"),
            "size_ok": size_ok,
            "verification_ok": verification_ok,
            "direct_hash_ok": direct_hash_ok,
        }
    files[CONVROT_TEXT_ENCODER_FILE]["available_for_benchmark"] = (
        files[CONVROT_TEXT_ENCODER_FILE]["verification_ok"]
        and files[CONVROT_TEXT_ENCODER_FILE]["direct_hash_ok"]
    )
    return {
        "ok": required_ok,
        "files": files,
        "completion_marker": str(marker),
        "completion_marker_present": marker.is_file(),
        "verification": str(verification),
        "verification_present": verification.is_file(),
        "verification_valid": verification_data.get("ok") is True,
    }


def _selected_encoder() -> str:
    override = os.getenv("MINIMAX_H3_ENCODER", "").strip().lower()
    if override in {"q4_k_m", "convrot"}:
        selected = override
    else:
        selected = "q4_k_m"
        try:
            data = json.loads(ENCODER_SELECTION_FILE.read_text())
            candidate = str(data.get("selected") or "").lower()
            if candidate in {"q4_k_m", "convrot"}:
                selected = candidate
        except (OSError, json.JSONDecodeError):
            pass
    if selected == "convrot" and not _asset_status()["files"][CONVROT_TEXT_ENCODER_FILE][
        "available_for_benchmark"
    ]:
        return "q4_k_m"
    return selected


def _encoder_metadata(encoder: str) -> dict[str, str]:
    if encoder == "convrot":
        return {
            "kind": "convrot",
            "file": CONVROT_TEXT_ENCODER_FILE,
            "revision": CONVROT_ENCODER_REVISION,
            "sha256": ASSET_SHA256[CONVROT_TEXT_ENCODER_FILE],
            "quantization": "INT4 ConvRot safetensors",
        }
    if encoder != "q4_k_m":
        raise ValueError(f"unsupported encoder selection: {encoder}")
    return {
        "kind": "q4_k_m",
        "file": Q4_TEXT_ENCODER_FILE,
        "revision": Q4_ENCODER_REVISION,
        "sha256": ASSET_SHA256[Q4_TEXT_ENCODER_FILE],
        "quantization": "Q4_K_M GGUF (INT4-class mixed quantization)",
    }


def _prepare_directories_and_links() -> None:
    for directory in (ROOT, INPUT_DIR, OUTPUT_DIR, TEMP_DIR, LOG_DIR, HANDOFF_DIR):
        directory.mkdir(parents=True, exist_ok=True)
    model_dirs = {
        MODEL_FILE: COMFY_ROOT / "models/diffusion_models",
        Q4_TEXT_ENCODER_FILE: COMFY_ROOT / "models/text_encoders",
        CONVROT_TEXT_ENCODER_FILE: COMFY_ROOT / "models/text_encoders",
        VIDEO_VAE_FILE: COMFY_ROOT / "models/vae",
        AUDIO_VAE_FILE: COMFY_ROOT / "models/vae",
    }
    for name, source in _asset_map().items():
        if not source.is_file():
            continue
        target_dir = model_dirs[name]
        target_dir.mkdir(parents=True, exist_ok=True)
        target = target_dir / name
        if target.is_symlink() and target.resolve(strict=False) == source:
            continue
        if target.exists() or target.is_symlink():
            target.unlink()
        target.symlink_to(source)


def _env_flag(name: str, default: bool = False) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _poll_interval() -> float:
    try:
        return max(0.05, float(os.getenv("MINIMAX_H3_POLL_INTERVAL", "0.15")))
    except ValueError:
        return 0.15


def _worker_python(stage: str) -> Path:
    if stage == "sampler":
        return SAMPLER_PYTHON
    override = os.getenv(f"MINIMAX_H3_{stage.upper()}_PYTHON", "").strip()
    if override:
        return Path(override).expanduser().absolute()
    return PYTHON


def _uses_dedicated_sampler_runtime(stage: str) -> bool:
    if SAMPLER_PYTHON == PYTHON:
        return False
    selected = _worker_python(stage)
    return selected == SAMPLER_PYTHON or (
        stage != "sampler" and selected != PYTHON and "cu130" in str(selected)
    )


def _worker_environment(stage: str) -> dict[str, str]:
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = GPU_SELECTOR
    env["PYTHONUNBUFFERED"] = "1"
    env["MINIMAX_H3_HANDOFF_DIR"] = str(HANDOFF_DIR)
    env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    if _uses_dedicated_sampler_runtime(stage):
        library_paths: list[str] = []
        for value in (SAMPLER_LIBRARY_PATH, env.get("LD_LIBRARY_PATH", "")):
            for path in value.split(":"):
                if path and path not in library_paths:
                    library_paths.append(path)
        if library_paths:
            env["LD_LIBRARY_PATH"] = ":".join(library_paths)
        env["TRITON_CACHE_DIR"] = str(SAMPLER_TRITON_CACHE_DIR)
        env["TORCHINDUCTOR_CACHE_DIR"] = str(SAMPLER_TORCHINDUCTOR_CACHE_DIR)
    else:
        env.pop("TRITON_CACHE_DIR", None)
        env.pop("TORCHINDUCTOR_CACHE_DIR", None)
    return env


def _comfy_command(stage: str, port: int = COMFY_PORT) -> list[str]:
    if stage not in {"encoder", "keyframes", "sampler", "decoder"}:
        raise ValueError(f"unsupported H3 worker stage: {stage}")
    command = [
        str(_worker_python(stage)),
        str(COMFY_ROOT / "main.py"),
        "--listen",
        "127.0.0.1",
        "--port",
        str(port),
        "--cuda-device",
        "0",
        "--disable-auto-launch",
        "--disable-api-nodes",
        "--whitelist-custom-nodes",
        "ComfyUI-GGUF",
        "MiniMaxH3-Staged",
        "--disable-metadata",
        "--preview-method",
        "none",
        "--cache-none",
        "--disable-pinned-memory",
        "--disable-async-offload",
    ]
    if stage == "encoder":
        # gpu-only prevents encoder offload; explicit DynamicVRAM initializes Comfy's
        # AIMDO mmap reader required by the repository's padded ConvRot safetensors.
        command.extend(["--gpu-only", "--enable-dynamic-vram"])
    else:
        command.extend(
            [
                "--enable-dynamic-vram",
                "--fast-disk",
                "--reserve-vram",
                os.getenv(f"MINIMAX_H3_{stage.upper()}_RESERVE_VRAM", "2.0" if stage == "sampler" else "1.0"),
            ]
        )
    fast_flags = [tok for tok in os.getenv("MINIMAX_H3_FAST_FLAGS", "").split() if tok]
    if fast_flags:
        command.extend(["--fast", *fast_flags])
    if stage == "sampler" and _env_flag("MINIMAX_H3_USE_FLASH_ATTENTION", False):
        command.append("--use-flash-attention")
    command.extend(
        [
            "--base-directory",
            str(COMFY_ROOT),
            "--models-directory",
            str(COMFY_ROOT / "models"),
            "--input-directory",
            str(INPUT_DIR),
            "--output-directory",
            str(OUTPUT_DIR),
            "--temp-directory",
            str(TEMP_DIR),
        ]
    )
    return command


def _comfy_url(port: int = COMFY_PORT) -> str:
    return f"http://127.0.0.1:{port}"


def _comfy_is_ready(port: int = COMFY_PORT, timeout: float = 2.0) -> bool:
    try:
        response = httpx.get(f"{_comfy_url(port)}/system_stats", timeout=timeout)
        return response.status_code == 200
    except Exception:
        return False


def _write_state(**updates: Any) -> None:
    state: dict[str, Any] = {}
    try:
        if STATE_FILE.is_file():
            state = json.loads(STATE_FILE.read_text())
    except (OSError, json.JSONDecodeError):
        state = {}
    state.update(updates)
    state["updated_at"] = time.time()
    temporary = STATE_FILE.with_suffix(".tmp")
    temporary.write_text(json.dumps(state, indent=2) + "\n")
    temporary.replace(STATE_FILE)


def _mem_available_gib() -> float:
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) / 1024 / 1024
    raise RuntimeError("MemAvailable missing from /proc/meminfo")


def _gtt_used_gib() -> float:
    used = 0
    for path in Path("/sys/class/drm").glob("card*/device/mem_info_gtt_used"):
        try:
            used += int(path.read_text().strip())
        except (OSError, ValueError):
            continue
    return used / 2**30


_NVML_READY: bool | None = None
_NVML_LOCK = threading.Lock()


def _nvidia_memory_nvml(selector: str) -> list[dict[str, Any]] | None:
    global _NVML_READY
    if _NVML_READY is False:
        return None
    try:
        import pynvml  # type: ignore[import-not-found]

        with _NVML_LOCK:
            if _NVML_READY is None:
                pynvml.nvmlInit()
                _NVML_READY = True
            if selector.isdigit():
                handle = pynvml.nvmlDeviceGetHandleByIndex(int(selector))
            else:
                handle = pynvml.nvmlDeviceGetHandleByUUID(selector)
            name = pynvml.nvmlDeviceGetName(handle)
            if isinstance(name, bytes):
                name = name.decode("utf-8", errors="replace")
            gpu_uuid = pynvml.nvmlDeviceGetUUID(handle)
            if isinstance(gpu_uuid, bytes):
                gpu_uuid = gpu_uuid.decode("utf-8", errors="replace")
            mem = pynvml.nvmlDeviceGetMemoryInfo(handle)
            util = pynvml.nvmlDeviceGetUtilizationRates(handle)
            return [
                {
                    "selector": selector,
                    "name": name,
                    "uuid": gpu_uuid,
                    "memory_total_mib": int(mem.total // (1024 * 1024)),
                    "memory_used_mib": int(mem.used // (1024 * 1024)),
                    "memory_free_mib": int(mem.free // (1024 * 1024)),
                    "utilization_percent": int(util.gpu),
                }
            ]
    except Exception:
        with _NVML_LOCK:
            _NVML_READY = False
        return None


def _nvidia_memory() -> list[dict[str, Any]]:
    # Query the same physical GPU selected for the child process. A UUID is safer
    # than an index on hosts whose PCI enumeration can change across reboots.
    selector = GPU_SELECTOR.split(",", 1)[0].strip()
    nvml_rows = _nvidia_memory_nvml(selector)
    if nvml_rows is not None:
        return nvml_rows
    result = subprocess.run(
        [
            "nvidia-smi",
            "--id",
            selector,
            "--query-gpu=name,uuid,memory.total,memory.used,memory.free,utilization.gpu",
            "--format=csv,noheader,nounits",
        ],
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    rows = []
    if result.returncode == 0:
        for line in result.stdout.splitlines():
            fields = [field.strip() for field in line.split(",")]
            if len(fields) == 6:
                rows.append(
                    {
                        "selector": selector,
                        "name": fields[0],
                        "uuid": fields[1],
                        "memory_total_mib": int(fields[2]),
                        "memory_used_mib": int(fields[3]),
                        "memory_free_mib": int(fields[4]),
                        "utilization_percent": int(fields[5]),
                    }
                )
    return rows


def _telemetry() -> dict[str, Any]:
    return {
        "timestamp": time.time(),
        "mem_available_gib": round(_mem_available_gib(), 3),
        "gtt_used_gib": round(_gtt_used_gib(), 3),
        "nvidia": _nvidia_memory(),
    }


def _process_memory_gib(pid: int) -> dict[str, float]:
    values = {"rss_gib": 0.0, "hwm_gib": 0.0, "swap_gib": 0.0}
    try:
        for line in Path(f"/proc/{pid}/status").read_text().splitlines():
            key, _, rest = line.partition(":")
            if key == "VmRSS":
                values["rss_gib"] = int(rest.strip().split()[0]) / 1024 / 1024
            elif key == "VmHWM":
                values["hwm_gib"] = int(rest.strip().split()[0]) / 1024 / 1024
            elif key == "VmSwap":
                values["swap_gib"] = int(rest.strip().split()[0]) / 1024 / 1024
    except (FileNotFoundError, ProcessLookupError):
        pass
    return values


def _monitor_worker(pid: int, stop_event: threading.Event, samples: list[dict[str, Any]]) -> None:
    while not stop_event.is_set():
        snapshot = _telemetry()
        snapshot["worker"] = _process_memory_gib(pid)
        samples.append(snapshot)
        stop_event.wait(0.75)


def _summarize_worker_samples(samples: list[dict[str, Any]]) -> dict[str, Any]:
    if not samples:
        return {"sample_count": 0}
    selected_gpu_used = [
        gpu["memory_used_mib"]
        for sample in samples
        for gpu in sample.get("nvidia", [])
    ]
    return {
        "sample_count": len(samples),
        "peak_worker_rss_gib": round(max(sample["worker"]["rss_gib"] for sample in samples), 3),
        "peak_worker_hwm_gib": round(max(sample["worker"]["hwm_gib"] for sample in samples), 3),
        "peak_worker_swap_gib": round(max(sample["worker"]["swap_gib"] for sample in samples), 3),
        "minimum_mem_available_gib": round(min(sample["mem_available_gib"] for sample in samples), 3),
        "maximum_gtt_used_gib": round(max(sample["gtt_used_gib"] for sample in samples), 3),
        "peak_selected_cuda_memory_used_mib": max(selected_gpu_used) if selected_gpu_used else None,
    }


def _preflight(stage: str) -> dict[str, Any]:
    defaults = {"encoder": 20.0, "keyframes": 12.0, "sampler": 24.0, "decoder": 12.0}
    required = float(os.getenv(f"MINIMAX_H3_{stage.upper()}_MIN_MEM_AVAILABLE_GIB", str(defaults[stage])))
    snapshot = _telemetry()
    if snapshot["mem_available_gib"] < required:
        raise RuntimeError(
            f"H3 {stage} deferred: MemAvailable {snapshot['mem_available_gib']:.2f} GiB is below "
            f"the {required:.2f} GiB fail-closed threshold; AMD GTT currently uses "
            f"{snapshot['gtt_used_gib']:.2f} GiB"
        )
    snapshot["required_mem_available_gib"] = required
    return snapshot


def _start_worker(stage: str, job_id: str) -> tuple[int, Path, list[str]]:
    global _worker_process, _worker_log_handle, _worker_stage
    with _process_lock:
        _stop_worker()
        if not _asset_status()["ok"]:
            raise RuntimeError("MiniMax H3 required assets are incomplete or unverified")
        _prepare_directories_and_links()
        _preflight(stage)
        log_path = LOG_DIR / f"{job_id}-{stage}-comfy.log"
        _worker_log_handle = log_path.open("ab", buffering=0)
        command = _comfy_command(stage, COMFY_PORT)
        worker_python = Path(command[0])
        if not worker_python.is_file():
            raise RuntimeError(f"H3 {stage} worker Python is missing: {worker_python}")
        if _uses_dedicated_sampler_runtime(stage):
            SAMPLER_TRITON_CACHE_DIR.mkdir(parents=True, exist_ok=True)
            SAMPLER_TORCHINDUCTOR_CACHE_DIR.mkdir(parents=True, exist_ok=True)
        env = _worker_environment(stage)
        logger.info("starting H3 %s worker: %s", stage, command)
        _worker_process = subprocess.Popen(
            command,
            cwd=str(COMFY_ROOT),
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=_worker_log_handle,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        _worker_stage = stage
        deadline = time.monotonic() + STARTUP_TIMEOUT
        while time.monotonic() < deadline:
            if _worker_process.poll() is not None:
                raise RuntimeError(
                    f"H3 {stage} worker exited during startup with code {_worker_process.returncode}; see {log_path}"
                )
            if _comfy_is_ready(COMFY_PORT):
                return _worker_process.pid, log_path, command
            time.sleep(_poll_interval())
        raise RuntimeError(f"timed out waiting for H3 {stage} worker; see {log_path}")


def _stop_worker() -> None:
    global _worker_process, _worker_log_handle, _worker_stage
    with _process_lock:
        process = _worker_process
        if process is not None and process.poll() is None:
            try:
                os.killpg(process.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                process.wait(timeout=45)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                process.wait(timeout=15)
        _worker_process = None
        _worker_stage = None
        if _worker_log_handle is not None:
            _worker_log_handle.close()
            _worker_log_handle = None


def _submit_and_wait(workflow: dict[str, Any], job_id: str, stage: str) -> dict[str, Any]:
    base = _comfy_url(COMFY_PORT)
    response = httpx.post(
        f"{base}/prompt",
        json={"prompt": workflow, "client_id": f"minimax-h3-{stage}-{job_id}"},
        timeout=60,
    )
    if response.status_code != 200:
        raise RuntimeError(f"H3 {stage} submission returned HTTP {response.status_code}: {response.text[:4000]}")
    submission = response.json()
    prompt_id = submission.get("prompt_id")
    if not prompt_id:
        raise RuntimeError(f"H3 {stage} worker did not return prompt_id: {submission}")
    _write_state(stage=stage, prompt_id=prompt_id)
    deadline = time.monotonic() + GENERATION_TIMEOUT
    while time.monotonic() < deadline:
        if _worker_process is None or _worker_process.poll() is not None:
            raise RuntimeError(f"H3 {stage} worker exited while its workflow was running")
        history_response = httpx.get(f"{base}/history/{prompt_id}", timeout=30)
        if history_response.status_code == 200:
            entry = history_response.json().get(prompt_id)
            if entry:
                status = entry.get("status", {})
                if status.get("status_str") == "error":
                    raise RuntimeError(f"H3 {stage} workflow failed: {str(status)[:6000]}")
                if status.get("completed") or entry.get("outputs"):
                    return entry
        time.sleep(_poll_interval())
    raise TimeoutError(f"H3 {stage} workflow exceeded {GENERATION_TIMEOUT:.0f} seconds")


def _verify_handoff(job_id: str, kind: str) -> dict[str, Any]:
    directory = (HANDOFF_DIR / job_id).resolve()
    directory.relative_to(HANDOFF_DIR.resolve())
    manifest_path = directory / f"{kind}.json"
    if not manifest_path.is_file():
        raise RuntimeError(f"H3 {kind} handoff manifest is missing for {job_id}")
    manifest = json.loads(manifest_path.read_text())
    if manifest.get("schema") != STAGED_NODE_SCHEMA or manifest.get("kind") != kind or manifest.get("bundle_id") != job_id:
        raise RuntimeError(f"H3 {kind} handoff identity/schema mismatch: {manifest}")
    tensor_file = manifest.get("tensor_file")
    expected_tensor_file = f"{kind}.safetensors"
    if tensor_file != expected_tensor_file or Path(str(tensor_file)).name != tensor_file:
        raise RuntimeError(
            f"H3 {kind} handoff tensor filename mismatch: expected {expected_tensor_file!r}"
        )
    tensor_path = (directory / tensor_file).resolve()
    try:
        tensor_path.relative_to(directory)
    except ValueError as exc:
        raise RuntimeError(f"H3 {kind} handoff tensor path escapes its bundle") from exc
    if not tensor_path.is_file():
        raise RuntimeError(f"H3 {kind} handoff tensor file is missing")
    actual = _sha256_path(tensor_path)
    if actual != manifest.get("sha256"):
        raise RuntimeError(f"H3 {kind} handoff SHA-256 mismatch")
    return {
        "manifest": str(manifest_path),
        "tensors": str(tensor_path),
        "bytes": tensor_path.stat().st_size,
        "sha256": actual,
        "tensor_count": manifest.get("tensor_count"),
        "metadata": manifest.get("metadata") or {},
    }


def _run_stage(stage: str, workflow: dict[str, Any], job_id: str, verify_kind: str | None = None) -> tuple[dict[str, Any], dict[str, Any]]:
    before = _preflight(stage)
    started = time.time()
    pid = None
    log_path = None
    command: list[str] | None = None
    history: dict[str, Any] | None = None
    handoff: dict[str, Any] | None = None
    samples: list[dict[str, Any]] = []
    monitor_stop = threading.Event()
    monitor_thread: threading.Thread | None = None
    try:
        pid, log_path, command = _start_worker(stage, job_id)
        _write_state(
            stage=stage,
            worker_pid=pid,
            worker_stage=stage,
            worker_log=str(log_path),
            worker_command=command,
        )
        monitor_thread = threading.Thread(
            target=_monitor_worker,
            args=(pid, monitor_stop, samples),
            name=f"h3-{stage}-telemetry",
            daemon=True,
        )
        monitor_thread.start()
        history = _submit_and_wait(workflow, job_id, stage)
        handoff = _verify_handoff(job_id, verify_kind) if verify_kind else None
    finally:
        monitor_stop.set()
        if monitor_thread is not None:
            monitor_thread.join(timeout=5)
        _stop_worker()
    after = _telemetry()
    metric = {
        "stage": stage,
        "elapsed_seconds": time.time() - started,
        "worker_pid": pid,
        "worker_log": str(log_path) if log_path else None,
        "worker_command": command,
        "before": before,
        "after": after,
        "peak": _summarize_worker_samples(samples),
        "handoff": handoff,
        "worker_exited": _worker_process is None,
    }
    _write_state(stage_last=metric, worker_pid=None, worker_stage=None)
    if history is None:
        raise RuntimeError(f"H3 {stage} completed without history")
    return history, metric


def _parse_size(size: str) -> tuple[int, int]:
    try:
        width_text, height_text = size.lower().split("x", 1)
        width, height = int(width_text), int(height_text)
    except (AttributeError, ValueError) as exc:
        raise ValueError("size must use WIDTHxHEIGHT, for example 832x480") from exc
    if width < 256 or height < 256:
        raise ValueError("width and height must each be at least 256")
    if width % 32 or height % 32:
        raise ValueError("width and height must each be multiples of 32")
    if width * height > MAX_PIXELS:
        raise ValueError(f"requested canvas exceeds the H3 native {MAX_PIXELS}-pixel cap")
    return width, height


def _frame_count(duration: float) -> int:
    frames = max(5, round(duration * 24))
    return frames + (5 - (frames % 17)) % 17


def _safe_prefix(value: str) -> str:
    cleaned = "".join(character if character.isalnum() or character in "-_" else "_" for character in value)
    return cleaned.strip("_")[:64] or "minimax_h3"


def _validated_image_suffix(data: bytes, role: str) -> str:
    try:
        with Image.open(io.BytesIO(data)) as image:
            image_format = str(image.format or "").upper()
            width, height = image.size
            if image_format not in {"PNG", "JPEG", "WEBP"}:
                raise ValueError(f"{role} is not a recognized PNG, JPEG, or WebP image")
            if width < 1 or height < 1 or width * height > MAX_REFERENCE_PIXELS:
                raise ValueError(
                    f"{role} exceeds the {MAX_REFERENCE_PIXELS}-pixel reference-image cap"
                )
            image.verify()
    except ValueError:
        raise
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as exc:
        raise ValueError(f"{role} is not a valid PNG, JPEG, or WebP image") from exc
    return {"PNG": ".png", "JPEG": ".jpg", "WEBP": ".webp"}[image_format]


def _decode_image(value: str, job_id: str, role: str) -> str:
    raw = value.strip()
    if raw.startswith("data:"):
        _, separator, raw = raw.partition(",")
        if not separator:
            raise ValueError(f"invalid {role} data URL")
    if len(raw) > ((MAX_IMAGE_BYTES + 2) // 3) * 4 + 32:
        raise ValueError(f"{role} exceeds the {MAX_IMAGE_BYTES // (1024 * 1024)} MiB cap")
    try:
        data = base64.b64decode(raw, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise ValueError(f"{role} must be base64 image bytes or a base64 data URL") from exc
    if not data:
        raise ValueError(f"{role} decoded to an empty file")
    if len(data) > MAX_IMAGE_BYTES:
        raise ValueError(f"{role} exceeds the {MAX_IMAGE_BYTES // (1024 * 1024)} MiB cap")
    suffix = _validated_image_suffix(data, role)
    filename = f"{job_id}_{role}{suffix}"
    (INPUT_DIR / filename).write_bytes(data)
    return filename


def _copy_upload(data: bytes, original_name: str | None, job_id: str, role: str) -> str:
    if not data:
        raise ValueError(f"{role} upload is empty")
    if len(data) > MAX_IMAGE_BYTES:
        raise ValueError(f"{role} exceeds the {MAX_IMAGE_BYTES // (1024 * 1024)} MiB cap")
    suffix = _validated_image_suffix(data, role)
    filename = f"{job_id}_{role}{suffix}"
    (INPUT_DIR / filename).write_bytes(data)
    return filename


def _handoff_metadata(request: VideoGenerationRequest, job_id: str, stage: str, **extra: Any) -> str:
    width, height = _parse_size(request.size)
    metadata = {
        "job_id": job_id,
        "stage": stage,
        "model_id": MODEL_ID,
        "model_revision": MODEL_REVISION,
        "comfy_revision": COMFY_REVISION,
        "width": width,
        "height": height,
        "frames": _frame_count(request.duration),
        **extra,
    }
    return json.dumps(metadata, sort_keys=True)


def _build_encoder_workflow(
    request: VideoGenerationRequest,
    job_id: str,
    encoder: str | None = None,
    first_image: str | None = None,
    last_image: str | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    width, height = _parse_size(request.size)
    selected = encoder or _selected_encoder()
    info = _encoder_metadata(selected)
    loader = (
        {"class_type": "CLIPLoader", "inputs": {"clip_name": info["file"], "type": "minimax"}}
        if selected == "convrot"
        else {"class_type": "CLIPLoaderGGUF", "inputs": {"clip_name": info["file"], "type": "minimax"}}
    )
    workflow: dict[str, Any] = {
        "1": loader,
        "2": {
            "class_type": "H3StageEncodePrompt",
            "inputs": {"clip": ["1", 0], "prompt": request.prompt, "width": width, "height": height},
        },
        "3": {
            "class_type": "H3SaveConditioning",
            "inputs": {
                "conditioning": ["2", 0],
                "bundle_id": job_id,
                "metadata_json": _handoff_metadata(request, job_id, "encoder", encoder=info),
            },
        },
    }
    if first_image:
        workflow["20"] = {"class_type": "LoadImage", "inputs": {"image": first_image}}
        workflow["2"]["inputs"]["first_frame"] = ["20", 0]
    if last_image:
        workflow["21"] = {"class_type": "LoadImage", "inputs": {"image": last_image}}
        workflow["2"]["inputs"]["last_frame"] = ["21", 0]
    return workflow, {"encoder": info, "width": width, "height": height}


def _build_keyframe_workflow(
    request: VideoGenerationRequest,
    job_id: str,
    first_image: str | None,
    last_image: str | None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    if not first_image and not last_image:
        raise ValueError("keyframe worker requires first_image or last_image")
    width, height = _parse_size(request.size)
    frames = _frame_count(request.duration)
    workflow: dict[str, Any] = {
        "1": {"class_type": "H3LoadConditioning", "inputs": {"bundle_id": job_id}},
        "2": {"class_type": "VAELoader", "inputs": {"vae_name": VIDEO_VAE_FILE}},
        "3": {
            "class_type": "H3StageAddKeyframes",
            "inputs": {
                "conditioning": ["1", 0],
                "vae": ["2", 0],
                "width": width,
                "height": height,
                "length": frames,
            },
        },
        "4": {
            "class_type": "H3SaveConditioning",
            "inputs": {
                "conditioning": ["3", 0],
                "bundle_id": job_id,
                "metadata_json": _handoff_metadata(request, job_id, "keyframes"),
            },
        },
    }
    if first_image:
        workflow["20"] = {"class_type": "LoadImage", "inputs": {"image": first_image}}
        workflow["3"]["inputs"]["first_frame"] = ["20", 0]
    if last_image:
        workflow["21"] = {"class_type": "LoadImage", "inputs": {"image": last_image}}
        workflow["3"]["inputs"]["last_frame"] = ["21", 0]
    return workflow, {"first_image": first_image, "last_image": last_image}


def _build_sampler_workflow(
    request: VideoGenerationRequest,
    job_id: str,
    seed: int,
) -> tuple[dict[str, Any], dict[str, Any]]:
    width, height = _parse_size(request.size)
    frames = _frame_count(request.duration)
    workflow: dict[str, Any] = {
        "1": {"class_type": "UNETLoader", "inputs": {"unet_name": MODEL_FILE, "weight_dtype": "default"}},
        "2": {
            "class_type": "MiniMaxH3SigmaShift",
            "inputs": {"model": ["1", 0], "shift_video": request.shift_video, "shift_audio": request.shift_audio},
        },
        "3": {"class_type": "H3LoadConditioning", "inputs": {"bundle_id": job_id}},
        "4": {
            "class_type": "EmptyMiniMaxH3LatentAV",
            "inputs": {"width": width, "height": height, "length": frames},
        },
        "5": {
            "class_type": "BasicScheduler",
            "inputs": {"model": ["2", 0], "scheduler": request.scheduler, "steps": request.steps, "denoise": 1.0},
        },
        "6": {"class_type": "RandomNoise", "inputs": {"noise_seed": seed}},
        "7": {"class_type": "BasicGuider", "inputs": {"model": ["2", 0], "conditioning": ["3", 0]}},
        "8": {"class_type": "KSamplerSelect", "inputs": {"sampler_name": request.sampler}},
        "9": {
            "class_type": "SamplerCustomAdvanced",
            "inputs": {
                "noise": ["6", 0],
                "guider": ["7", 0],
                "sampler": ["8", 0],
                "sigmas": ["5", 0],
                "latent_image": ["4", 0],
            },
        },
        "10": {
            "class_type": "H3SaveLatent",
            "inputs": {
                "samples": ["9", 0],
                "bundle_id": job_id,
                "metadata_json": _handoff_metadata(request, job_id, "sampler", seed=seed),
            },
        },
    }
    if _env_flag("MINIMAX_H3_TORCH_COMPILE", False):
        backend = os.getenv("MINIMAX_H3_TORCH_COMPILE_BACKEND", "inductor").strip() or "inductor"
        workflow["2c"] = {
            "class_type": "TorchCompileModel",
            "inputs": {"model": ["2", 0], "backend": backend},
        }
        workflow["5"]["inputs"]["model"] = ["2c", 0]
        workflow["7"]["inputs"]["model"] = ["2c", 0]
    return workflow, {"seed": seed, "width": width, "height": height, "frames": frames}


def _build_decoder_workflow(
    request: VideoGenerationRequest,
    job_id: str,
    output_prefix: str,
) -> tuple[dict[str, Any], dict[str, Any]]:
    workflow: dict[str, Any] = {
        "1": {"class_type": "H3LoadLatent", "inputs": {"bundle_id": job_id}},
        "2": {"class_type": "VAELoader", "inputs": {"vae_name": VIDEO_VAE_FILE}},
        "3": {"class_type": "VAELoader", "inputs": {"vae_name": AUDIO_VAE_FILE}},
        "4": {"class_type": "VAEDecode", "inputs": {"samples": ["1", 0], "vae": ["2", 0]}},
        "5": {"class_type": "VAEDecodeAudio", "inputs": {"samples": ["1", 0], "vae": ["3", 0]}},
        "6": {"class_type": "CreateVideo", "inputs": {"images": ["4", 0], "fps": 24.0, "audio": ["5", 0], "bit_depth": 8}},
        "7": {
            "class_type": "SaveVideo",
            "inputs": {
                "video": ["6", 0],
                "filename_prefix": output_prefix,
                "format": "mp4",
                "codec": "h264",
                "codec.encoding": "re-encode",
                "codec.encoding.crf": 18.0,
            },
        },
    }
    return workflow, {"output_prefix": output_prefix}


def _extract_output_path(history_entry: dict[str, Any]) -> Path:
    candidates: list[dict[str, Any]] = []

    def visit(value: Any) -> None:
        if isinstance(value, dict):
            if isinstance(value.get("filename"), str):
                candidates.append(value)
            for nested in value.values():
                visit(nested)
        elif isinstance(value, list):
            for nested in value:
                visit(nested)

    visit(history_entry.get("outputs", {}))
    for item in candidates:
        filename = Path(item["filename"]).name
        subfolder = Path(str(item.get("subfolder") or ""))
        if subfolder.is_absolute() or ".." in subfolder.parts:
            continue
        candidate = OUTPUT_DIR / subfolder / filename
        try:
            candidate.resolve().relative_to(OUTPUT_DIR.resolve())
        except ValueError:
            continue
        if candidate.is_file() and candidate.stat().st_size > 0 and candidate.suffix.lower() == ".mp4":
            return candidate
    raise RuntimeError(f"decoder completed without a verified MP4 output: {str(history_entry)[:3000]}")


def _probe_output(path: Path) -> dict[str, Any]:
    result = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "format=duration,size:stream=index,codec_type,codec_name,width,height,r_frame_rate,sample_rate,channels",
            "-of",
            "json",
            str(path),
        ],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    if result.returncode != 0:
        raise RuntimeError(f"ffprobe failed for {path}: {result.stderr[-1000:]}")
    probe = json.loads(result.stdout)
    stream_types = {stream.get("codec_type") for stream in probe.get("streams", [])}
    if "video" not in stream_types or "audio" not in stream_types:
        raise RuntimeError(f"generated file lacks video or audio stream: {probe}")
    return probe


def _run_generation(
    request: VideoGenerationRequest,
    first_upload: tuple[bytes, str | None] | None = None,
    last_upload: tuple[bytes, str | None] | None = None,
) -> dict[str, Any]:
    if request.model not in {MODEL_ID, "minimax-h3", "fl2va"}:
        raise ValueError(f"unsupported model {request.model!r}; use {MODEL_ID!r}")
    job_id = uuid.uuid4().hex
    with _generation_lock:
        _prepare_directories_and_links()
        first_name = None
        last_name = None
        if first_upload:
            first_name = _copy_upload(first_upload[0], first_upload[1], job_id, "first")
        elif request.first_image_b64:
            first_name = _decode_image(request.first_image_b64, job_id, "first")
        if last_upload:
            last_name = _copy_upload(last_upload[0], last_upload[1], job_id, "last")
        elif request.last_image_b64:
            last_name = _decode_image(request.last_image_b64, job_id, "last")

        width, height = _parse_size(request.size)
        frames = _frame_count(request.duration)
        seed = random.SystemRandom().randrange(0, 2**63) if request.seed < 0 else request.seed
        encoder = _selected_encoder()
        encoder_info = _encoder_metadata(encoder)
        output_prefix = (
            f"minimax_h3/{time.strftime('%Y%m%d-%H%M%S')}_{job_id[:8]}_{_safe_prefix(request.filename_prefix)}"
        )
        parameters = {
            "width": width,
            "height": height,
            "requested_duration": request.duration,
            "frames": frames,
            "actual_duration": frames / 24.0,
            "steps": request.steps,
            "seed": seed,
            "scheduler": request.scheduler,
            "sampler": request.sampler,
            "shift_video": request.shift_video,
            "shift_audio": request.shift_audio,
            "first_image": first_name,
            "last_image": last_name,
            "output_prefix": output_prefix,
            "encoder": encoder_info,
            "layout": "encoder -> optional keyframe VAE -> DiT sampler -> VAE decoder",
        }
        started_at = time.time()
        stage_metrics: list[dict[str, Any]] = []
        _write_state(
            backend="staged-ready",
            generation="running",
            job_id=job_id,
            started_at=started_at,
            stage="encoder",
            parameters=parameters,
            prompt_id=None,
            failed_at=None,
            completed_at=None,
            result=None,
            error=None,
        )
        try:
            encoder_workflow, _ = _build_encoder_workflow(
                request, job_id, encoder=encoder, first_image=first_name, last_image=last_name
            )
            _, metric = _run_stage("encoder", encoder_workflow, job_id, verify_kind="conditioning")
            stage_metrics.append(metric)

            if first_name or last_name:
                keyframe_workflow, _ = _build_keyframe_workflow(request, job_id, first_name, last_name)
                _, metric = _run_stage("keyframes", keyframe_workflow, job_id, verify_kind="conditioning")
                stage_metrics.append(metric)

            sampler_workflow, _ = _build_sampler_workflow(request, job_id, seed)
            _, metric = _run_stage("sampler", sampler_workflow, job_id, verify_kind="latent")
            stage_metrics.append(metric)

            decoder_workflow, _ = _build_decoder_workflow(request, job_id, output_prefix)
            decoder_history, metric = _run_stage("decoder", decoder_workflow, job_id)
            stage_metrics.append(metric)

            output = _extract_output_path(decoder_history)
            probe = _probe_output(output)
            elapsed = time.time() - started_at
            relative = output.resolve().relative_to(OUTPUT_DIR.resolve())
            result = {
                "ok": True,
                "id": job_id,
                "created": int(started_at),
                "model": MODEL_ID,
                "prompt": request.prompt,
                "file": str(output.resolve()),
                "url": f"/outputs/{relative.as_posix()}",
                "parameters": parameters,
                "elapsed_seconds": elapsed,
                "stage_metrics": stage_metrics,
                "ffprobe": probe,
                "revisions": {
                    "model": MODEL_REVISION,
                    "encoder": encoder_info["revision"],
                    "comfyui": COMFY_REVISION,
                    "comfyui_gguf": COMFY_GGUF_REVISION,
                    "staged_handoff_schema": STAGED_NODE_SCHEMA,
                },
            }
            _write_state(generation="completed", completed_at=time.time(), stage="completed", result=result)
            if os.getenv("MINIMAX_H3_KEEP_HANDOFFS", "0") != "1":
                shutil.rmtree(HANDOFF_DIR / job_id, ignore_errors=True)
            return result
        except Exception as exc:
            _write_state(generation="failed", failed_at=time.time(), stage="failed", worker_pid=None, error=str(exc))
            raise
        finally:
            _stop_worker()


@asynccontextmanager
async def lifespan(_: FastAPI):
    _refresh_asset_hash_cache()
    _prepare_directories_and_links()
    _write_state(
        backend="staged-ready",
        generation="idle",
        stage="idle",
        worker_pid=None,
        worker_stage=None,
        comfy_pid=None,
        comfy_port=None,
        comfy_command=None,
        comfy_log=None,
        error=None,
    )
    yield
    _stop_worker()


app = FastAPI(title="MiniMax H3 FL2VA Staged API", version="2.0.0", lifespan=lifespan)


@app.get("/health")
def health() -> JSONResponse:
    assets = _asset_status()
    process_alive = _worker_process is not None and _worker_process.poll() is None
    worker_ready = _comfy_is_ready(COMFY_PORT) if process_alive else False
    worker_ok = not process_alive or worker_ready
    ok = assets["ok"] and worker_ok
    payload = {
        "status": "ok" if ok else "worker_starting" if assets["ok"] else "assets_incomplete",
        "ok": ok,
        "model": MODEL_ID,
        "layout": "three isolated CUDA workers: encoder -> DiT sampler -> VAE decoder",
        "selected_encoder": _encoder_metadata(_selected_encoder()),
        "assets": assets,
        "worker": {
            "stage": _worker_stage,
            "pid": _worker_process.pid if process_alive and _worker_process else None,
            "alive": process_alive,
            "ready": worker_ready,
            "port": COMFY_PORT if process_alive else None,
        },
        "gpu": f"CUDA_VISIBLE_DEVICES={GPU_SELECTOR}; workers see only logical CUDA device 0",
        "telemetry": _telemetry(),
    }
    return JSONResponse(payload, status_code=200 if ok else 503)


@app.get("/capabilities")
def capabilities() -> dict[str, Any]:
    return {
        "model": MODEL_ID,
        "tasks": [
            "text-to-audio-video",
            "first-frame-to-audio-video",
            "last-frame-to-audio-video",
            "first-last-frame-to-audio-video",
        ],
        "duration_seconds": {"min": 4, "max": 15},
        "frame_rate": 24,
        "audio": "32 kHz stereo native joint generation",
        "size_rules": {"multiple": 32, "max_pixels": MAX_PIXELS, "native": "1344x768"},
        "default_preview": "832x480",
        "default_sampler": "res_multistep",
        "default_steps": 20,
        "serving_layout": "isolated encoder, sampler, and decoder workers",
    }


@app.get("/v1/models")
def models() -> dict[str, Any]:
    encoder = _encoder_metadata(_selected_encoder())
    return {
        "object": "list",
        "data": [
            {
                "id": MODEL_ID,
                "object": "model",
                "owned_by": "local",
                "revision": MODEL_REVISION,
                "encoder_revision": encoder["revision"],
                "runtime_revision": {"comfyui": COMFY_REVISION, "comfyui_gguf": COMFY_GGUF_REVISION},
                "quantization": f"INT8 ConvRot FL2VA DiT + {encoder['quantization']}",
                "serving_layout": "three isolated CUDA workers",
                "aliases": ["minimax-h3", "fl2va"],
            }
        ],
    }


@app.get("/state")
def state() -> dict[str, Any]:
    try:
        return json.loads(STATE_FILE.read_text())
    except (OSError, json.JSONDecodeError):
        return {"backend": "unknown"}


@app.get("/outputs/{relative_path:path}")
def output_file(relative_path: str):
    candidate = (OUTPUT_DIR / relative_path).resolve()
    try:
        candidate.relative_to(OUTPUT_DIR.resolve())
    except ValueError as exc:
        raise HTTPException(status_code=400, detail="invalid output path") from exc
    if not candidate.is_file():
        raise HTTPException(status_code=404, detail="output not found")
    return FileResponse(candidate, media_type="video/mp4", filename=candidate.name)


@app.post("/v1/videos/generations")
@app.post("/v1/videos")
async def videos(request: Request, generation: VideoGenerationRequest) -> dict[str, Any]:
    try:
        result = await asyncio.to_thread(_run_generation, generation)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("generation failed")
        raise HTTPException(status_code=503 if "deferred" in str(exc) else 500, detail=str(exc)) from exc
    base = str(request.base_url).rstrip("/")
    item = dict(result)
    item["url"] = base + result["url"]
    return {"created": result["created"], "model": MODEL_ID, "data": [item]}


async def _read_limited_upload(upload: UploadFile, role: str) -> bytes:
    data = await upload.read(MAX_IMAGE_BYTES + 1)
    if len(data) > MAX_IMAGE_BYTES:
        raise HTTPException(
            status_code=413,
            detail=f"{role} exceeds the {MAX_IMAGE_BYTES // (1024 * 1024)} MiB cap",
        )
    return data


@app.post("/generate")
async def generate_multipart(
    prompt: str = Form(...),
    size: str = Form("832x480"),
    duration: float = Form(4.0),
    steps: int = Form(20),
    seed: int = Form(-1),
    filename_prefix: str = Form("minimax_h3"),
    first_frame: UploadFile | None = File(None),
    last_frame: UploadFile | None = File(None),
) -> dict[str, Any]:
    request = VideoGenerationRequest(
        prompt=prompt,
        size=size,
        duration=duration,
        steps=steps,
        seed=seed,
        filename_prefix=filename_prefix,
    )
    first_upload = None
    last_upload = None
    if first_frame is not None:
        first_upload = (await _read_limited_upload(first_frame, "first_frame"), first_frame.filename)
    if last_frame is not None:
        last_upload = (await _read_limited_upload(last_frame, "last_frame"), last_frame.filename)
    try:
        return await asyncio.to_thread(_run_generation, request, first_upload, last_upload)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("generation failed")
        raise HTTPException(status_code=503 if "deferred" in str(exc) else 500, detail=str(exc)) from exc


@app.post("/free")
def free_memory() -> dict[str, Any]:
    stage = _worker_stage
    pid = _worker_process.pid if _worker_process is not None and _worker_process.poll() is None else None
    _stop_worker()
    _write_state(worker_pid=None, worker_stage=None, backend="staged-ready")
    return {"ok": True, "stopped_stage": stage, "stopped_pid": pid}
