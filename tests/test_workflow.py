from __future__ import annotations

import base64
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

import pytest


def load_app_module():
    path = Path(__file__).resolve().parents[1] / "coordinator/app.py"
    spec = importlib.util.spec_from_file_location("minimax_h3_api_app", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def request(app):
    return app.VideoGenerationRequest(
        prompt="three worker topology regression",
        size="256x256",
        duration=4,
        steps=1,
        seed=1,
    )


def classes(workflow):
    return [node["class_type"] for node in workflow.values()]


def test_encoder_worker_contains_only_encoder_side_models():
    app = load_app_module()
    workflow, _ = app._build_encoder_workflow(request(app), "stage-test", encoder="convrot")
    node_classes = classes(workflow)
    assert "CLIPLoader" in node_classes
    assert "H3StageEncodePrompt" in node_classes
    assert "H3SaveConditioning" in node_classes
    assert "CLIPLoaderGGUF" not in node_classes
    assert "UNETLoader" not in node_classes
    assert "VAELoader" not in node_classes
    assert "SamplerCustomAdvanced" not in node_classes


def test_q4_encoder_worker_uses_gguf_loader_only():
    app = load_app_module()
    workflow, _ = app._build_encoder_workflow(request(app), "stage-test", encoder="q4_k_m")
    node_classes = classes(workflow)
    assert "CLIPLoaderGGUF" in node_classes
    assert "CLIPLoader" not in node_classes


def test_sampler_worker_has_no_encoder_or_vae_loader():
    app = load_app_module()
    workflow, _ = app._build_sampler_workflow(request(app), "stage-test", seed=1)
    node_classes = classes(workflow)
    assert "UNETLoader" in node_classes
    assert "H3LoadConditioning" in node_classes
    assert "EmptyMiniMaxH3LatentAV" in node_classes
    assert "SamplerCustomAdvanced" in node_classes
    assert "H3SaveLatent" in node_classes
    assert "CLIPLoader" not in node_classes
    assert "CLIPLoaderGGUF" not in node_classes
    assert "VAELoader" not in node_classes


def test_decoder_worker_has_only_vaes_and_saved_latent():
    app = load_app_module()
    workflow, _ = app._build_decoder_workflow(request(app), "stage-test", "minimax_h3/test")
    node_classes = classes(workflow)
    assert node_classes.count("VAELoader") == 2
    assert "H3LoadLatent" in node_classes
    assert "VAEDecode" in node_classes
    assert "VAEDecodeAudio" in node_classes
    assert "SaveVideo" in node_classes
    assert "UNETLoader" not in node_classes
    assert "CLIPLoader" not in node_classes
    assert "CLIPLoaderGGUF" not in node_classes
    save_node = next(node for node in workflow.values() if node["class_type"] == "SaveVideo")
    inputs = save_node["inputs"]
    assert inputs["codec"] == "h264"
    assert inputs["codec.encoding"] == "re-encode"
    assert inputs["codec.encoding.crf"] == 18.0


def test_keyframe_prep_is_a_separate_vae_only_worker():
    app = load_app_module()
    workflow, _ = app._build_keyframe_workflow(
        request(app), "stage-test", first_image="first.png", last_image="last.png"
    )
    node_classes = classes(workflow)
    assert node_classes.count("VAELoader") == 1
    assert node_classes.count("LoadImage") == 2
    assert "H3LoadConditioning" in node_classes
    assert "H3StageAddKeyframes" in node_classes
    assert "H3SaveConditioning" in node_classes
    assert "UNETLoader" not in node_classes
    assert "CLIPLoader" not in node_classes
    assert "CLIPLoaderGGUF" not in node_classes
    assert "SamplerCustomAdvanced" not in node_classes


def test_stage_specific_comfy_commands_minimize_host_ram():
    app = load_app_module()
    encoder = app._comfy_command("encoder", 9497)
    sampler = app._comfy_command("sampler", 9497)
    decoder = app._comfy_command("decoder", 9497)

    for command in (encoder, sampler, decoder):
        assert "--cache-none" in command
        assert "--disable-pinned-memory" in command
        assert "--disable-async-offload" in command
        assert "--cache-ram" not in command

    assert "--gpu-only" in encoder
    assert "--enable-dynamic-vram" in encoder
    assert "--enable-dynamic-vram" in sampler
    assert "--fast-disk" in sampler
    assert "--enable-dynamic-vram" in decoder
    assert "--fast-disk" in decoder


def test_configured_runtime_paths_preserve_venv_symlinks(tmp_path, monkeypatch):
    base = tmp_path / "base/bin/python"
    sampler = tmp_path / "sampler/bin/python"
    base.parent.mkdir(parents=True)
    sampler.parent.mkdir(parents=True)
    base.symlink_to(sys.executable)
    sampler.symlink_to(sys.executable)
    monkeypatch.setenv("MINIMAX_H3_PYTHON", str(base))
    monkeypatch.setenv("MINIMAX_H3_SAMPLER_PYTHON", str(sampler))

    app = load_app_module()

    assert app.PYTHON == base.absolute()
    assert app.SAMPLER_PYTHON == sampler.absolute()
    assert app.PYTHON != Path(sys.executable).resolve()
    assert app.SAMPLER_PYTHON != Path(sys.executable).resolve()


def test_sampler_command_uses_dedicated_runtime_only(monkeypatch):
    app = load_app_module()
    monkeypatch.setattr(app, "PYTHON", Path("/runtime/cu128/bin/python"))
    monkeypatch.setattr(app, "SAMPLER_PYTHON", Path("/runtime/cu130/bin/python"), raising=False)

    assert app._comfy_command("encoder", 9497)[0] == str(app.PYTHON)
    assert app._comfy_command("keyframes", 9497)[0] == str(app.PYTHON)
    assert app._comfy_command("sampler", 9497)[0] == str(app.SAMPLER_PYTHON)
    assert app._comfy_command("decoder", 9497)[0] == str(app.PYTHON)


def test_sampler_environment_adds_runtime_libraries_and_isolated_caches(monkeypatch):
    app = load_app_module()
    monkeypatch.setattr(app, "SAMPLER_LIBRARY_PATH", "/cuda-compat:/cuda/lib", raising=False)
    monkeypatch.setattr(app, "SAMPLER_TRITON_CACHE_DIR", Path("/data/cache/triton-cu130"), raising=False)
    monkeypatch.setattr(
        app, "SAMPLER_TORCHINDUCTOR_CACHE_DIR", Path("/data/cache/inductor-cu130"), raising=False
    )
    monkeypatch.setenv("LD_LIBRARY_PATH", "/existing/lib")
    monkeypatch.setenv("TORCHINDUCTOR_CACHE_DIR", "/unrelated/cache")

    sampler = app._worker_environment("sampler")
    decoder = app._worker_environment("decoder")

    assert sampler["LD_LIBRARY_PATH"] == "/cuda-compat:/cuda/lib:/existing/lib"
    assert sampler["TRITON_CACHE_DIR"] == str(app.SAMPLER_TRITON_CACHE_DIR)
    assert sampler["TORCHINDUCTOR_CACHE_DIR"] == str(app.SAMPLER_TORCHINDUCTOR_CACHE_DIR)
    assert decoder["LD_LIBRARY_PATH"] == "/existing/lib"
    assert "TRITON_CACHE_DIR" not in decoder
    assert "TORCHINDUCTOR_CACHE_DIR" not in decoder


def test_base_runtime_rollback_omits_sampler_specific_environment(monkeypatch):
    app = load_app_module()
    base = Path("/runtime/cu128/bin/python")
    monkeypatch.setattr(app, "PYTHON", base)
    monkeypatch.setattr(app, "SAMPLER_PYTHON", base)
    monkeypatch.setattr(app, "SAMPLER_LIBRARY_PATH", "/dedicated/cuda")
    monkeypatch.setenv("LD_LIBRARY_PATH", "/base/lib")
    monkeypatch.setenv("TRITON_CACHE_DIR", "/unrelated/triton")

    sampler = app._worker_environment("sampler")

    assert sampler["LD_LIBRARY_PATH"] == "/base/lib"
    assert "TRITON_CACHE_DIR" not in sampler
    assert "TORCHINDUCTOR_CACHE_DIR" not in sampler


def test_sampler_environment_deduplicates_library_paths(monkeypatch):
    app = load_app_module()
    monkeypatch.setattr(app, "SAMPLER_LIBRARY_PATH", "/cuda-compat:/cuda/lib", raising=False)
    monkeypatch.setenv("LD_LIBRARY_PATH", "/cuda-compat:/existing/lib:/cuda/lib")

    sampler = app._worker_environment("sampler")

    assert sampler["LD_LIBRARY_PATH"] == "/cuda-compat:/cuda/lib:/existing/lib"


def test_peak_summary_reports_host_gpu_and_gtt_extrema():
    app = load_app_module()
    samples = [
        {
            "mem_available_gib": 100.0,
            "gtt_used_gib": 10.0,
            "worker": {"rss_gib": 2.0, "hwm_gib": 3.0, "swap_gib": 0.0},
            "nvidia": [{"selector": "0", "memory_used_mib": 8000}],
        },
        {
            "mem_available_gib": 80.0,
            "gtt_used_gib": 12.0,
            "worker": {"rss_gib": 7.0, "hwm_gib": 8.0, "swap_gib": 1.0},
            "nvidia": [{"selector": "0", "memory_used_mib": 16000}],
        },
    ]
    peak = app._summarize_worker_samples(samples)
    assert peak == {
        "sample_count": 2,
        "peak_worker_rss_gib": 7.0,
        "peak_worker_hwm_gib": 8.0,
        "peak_worker_swap_gib": 1.0,
        "minimum_mem_available_gib": 80.0,
        "maximum_gtt_used_gib": 12.0,
        "peak_selected_cuda_memory_used_mib": 16000,
    }


def test_asset_status_requires_a_matching_verification_manifest(tmp_path, monkeypatch):
    app = load_app_module()
    paths = {}
    expected_sizes = {}
    expected_hashes = {}
    records = {}
    for index, name in enumerate(app.EXPECTED_ASSETS):
        relative = Path("optional" if name == app.CONVROT_TEXT_ENCODER_FILE else "required") / name
        path = tmp_path / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        data = bytes([index + 1]) * (index + 2)
        path.write_bytes(data)
        paths[name] = path
        expected_sizes[name] = len(data)
        expected_hashes[name] = hashlib.sha256(data).hexdigest()
        records[name] = {
            "relative": relative.as_posix(),
            "required": name != app.CONVROT_TEXT_ENCODER_FILE,
            "actual_bytes": len(data),
            "actual_sha256": expected_hashes[name],
            "mtime_ns": path.stat().st_mtime_ns,
            "ok": True,
        }

    (tmp_path / ".download-complete-fl2va-hybrid").write_text("verified\n")
    manifest_path = tmp_path / "verification.json"
    manifest_path.write_text(json.dumps({"ok": True, "files": records}))
    monkeypatch.setattr(app, "ASSET_ROOT", tmp_path)
    monkeypatch.setattr(app, "EXPECTED_ASSETS", expected_sizes)
    monkeypatch.setattr(app, "ASSET_SHA256", expected_hashes)
    monkeypatch.setattr(app, "_asset_map", lambda: paths)

    status = app._asset_status()
    assert status["ok"] is True
    assert status["files"][app.CONVROT_TEXT_ENCODER_FILE]["available_for_benchmark"] is True

    records[app.Q4_TEXT_ENCODER_FILE]["actual_sha256"] = "0" * 64
    manifest_path.write_text(json.dumps({"ok": True, "files": records}))
    assert app._asset_status()["ok"] is False


def test_reference_image_size_caps_fail_before_writing(tmp_path, monkeypatch):
    app = load_app_module()
    monkeypatch.setattr(app, "MAX_IMAGE_BYTES", 4)
    monkeypatch.setattr(app, "INPUT_DIR", tmp_path)

    with pytest.raises(ValueError, match="cap"):
        app._copy_upload(b"12345", "frame.png", "job", "first")
    with pytest.raises(ValueError, match="cap"):
        app._decode_image(base64.b64encode(b"12345").decode(), "job", "first")
    monkeypatch.setattr(app, "MAX_IMAGE_BYTES", 100)
    with pytest.raises(ValueError, match="valid"):
        app._decode_image(base64.b64encode(b"RIFF0000NOPE").decode(), "job", "first")
    assert not list(tmp_path.iterdir())


def test_handoff_manifest_rejects_escaping_tensor_path(tmp_path, monkeypatch):
    app = load_app_module()
    monkeypatch.setattr(app, "HANDOFF_DIR", tmp_path)
    bundle = tmp_path / "job"
    bundle.mkdir()
    (bundle / "conditioning.json").write_text(
        json.dumps(
            {
                "schema": app.STAGED_NODE_SCHEMA,
                "kind": "conditioning",
                "bundle_id": "job",
                "tensor_file": "../../outside.safetensors",
                "sha256": "0" * 64,
            }
        )
    )
    with pytest.raises(RuntimeError, match="filename mismatch"):
        app._verify_handoff("job", "conditioning")


def test_per_stage_cu130_override_propagates_libraries_and_caches(monkeypatch):
    app = load_app_module()
    base = Path("/runtime/cu128/bin/python")
    cu130 = Path("/runtime/cu130/bin/python")
    monkeypatch.setattr(app, "PYTHON", base)
    monkeypatch.setattr(app, "SAMPLER_PYTHON", cu130)
    monkeypatch.setattr(app, "SAMPLER_LIBRARY_PATH", "/cuda-compat:/cuda/lib")
    monkeypatch.setattr(app, "SAMPLER_TRITON_CACHE_DIR", Path("/data/cache/triton-cu130"))
    monkeypatch.setattr(app, "SAMPLER_TORCHINDUCTOR_CACHE_DIR", Path("/data/cache/inductor-cu130"))
    monkeypatch.setenv("MINIMAX_H3_ENCODER_PYTHON", str(cu130))
    monkeypatch.setenv("LD_LIBRARY_PATH", "/existing/lib")

    assert app._comfy_command("encoder", 9497)[0] == str(cu130)
    assert app._comfy_command("decoder", 9497)[0] == str(base)
    enc_env = app._worker_environment("encoder")
    dec_env = app._worker_environment("decoder")
    assert enc_env["LD_LIBRARY_PATH"] == "/cuda-compat:/cuda/lib:/existing/lib"
    assert enc_env["TRITON_CACHE_DIR"] == str(app.SAMPLER_TRITON_CACHE_DIR)
    assert dec_env["LD_LIBRARY_PATH"] == "/existing/lib"
    assert "TRITON_CACHE_DIR" not in dec_env


def test_optional_fast_flags_flash_attn_and_torch_compile_workflow(monkeypatch):
    app = load_app_module()
    monkeypatch.setenv("MINIMAX_H3_FAST_FLAGS", "autotune")
    monkeypatch.setenv("MINIMAX_H3_USE_FLASH_ATTENTION", "1")
    monkeypatch.setenv("MINIMAX_H3_TORCH_COMPILE", "1")
    monkeypatch.setenv("MINIMAX_H3_TORCH_COMPILE_BACKEND", "inductor")
    monkeypatch.setenv("MINIMAX_H3_POLL_INTERVAL", "0.15")

    sampler_cmd = app._comfy_command("sampler", 9497)
    decoder_cmd = app._comfy_command("decoder", 9497)
    assert "--fast" in sampler_cmd and "autotune" in sampler_cmd
    assert "--use-flash-attention" in sampler_cmd
    assert "--fast" in decoder_cmd and "autotune" in decoder_cmd
    assert "--use-flash-attention" not in decoder_cmd
    assert app._poll_interval() == pytest.approx(0.15)

    workflow, _ = app._build_sampler_workflow(request(app), "stage-test", seed=1)
    assert workflow["2c"] == {
        "class_type": "TorchCompileModel",
        "inputs": {"model": ["2", 0], "backend": "inductor"},
    }
    assert workflow["5"]["inputs"]["model"] == ["2c", 0]
    assert workflow["7"]["inputs"]["model"] == ["2c", 0]


def test_nvidia_memory_prefers_nvml_and_falls_back_to_nvidia_smi(monkeypatch):
    from types import SimpleNamespace

    app = load_app_module()
    monkeypatch.setattr(app, "_NVML_READY", None)
    monkeypatch.setattr(app, "GPU_SELECTOR", "GPU-1234-abcd")

    fake_mem = SimpleNamespace(total=24 * 1024**3, used=2 * 1024**3, free=22 * 1024**3)
    fake_util = SimpleNamespace(gpu=37)
    fake_nvml = SimpleNamespace(
        nvmlInit=lambda: None,
        nvmlDeviceGetHandleByUUID=lambda u: f"handle:{u}",
        nvmlDeviceGetHandleByIndex=lambda i: f"handle:{i}",
        nvmlDeviceGetName=lambda h: b"NVIDIA GeForce RTX 3090",
        nvmlDeviceGetUUID=lambda h: b"GPU-1234-abcd",
        nvmlDeviceGetMemoryInfo=lambda h: fake_mem,
        nvmlDeviceGetUtilizationRates=lambda h: fake_util,
    )
    monkeypatch.setitem(sys.modules, "pynvml", fake_nvml)

    rows = app._nvidia_memory()
    assert rows == [
        {
            "selector": "GPU-1234-abcd",
            "name": "NVIDIA GeForce RTX 3090",
            "uuid": "GPU-1234-abcd",
            "memory_total_mib": 24576,
            "memory_used_mib": 2048,
            "memory_free_mib": 22528,
            "utilization_percent": 37,
        }
    ]

    # Simulate NVML failure -> clean fallback to nvidia-smi subprocess
    monkeypatch.setattr(app, "_NVML_READY", False)
    fake_proc = SimpleNamespace(
        returncode=0,
        stdout="NVIDIA GeForce RTX 3090, GPU-1234-abcd, 24576, 100, 24476, 5\n",
    )
    monkeypatch.setattr(app.subprocess, "run", lambda *a, **kw: fake_proc)
    fallback_rows = app._nvidia_memory()
    assert fallback_rows[0]["memory_used_mib"] == 100
    assert fallback_rows[0]["utilization_percent"] == 5
