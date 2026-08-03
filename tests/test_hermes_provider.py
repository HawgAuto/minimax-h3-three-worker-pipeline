from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

pytest.importorskip("agent.video_gen_provider")


def load_provider_module():
    path = Path(__file__).resolve().parents[1] / "integrations/hermes/minimax-h3-video/__init__.py"
    spec = importlib.util.spec_from_file_location("minimax_h3_video_provider_test", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_output_url_preserves_llama_swap_upstream_prefix():
    provider = load_provider_module()
    assert provider._output_url(
        "http://127.0.0.1:8080/upstream/minimax-h3-fl2va/v1",
        "/outputs/minimax_h3/example.mp4",
    ) == "http://127.0.0.1:8080/upstream/minimax-h3-fl2va/outputs/minimax_h3/example.mp4"


def test_output_url_keeps_absolute_backend_url():
    provider = load_provider_module()
    absolute = "http://example.invalid/video.mp4"
    assert provider._output_url("http://unused/v1", absolute) == absolute


def test_native_capabilities_report_always_on_audio():
    provider = load_provider_module()
    capabilities = provider.MiniMaxH3VideoProvider().capabilities()
    assert capabilities["supports_audio"] is True
    assert capabilities["modalities"] == ["text", "image"]
