from __future__ import annotations

import importlib.util
import json
import os
import sys
import types
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

COMFY_ROOT = Path(os.getenv("MINIMAX_H3_COMFY_ROOT", "/opt/minimax-h3-runtime/ComfyUI"))
NODE_PATH = Path(__file__).resolve().parents[1] / "comfyui_nodes/minimax_h3_staged/nodes.py"


def _install_comfy_stubs():
    comfy = types.ModuleType("comfy")
    nested = types.ModuleType("comfy.nested_tensor")

    class NestedTensor:
        def __init__(self, tensors):
            self._tensors = tuple(tensors)

        def unbind(self):
            return self._tensors

    nested.NestedTensor = NestedTensor
    comfy.nested_tensor = nested

    extras = types.ModuleType("comfy_extras")
    minimax = types.ModuleType("comfy_extras.nodes_minimax_h3")
    minimax._resize = lambda image, *_args, **_kwargs: image
    minimax.align_frame_count = lambda count: count
    extras.nodes_minimax_h3 = minimax

    helpers = types.ModuleType("node_helpers")
    helpers.conditioning_set_values = lambda conditioning, _values: conditioning

    sys.modules["comfy"] = comfy
    sys.modules["comfy.nested_tensor"] = nested
    sys.modules["comfy_extras"] = extras
    sys.modules["comfy_extras.nodes_minimax_h3"] = minimax
    sys.modules["node_helpers"] = helpers


def load_nodes_module():
    if COMFY_ROOT.is_dir():
        sys.path.insert(0, str(COMFY_ROOT))
    else:
        _install_comfy_stubs()
    spec = importlib.util.spec_from_file_location("minimax_h3_staged_nodes", NODE_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def assert_tensor_equal(a, b):
    assert a.dtype == b.dtype
    assert a.device.type == "cpu"
    assert torch.equal(a, b)


def test_conditioning_bundle_roundtrip_is_tensor_safe(tmp_path):
    nodes = load_nodes_module()
    original = [
        [
            torch.arange(12, dtype=torch.float16).reshape(1, 3, 4),
            {
                "pooled_output": torch.arange(4, dtype=torch.float32).reshape(1, 4),
                "attention_mask": torch.tensor([[True, True, False]]),
                "flag": True,
                "none": None,
                "shape": (3, 4),
            },
        ]
    ]
    paths = nodes._write_bundle(tmp_path, "conditioning", "conditioning", original, {"job_id": "conditioning"})
    restored, metadata = nodes._read_bundle(tmp_path, "conditioning", "conditioning")

    assert metadata["job_id"] == "conditioning"
    assert isinstance(restored, list)
    assert isinstance(restored[0], list)
    assert isinstance(restored[0][1]["shape"], tuple)
    assert_tensor_equal(restored[0][0], original[0][0])
    assert_tensor_equal(restored[0][1]["pooled_output"], original[0][1]["pooled_output"])
    assert_tensor_equal(restored[0][1]["attention_mask"], original[0][1]["attention_mask"])
    assert paths["manifest"].is_file()
    assert paths["tensors"].is_file()


def test_joint_av_latent_roundtrip_reconstructs_nested_tensor(tmp_path):
    nodes = load_nodes_module()
    from comfy.nested_tensor import NestedTensor

    video = torch.arange(48, dtype=torch.float16).reshape(1, 2, 2, 3, 4)
    audio = torch.arange(24, dtype=torch.float32).reshape(1, 2, 3, 4)
    original = {"samples": NestedTensor((video, audio)), "batch_index": torch.tensor([0])}

    nodes._write_bundle(tmp_path, "latent", "latent", original, {"job_id": "latent"})
    restored, metadata = nodes._read_bundle(tmp_path, "latent", "latent")
    restored_video, restored_audio = restored["samples"].unbind()

    assert metadata["job_id"] == "latent"
    assert isinstance(restored["samples"], NestedTensor)
    assert_tensor_equal(restored_video, video)
    assert_tensor_equal(restored_audio, audio)
    assert_tensor_equal(restored["batch_index"], original["batch_index"])


def test_bundle_hash_tamper_is_rejected(tmp_path):
    nodes = load_nodes_module()
    paths = nodes._write_bundle(tmp_path, "tamper", "conditioning", [[torch.ones(1), {}]], {})
    manifest = json.loads(paths["manifest"].read_text())
    manifest["sha256"] = "0" * 64
    paths["manifest"].write_text(json.dumps(manifest))

    with pytest.raises(ValueError, match="SHA-256"):
        nodes._read_bundle(tmp_path, "tamper", "conditioning")


def test_bundle_id_rejects_path_traversal(tmp_path):
    nodes = load_nodes_module()
    with pytest.raises(ValueError, match="bundle_id"):
        nodes._bundle_paths(tmp_path, "../escape", "conditioning")
