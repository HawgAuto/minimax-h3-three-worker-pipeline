from __future__ import annotations

import hashlib
import json
import os
import re
import time
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import load_file, save_file

import node_helpers
from comfy.nested_tensor import NestedTensor
from comfy_extras.nodes_minimax_h3 import _resize, align_frame_count

SCHEMA_VERSION = 1
_BUNDLE_ID = re.compile(r"^[A-Za-z0-9_-]{1,96}$")
_DEFAULT_HANDOFF_ROOT = Path.home() / ".local/share/minimax-h3-three-worker/handoffs"


def _handoff_root() -> Path:
    return Path(os.getenv("MINIMAX_H3_HANDOFF_DIR", str(_DEFAULT_HANDOFF_ROOT))).resolve()


def _bundle_paths(root: Path, bundle_id: str, kind: str) -> dict[str, Path]:
    if not _BUNDLE_ID.fullmatch(bundle_id):
        raise ValueError("bundle_id must contain only letters, digits, underscore, or hyphen")
    if kind not in {"conditioning", "latent"}:
        raise ValueError(f"unsupported bundle kind: {kind}")
    root = Path(root).resolve()
    directory = (root / bundle_id).resolve()
    try:
        directory.relative_to(root)
    except ValueError as exc:
        raise ValueError("bundle_id escaped handoff root") from exc
    return {
        "directory": directory,
        "manifest": directory / f"{kind}.json",
        "tensors": directory / f"{kind}.safetensors",
    }


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _encode_tree(value: Any, tensors: dict[str, torch.Tensor]) -> Any:
    if isinstance(value, torch.Tensor):
        key = f"tensor_{len(tensors):06d}"
        try:
            tensors[key] = value.detach().to(device="cpu").contiguous()
        except RuntimeError as exc:
            raise TypeError(f"handoff tensor must be dense and contiguous-compatible: {value.layout}") from exc
        return {"__h3_kind__": "tensor", "key": key}
    if isinstance(value, NestedTensor):
        return {
            "__h3_kind__": "nested_tensor",
            "items": [_encode_tree(tensor, tensors) for tensor in value.unbind()],
        }
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, list):
        return {"__h3_kind__": "list", "items": [_encode_tree(item, tensors) for item in value]}
    if isinstance(value, tuple):
        return {"__h3_kind__": "tuple", "items": [_encode_tree(item, tensors) for item in value]}
    if isinstance(value, dict):
        if not all(isinstance(key, str) for key in value):
            raise TypeError("bundle dictionaries require string keys")
        return {
            "__h3_kind__": "dict",
            "items": {key: _encode_tree(item, tensors) for key, item in value.items()},
        }
    raise TypeError(f"unsupported handoff value type: {type(value).__module__}.{type(value).__qualname__}")


def _decode_tree(value: Any, tensors: dict[str, torch.Tensor]) -> Any:
    if not isinstance(value, dict) or "__h3_kind__" not in value:
        return value
    kind = value["__h3_kind__"]
    if kind == "tensor":
        key = value["key"]
        if key not in tensors:
            raise ValueError(f"bundle references missing tensor {key}")
        return tensors[key]
    if kind == "nested_tensor":
        return NestedTensor([_decode_tree(item, tensors) for item in value["items"]])
    if kind == "list":
        return [_decode_tree(item, tensors) for item in value["items"]]
    if kind == "tuple":
        return tuple(_decode_tree(item, tensors) for item in value["items"])
    if kind == "dict":
        return {key: _decode_tree(item, tensors) for key, item in value["items"].items()}
    raise ValueError(f"unknown handoff tree kind: {kind}")


def _write_bundle(root: Path, bundle_id: str, kind: str, value: Any, metadata: dict[str, Any]) -> dict[str, Path]:
    paths = _bundle_paths(root, bundle_id, kind)
    paths["directory"].mkdir(parents=True, exist_ok=True)
    tensors: dict[str, torch.Tensor] = {}
    tree = _encode_tree(value, tensors)
    if not tensors:
        raise ValueError(f"{kind} bundle contains no tensors")

    tensor_tmp = paths["tensors"].with_suffix(".safetensors.tmp")
    manifest_tmp = paths["manifest"].with_suffix(".json.tmp")
    tensor_tmp.unlink(missing_ok=True)
    manifest_tmp.unlink(missing_ok=True)
    save_file(tensors, str(tensor_tmp), metadata={"schema": str(SCHEMA_VERSION), "kind": kind})
    os.replace(tensor_tmp, paths["tensors"])

    manifest = {
        "schema": SCHEMA_VERSION,
        "kind": kind,
        "bundle_id": bundle_id,
        "created_at": time.time(),
        "sha256": _sha256(paths["tensors"]),
        "tensor_file": paths["tensors"].name,
        "tensor_count": len(tensors),
        "tensors": {
            key: {"shape": list(tensor.shape), "dtype": str(tensor.dtype)}
            for key, tensor in tensors.items()
        },
        "tree": tree,
        "metadata": metadata,
    }
    manifest_tmp.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    os.replace(manifest_tmp, paths["manifest"])
    return paths


def _read_bundle(root: Path, bundle_id: str, kind: str) -> tuple[Any, dict[str, Any]]:
    paths = _bundle_paths(root, bundle_id, kind)
    if not paths["manifest"].is_file() or not paths["tensors"].is_file():
        raise FileNotFoundError(f"incomplete {kind} bundle for {bundle_id}")
    manifest = json.loads(paths["manifest"].read_text())
    if manifest.get("schema") != SCHEMA_VERSION:
        raise ValueError(f"unsupported handoff schema: {manifest.get('schema')}")
    if manifest.get("kind") != kind or manifest.get("bundle_id") != bundle_id:
        raise ValueError("handoff manifest identity mismatch")
    actual_hash = _sha256(paths["tensors"])
    if actual_hash != manifest.get("sha256"):
        raise ValueError(f"handoff SHA-256 mismatch: expected {manifest.get('sha256')}, got {actual_hash}")
    tensors = load_file(str(paths["tensors"]), device="cpu")
    if set(tensors) != set(manifest.get("tensors", {})):
        raise ValueError("handoff tensor inventory mismatch")
    value = _decode_tree(manifest["tree"], tensors)
    metadata = manifest.get("metadata") or {}
    if not isinstance(metadata, dict):
        raise ValueError("handoff metadata must be an object")
    return value, metadata


def _metadata_json(value: str) -> dict[str, Any]:
    try:
        metadata = json.loads(value or "{}")
    except json.JSONDecodeError as exc:
        raise ValueError(f"invalid handoff metadata JSON: {exc}") from exc
    if not isinstance(metadata, dict):
        raise ValueError("handoff metadata JSON must be an object")
    return metadata


class H3StageEncodePrompt:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "clip": ("CLIP",),
                "prompt": ("STRING", {"multiline": True, "dynamicPrompts": True}),
                "width": ("INT", {"default": 832, "min": 32, "step": 32}),
                "height": ("INT", {"default": 480, "min": 32, "step": 32}),
            },
            "optional": {"first_frame": ("IMAGE",), "last_frame": ("IMAGE",)},
        }

    RETURN_TYPES = ("CONDITIONING",)
    FUNCTION = "encode"
    CATEGORY = "MiniMax H3/Staged"

    def encode(self, clip, prompt, width, height, first_frame=None, last_frame=None):
        images = []
        if first_frame is not None:
            images.append(_resize(first_frame[:1], width, height, "disabled"))
        if last_frame is not None:
            images.append(_resize(last_frame[:1], width, height, "center"))
        tokens = clip.tokenize(prompt, images=images)
        conditioning = clip.encode_from_tokens_scheduled(tokens)
        return (conditioning,)


class H3StageAddKeyframes:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "conditioning": ("CONDITIONING",),
                "vae": ("VAE",),
                "width": ("INT", {"default": 832, "min": 32, "step": 32}),
                "height": ("INT", {"default": 480, "min": 32, "step": 32}),
                "length": ("INT", {"default": 107, "min": 5, "step": 17}),
            },
            "optional": {"first_frame": ("IMAGE",), "last_frame": ("IMAGE",)},
        }

    RETURN_TYPES = ("CONDITIONING",)
    FUNCTION = "add"
    CATEGORY = "MiniMax H3/Staged"

    def add(self, conditioning, vae, width, height, length, first_frame=None, last_frame=None):
        frame_count = align_frame_count(max(5, length))
        keyframes = []
        if first_frame is not None:
            image = _resize(first_frame[:1], width, height, "disabled")
            keyframes.append({"resolved_frame_index": 0, "latent": vae.encode(image)})
        if last_frame is not None:
            image = _resize(last_frame[:1], width, height, "center")
            keyframes.append({"resolved_frame_index": frame_count - 1, "latent": vae.encode(image)})
        if not keyframes:
            return (conditioning,)
        return (
            node_helpers.conditioning_set_values(
                conditioning,
                {"minimax_keyframes": keyframes, "minimax_frame_count": frame_count},
            ),
        )


class H3SaveConditioning:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "conditioning": ("CONDITIONING",),
                "bundle_id": ("STRING", {"default": "job"}),
                "metadata_json": ("STRING", {"default": "{}", "multiline": True}),
            }
        }

    RETURN_TYPES = ("CONDITIONING",)
    RETURN_NAMES = ("conditioning",)
    FUNCTION = "save"
    OUTPUT_NODE = True
    CATEGORY = "MiniMax H3/Staged"

    def save(self, conditioning, bundle_id, metadata_json="{}"):
        paths = _write_bundle(_handoff_root(), bundle_id, "conditioning", conditioning, _metadata_json(metadata_json))
        return {
            "ui": {"h3_handoffs": [{"bundle_id": bundle_id, "kind": "conditioning", "manifest": str(paths["manifest"])}]},
            "result": (conditioning,),
        }


class H3LoadConditioning:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"bundle_id": ("STRING", {"default": "job"})}}

    RETURN_TYPES = ("CONDITIONING",)
    FUNCTION = "load"
    CATEGORY = "MiniMax H3/Staged"

    def load(self, bundle_id):
        conditioning, _ = _read_bundle(_handoff_root(), bundle_id, "conditioning")
        return (conditioning,)

    @classmethod
    def IS_CHANGED(cls, bundle_id):
        paths = _bundle_paths(_handoff_root(), bundle_id, "conditioning")
        return _sha256(paths["manifest"]) if paths["manifest"].is_file() else float("nan")


class H3SaveLatent:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "samples": ("LATENT",),
                "bundle_id": ("STRING", {"default": "job"}),
                "metadata_json": ("STRING", {"default": "{}", "multiline": True}),
            }
        }

    RETURN_TYPES = ("LATENT",)
    RETURN_NAMES = ("samples",)
    FUNCTION = "save"
    OUTPUT_NODE = True
    CATEGORY = "MiniMax H3/Staged"

    def save(self, samples, bundle_id, metadata_json="{}"):
        paths = _write_bundle(_handoff_root(), bundle_id, "latent", samples, _metadata_json(metadata_json))
        return {
            "ui": {"h3_handoffs": [{"bundle_id": bundle_id, "kind": "latent", "manifest": str(paths["manifest"])}]},
            "result": (samples,),
        }


class H3LoadLatent:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"bundle_id": ("STRING", {"default": "job"})}}

    RETURN_TYPES = ("LATENT",)
    FUNCTION = "load"
    CATEGORY = "MiniMax H3/Staged"

    def load(self, bundle_id):
        latent, _ = _read_bundle(_handoff_root(), bundle_id, "latent")
        return (latent,)

    @classmethod
    def IS_CHANGED(cls, bundle_id):
        paths = _bundle_paths(_handoff_root(), bundle_id, "latent")
        return _sha256(paths["manifest"]) if paths["manifest"].is_file() else float("nan")


NODE_CLASS_MAPPINGS = {
    "H3StageEncodePrompt": H3StageEncodePrompt,
    "H3StageAddKeyframes": H3StageAddKeyframes,
    "H3SaveConditioning": H3SaveConditioning,
    "H3LoadConditioning": H3LoadConditioning,
    "H3SaveLatent": H3SaveLatent,
    "H3LoadLatent": H3LoadLatent,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "H3StageEncodePrompt": "H3 Stage: Encode Prompt",
    "H3StageAddKeyframes": "H3 Stage: Add FL2 Keyframes",
    "H3SaveConditioning": "H3 Stage: Save Conditioning",
    "H3LoadConditioning": "H3 Stage: Load Conditioning",
    "H3SaveLatent": "H3 Stage: Save Joint AV Latent",
    "H3LoadLatent": "H3 Stage: Load Joint AV Latent",
}
