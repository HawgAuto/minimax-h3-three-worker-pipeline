#!/usr/bin/env python3
from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from pathlib import Path

ASSETS = {
    "MiniMax_H3_FL2VA_pruned_int8_convrot.safetensors": {
        "relative": "MiniMax_H3_FL2VA_pruned_int8_convrot.safetensors",
        "bytes": 20_970_379_688,
        "sha256": "f07a54277ca85b59e5243a924fb5c54d79768f820fc4155c1b614b6f613e9dbf",
        "required": True,
        "source": "Abiray/Minimax-H3-nvfp4-INT4-INT8-Convrot",
        "revision": "8934a2f90cb410a3b430ecce81c1791cd92377ff",
    },
    "qwen3vl_32b_minimax_h3-Q4_K_M.gguf": {
        "relative": "text_encoders/qwen3vl_32b_minimax_h3-Q4_K_M.gguf",
        "bytes": 14_576_977_960,
        "sha256": "ccfaa8d786cafce211cb4cd3ab69b64a5240f124eb237d62c0178e58d3ba5121",
        "required": True,
        "source": "Abiray/MiniMax-H3-GGUF",
        "revision": "d455f3ef499c708e2dc14366027a485533fe60c9",
    },
    "qwen3vl_32b_minimax_h3_int4_convrot.safetensors": {
        "relative": "text_encoders/qwen3vl_32b_minimax_h3_int4_convrot.safetensors",
        "bytes": 14_952_506_709,
        "sha256": "f0af0c74d56f615b72a1c7c745a5fb4e218b1c73f08f5031b25148e5479d100a",
        "required": False,
        "source": "Abiray/Minimax-H3-nvfp4-INT4-INT8-Convrot",
        "revision": "8934a2f90cb410a3b430ecce81c1791cd92377ff",
    },
    "minimax_h3_video_vae_fp16.safetensors": {
        "relative": "vae/minimax_h3_video_vae_fp16.safetensors",
        "bytes": 5_207_808_557,
        "sha256": "88539d729fd7e9f9de765498428cd8e9152b8420317ec0e7542a362fffb7e0e1",
        "required": True,
        "source": "Abiray/MiniMax-H3-GGUF",
        "revision": "d455f3ef499c708e2dc14366027a485533fe60c9",
    },
    "minimax_h3_audio_vae_fp32.safetensors": {
        "relative": "vae/minimax_h3_audio_vae_fp32.safetensors",
        "bytes": 605_254_869,
        "sha256": "83043bf3afccf4cab4d7e114f6e04607e9687bef16930a2f6088d721a893d3c4",
        "required": True,
        "source": "Abiray/MiniMax-H3-GGUF",
        "revision": "d455f3ef499c708e2dc14366027a485533fe60c9",
    },
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    root_value = os.getenv("MINIMAX_H3_ASSET_ROOT")
    if not root_value:
        print("MINIMAX_H3_ASSET_ROOT is required", file=sys.stderr)
        return 2
    root = Path(root_value).expanduser().resolve()
    report = {"schema": 1, "created_at": time.time(), "files": {}, "ok": True}

    for name, expected in ASSETS.items():
        path = root / expected["relative"]
        present = path.is_file()
        size = path.stat().st_size if present else None
        digest = sha256(path) if present and size == expected["bytes"] else None
        ok = present and size == expected["bytes"] and digest == expected["sha256"]
        if expected["required"] and not ok:
            report["ok"] = False
        report["files"][name] = {
            "relative": expected["relative"],
            "required": expected["required"],
            "source": expected["source"],
            "revision": expected["revision"],
            "expected_bytes": expected["bytes"],
            "actual_bytes": size,
            "expected_sha256": expected["sha256"],
            "actual_sha256": digest,
            "mtime_ns": path.stat().st_mtime_ns if present else None,
            "ok": ok,
        }
        print(f"{'OK' if ok else 'MISSING' if not present else 'FAIL'}  {expected['relative']}")

    manifest = root / "verification.json"
    marker = root / ".download-complete-fl2va-hybrid"
    if report["ok"]:
        manifest.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
        marker.write_text("verified\n")
        print(f"verified manifest: {manifest}")
        return 0

    marker.unlink(missing_ok=True)
    failed_manifest = root / "verification.failed.json"
    failed_manifest.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(f"required assets failed verification; details: {failed_manifest}", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
