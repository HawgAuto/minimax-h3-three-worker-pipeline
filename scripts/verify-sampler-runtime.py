#!/usr/bin/env python3
"""Fail-closed verifier for the dedicated sampler CUDA runtime."""
from __future__ import annotations

import argparse
import base64
import csv
import hashlib
import importlib
import json
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
import sys


def package_version(name: str) -> str | None:
    try:
        return version(name)
    except PackageNotFoundError:
        return None


def verify_torch_header_record(torch_module) -> dict[str, object]:
    package_root = Path(torch_module.__file__).resolve().parent
    site_packages = package_root.parent
    header = package_root / "include/ATen/core/List_inl.h"
    records = sorted(site_packages.glob("torch-*.dist-info/RECORD"))
    if not header.is_file() or len(records) != 1:
        return {
            "ok": False,
            "header": str(header),
            "record_count": len(records),
            "reason": "torch header or unique RECORD missing",
        }
    relative = header.relative_to(site_packages).as_posix()
    with records[0].open(newline="") as handle:
        row = next((entry for entry in csv.reader(handle) if entry and entry[0] == relative), None)
    if row is None or not row[1].startswith("sha256="):
        return {"ok": False, "header": str(header), "reason": "header hash absent from RECORD"}
    digest = base64.urlsafe_b64encode(hashlib.sha256(header.read_bytes()).digest()).decode().rstrip("=")
    actual = "sha256=" + digest
    return {
        "ok": actual == row[1] and str(header.stat().st_size) == row[2],
        "header": str(header),
        "record_hash": row[1],
        "actual_hash": actual,
        "record_size": row[2],
        "actual_size": header.stat().st_size,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--expected-cuda", help="Exact torch.version.cuda value, for example 13.0")
    parser.add_argument("--expected-cc", help="Exact compute capability, for example 8.6")
    parser.add_argument("--verify-torch-record", action="store_true")
    args = parser.parse_args()

    failures: list[str] = []
    try:
        torch = importlib.import_module("torch")
        torchvision = importlib.import_module("torchvision")
        torchaudio = importlib.import_module("torchaudio")
        triton = importlib.import_module("triton")
        ck = importlib.import_module("comfy_kitchen")
    except Exception as exc:
        print(json.dumps({"ok": False, "import_error": repr(exc)}, indent=2))
        return 1

    cuda_available = bool(torch.cuda.is_available())
    cc = None
    device = None
    if cuda_available:
        capability = torch.cuda.get_device_capability(0)
        cc = f"{capability[0]}.{capability[1]}"
        device = torch.cuda.get_device_name(0)
    else:
        failures.append("torch CUDA unavailable")

    try:
        backends = ck.list_backends()
    except Exception as exc:
        backends = {"error": repr(exc)}
        failures.append("comfy-kitchen backend registry failed")
    cuda_backend = backends.get("cuda", {}) if isinstance(backends, dict) else {}
    if not cuda_backend.get("available", False):
        failures.append("comfy-kitchen CUDA backend unavailable")
    if args.expected_cuda and torch.version.cuda != args.expected_cuda:
        failures.append(f"torch CUDA mismatch: {torch.version.cuda!r} != {args.expected_cuda!r}")
    if args.expected_cc and cc != args.expected_cc:
        failures.append(f"compute capability mismatch: {cc!r} != {args.expected_cc!r}")

    record = verify_torch_header_record(torch) if args.verify_torch_record else None
    if record is not None and not record["ok"]:
        failures.append("torch header differs from installed wheel RECORD")

    result = {
        "ok": not failures,
        "failures": failures,
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "torchvision": torchvision.__version__,
        "torchaudio": torchaudio.__version__,
        "triton": triton.__version__,
        "comfy_kitchen": package_version("comfy-kitchen"),
        "cuda_available": cuda_available,
        "device": device,
        "compute_capability": cc,
        "backends": backends,
        "torch_header_record": record,
    }
    print(json.dumps(result, indent=2, default=str))
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
