from __future__ import annotations

import base64
import hashlib
import importlib.util
import os
from pathlib import Path
import subprocess
from types import SimpleNamespace


def load_verifier_module():
    path = Path(__file__).resolve().parents[1] / "scripts/verify-sampler-runtime.py"
    spec = importlib.util.spec_from_file_location("verify_sampler_runtime", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_torch_header_record_verification_detects_tampering(tmp_path):
    verifier = load_verifier_module()
    site_packages = tmp_path / "site-packages"
    torch_root = site_packages / "torch"
    header = torch_root / "include/ATen/core/List_inl.h"
    header.parent.mkdir(parents=True)
    header.write_bytes(b"known torch header\n")
    (torch_root / "__init__.py").write_text("")

    record_dir = site_packages / "torch-2.11.0.dist-info"
    record_dir.mkdir()
    digest = base64.urlsafe_b64encode(hashlib.sha256(header.read_bytes()).digest()).decode().rstrip("=")
    relative = header.relative_to(site_packages).as_posix()
    (record_dir / "RECORD").write_text(f"{relative},sha256={digest},{header.stat().st_size}\n")
    torch_module = SimpleNamespace(__file__=str(torch_root / "__init__.py"))

    assert verifier.verify_torch_header_record(torch_module)["ok"] is True
    header.write_bytes(b"tampered\n")
    assert verifier.verify_torch_header_record(torch_module)["ok"] is False


def test_bootstrap_rejects_aliases_to_the_same_venv(tmp_path):
    root = Path(__file__).resolve().parents[1]
    base_venv = tmp_path / "base-venv"
    (base_venv / "bin").mkdir(parents=True)
    sampler_alias = tmp_path / "sampler-alias"
    sampler_alias.symlink_to(base_venv, target_is_directory=True)
    comfy_root = tmp_path / "ComfyUI"
    (comfy_root / ".git").mkdir(parents=True)
    tools = tmp_path / "tools"
    tools.mkdir()
    for command in ("ffmpeg", "nvidia-smi"):
        executable = tools / command
        executable.write_text("#!/bin/sh\nexit 0\n")
        executable.chmod(0o755)
    env = os.environ.copy()
    env.update(
        {
            "PATH": f"{tools}:{env['PATH']}",
            "MINIMAX_H3_RUNTIME_ROOT": str(tmp_path / "runtime"),
            "MINIMAX_H3_COMFY_ROOT": str(comfy_root),
            "MINIMAX_H3_PYTHON": str(base_venv / "bin/python"),
            "MINIMAX_H3_SAMPLER_PYTHON": str(sampler_alias / "bin/python"),
        }
    )

    result = subprocess.run(
        ["bash", str(root / "scripts/bootstrap-runtime.sh")],
        env=env,
        text=True,
        capture_output=True,
        timeout=30,
        check=False,
    )

    assert result.returncode == 1
    assert "resolve to the same virtual environment" in result.stderr


def test_bootstrap_accepts_distinct_venv_roots(tmp_path):
    root = Path(__file__).resolve().parents[1]
    base_venv = tmp_path / "base-venv"
    sampler_venv = tmp_path / "sampler-venv"
    (base_venv / "bin").mkdir(parents=True)
    (sampler_venv / "bin").mkdir(parents=True)
    comfy_root = tmp_path / "ComfyUI"
    (comfy_root / ".git").mkdir(parents=True)
    tools = tmp_path / "tools"
    tools.mkdir()
    fake_git = tools / "git"
    fake_git.write_text("#!/bin/sh\nexit 23\n")
    fake_git.chmod(0o755)
    for command in ("ffmpeg", "nvidia-smi"):
        executable = tools / command
        executable.write_text("#!/bin/sh\nexit 0\n")
        executable.chmod(0o755)
    env = os.environ.copy()
    env.update(
        {
            "PATH": f"{tools}:{env['PATH']}",
            "MINIMAX_H3_RUNTIME_ROOT": str(tmp_path / "runtime"),
            "MINIMAX_H3_COMFY_ROOT": str(comfy_root),
            "MINIMAX_H3_PYTHON": str(base_venv / "bin/python"),
            "MINIMAX_H3_SAMPLER_PYTHON": str(sampler_venv / "bin/python"),
        }
    )

    result = subprocess.run(
        ["bash", str(root / "scripts/bootstrap-runtime.sh")],
        env=env,
        text=True,
        capture_output=True,
        timeout=30,
        check=False,
    )

    assert result.returncode == 23
    assert "resolve to the same virtual environment" not in result.stderr


def test_public_runtime_configuration_declares_two_pinned_venvs():
    root = Path(__file__).resolve().parents[1]
    environment = (root / "examples/minimax-h3.env.example").read_text()
    bootstrap = (root / "scripts/bootstrap-runtime.sh").read_text()

    assert "MINIMAX_H3_PYTHON=/opt/minimax-h3-runtime/.venv/bin/python" in environment
    assert "MINIMAX_H3_SAMPLER_PYTHON=/opt/minimax-h3-runtime/.venv-cu130/bin/python" in environment
    assert "SAMPLER_PYTORCH_INDEX_URL=https://download.pytorch.org/whl/cu130" in environment
    assert "COMFY_KITCHEN_VERSION=0.2.26" in environment
    assert 'install_runtime "$VENV"' in bootstrap
    assert 'install_runtime "$SAMPLER_VENV"' in bootstrap
    assert '"$SAMPLER_VENV" -m pip install "comfy-kitchen==$COMFY_KITCHEN_VERSION"' in bootstrap
    assert '"$python_path" -m pip install "comfy-kitchen==$COMFY_KITCHEN_VERSION"' not in bootstrap
    assert "verify-sampler-runtime.py" in bootstrap
