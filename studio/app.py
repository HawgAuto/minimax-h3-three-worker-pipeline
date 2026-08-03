from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import requests
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

LLAMA_SWAP_API = os.getenv("LLAMA_SWAP_API", "http://127.0.0.1:8080").rstrip("/")
MINIMAX_MODEL = os.getenv("MINIMAX_MODEL", "minimax-h3-fl2va")
MINIMAX_API = os.getenv(
    "MINIMAX_API",
    f"{LLAMA_SWAP_API}/upstream/{MINIMAX_MODEL}",
).rstrip("/")
DATA_ROOT = Path(
    os.getenv(
        "MINIMAX_H3_DATA_ROOT",
        str(Path.home() / ".local/share/minimax-h3-three-worker"),
    )
).expanduser().resolve()
OUTPUT_DIR = Path(os.getenv("MINIMAX_OUTPUT_DIR", str(DATA_ROOT / "outputs"))).expanduser().resolve()
STATIC_DIR = Path(__file__).resolve().with_name("static")
MAX_IMAGE_BYTES = int(os.getenv("MINIMAX_H3_MAX_IMAGE_BYTES", str(50 * 1024 * 1024)))

app = FastAPI(title="MiniMax H3 Studio")
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


def _response_json_or_empty(response: requests.Response) -> dict[str, Any]:
    if not response.content.strip():
        return {}
    try:
        body = response.json()
    except requests.exceptions.JSONDecodeError:
        return {"text": response.text.strip()}
    return body if isinstance(body, dict) else {"value": body}


def _running_models() -> list[dict[str, Any]]:
    try:
        response = requests.get(f"{LLAMA_SWAP_API}/running", timeout=5)
        if response.status_code != 200:
            return []
        return response.json().get("running", [])
    except Exception:
        return []


def _is_running() -> bool:
    return any(item.get("model") == MINIMAX_MODEL for item in _running_models())


def _safe_output(relative_path: str) -> Path:
    candidate = (OUTPUT_DIR / relative_path).resolve()
    try:
        candidate.relative_to(OUTPUT_DIR.resolve())
    except ValueError as exc:
        raise HTTPException(status_code=400, detail="invalid output path") from exc
    if not candidate.is_file():
        raise HTTPException(status_code=404, detail="output not found")
    return candidate


@app.get("/")
def root():
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/health")
def health() -> dict[str, Any]:
    running = _is_running()
    upstream = None
    if running:
        try:
            response = requests.get(f"{MINIMAX_API}/health", timeout=10)
            upstream = {"status_code": response.status_code, "body": response.json()}
        except Exception as exc:
            upstream = {"ok": False, "error": str(exc)}
    return {
        "ok": True,
        "model": MINIMAX_MODEL,
        "running": running,
        "upstream": upstream,
        "llama_swap_api": LLAMA_SWAP_API,
        "minimax_api": MINIMAX_API,
    }


@app.post("/start")
def start() -> dict[str, Any]:
    try:
        response = requests.get(f"{MINIMAX_API}/health", timeout=300)
        body = response.json()
        return {
            "ok": response.status_code == 200 and body.get("ok") is True,
            "status_code": response.status_code,
            "upstream": body,
        }
    except Exception as exc:
        return {"ok": False, "error": str(exc)}


@app.post("/unload")
def unload() -> dict[str, Any]:
    try:
        response = requests.post(
            f"{LLAMA_SWAP_API}/api/models/unload/{MINIMAX_MODEL}",
            timeout=120,
        )
        body = _response_json_or_empty(response)
        return {
            "ok": 200 <= response.status_code < 300,
            "status_code": response.status_code,
            "body": body,
        }
    except Exception as exc:
        return {"ok": False, "error": str(exc)}


@app.get("/state")
def state() -> dict[str, Any]:
    if not _is_running():
        return {"backend": "unloaded", "model": MINIMAX_MODEL}
    try:
        response = requests.get(f"{MINIMAX_API}/state", timeout=10)
        return response.json()
    except Exception as exc:
        return {"backend": "error", "error": str(exc)}


@app.get("/recent")
def recent(limit: int = 12) -> dict[str, Any]:
    files = sorted(
        (path for path in OUTPUT_DIR.rglob("*.mp4") if path.is_file()),
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )[: max(1, min(limit, 50))]
    return {
        "ok": True,
        "outputs": [
            {
                "name": path.name,
                "relative": path.resolve().relative_to(OUTPUT_DIR.resolve()).as_posix(),
                "url": f"/outputs/{path.resolve().relative_to(OUTPUT_DIR.resolve()).as_posix()}",
                "bytes": path.stat().st_size,
                "modified": path.stat().st_mtime,
            }
            for path in files
        ],
    }


@app.get("/outputs/{relative_path:path}")
def output(relative_path: str):
    path = _safe_output(relative_path)
    return FileResponse(path, media_type="video/mp4", filename=path.name)


async def _read_upload(upload: UploadFile, role: str) -> bytes:
    data = await upload.read(MAX_IMAGE_BYTES + 1)
    if len(data) > MAX_IMAGE_BYTES:
        raise HTTPException(
            status_code=413,
            detail=f"{role} exceeds the {MAX_IMAGE_BYTES // (1024 * 1024)} MiB cap",
        )
    return data


@app.post("/generate")
async def generate(
    prompt: str = Form(...),
    size: str = Form("832x480"),
    duration: float = Form(4.0),
    steps: int = Form(20),
    seed: int = Form(-1),
    filename_prefix: str = Form("minimax_h3"),
    first_frame: UploadFile | None = File(None),
    last_frame: UploadFile | None = File(None),
) -> dict[str, Any]:
    files = {}
    if first_frame is not None:
        files["first_frame"] = (
            first_frame.filename or "first.png",
            await _read_upload(first_frame, "first_frame"),
            first_frame.content_type or "application/octet-stream",
        )
    if last_frame is not None:
        files["last_frame"] = (
            last_frame.filename or "last.png",
            await _read_upload(last_frame, "last_frame"),
            last_frame.content_type or "application/octet-stream",
        )
    data = {
        "prompt": prompt,
        "size": size,
        "duration": str(duration),
        "steps": str(steps),
        "seed": str(seed),
        "filename_prefix": filename_prefix,
    }
    try:
        response = requests.post(
            f"{MINIMAX_API}/generate",
            data=data,
            files=files or None,
            timeout=10800,
        )
        try:
            body = response.json()
        except Exception:
            body = {"raw": response.text[:4000]}
        if response.status_code != 200:
            return {"ok": False, "status_code": response.status_code, "response": body}
        if isinstance(body, dict) and isinstance(body.get("file"), str):
            path = Path(body["file"])
            try:
                relative = path.resolve().relative_to(OUTPUT_DIR.resolve()).as_posix()
                body["ui_url"] = f"/outputs/{relative}"
            except ValueError:
                pass
        return body
    except Exception as exc:
        return {"ok": False, "error": str(exc)}
