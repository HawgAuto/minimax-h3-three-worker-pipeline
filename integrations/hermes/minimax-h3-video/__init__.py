"""Local MiniMax H3 FL2VA provider for Hermes' native video_generate tool."""

from __future__ import annotations

import base64
import json
import mimetypes
import os
from pathlib import Path
from typing import Any, Dict, List, Optional
import urllib.error
import urllib.request

from agent.video_gen_provider import (
    DEFAULT_ASPECT_RATIO,
    DEFAULT_RESOLUTION,
    VideoGenProvider,
    error_response,
    success_response,
)

DEFAULT_BASE_URL = "http://127.0.0.1:9396/v1"
MODEL_ID = "minimax-h3-fl2va"
MAX_IMAGE_BYTES = 50 * 1024 * 1024

_SIZE_MAP = {
    ("16:9", "480p"): "832x480",
    ("16:9", "720p"): "1344x768",
    ("9:16", "480p"): "480x832",
    ("9:16", "720p"): "768x1344",
    ("1:1", "480p"): "512x512",
    ("1:1", "720p"): "768x768",
}


def _provider_config() -> Dict[str, Any]:
    try:
        from hermes_cli.config import load_config

        cfg = load_config()
        section = cfg.get("video_gen") if isinstance(cfg, dict) else None
        local = section.get("minimax_h3") if isinstance(section, dict) else None
        return local if isinstance(local, dict) else {}
    except Exception:
        return {}


def _base_url() -> str:
    value = _provider_config().get("base_url")
    if isinstance(value, str) and value.strip():
        return value.rstrip("/")
    return os.getenv("MINIMAX_H3_VIDEO_BASE_URL", DEFAULT_BASE_URL).rstrip("/")


def _output_url(base_url: str, item_url: str | None) -> str | None:
    if not item_url:
        return None
    if item_url.startswith(("http://", "https://")):
        return item_url
    upstream_root = base_url.rstrip("/")
    if upstream_root.endswith("/v1"):
        upstream_root = upstream_root[:-3]
    return f"{upstream_root}/{item_url.lstrip('/')}"


def _read_limited(response) -> bytes:
    data = response.read(MAX_IMAGE_BYTES + 1)
    if len(data) > MAX_IMAGE_BYTES:
        raise ValueError(f"reference image exceeds the {MAX_IMAGE_BYTES // (1024 * 1024)} MiB cap")
    return data


def _image_as_data_url(value: str, role: str) -> str:
    value = value.strip()
    if value.startswith("data:"):
        return value
    if value.startswith("http://") or value.startswith("https://"):
        request = urllib.request.Request(value, headers={"User-Agent": "Hermes-MiniMax-H3/1.0"})
        with urllib.request.urlopen(request, timeout=60) as response:
            data = _read_limited(response)
            content_type = response.headers.get_content_type() or "application/octet-stream"
    else:
        path = Path(value).expanduser()
        if not path.is_file():
            raise ValueError(f"{role} is not an existing file: {path}")
        if path.stat().st_size > MAX_IMAGE_BYTES:
            raise ValueError(f"{role} exceeds the {MAX_IMAGE_BYTES // (1024 * 1024)} MiB cap")
        data = path.read_bytes()
        content_type = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
    if data.startswith(b"\x89PNG"):
        content_type = "image/png"
    elif data.startswith(b"\xff\xd8\xff"):
        content_type = "image/jpeg"
    elif data.startswith(b"RIFF") and data[8:12] == b"WEBP":
        content_type = "image/webp"
    else:
        raise ValueError(f"{role} must be a PNG, JPEG, or WebP image")
    return f"data:{content_type};base64,{base64.b64encode(data).decode('ascii')}"


class MiniMaxH3VideoProvider(VideoGenProvider):
    @property
    def name(self) -> str:
        return "minimax-h3-video"

    @property
    def display_name(self) -> str:
        return "MiniMax H3 FL2VA (local three-worker backend)"

    def is_available(self) -> bool:
        """Check the configured backend without issuing a generation request."""
        configured = os.getenv("MINIMAX_H3_VIDEO_HEALTH_URL", "").strip()
        if configured:
            health_url = configured
        else:
            root = _base_url()
            if root.endswith("/v1"):
                root = root[:-3]
            health_url = root.rstrip("/") + "/health"
        try:
            request = urllib.request.Request(health_url, method="GET")
            with urllib.request.urlopen(request, timeout=2) as response:
                return 200 <= response.status < 300
        except Exception:
            return False

    def list_models(self) -> List[Dict[str, Any]]:
        return [
            {
                "id": MODEL_ID,
                "display": "MiniMax H3 FL2VA INT8 ConvRot",
                "speed": "local / several minutes",
                "strengths": "Joint 24 fps video and 32 kHz stereo audio; T2V and first/last-frame conditioning",
                "price": "free/local",
                "modalities": ["text", "image"],
            }
        ]

    def default_model(self) -> Optional[str]:
        return MODEL_ID

    def get_setup_schema(self) -> Dict[str, Any]:
        return {
            "name": self.display_name,
            "badge": "local",
            "tag": "Local FL2VA backend with serial process-isolated workers",
            "env_vars": [],
        }

    def capabilities(self) -> Dict[str, Any]:
        return {
            "modalities": ["text", "image"],
            "aspect_ratios": ["16:9", "9:16", "1:1"],
            "resolutions": ["480p", "720p"],
            "max_duration": 15,
            "min_duration": 4,
            "supports_audio": True,  # Audio is always generated; there is no toggle.
            "supports_negative_prompt": False,
            "max_reference_images": 1,
        }

    def generate(
        self,
        prompt: str,
        *,
        model: Optional[str] = None,
        image_url: Optional[str] = None,
        reference_image_urls: Optional[List[str]] = None,
        duration: Optional[int] = None,
        aspect_ratio: str = DEFAULT_ASPECT_RATIO,
        resolution: str = DEFAULT_RESOLUTION,
        negative_prompt: Optional[str] = None,
        audio: Optional[bool] = None,
        seed: Optional[int] = None,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        del negative_prompt, kwargs
        prompt = (prompt or "").strip()
        selected_model = model or MODEL_ID
        if not prompt:
            return error_response(error="prompt is required", error_type="invalid_request", provider=self.name)
        if selected_model not in {MODEL_ID, "minimax-h3", "fl2va"}:
            return error_response(
                error=f"unsupported model {selected_model!r}; use {MODEL_ID!r}",
                error_type="invalid_model",
                provider=self.name,
                model=selected_model,
                prompt=prompt,
                aspect_ratio=aspect_ratio,
            )
        if aspect_ratio not in {"16:9", "9:16", "1:1"}:
            aspect_ratio = "16:9"
        if resolution not in {"480p", "720p"}:
            resolution = "720p" if resolution == "1080p" else "480p"
        size = _SIZE_MAP[(aspect_ratio, resolution)]
        requested_duration = int(duration or _provider_config().get("duration") or 4)
        requested_duration = max(4, min(15, requested_duration))
        references = reference_image_urls or []
        if len(references) > 1:
            return error_response(
                error="MiniMax H3 accepts at most one reference_image_url here; it is used as the last frame",
                error_type="invalid_request",
                provider=self.name,
                model=selected_model,
                prompt=prompt,
                aspect_ratio=aspect_ratio,
            )

        payload: Dict[str, Any] = {
            "model": MODEL_ID,
            "prompt": prompt,
            "size": size,
            "duration": requested_duration,
            "steps": int(_provider_config().get("steps") or 20),
            "seed": int(seed) if seed is not None else -1,
            "filename_prefix": "hermes_video",
        }
        try:
            if image_url:
                payload["first_image_b64"] = _image_as_data_url(image_url, "image_url")
            if references:
                payload["last_image_b64"] = _image_as_data_url(references[0], "reference_image_urls[0]")
        except (OSError, ValueError, urllib.error.URLError) as exc:
            return error_response(
                error=str(exc),
                error_type="invalid_reference_image",
                provider=self.name,
                model=selected_model,
                prompt=prompt,
                aspect_ratio=aspect_ratio,
            )

        endpoint = _base_url() + "/videos/generations"
        request = urllib.request.Request(
            endpoint,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        timeout = float(_provider_config().get("timeout") or 10800)
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                body = json.loads(response.read().decode("utf-8", "replace"))
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", "replace")[:4000]
            return error_response(
                error=f"MiniMax H3 endpoint returned HTTP {exc.code}: {detail}",
                error_type="http_error",
                provider=self.name,
                model=selected_model,
                prompt=prompt,
                aspect_ratio=aspect_ratio,
            )
        except Exception as exc:
            return error_response(
                error=f"failed to call MiniMax H3 endpoint: {exc}",
                error_type="provider_error",
                provider=self.name,
                model=selected_model,
                prompt=prompt,
                aspect_ratio=aspect_ratio,
            )

        try:
            item = body["data"][0]
            output = Path(item["file"])
            if not output.is_file() or output.stat().st_size <= 0:
                raise ValueError(f"endpoint returned a missing or empty output path: {output}")
            probe = item.get("ffprobe") or {}
            stream_types = {stream.get("codec_type") for stream in probe.get("streams", [])}
            if stream_types and not {"video", "audio"}.issubset(stream_types):
                raise ValueError(f"verified output does not include both audio and video: {stream_types}")
        except (KeyError, IndexError, TypeError, ValueError) as exc:
            return error_response(
                error=f"invalid MiniMax H3 response: {exc}",
                error_type="provider_response_error",
                provider=self.name,
                model=selected_model,
                prompt=prompt,
                aspect_ratio=aspect_ratio,
            )

        modality = "image" if image_url else "text"
        return success_response(
            video=str(output.resolve()),
            model=MODEL_ID,
            prompt=prompt,
            modality=modality,
            aspect_ratio=aspect_ratio,
            duration=requested_duration,
            provider=self.name,
            extra={
                "url": _output_url(_base_url(), item.get("url")),
                "parameters": item.get("parameters"),
                "elapsed_seconds": item.get("elapsed_seconds"),
                "ffprobe": probe,
                "revisions": item.get("revisions"),
                "endpoint": endpoint,
                "resolution": resolution,
                "size": size,
                "native_audio": True,
                "audio_requested": audio,
            },
        )


def register(ctx) -> None:
    ctx.register_video_gen_provider(MiniMaxH3VideoProvider())
