from __future__ import annotations

import importlib.util
from pathlib import Path

import requests


def load_ui_module():
    path = Path(__file__).resolve().parents[1] / "studio/app.py"
    spec = importlib.util.spec_from_file_location("minimax_h3_ui_app", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_empty_llama_swap_response_is_a_valid_empty_body():
    app = load_ui_module()
    response = requests.Response()
    response.status_code = 200
    response._content = b"\n"

    assert app._response_json_or_empty(response) == {}


def test_plain_text_llama_swap_success_is_preserved_without_json_parsing():
    app = load_ui_module()
    response = requests.Response()
    response.status_code = 200
    response._content = b"OK"
    response.headers["Content-Type"] = "text/plain; charset=utf-8"

    assert app._response_json_or_empty(response) == {"text": "OK"}
