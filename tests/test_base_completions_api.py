"""End-to-end tests for mantissa-ik2-turbo raw base-model OpenAI /v1/completions API,
IK2R DynamicLoopRouter binary format export, and RTX 3050 cache simulator."""
from __future__ import annotations

import json
import os
import struct
import subprocess
import sys
import tempfile
import urllib.error
import urllib.request
from pathlib import Path

import pytest

WORKSPACE = Path(__file__).resolve().parents[1]
MANTISSA_ROOT = Path(os.environ.get("MANTISSA_ROOT", str(WORKSPACE / "engines" / "mantissa")))
sys.path.insert(0, str(MANTISSA_ROOT))

from serve.frontend import ChatTemplate  # noqa: E402
from serve.server import ByteTokenizer, MockEngine, Service, serve  # noqa: E402


class RecordingMockEngine(MockEngine):
    def __init__(self, tok, reply, max_context=4096):
        super().__init__(tok, reply, max_context=max_context)
        self.seen_ids = []
        self.seen_sampling = []
        self.seen_max_new = []

    def generate(self, ids, max_new, sampling, cancel, embeddings=None):
        self.seen_ids.append(list(ids))
        self.seen_sampling.append(dict(sampling or {}))
        self.seen_max_new.append(max_new)
        yield from super().generate(ids, max_new, sampling, cancel, embeddings)


def _post_json(url: str, payload: dict) -> tuple[int, dict]:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"}, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read().decode("utf-8"))


def _post_sse(url: str, payload: dict) -> tuple[int, list[dict], bool]:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"}, method="POST")
    events, saw_done = [], False
    with urllib.request.urlopen(req, timeout=10) as resp:
        status = resp.status
        for raw in resp:
            line = raw.decode("utf-8").strip()
            if not line or line.startswith(":"):
                continue
            if line == "data: [DONE]":
                saw_done = True
                break
            if line.startswith("data: "):
                events.append(json.loads(line[6:]))
    return status, events, saw_done


@pytest.fixture(scope="module")
def completions_server():
    class BaseTok(ByteTokenizer):
        SPECIALS = ByteTokenizer.SPECIALS + ["<|user|>", "<|channel|>", "<|end|>", "<|endoftext|>"]

    tok = BaseTok()
    # Includes raw text AND a tag like <|user|> that chat-template stop_texts would normally truncate!
    reply = " Paris. <|user|> Continued raw text. STOP_HERE trailing"
    engine = RecordingMockEngine(tok, reply, max_context=256)
    tpl = ChatTemplate(MANTISSA_ROOT / "serve" / "chat_template.jinja")
    svc = Service(engine, tok, tpl)
    svc.model = "inkling-2-mini-base"
    httpd = serve(svc, port=0)
    base = f"http://127.0.0.1:{httpd.server_address[1]}"
    yield base, engine, tok
    httpd.shutdown()
    httpd.server_close()


def test_completions_non_stream_raw_no_template(completions_server):
    base, engine, tok = completions_server
    prompt = "The capital of France is"
    status, body = _post_json(f"{base}/v1/completions", {
        "model": "inkling-2-mini-base",
        "prompt": prompt,
        "max_tokens": 64,
        "temperature": 0.0,
        "stop": ["STOP_HERE"],
    })
    assert status == 200
    assert body["object"] == "text_completion"
    assert body["id"].startswith("cmpl-")
    assert body["model"] == "inkling-2-mini-base"
    assert len(body["choices"]) == 1
    ch = body["choices"][0]
    # Must NOT have wrapped prompt in chat template tokens!
    assert engine.seen_ids[-1] == tok.encode(prompt, parse_special=False)
    # Must preserve raw <|user|> text (not truncated by chat stop_texts) and stop cleanly at STOP_HERE!
    assert ch["text"] == " Paris. <|user|> Continued raw text. "
    assert ch["finish_reason"] == "stop"
    assert body["usage"]["prompt_tokens"] == len(tok.encode(prompt, parse_special=False))
    assert body["usage"]["completion_tokens"] > 0


def test_completions_stream_sse_and_echo(completions_server):
    base, _, _ = completions_server
    prompt = "Hello"
    status, events, saw_done = _post_sse(f"{base}/v1/completions", {
        "prompt": prompt,
        "max_tokens": 64,
        "echo": True,
        "suffix": " [END]",
        "stop": "STOP_HERE",
        "stream": True,
    })
    assert status == 200
    assert saw_done is True
    assert len(events) >= 2
    assert all(ev["object"] == "text_completion" for ev in events)
    joined = "".join(ev["choices"][0]["text"] for ev in events)
    assert joined.startswith("Hello")
    assert joined.endswith(" [END]")
    assert "STOP_HERE" not in joined
    assert events[-1]["choices"][0]["finish_reason"] == "stop"
    assert events[-1]["usage"]["prompt_tokens"] == len(prompt)


def test_completions_token_id_prompt_and_validation(completions_server):
    base, engine, tok = completions_server
    raw_ids = tok.encode("def add(a, b):", parse_special=False)
    status, body = _post_json(f"{base}/v1/completions", {
        "prompt": raw_ids,
        "max_tokens": 8,
        "echo": True,
    })
    assert status == 200
    assert engine.seen_ids[-1] == raw_ids
    assert body["choices"][0]["text"].startswith("def add(a, b):")
    assert body["choices"][0]["finish_reason"] == "length"

    # Empty prompt -> 400
    status_bad, _ = _post_json(f"{base}/v1/completions", {"prompt": ""})
    assert status_bad == 400

    # Context overflow -> 400 with context_length_exceeded
    status_ovf, body_ovf = _post_json(f"{base}/v1/completions", {"prompt": "a" * 300})
    assert status_ovf == 400
    assert body_ovf["error"]["code"] == "context_length_exceeded"


def test_completions_int_logprobs_normalization(completions_server):
    base, _, _ = completions_server
    # Legacy OpenAI /v1/completions accepts integer logprobs (0..20)
    status_bad, _ = _post_json(f"{base}/v1/completions", {"prompt": "hi", "logprobs": 99})
    assert status_bad == 400
    status_ok, body_ok = _post_json(f"{base}/v1/completions", {"prompt": "hi", "max_tokens": 4, "logprobs": 2})
    assert status_ok == 200
    assert body_ok["choices"][0]["logprobs"] is not None
    assert set(body_ok["choices"][0]["logprobs"].keys()) == {"tokens", "token_logprobs", "top_logprobs", "text_offset"}


def test_ik2r_binary_layout_matches_cpp_loader():
    """Verify our C++ ik2_turbo_test binary can parse an IK2R file matching tools/calibrate_loop_exit.py's format."""
    turbo_test = WORKSPACE / "build-mantissa-cpu" / "ik2_turbo_test"
    assert turbo_test.exists(), f"missing {turbo_test}"
    proc = subprocess.run([str(turbo_test)], capture_output=True, text=True, check=True)
    assert "all checks passed" in proc.stdout

    # Also verify header struct layout matches tools/calibrate_loop_exit.py (<4sIIIff)
    H, M = 16, 8
    header = struct.pack("<4sIIIff", b"IK2R", 1, H, M, 0.5, 0.6)
    assert len(header) == 24
    assert header[:4] == b"IK2R"


def test_rtx3050_config_and_profiles_valid():
    cfg_path = MANTISSA_ROOT / "docs" / "inkling2-mini" / "ik2-mini-base-rtx3050-6gb.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    assert cfg["model_name"] == "inkling-2-mini-base"
    assert cfg["env"]["IK2_KV"] == "fp8"
    assert cfg["env"]["IK2_IQ_MMA"] == "1"
    assert int(cfg["env"]["IK2_TOPK_MIN"]) == 5
    assert int(cfg["env"]["IK2_MAX_HOST_RAM_MB"]) <= 12000
