"""The self-hosted model client (vqa/llm/local_client.py), against a fake
OpenAI-compatible server on loopback: no GPU, no network, no API spend."""

from __future__ import annotations

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from vqa.answer.writer import AnswerWriter
from vqa.llm.client import LLMBadJSON, LLMClient, LLMTruncated
from vqa.llm.local_client import (LocalCallError, LocalLLMClient, client_for, is_local, local_client,
                                  resolve_model)
from vqa.parsing.claude_parser import ClaudeParser
from vqa.parsing.wire import WParse, json_schema
from vqa.perception.cache import scene_key

MODEL_ID = "qwen3.5-9b-q4_k_m"

GOOD = {"out_of_scope": False, "missing_slots": [],
        "program": {"intent": "forbidden", "action": "enter", "vehicle": {"vehicle_class": "car"},
                    "when": {"start": "06:00", "end": "22:00", "quantifier": "all"}}}
BAD = {"program": {"intent": "lanes_for", "vehicle": {"vehicle_class": "every_vehicle"}}}


class FakeServer:
    """llama-server's two endpoints. `replies` are consumed one per chat request: a dict
    (the reply's JSON content), a str (raw content), ("status", code), ("sleep", s, reply)
    or ("finish", reason, content)."""

    def __init__(self, replies, served=(MODEL_ID,)):
        self.replies, self.served, self.requests = list(replies), list(served), []
        outer = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def _send(self, code, body):
                data = json.dumps(body).encode()
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                try:
                    self.wfile.write(data)
                except (BrokenPipeError, ConnectionResetError):
                    pass

            def do_GET(self):
                assert self.path == "/v1/models"
                self._send(200, {"object": "list", "data": [{"id": m} for m in outer.served]})

            def do_POST(self):
                assert self.path == "/v1/chat/completions"
                n = int(self.headers["Content-Length"])
                req = json.loads(self.rfile.read(n))
                req["_auth"] = self.headers.get("Authorization")
                outer.requests.append(req)
                r = outer.replies.pop(0)
                finish = "stop"
                if isinstance(r, tuple) and r[0] == "status":
                    return self._send(r[1], {"error": {"message": "loading model"}})
                if isinstance(r, tuple) and r[0] == "sleep":
                    time.sleep(r[1])
                    r = r[2]
                if isinstance(r, tuple) and r[0] == "finish":
                    finish, r = r[1], r[2]
                content = r if isinstance(r, str) else json.dumps(r)
                self._send(200, {"id": "chatcmpl-1", "object": "chat.completion", "model": req["model"],
                                 "choices": [{"index": 0, "finish_reason": finish,
                                              "message": {"role": "assistant", "content": content}}],
                                 "usage": {"prompt_tokens": 1234, "completion_tokens": 56}})

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.httpd.daemon_threads = True
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}/v1"
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def close(self):
        self.httpd.shutdown()
        self.httpd.server_close()


@pytest.fixture(autouse=True)
def tmp_log(tmp_path, monkeypatch):
    monkeypatch.setenv("VQA_LOG_DIR", str(tmp_path))
    for k in ("VQA_LOCAL_BASE_URL", "VQA_LOCAL_MODEL", "VQA_LOCAL_PARSER_MODEL", "VQA_LOCAL_PARSER_BASE_URL",
              "VQA_LOCAL_TIMEOUT", "VQA_LOCAL_API_KEY"):
        monkeypatch.delenv(k, raising=False)


@pytest.fixture
def server(request):
    servers = []

    def make(replies, **kw):
        s = FakeServer(replies, **kw)
        servers.append(s)
        return s
    yield make
    for s in servers:
        s.close()


def log_records(tmp_path):
    return [json.loads(x) for x in (tmp_path / "api_calls.jsonl").read_text().splitlines()]


def client(srv, **kw):
    return LocalLLMClient(model="local:" + MODEL_ID, base_url=srv.url, backoff=0.0, **kw)


# ---------------------------------------------------------------- one call

def test_schema_valid_reply(server, tmp_path):
    srv = server([GOOD])
    c = client(srv, schemas={"parse": json_schema()})
    r = c.json_reply(system="SYS", user="Question: ...", purpose="parse", effort="medium", max_tokens=800)
    assert r.data == GOOD and r.cost_usd == 0.0
    assert r.usage == {"input_tokens": 1234, "output_tokens": 56, "cache_read_tokens": 0, "cache_write_tokens": 0}
    req = srv.requests[0]
    assert req["model"] == MODEL_ID and req["max_tokens"] == 800 and req["temperature"] == 0
    assert req["messages"] == [{"role": "system", "content": "SYS"}, {"role": "user", "content": "Question: ..."}]
    assert req["response_format"]["type"] == "json_schema"
    assert req["response_format"]["json_schema"]["schema"] == WParse.model_json_schema()
    assert req["chat_template_kwargs"] == {"enable_thinking": False}
    assert req["_auth"] == "Bearer local"
    rec = log_records(tmp_path)[-1]
    assert rec["backend"] == "local" and rec["model"] == "local:" + MODEL_ID and rec["status"] == "ok"
    assert rec["cost_usd"] == 0.0 and rec["latency_s"] >= 0 and rec["served_model"] == MODEL_ID
    assert rec["input_tokens"] == 1234 and rec["effort"] == "medium"


def test_no_schema_asks_for_a_json_object(server):
    srv = server([{"answer": "x"}])
    c = client(srv)
    c.json_reply(system="S", user="u", purpose="answer")
    assert srv.requests[0]["response_format"] == {"type": "json_object"}


def test_call_schema_wins_over_the_purpose_schema(server):
    srv = server([{"a": 1}])
    c = client(srv, schemas={"x": {"type": "object"}})
    c.json_reply(system="S", user="u", purpose="x", output_schema={"type": "object", "required": ["a"]})
    assert srv.requests[0]["response_format"]["json_schema"]["schema"]["required"] == ["a"]


def test_image_blocks_become_data_uris(server):
    srv = server([{"signs": []}])
    c = client(srv)
    user = [{"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": "QUJD"}},
            {"type": "text", "text": "Read the road signs."}]
    c.json_reply(system="S", user=user, purpose="scene")
    assert srv.requests[0]["messages"][1]["content"] == [
        {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,QUJD"}},
        {"type": "text", "text": "Read the road signs."}]


def test_think_block_is_dropped(server):
    srv = server(['<think>\nhmm\n</think>\n{"a": 1}'])
    assert client(srv).json_reply(system="S", user="u").data == {"a": 1}


def test_bad_json_and_truncation_raise_like_the_claude_client(server, tmp_path):
    srv = server(["not json", ("finish", "length", '{"a"')])
    c = client(srv)
    with pytest.raises(LLMBadJSON) as e:
        c.json_reply(system="S", user="u")
    assert e.value.raw_text == "not json" and e.value.cost_usd == 0.0
    with pytest.raises(LLMTruncated):
        c.json_reply(system="S", user="u")
    assert [r["status"] for r in log_records(tmp_path)] == ["bad_json", "max_tokens"]


# ---------------------------------------------------------------- retry with the validator's errors

def test_invalid_reply_then_retry_through_the_parser(server, engine):
    srv = server([BAD, GOOD])
    p = ClaudeParser(llm=client(srv), engine=engine, context_year=2026, prompt_version="v18")
    r = p.parse("Xe ô tô không được phép đi vào từ 6:00 đến 22:00, đúng hay sai?")
    assert r.status == "ok" and r.attempts == 2 and r.cost_usd == 0.0
    assert r.query.program.intent == "forbidden"
    second = srv.requests[1]["messages"]
    assert [m["role"] for m in second] == ["system", "user", "assistant", "user"]
    assert "every_vehicle" in second[3]["content"]
    # the parser registers the wire schema on a local client
    assert srv.requests[0]["response_format"]["json_schema"]["schema"] == json_schema()


def test_bad_json_then_retry_through_the_parser(server, engine):
    srv = server(["Sure! here it is", GOOD])
    p = ClaudeParser(llm=client(srv), engine=engine, context_year=2026, prompt_version="v18")
    r = p.parse("...")
    assert r.status == "ok" and r.attempts == 2


def test_server_loading_503_is_retried(server):
    srv = server([("status", 503), {"a": 1}])
    assert client(srv).json_reply(system="S", user="u").data == {"a": 1}
    assert len(srv.requests) == 2


def test_http_error_is_an_llm_error(server, tmp_path):
    srv = server([("status", 500)])
    with pytest.raises(LocalCallError) as e:
        client(srv).json_reply(system="S", user="u")
    assert e.value.http_status == 500 and not e.value.timeout
    assert log_records(tmp_path)[-1]["status"] == "http_error"


# ---------------------------------------------------------------- timeout

def test_timeout(server, tmp_path):
    srv = server([("sleep", 1.0, {"a": 1})])
    c = client(srv, timeout=0.2)
    t0 = time.monotonic()
    with pytest.raises(LocalCallError) as e:
        c.json_reply(system="S", user="u", purpose="parse")
    assert e.value.timeout and time.monotonic() - t0 < 0.9
    assert len(srv.requests) == 1                      # a timeout is not retried
    rec = log_records(tmp_path)[-1]
    assert rec["status"] == "timeout" and rec["cost_usd"] == 0.0


def test_timeout_makes_the_parse_an_error(server, engine):
    srv = server([("sleep", 1.0, GOOD)])
    p = ClaudeParser(llm=client(srv, timeout=0.2), engine=engine, prompt_version="v18")
    r = p.parse("...")
    assert r.status == "error" and r.attempts == 1 and "no reply within" in r.errors[0]


def test_dropped_connection_is_retried(server):
    srv = server([{"a": 1}])                          # the second request finds no reply: dropped
    c = client(srv, retries=1)
    assert c.json_reply(system="S", user="u").data == {"a": 1}
    with pytest.raises(LocalCallError):
        c.json_reply(system="S", user="u")
    assert len(srv.requests) == 3


def test_unreachable_server(tmp_path):
    c = LocalLLMClient(model="local:x", base_url="http://127.0.0.1:9/v1", retries=1, backoff=0.0)
    with pytest.raises(LocalCallError):
        c.json_reply(system="S", user="u")


# ---------------------------------------------------------------- model ids and cache keys

def test_wrong_served_model_is_refused_before_any_call(server):
    srv = server([{"a": 1}], served=["gemma-3-12b-it"])
    with pytest.raises(LocalCallError, match="--alias"):
        client(srv).json_reply(system="S", user="u")
    assert srv.requests == []


def test_local_ids_never_share_a_cache_key_with_claude():
    sha = "0" * 64
    keys = {scene_key(sha, m, None, "scene/v5@x") for m in
            ("claude-haiku-5-5", "local:qwen3-vl-8b-instruct-q4_k_m", "local:gemma-3-12b-it")}
    assert len(keys) == 3
    assert LocalLLMClient(model="local:qwen3-vl-8b").model == "local:qwen3-vl-8b"


def test_env_configuration(monkeypatch):
    monkeypatch.setenv("VQA_LOCAL_MODEL", "base-model")
    monkeypatch.setenv("VQA_LOCAL_PARSER_MODEL", MODEL_ID)
    monkeypatch.setenv("VQA_LOCAL_PARSER_BASE_URL", "http://10.0.0.1:18080/v1/")
    monkeypatch.setenv("VQA_LOCAL_TIMEOUT", "30")
    c = local_client("local", role="parser")
    assert c.model == "local:" + MODEL_ID and c.base_url == "http://10.0.0.1:18080/v1" and c.timeout == 30
    assert local_client("local", role="writer").model == "local:base-model"
    assert resolve_model("local:abc") == "local:abc"
    with pytest.raises(ValueError):
        resolve_model("local:")


def test_client_for_switches_by_model_setting(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-not-a-key")
    assert isinstance(client_for("local:x"), LocalLLMClient)
    assert isinstance(client_for("claude-haiku-5-5", sdk=object()), LLMClient)
    assert is_local("local") and is_local("local:x") and not is_local("claude-sonnet-5-5")


def test_parser_and_writer_take_a_local_model(engine):
    p = ClaudeParser(model="local:" + MODEL_ID, engine=engine, prompt_version="v18")
    assert isinstance(p.llm, LocalLLMClient) and "parse" in p.llm.schemas
    w = AnswerWriter(model="local:" + MODEL_ID, version="v3")
    assert isinstance(w.llm, LocalLLMClient) and w.llm.model_id == MODEL_ID


def test_writer_through_the_local_client(server, engine):
    from vqa.schemas import Answer, Verdict
    srv = server([{"answer": "Có."}] * 2)            # the writer may retry after its own check
    w = AnswerWriter(llm=client(srv), version="v3", catalog=engine.catalog)
    res = w.write("Xe ô tô được đi thẳng không?", Answer(verdict=Verdict.yes), None)
    assert res.cost_usd == 0.0 and len(srv.requests) >= 1
