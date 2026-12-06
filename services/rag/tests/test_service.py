"""The RAG service (ns-vqa plan F2), on any machine: fake llama-servers and encoders, the real
index and train bank (skipped when services/rag's runtime files are absent, as in CI).

    cd services/rag && .venv/bin/python -m pytest -q tests
"""

from __future__ import annotations

import hashlib
import io
import json
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from text_based_rag import inference as qa
from text_based_rag import natural_qa_runner as runner
from text_based_rag import service as svc

ROOT = Path(__file__).resolve().parent.parent
ASSETS = (svc.CORPUS_CHUNKS / "corpus_vectors.npy").is_file() and (svc.DATASET / "train data").exists()
needs_assets = pytest.mark.skipif(not ASSETS, reason="services/rag runtime files not present")
PUBLIC_IDS = ["public_natural_0001", "public_natural_0002", "public_natural_0005", "public_natural_0026",
              "public_natural_0043", "public_natural_0097"]
FLAGS_C = ["--embedding-model", "f2llm-v2-0.6b", "--embedding-dtype", "bf16", "--answer-model", "qwen3.5-9b-gguf",
           "--corpus-chunks", str(svc.CORPUS_CHUNKS), "--reuse-precomputed-embeddings", "--fresh-captions",
           "--allow-incomplete-captions", "--fewshot-k", "5", "--context-size", "65536",
           "--current-context-budget", "20000", "--answer-max-tokens", "2048", "--corpus-k", "5", "--examples-k", "4",
           "--high-examples-k", "3", "--gate-low", "0.70", "--gate-high", "0.7835", "--weight-high", "0.87",
           "--weight-middle", "0.05", "--weight-low", "0.40"]


@pytest.fixture(scope="module")
def engine():
    e = svc.RagEngine()
    e.load_bank()
    return e


@pytest.fixture(scope="module")
def public(engine):
    """Public rows with their cached captions and query embeddings (the saved runs' inputs)."""
    _, rows = runner.load_rows(engine.root, "public_test")
    args = SimpleNamespace(split="public_test", caption_dir=None, train_caption_dir=None,
                           allow_incomplete_captions=True)
    captions, _ = runner.load_fresh_caption_artifacts(rows, engine.root, "public_test", args, qa)
    rows = [r for r in rows if r["id"] in PUBLIC_IDS]       # the caption check needs the whole split first
    path = ROOT / "artifacts/public-test/text_based_rag/natural_qa/query_embeddings/f2llm-v2-0.6b/embeddings.jsonl"
    cached = {r["id"]: r for r in map(json.loads, path.read_text(encoding="utf-8").splitlines()) if r["id"] in PUBLIC_IDS}
    return rows, captions, cached


# ---------------------------------------------------------------------- retrieval = the runner's
@needs_assets
def test_retrieval_matches_the_runners_own_run(engine, public, tmp_path):
    rows, captions, cached = public
    subprocess.run([sys.executable, "-m", "text_based_rag.natural_qa_runner", "--dataset-root", str(svc.DATASET),
                    "--split", "public_test", "--output-dir", str(tmp_path / "out"), *FLAGS_C, "--retrieval-only"],
                   cwd=ROOT, check=True, capture_output=True)
    expected = {r["id"]: r["retrieval"] for r in map(
        json.loads, (tmp_path / "out/public_test/retrievals.jsonl").read_text(encoding="utf-8").splitlines())}
    assert set(PUBLIC_IDS) <= set(expected)
    for row in rows:
        rep = engine.represent(row["question"], captions[row["id"]], row["id"])
        assert rep == cached[row["id"]]["representation"]
        got = engine.retrieve(np.asarray(cached[row["id"]]["vector"], dtype=np.float32), rep["text"],
                              row["question"], row["id"])
        assert len(got.pop("fewshot_neighbors")) == 5
        assert got == expected[row["id"]], row["id"]


# ---------------------------------------------------------------------- answer = answer_rows
class FakeAnswerServer:
    """apply-template/tokenize count characters; generate returns a reply derived from the messages."""
    url = "http://fake"

    def __init__(self):
        self.calls = []

    def launch(self, *a, **k): pass
    def close(self): pass

    def post(self, endpoint, payload):
        if endpoint == "/apply-template":
            return {"prompt": json.dumps(payload["messages"], ensure_ascii=False)}
        return {"tokens": list(range(len(payload["content"]) // 4))}

    def generate(self, messages, schema, max_tokens):
        self.calls.append(messages)
        h = hashlib.sha256(json.dumps(messages, ensure_ascii=False).encode()).hexdigest()[:8]
        return {k: f"{k} {h}" for k in qa.FIELDS}, {"completion_tokens": 7}


@needs_assets
def test_answer_one_gives_the_runners_prediction(engine, public):
    rows, captions, cached = public
    engine.answer_server = FakeAnswerServer()
    for row in rows[:3]:
        rep = engine.represent(row["question"], captions[row["id"]], row["id"])
        vec = np.asarray(cached[row["id"]]["vector"], dtype=np.float32)
        retrieval = engine.retrieve(vec, rep["text"], row["question"], row["id"])
        mine = engine.answer_one(row, rep["text"], retrieval)
        theirs = runner.answer_rows(svc.MemoryRun(), [row], {row["id"]: rep}, {row["id"]: {"retrieval": retrieval}},
                                    engine.registry, FakeAnswerServer(), svc._NoProgress(), 65536, 2048,
                                    engine.fewshot_data, 20000, True)[row["id"]]
        for k in ("elapsed_seconds",):
            mine.pop(k), theirs.pop(k)
        theirs = {k: v for k, v in theirs.items() if k not in ("id", "image_id", "question", "image")}
        assert mine == theirs, row["id"]
        assert mine["fewshot_used_ids"] and mine["answer"].startswith("final_answer")


# ---------------------------------------------------------------------- streaming = generate
REPLY = {"visual_matching": "Biển tròn", "legal_rule_extraction": "B.31", "option_evaluation": "đúng",
         "final_answer": 'Đây là biển "cấm đỗ xe ngày chẵn".\nÁp dụng 24 giờ.'}


class _Handler(BaseHTTPRequestHandler):
    def log_message(self, *a): pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        text = json.dumps(REPLY, ensure_ascii=False)       # raw UTF-8, as llama-server sends it
        if not body.get("stream"):
            out = json.dumps({"choices": [{"finish_reason": "stop", "message": {"content": text}}],
                              "usage": {"completion_tokens": 40}}, ensure_ascii=False).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(out)))
            self.end_headers()
            self.wfile.write(out)
            return
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")       # no charset, like llama-server
        self.end_headers()
        pieces = [text[i:i + 3] for i in range(0, len(text), 3)]
        for p in pieces:
            chunk = json.dumps({'choices': [{'delta': {'content': p}, 'finish_reason': None}]}, ensure_ascii=False)
            self.wfile.write(f"data: {chunk}\n\n".encode("utf-8"))
        self.wfile.write(f"data: {json.dumps({'choices': [{'delta': {}, 'finish_reason': 'stop'}]})}\n\n".encode())
        self.wfile.write(f"data: {json.dumps({'choices': [], 'usage': {'completion_tokens': 40}})}\n\n".encode())
        self.wfile.write(b"data: [DONE]\n\n")


@pytest.fixture
def llama():
    srv = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    s = runner.Server()
    s.url = f"http://127.0.0.1:{srv.server_address[1]}"
    yield s
    srv.shutdown()


def test_streaming_gives_the_same_payload_as_generate(llama):
    plain, usage = llama.generate([{"role": "user", "content": "x"}], svc.ANSWER_SCHEMA, 100)
    deltas = []
    streamed, usage2 = svc.generate_streaming(llama, [{"role": "user", "content": "x"}], svc.ANSWER_SCHEMA, 100,
                                              deltas.append)
    assert streamed == plain == REPLY and usage2 == usage
    fs = svc.FinalAnswerStream()
    assert "".join(fs.feed(d) for d in deltas) == REPLY["final_answer"]


# ---------------------------------------------------------------------- the HTTP API
class FakeEngine:
    def close(self): pass

    def ask(self, image, question, emit=None, stream=False):
        if question == "boom":
            raise RuntimeError("model down")
        if emit:
            emit("caption", {"status": "COMPLETED"})
            emit("retrieval", {"gate": "high", "laws": [{"law_id": "QCVN 41:2024/BGTVT", "article_id": "B.31"}]})
            if stream:
                for t in ("Đây là ", "biển cấm đỗ."):
                    emit("token", {"text": t})
        return svc.RagResult(answer="Đây là biển cấm đỗ.", analysis={}, citations=[], retrieved=[], gate="high",
                             s_max=0.9, fewshot_used_ids=[], caption_status="COMPLETED", timings={"total": 1.0},
                             usage=None)


def png() -> bytes:
    from PIL import Image
    buf = io.BytesIO()
    Image.new("RGB", (32, 32), (200, 0, 0)).save(buf, format="PNG")
    return buf.getvalue()


def test_the_api_answers_and_streams():
    from fastapi.testclient import TestClient
    from text_based_rag.service_api import create_app
    with TestClient(create_app(lambda: FakeEngine(), start=False)) as c:
        assert c.get("/health").json()["status"] == "ok"
        v = c.get("/version").json()
        assert v["config_version"] == svc.CONFIG_VERSION and v["llama_parallel"] == 1 and v["workers"] == 1
        r = c.post("/answer", files={"image": ("a.png", png(), "image/png")}, data={"question": "Biển gì?"})
        assert r.status_code == 200 and r.json()["answer"] == "Đây là biển cấm đỗ."
        s = c.post("/answer/stream", files={"image": ("a.png", png(), "image/png")}, data={"question": "Biển gì?"})
        names = [ln[7:] for ln in s.text.splitlines() if ln.startswith("event: ")]
        assert names == ["caption", "retrieval", "token", "token", "answer", "done"]
        assert c.post("/answer", files={"image": ("a.png", b"xx", "image/png")}, data={"question": "q"}).status_code == 415
        e = c.post("/answer", files={"image": ("a.png", png(), "image/png")}, data={"question": "boom"})
        assert e.status_code == 500 and "model down" in e.json()["detail"]


def test_health_reports_a_failed_start():
    from fastapi.testclient import TestClient
    from text_based_rag.service_api import create_app

    def broken():
        raise FileNotFoundError("no llama-server")
    with TestClient(create_app(broken)) as c:
        h = c.get("/health").json()
        assert h["status"] == "error" and "llama-server" in h["error"]
        r = c.post("/answer", files={"image": ("a.png", png(), "image/png")}, data={"question": "q"})
        assert r.status_code == 503


# ---------------------------------------------------------------------------- several at once
def test_workers_answer_requests_at_the_same_time(monkeypatch):
    """RAG_WORKERS=3: three slow requests take about the time of one (default 1: one at a time)."""
    import threading
    import time

    from fastapi.testclient import TestClient
    from text_based_rag.service_api import create_app

    class Slow(FakeEngine):
        def ask(self, image, question, emit=None, stream=False):
            time.sleep(0.4)
            return super().ask(image, question, emit, stream)

    def timed(workers):
        monkeypatch.setenv("RAG_WORKERS", str(workers))
        with TestClient(create_app(lambda: Slow(), start=False)) as c:
            t0 = time.monotonic()
            ts = [threading.Thread(target=lambda: c.post("/answer", data={"question": "Biển gì?"},
                                                           files={"image": ("a.png", png(), "image/png")}))
                  for _ in range(3)]
            [t.start() for t in ts]
            [t.join() for t in ts]
            return time.monotonic() - t0

    one, three = timed(1), timed(3)
    assert one > 1.1 and three < 0.9, (one, three)


def test_llama_servers_get_slots_with_the_full_context_each(monkeypatch, tmp_path):
    """RAG_LLAMA_PARALLEL=N: --parallel N and N times the context, so each slot keeps it all."""
    import subprocess

    from text_based_rag import natural_qa_runner as runner
    seen = []

    class P:
        returncode = None

        def __init__(self, cmd, **kw):
            seen.append(cmd)

        def poll(self):
            return None

    monkeypatch.setattr(subprocess, "Popen", P)
    monkeypatch.setattr(svc.requests, "get", lambda *a, **k: type("R", (), {"status_code": 200, "ok": True})())
    monkeypatch.setattr(runner.requests, "get", lambda *a, **k: type("R", (), {"status_code": 200, "ok": True})())
    for n in ("1", "4"):
        monkeypatch.setenv("RAG_LLAMA_PARALLEL", n)
        svc.CaptionServer(65536).launch(tmp_path)
        runner.Server().launch(type("Run", (), {"folder": tmp_path})(), False, 65536)
    flag = lambda cmd, f: cmd[cmd.index(f) + 1]  # noqa: E731
    assert [(flag(c, "--parallel"), flag(c, "-c")) for c in seen] == \
        [("1", "65536"), ("1", "65536"), ("4", "262144"), ("4", "262144")]
    monkeypatch.setenv("RAG_LLAMA_SLOT_CONTEXT", "32768")          # smaller slots save KV memory
    seen.clear()
    svc.CaptionServer(65536).launch(tmp_path)
    runner.Server().launch(type("Run", (), {"folder": tmp_path})(), False, 65536)
    assert [flag(c, "-c") for c in seen] == ["131072", "131072"]


def test_one_27b_server_captions_and_answers(monkeypatch, tmp_path):
    """Since 2026-12-06 the service starts one llama-server (the 27B with its projector) and sends
    the caption requests to it; no second model is loaded."""
    launched, posted = [], []
    monkeypatch.setattr(svc.RagEngine, "load_bank", lambda self: None)
    monkeypatch.setattr(runner, "NaturalEncoder", lambda *a, **k: object())
    monkeypatch.setattr(svc.Path, "is_file", lambda self: True)

    class FakeServer:
        def __init__(self, model_path=None, projector_path=None):
            self.model_path, self.projector_path, self.url = model_path, projector_path, "http://127.0.0.1:9"

        def launch(self, run, vision, context):
            launched.append((self.model_path, self.projector_path, vision, context))

    def post(url, json=None, timeout=None):
        posted.append(url)
        return type("R", (), {"raise_for_status": lambda self: None, "json": lambda self: {"choices": []}})()

    monkeypatch.setattr(runner, "Server", FakeServer)
    monkeypatch.setattr(svc.requests, "post", post)
    e = svc.RagEngine()
    e.start()
    assert launched == [(svc.MODEL_27B, svc.PROJECTOR_27B, True, 65536)]
    assert isinstance(e.caption_server, svc.SharedCaptionServer)
    e.caption_server.chat({"messages": []})
    assert posted == ["http://127.0.0.1:9/v1/chat/completions"]
    assert svc.CONFIG_C["answer_model"] == "qwen3.5-27b-gguf"
    assert e.caption_settings["model"] == str(svc.MODEL_27B)


# ---------------------------------------------------------------------------- no test-split files
TEST_SPLIT = ("public-test", "public_test", "private_test", "private-test")
REFERENCE = svc.ROOT / "artifacts/public-test/text_based_rag/natural_qa/image_captioning/manifest.json"


def test_the_service_code_names_no_test_split_path():
    """The service needs no test-split file (owner, 2026-11-23): its code names none."""
    for name in ("service.py", "service_api.py"):
        code = [ln for ln in (Path(svc.__file__).with_name(name)).read_text(encoding="utf-8").splitlines()
                if not ln.lstrip().startswith("#")]
        assert not [ln for ln in code if any(w in ln for w in TEST_SPLIT)], name


@pytest.mark.skipif(not REFERENCE.is_file(), reason="the public-test caption manifest is not present")
def test_the_caption_settings_are_the_evaluated_ones():
    """caption_settings.json is the public-test manifest's settings block, unchanged."""
    ref = json.loads(REFERENCE.read_text(encoding="utf-8-sig"))["settings"]
    assert json.loads(svc.CAPTION_SETTINGS.read_text(encoding="utf-8"))["settings"] == ref


def test_the_caption_settings_match_the_code():
    s = json.loads(svc.CAPTION_SETTINGS.read_text(encoding="utf-8"))["settings"]
    assert s["prompt"] == svc.cap.QUERY_PROMPT and s["max_new_tokens"] == svc.cap.MAX_NEW_TOKENS
    assert s["context_size"] == 16384 and s["temperature"] == 0 and s["seed"] == 2025


@needs_assets
def test_starting_the_engine_opens_no_test_split_file(monkeypatch):
    """With every runtime file present (test-split ones too), loading the bank and the caption
    settings never opens a test-split path."""
    import builtins
    opened = []
    real_open, real_read = builtins.open, Path.read_text

    def spy_open(file, *a, **k):
        opened.append(str(file))
        return real_open(file, *a, **k)

    def spy_read(self, *a, **k):
        opened.append(str(self))
        return real_read(self, *a, **k)

    monkeypatch.setattr(builtins, "open", spy_open)
    monkeypatch.setattr(Path, "read_text", spy_read)
    eng = svc.RagEngine()
    eng.load_bank()
    settings = json.loads(svc.CAPTION_SETTINGS.read_text(encoding="utf-8"))["settings"]
    assert settings["context_size"] == 16384
    assert opened and not [p for p in opened if any(w in p for w in TEST_SPLIT)]


def test_the_service_bundle_holds_no_test_split_file():
    """make_bundle's service bundle: no path with private, public or test in it; the eval bundle
    holds the public-test files and nothing private."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("make_bundle", svc.ROOT / "scripts/make_bundle.py")
    mb = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mb)
    links = json.loads((svc.ROOT / "assets_manifest.json").read_text(encoding="utf-8"))["dataset_links"]
    if not all((svc.ROOT / d).exists() for d in links if "private" not in d):
        pytest.skip("the dataset links are not present")
    service, evaluation = mb.members("service"), mb.members("eval")
    assert service and not [p for p in service if any(w in p.lower() for w in ("private", "public", "test"))]
    assert evaluation and all("public" in p for p in evaluation) and not [p for p in evaluation if "private" in p]


# ---------------------------------------------------------------------- the model pass-through (ns-vqa plan part 10)
class _FakeLlama(BaseHTTPRequestHandler):
    seen: list = []

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        _FakeLlama.seen.append((self.path, body))
        out = json.dumps({"choices": [{"message": {"content": "{\"ok\": true} – đúng"}}]}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")      # no charset, as llama-server
        self.end_headers()
        self.wfile.write(out)

    def log_message(self, *a):
        pass


def test_the_model_pass_through_forwards_to_the_warm_server():
    from fastapi.testclient import TestClient
    from text_based_rag.service_api import LLM_ALIAS, create_app

    server = ThreadingHTTPServer(("127.0.0.1", 0), _FakeLlama)
    threading.Thread(target=server.serve_forever, daemon=True).start()

    class WithServer(FakeEngine):
        answer_server = SimpleNamespace(url=f"http://127.0.0.1:{server.server_address[1]}")
    try:
        with TestClient(create_app(lambda: WithServer(), start=False)) as c:
            assert c.get("/llm/v1/models").json()["data"][0]["id"] == LLM_ALIAS
            r = c.post("/llm/v1/chat/completions", json={"model": "anything", "messages": [{"role": "user", "content": "x"}]})
            assert r.status_code == 200 and r.json()["choices"][0]["message"]["content"].endswith("đúng")
            path, body = _FakeLlama.seen[-1]
            assert path == "/v1/chat/completions" and body["model"] == LLM_ALIAS and body["messages"][0]["content"] == "x"
            assert c.post("/llm/v1/chat/completions", json={"stream": True}).status_code == 400
            assert c.post("/answer", files={"image": ("a.png", png(), "image/png")},
                          data={"question": "Biển gì?"}).status_code == 200          # the RAG is unchanged
    finally:
        server.shutdown()


def test_the_model_pass_through_needs_a_running_server():
    from fastapi.testclient import TestClient
    from text_based_rag.service_api import create_app
    with TestClient(create_app(lambda: FakeEngine(), start=False)) as c:
        assert c.get("/llm/v1/models").status_code == 503
        assert c.post("/llm/v1/chat/completions", json={"messages": []}).status_code == 503
