"""System B end to end (docs/plans/committee-review-3.md, parts 2-4): YOLO perception, the local
sign reader, and self-hosted parser / writer / scope check, against a fake detector and a fake
OpenAI-compatible server. No GPU, no weights, no network, no Claude call."""

from __future__ import annotations

import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread

import pytest
from PIL import Image

import vqa.pipeline as pl
from app.api.profiles import PROFILES
from vqa.llm.client import LLMClient
from vqa.llm.local_client import LocalLLMClient
from vqa.perception import scope
from vqa.perception.yolo import Detection
from vqa.perception.yolo_reader import LocalSignReader, crop, to_reading
from vqa.kb import load_catalog
from vqa.schemas import Confidence

MODEL_ID = "qwen-test"
Q = "Xe ô tô có được đi vào đường này không?"
PROG = {"out_of_scope": False, "missing_slots": [],
        "program": {"intent": "permitted", "action": "enter", "vehicle": {"vehicle_class": "car"}}}
WRITER_NO = {"verdict": "no", "answer": "Không. Biển s1 cấm xe ô tô.", "cited_signs": ["s1"], "cited_rules": []}


class KeyedServer:
    """A fake llama-server whose reply depends on the request's system prompt, so the order in
    which the pipeline's parallel calls arrive does not matter."""

    def __init__(self, replies: dict[str, object]):
        self.replies, self.requests = replies, []
        outer = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def _send(self, body):
                data = json.dumps(body).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self):
                self._send({"object": "list", "data": [{"id": MODEL_ID}]})

            def do_POST(self):
                req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                system = next(m["content"] for m in req["messages"] if m["role"] == "system")
                role = next((k for k in outer.replies if system.startswith(k)), None)
                assert role is not None, f"unexpected call: {system[:60]!r}"
                outer.requests.append(role)
                r = outer.replies[role]
                r = r(req) if callable(r) else r          # a reply may depend on the request
                self._send({"id": "c1", "object": "chat.completion", "model": req["model"],
                            "choices": [{"index": 0, "finish_reason": "stop",
                                         "message": {"role": "assistant", "content": json.dumps(r)}}],
                            "usage": {"prompt_tokens": 100, "completion_tokens": 10}})

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.httpd.daemon_threads = True
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}/v1"
        Thread(target=self.httpd.serve_forever, daemon=True).start()

    def close(self):
        self.httpd.shutdown()


PARSER, WRITER, SCOPE, READER = ("# Task\n\nYou turn one Vietnamese question", "You write the final answer",
                                 "# Is this a road photo?", "# Read one traffic sign")


class NoClaude:
    """An SDK that fails the test on any Claude call."""

    def __init__(self):
        self.messages = self

    def create(self, **kw):
        raise AssertionError("System B made a Claude call")

    def count_tokens(self, **kw):
        raise AssertionError("System B made a Claude call")


class FakeDetector:
    model_id = "yolo26m_vtsdb100@test"

    def __init__(self, detections):
        self.detections = detections

    def detect(self, image):
        return list(self.detections)


@pytest.fixture
def photo(tmp_path, monkeypatch):
    monkeypatch.setenv("VQA_LOG_DIR", str(tmp_path / "logs"))
    p = tmp_path / "photo.jpg"
    Image.new("RGB", (640, 480), (120, 130, 140)).save(p, format="JPEG")
    return p


def system_b(tmp_path, monkeypatch, server, detections, **over):
    monkeypatch.setenv("VQA_LOCAL_BASE_URL", server.url)
    monkeypatch.setenv("VQA_LOCAL_MODEL", MODEL_ID)
    cfg = pl.PipelineConfig(**{**PROFILES["system_b"], "cache_dir": tmp_path / "scenes", "answer_fallback": False,
                               **over})
    p = pl.Pipeline(cfg, sdk=NoClaude())
    p._detector = FakeDetector(detections)
    return p


def test_the_profile_makes_every_call_local_and_phase53_none(tmp_path, monkeypatch):
    monkeypatch.setenv("VQA_LOCAL_MODEL", MODEL_ID)
    b = pl.Pipeline(pl.PipelineConfig(**PROFILES["system_b"], cache_dir=tmp_path))
    assert b.yolo and b._perception_client is None
    for c in (b.parser.llm, b.writer.llm, b.fallback.llm, b._vision_client):
        assert isinstance(c, LocalLLMClient) and c.model == f"local:{MODEL_ID}"
    a = pl.Pipeline(pl.PipelineConfig(**PROFILES["phase53"], cache_dir=tmp_path))
    assert not a.yolo
    for c in (a.parser.llm, a.writer.llm, a.fallback.llm, a._perception_client):
        assert isinstance(c, LLMClient)
    assert (a.writer.llm.model, a.fallback.llm.model) == ("claude-haiku-5-5", "claude-sonnet-5-5")


def test_system_b_is_phase53_with_yolo_and_local_models():
    b, a = PROFILES["system_b"], PROFILES["phase53"]
    same = {k for k in a if a[k] == b.get(k)}
    assert {"parser_version", "writer_version", "reading_policy", "scope_check", "no_signs_direct",
            "context_year"} <= same
    assert b["perception_backend"] == "yolo" and b["parser_model"] == b["writer_model"] == "local"


def test_yolo_signs_and_a_read_speed_number_reach_the_rules(tmp_path, monkeypatch, photo):
    server = KeyedServer({PARSER: PROG, WRITER: WRITER_NO,
                          READER: {"value": 50, "code": None, "confidence": "high"}})
    try:
        p = system_b(tmp_path, monkeypatch, server, [Detection("No_cars", 0.93, (100, 50, 160, 110)),
                                                      Detection("speed_limit", 0.88, (300, 60, 350, 110))])
        a = p.answer(photo, Q)
    finally:
        server.close()
    assert sorted(server.requests) == sorted([PARSER, READER, WRITER])       # all local, one read
    assert (a.answered_by, a.verdict, a.text) == ("rules", "no", WRITER_NO["answer"])
    per = a.trace["perception"]
    assert per["backend"] == "yolo" and per["reader"]["calls"] == 1 and per["cost_usd"] == 0.0
    assert [(d["label"], d["read"]) for d in per["detections"]] == [("No_cars", False), ("speed_limit", True)]
    assert a.cost_usd == 0.0 and "QCVN 41:2024/BGTVT B.3" in a.citations


def test_no_detection_and_not_a_road_gets_the_scope_reply(tmp_path, monkeypatch, photo):
    server = KeyedServer({PARSER: PROG, SCOPE: {"road_scene": False, "place": "lớp học"}})
    try:
        a = system_b(tmp_path, monkeypatch, server, []).answer(photo, Q)
    finally:
        server.close()
    assert sorted(server.requests) == sorted([PARSER, SCOPE])
    assert (a.answered_by, a.text) == ("scope_check", scope.not_road_text("lớp học"))
    assert a.trace["scope"]["called"]


def test_no_detection_on_a_road_is_not_a_yes(tmp_path, monkeypatch, photo):
    server = KeyedServer({PARSER: PROG, SCOPE: {"road_scene": True, "place": "đường phố"}})
    try:
        a = system_b(tmp_path, monkeypatch, server, []).answer(photo, Q)
    finally:
        server.close()
    assert (a.answered_by, a.verdict, a.text) == ("rules", "unknown", pl.NO_SIGNS_TEXT)


# ---------------------------------------------------------------- the reader
def test_a_reading_must_be_in_range_or_in_the_catalog():
    cat = load_catalog()
    r = to_reading({"value": 60, "code": None, "confidence": "high"}, "value", "P.127", cat)
    assert (r.code, r.value, r.unit, r.confidence) == ("P.127", 60.0, "km/h", Confidence.high)
    assert to_reading({"value": 600, "code": None, "confidence": "high"}, "value", "P.127", cat) is None
    assert to_reading({"value": None, "code": None, "confidence": "low"}, "value", "P.127", cat) is None
    assert to_reading({"value": None, "code": "P.104", "confidence": "medium"}, "code", None, cat).code == "P.104"
    assert to_reading({"value": None, "code": "P.999", "confidence": "high"}, "code", None, cat) is None
    assert to_reading("nonsense", "code", None, cat) is None


def test_the_crop_has_a_margin_and_tiny_boxes_are_upscaled():
    img = Image.new("RGB", (640, 480))
    c = crop(img, (100, 100, 140, 140), padding=0.25, min_side=96)
    assert min(c.size) == 96
    assert crop(img, (0, 0, 300, 300), padding=0.25, min_side=96).size == (375, 375)    # clipped at 0


def test_the_code_request_lists_the_catalog_prohibitory_signs():
    r = LocalSignReader(client=None)
    text = r.request_text("code", None)
    assert "- P.104:" in text and "W.227" not in text
    assert r.read(None, (0, 0, 1, 1), "value", "P.127") is None and r.calls == 0
