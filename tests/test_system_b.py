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

    def __init__(self, replies: dict[str, object], served: str = MODEL_ID):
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
                self._send({"object": "list", "data": [{"id": served}]})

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


CLASSROOM_REPLY = {"road_scene": False, "place": "lớp học"}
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


# ---------------------------------------------------------------- v2: the VLM when YOLO finds nothing
SCENE = "# Task\n\nYou read the road signs in one photo"
VLM_SCENE = {"signs": [{"code": "P.103a", "shape": "circle", "border": "red", "background": "white", "rank": 1,
                        "side": "right", "confidence": "high", "plates": []}],
             "road": {"type": "urban"}, "vehicles": []}


def test_system_b2_is_system_b_with_vlm_first_and_boards():
    assert PROFILES["system_b2"] == {**PROFILES["system_b"], "vlm_first": True, "guide_reading": True}
    assert pl.PipelineConfig().vlm_first is False and "vlm_first" not in PROFILES["system_b"]
    assert pl.PipelineConfig().vlm_when_empty is False and pl.PipelineConfig().vlm_when_undecided is False


def test_no_detection_the_vlm_reads_the_photo(tmp_path, monkeypatch, photo):
    server = KeyedServer({PARSER: PROG, WRITER: WRITER_NO, SCENE: VLM_SCENE})
    try:
        p = system_b(tmp_path, monkeypatch, server, [], vlm_when_empty=True)
        a = p.answer(photo, Q)
        a2 = p.answer(photo, Q)                         # the VLM scene is cached
    finally:
        server.close()
    assert sorted(server.requests) == sorted([PARSER, SCENE, WRITER, PARSER, WRITER])
    assert (a.answered_by, a.verdict) == ("rules", "no") and "QCVN 41:2024/BGTVT B.3" in a.citations
    vlm = a.trace["perception"]["vlm"]
    assert vlm["ok"] and vlm["signs"] == 1 and vlm["model"] == f"local:{MODEL_ID}" and not vlm["cache_hit"]
    assert a2.trace["perception"]["vlm"]["cache_hit"] and a.cost_usd == 0.0


def test_a_detection_never_calls_the_vlm(tmp_path, monkeypatch, photo):
    server = KeyedServer({PARSER: PROG, WRITER: WRITER_NO})
    try:
        a = system_b(tmp_path, monkeypatch, server, [Detection("No_cars", 0.93, (100, 50, 160, 110))],
                     vlm_when_empty=True).answer(photo, Q)
    finally:
        server.close()
    assert "vlm" not in a.trace["perception"] and a.verdict == "no"


def test_an_empty_vlm_scene_still_gets_the_scope_check(tmp_path, monkeypatch, photo):
    server = KeyedServer({PARSER: PROG, SCENE: {"signs": [], "road": {"type": "unknown"}, "vehicles": []},
                          SCOPE: {"road_scene": False, "place": "lớp học"}})
    try:
        a = system_b(tmp_path, monkeypatch, server, [], vlm_when_empty=True).answer(photo, Q)
    finally:
        server.close()
    assert sorted(server.requests) == sorted([PARSER, SCENE, SCOPE])
    assert (a.answered_by, a.text) == ("scope_check", scope.not_road_text("lớp học"))


def test_a_failed_vlm_call_keeps_the_empty_yolo_scene(tmp_path, monkeypatch, photo):
    server = KeyedServer({PARSER: PROG, SCENE: "not a scene", SCOPE: {"road_scene": True, "place": "đường"}})
    try:
        a = system_b(tmp_path, monkeypatch, server, [], vlm_when_empty=True).answer(photo, Q)
    finally:
        server.close()
    assert a.trace["perception"]["vlm"]["ok"] is False
    assert (a.answered_by, a.verdict, a.text) == ("rules", "unknown", pl.NO_SIGNS_TEXT)


GUIDE = "# Task\n\nYou transcribe the guide and information boards"
BOARD_SCENE = {"signs": [{"code": "I.414a", "shape": "rectangle", "border": "white", "background": "blue",
                          "rank": 1, "side": "right", "confidence": "high", "plates": []}],
               "road": {"type": "urban"}, "vehicles": []}
BOARDS = {"boards": [{"entries": [{"text": "Hà Nội", "direction": "straight", "distance": "5 km"}]}]}


def test_a_guide_board_in_the_vlm_scene_is_read_by_the_local_model(tmp_path, monkeypatch, photo):
    server = KeyedServer({PARSER: {"out_of_scope": False, "missing_slots": [],
                                   "program": {"intent": "meaning", "sign": {"only": True}}},
                          WRITER: {"verdict": "value", "answer": "Chỉ hướng đường.", "cited_signs": ["s1"],
                                   "cited_rules": []},
                          SCENE: BOARD_SCENE, GUIDE: BOARDS})
    try:
        a = system_b(tmp_path, monkeypatch, server, [], vlm_when_empty=True, guide_reading=True).answer(photo, Q)
    finally:
        server.close()
    assert GUIDE in server.requests
    g = a.trace["perception"]["guide"]
    assert g["ok"] and g["boards"] == 1 and g["model"] == f"local:{MODEL_ID}" and a.cost_usd == 0.0


# ---------------------------------------------------------------- fix 2: a second look when the rules can't answer
UNREAD = [Detection("speed_limit", 0.9, (300, 60, 350, 110))]          # the reader can't read it: unknown
NO_READ = {"value": None, "code": None, "confidence": "low"}


def test_yolo_signs_that_leave_the_question_open_get_a_second_look(tmp_path, monkeypatch, photo):
    server = KeyedServer({PARSER: PROG, READER: NO_READ, SCENE: VLM_SCENE, WRITER: WRITER_NO})
    try:
        a = system_b(tmp_path, monkeypatch, server, UNREAD, vlm_when_empty=True,
                     vlm_when_undecided=True).answer(photo, Q)
    finally:
        server.close()
    assert sorted(server.requests) == sorted([PARSER, READER, SCENE, WRITER])
    assert (a.answered_by, a.verdict) == ("rules", "no") and "QCVN 41:2024/BGTVT B.3" in a.citations
    assert a.trace["second_look"]["used"] and a.trace["engine"]["scene"] == "second_look"
    assert "vlm" not in a.trace["perception"]                          # YOLO's own look found a sign


def test_a_second_look_that_still_cannot_decide_keeps_the_first_answer(tmp_path, monkeypatch, photo):
    unread = {"signs": [{"code": "UNKNOWN", "shape": "circle", "border": "red", "background": "white", "rank": 1,
                         "side": "right", "confidence": "low", "plates": []}], "road": {"type": "urban"},
              "vehicles": []}
    server = KeyedServer({PARSER: PROG, READER: NO_READ, SCENE: unread})
    try:
        a = system_b(tmp_path, monkeypatch, server, UNREAD, vlm_when_empty=True,
                     vlm_when_undecided=True).answer(photo, Q)
    finally:
        server.close()
    assert a.answered_by == "not_decided" and a.trace["second_look"]["used"] is False
    assert a.trace["fallback"]["trigger"] == "unreadable_sign"


def test_without_the_switch_there_is_no_second_look(tmp_path, monkeypatch, photo):
    server = KeyedServer({PARSER: PROG, READER: NO_READ})
    try:
        a = system_b(tmp_path, monkeypatch, server, UNREAD, vlm_when_empty=True).answer(photo, Q)
    finally:
        server.close()
    assert SCENE not in server.requests and "second_look" not in a.trace and a.answered_by == "not_decided"



# ---------------------------------------------------------------- VLM first, YOLO backup (system_b2)
class NoDetector:
    model_id = "yolo26m_vtsdb100@test"

    def detect(self, image):
        raise AssertionError("YOLO ran although the vision model found a sign")


def b2(tmp_path, monkeypatch, server, detector):
    p = system_b(tmp_path, monkeypatch, server, [], **{k: v for k, v in PROFILES["system_b2"].items()
                                                       if k not in PROFILES["system_b"] or k == "guide_reading"})
    p._detector = detector
    return p


def test_vlm_first_a_sign_read_by_the_vision_model_never_runs_yolo(tmp_path, monkeypatch, photo):
    server = KeyedServer({PARSER: PROG, SCENE: VLM_SCENE, WRITER: WRITER_NO})
    try:
        a = b2(tmp_path, monkeypatch, server, NoDetector()).answer(photo, Q)
    finally:
        server.close()
    assert sorted(server.requests) == sorted([PARSER, SCENE, WRITER])
    per = a.trace["perception"]
    assert per["backend"] == "vlm_first" and per["vlm"]["signs"] == 1 and "yolo_backup" not in per
    assert (a.answered_by, a.verdict) == ("rules", "no") and "second_look" not in a.trace


def test_vlm_first_an_empty_read_falls_back_to_yolo(tmp_path, monkeypatch, photo):
    server = KeyedServer({PARSER: PROG, SCENE: {"signs": [], "road": {"type": "urban"}, "vehicles": []},
                          WRITER: WRITER_NO})
    try:
        a = b2(tmp_path, monkeypatch, server,
               FakeDetector([Detection("No_cars", 0.93, (100, 50, 160, 110))])).answer(photo, Q)
    finally:
        server.close()
    per = a.trace["perception"]
    assert per["yolo_backup"] and [d["label"] for d in per["detections"]] == ["No_cars"]
    assert (a.answered_by, a.verdict) == ("rules", "no")


def test_vlm_first_a_failed_read_falls_back_to_yolo(tmp_path, monkeypatch, photo):
    server = KeyedServer({PARSER: PROG, SCENE: "not a scene", WRITER: WRITER_NO})
    try:
        a = b2(tmp_path, monkeypatch, server,
               FakeDetector([Detection("No_cars", 0.93, (100, 50, 160, 110))])).answer(photo, Q)
    finally:
        server.close()
    assert a.trace["perception"]["vlm"]["ok"] is False and a.trace["perception"]["yolo_backup"]
    assert a.verdict == "no"


def test_vlm_first_both_empty_gets_the_scope_check(tmp_path, monkeypatch, photo):
    server = KeyedServer({PARSER: PROG, SCENE: {"signs": [], "road": {"type": "unknown"}, "vehicles": []},
                          SCOPE: CLASSROOM_REPLY})
    try:
        a = b2(tmp_path, monkeypatch, server, FakeDetector([])).answer(photo, Q)
    finally:
        server.close()
    assert sorted(server.requests) == sorted([PARSER, SCENE, SCOPE])
    assert (a.answered_by, a.text) == ("scope_check", scope.not_road_text("lớp học"))
