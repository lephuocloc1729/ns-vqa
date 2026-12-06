"""The real API (app/api) with a fake pipeline, for the web UI's end-to-end test. No Claude calls.

    python web/e2e/fake_api.py --port 8765

The fake has the stage methods the API's runner wraps (perception, parser, engine, writer,
fallback), so every stream event comes from the real runner and endpoint code:
- a question containing "RAG" goes to the fallback, which answers as the RAG service would
  (streamed text, `basis` gains "rag", the laws it used in `retrieved`);
- a follow-up "Còn X thì sao?" in the same chat is rewritten by a fake follow-up model
  ("Xe ô tô có được đi vào …" becomes "X có được đi vào …"), as app/api/followup.py would;
- a question containing "bài thơ" is out of scope (fallback off): the API shows its scope message;
- any other question is answered by the "rules": the writer streams a first draft, withdraws
  it (`token_reset`) and streams the final text, as on a retry.
By default each start uses a fresh temporary database and upload folder; VQA_DATABASE_URL and
VQA_UPLOAD_DIR override them (the Docker Compose stack's demo mode uses its Postgres).
`/version` reports the profile "fake-e2e", and the UI shows a warning banner for it, so the fake
is never mistaken for the real system.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import sys
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import uvicorn  # noqa: E402

from app.api.main import create_app  # noqa: E402
from app.api.settings import Settings  # noqa: E402
from vqa.schemas import Position, SceneGraph, Sign  # noqa: E402

DELAY = 0.12   # seconds between streamed pieces, so the UI's streaming is visible

NAMES = {"P.103a": "Cấm xe ô tô", "W.207a": "Giao nhau với đường không ưu tiên"}

# a real engine answer for this photo's signs (P.103a, W.207a) and "may a car enter?", saved from the
# rule engine (vqa/reasoning/engine.py), so the readable proof view shows real steps and rules
PROOF_NO = json.loads((Path(__file__).with_name("fixtures") / "proof_no.json").read_text(encoding="utf-8"))

PROOF_PLATE = {
    **PROOF_NO, "basis": ["non_standard_plate"],
    "reasons": [{
        "sign_id": "s2", "truth": "true", "detail": "biển phụ địa phương cấm xe 2 và 3 bánh",
        "proof": {"type": "rule", "rule": "forbids", "goal": "forbids(s2, motorbike, enter)", "children": [
            {"type": "fact", "goal": "local_plate(s2,'CẤM XE 2 VÀ 3 BÁNH')", "children": []},
            {"type": "cite", "goal": "cite(r_non_standard_plate_not_in_qcvn41)", "children": []},
        ]},
    }],
}

RAG_LAWS = [
    {"law_id": "QCVN 41:2024/BGTVT", "article_id": "B.3", "rank": 1, "score": 0.812,
     "text": "Biển số P.103a \"Cấm xe ô tô\": để báo đường cấm các loại xe cơ giới bốn bánh trở lên ..."},
    {"law_id": "36/2024/QH15", "article_id": "11", "rank": 2, "score": 0.644,
     "text": "Điều 11. Chấp hành báo hiệu đường bộ ..."},
]


def stream(listener, pieces):
    for p in pieces:
        time.sleep(DELAY)
        if listener is not None:
            listener("delta", {"text": p})


class FakePipeline:
    def __init__(self) -> None:
        catalog = SimpleNamespace(get=lambda code: SimpleNamespace(name_vi=NAMES[code]))
        self.engine = SimpleNamespace(answer=self._engine_answer, catalog=catalog)
        self.parser = SimpleNamespace(parse=self._parse)
        self.writer = SimpleNamespace(write=self._write, on_event=None)
        self.fallback = SimpleNamespace(answer=self._fallback, on_event=None)

    # stage methods (the runner wraps the instance attributes)
    def _perceive(self, image_path):
        time.sleep(DELAY)
        scene = SceneGraph(scene_id="s", signs=[
            Sign(id="s1", code="P.103a", confidence="high", position=Position(box=(400, 60, 520, 180))),
            Sign(id="s2", code="W.207a", confidence="low", position=Position(box=(120, 90, 220, 180))),
        ])
        return SimpleNamespace(ok=True, scene=scene), {"cache_hit": False, "error": None}

    def _parse(self, question):
        time.sleep(DELAY)
        return SimpleNamespace(status="out_of_scope" if "bài thơ" in question else "ok", query=None)

    def _engine_answer(self, scene, program):
        return SimpleNamespace(verdict=SimpleNamespace(value=program))

    def _write(self, question, verdict):
        listener = self.writer.on_event
        stream(listener, ["Có, ", "xe ô tô ", "được đi"])
        if listener is not None:
            listener("reset", {"reason": "retry"})
        text = "Không. Biển số 1 (P.103a) cấm xe ô tô đi vào."
        stream(listener, ["Không. ", "Biển số 1 (P.103a) ", "cấm xe ô tô đi vào."])
        return SimpleNamespace(text=text)

    def _fallback(self, question):
        text = "Theo QCVN 41:2024/BGTVT, biển P.103a cấm xe ô tô, nên xe ô tô không được đi vào."
        stream(self.fallback.on_event, ["Theo QCVN 41:2024/BGTVT, ", "biển P.103a cấm xe ô tô, ",
                                        "nên xe ô tô không được đi vào."])
        return SimpleNamespace(text=text)

    def answer(self, image_path, question):
        t0 = time.monotonic()
        res, _ = self._perceive(image_path)
        self.parser.parse(question)
        if "bài thơ" in question:      # not a road-sign question, and the fallback is off
            return SimpleNamespace(
                text="Chưa xác định được: câu trả lời còn tùy điều kiện không thấy trong ảnh.",
                verdict="unknown", answered_by="not_decided", basis=["not_decided"], citations=[], proof=None,
                trace={"parser": {"status": "out_of_scope"}, "fallback": {"trigger": "out_of_scope", "status": "off"}},
                cost_usd=0.002, seconds=round(time.monotonic() - t0, 2))
        if "RAG" in question:
            self.engine.answer(res.scene, "unknown")
            fa = self.fallback.answer(question)
            raw = json.dumps({"config_version": "C", "retrieved": RAG_LAWS}, ensure_ascii=False)
            return SimpleNamespace(
                text=fa.text, verdict="no", answered_by="fallback", basis=["fallback"], citations=[],
                proof={**PROOF_NO, "verdict": "unknown", "reasons": [], "citations": []},
                trace={"fallback": {"trigger": "unknown", "status": "ok", "prompt_id": "rag-C", "raw": [raw]}},
                cost_usd=0.003, seconds=round(time.monotonic() - t0, 2))
        self.engine.answer(res.scene, "no")
        w = self.writer.write(question, "no")
        # "biển phụ": the answer rests on the low-confidence sign 2 and its local plate
        plate = "biển phụ" in question
        return SimpleNamespace(
            text=w.text, verdict="no", answered_by="rules",
            basis=["rules", "non_standard_plate"] if plate else ["rules"],
            citations=["QCVN 41:2024/BGTVT B.3"], proof=PROOF_PLATE if plate else PROOF_NO,
            trace={"writer": {"status": "retry", "cost_usd": 0.001}},
            cost_usd=0.002, seconds=round(time.monotonic() - t0, 2))


class FakeSystemPipeline(FakePipeline):
    """B-Qwen or B-YOLO, faked (the system switch): its answer names the system."""

    def __init__(self, label: str) -> None:
        super().__init__()
        self.label = label

    def _write(self, question, verdict):
        text = f"{self.label}: Không. Biển P.103a cấm xe ô tô đi vào."
        stream(self.writer.on_event, [f"{self.label}: ", "Không. ", "Biển P.103a cấm xe ô tô đi vào."])
        return SimpleNamespace(text=text)


def make_app():
    """The app for one server process (uvicorn calls this in each worker).

    FAKE_COMPARE=1 also offers the system switch (app/api/compare.py) with fake B-Qwen and B-YOLO
    pipelines and turns comparison mode on, for trying the switch in a browser; the e2e tests run
    without it."""
    settings = dataclasses.replace(
        Settings.from_env(), profile="fake-e2e", answer_fallback="off",
        database_url=os.environ["VQA_DATABASE_URL"], upload_dir=Path(os.environ["VQA_UPLOAD_DIR"]),
        heartbeat_s=1.0)
    pipe = FakePipeline()
    if os.environ.get("FAKE_COMPARE") != "1":
        return create_app(settings, pipeline_factory=lambda: pipe, followup_llm=lambda: FakeFollowup())
    qwen, yolo = FakeSystemPipeline("B-Qwen"), FakeSystemPipeline("B-YOLO")
    app = create_app(settings, pipeline_factory=lambda: pipe, followup_llm=lambda: FakeFollowup(),
                     system_factories={"b_qwen": lambda: qwen, "b_yolo": lambda: yolo},
                     local_probe=lambda: (True, "sẵn sàng"), yolo_check=lambda: True)
    from app.api.compare import COMPARE_KEY
    app.state.store.set_overrides({COMPARE_KEY: "on"})
    return app


class FakeFollowup:
    """The follow-up rewriter's model, faked: "Còn X thì sao?" takes X in place of the vehicle."""

    def json_reply(self, *, system, user, **kw):
        prev, new = (line.split(": ", 1)[1] for line in user.split("\n")[:2])
        if new.startswith("Còn ") and new.endswith(" thì sao?"):
            who = new[4:-9]
            text = prev.replace("Xe ô tô", who[:1].upper() + who[1:], 1)
            return SimpleNamespace(data={"question": text, "changed": True}, cost_usd=0.0004)
        return SimpleNamespace(data={"question": new, "changed": False}, cost_usd=0.0004)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--workers", type=int, default=int(os.environ.get("API_WORKERS", "1")),
                    help="server processes; each answers VQA_ANSWER_SLOTS questions at once (the load test compares setups)")
    args = ap.parse_args()
    tmp = Path(tempfile.mkdtemp(prefix="vqa-e2e-"))
    # set here so every worker process uses the same database and upload folder
    os.environ.setdefault("VQA_DATABASE_URL", f"sqlite:///{tmp / 'app.db'}")
    os.environ.setdefault("VQA_UPLOAD_DIR", str(tmp / "uploads"))
    if args.workers == 1:
        uvicorn.run(make_app(), host=args.host, port=args.port, log_level="warning")
    else:
        uvicorn.run("fake_api:make_app", factory=True, app_dir=str(Path(__file__).parent),
                    host=args.host, port=args.port, workers=args.workers, log_level="warning")


if __name__ == "__main__":
    main()
