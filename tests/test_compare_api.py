"""The system switch (app/api/compare.py, docs/plans/committee-review-3.md part 10)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from app.api import compare
from app.api.main import create_app
from app.api.runner import PipelineRunner
from app.api.settings import Settings
from tests.test_admin_api import ADMIN
from tests.test_api import FakePipeline, ask, sse_events
from vqa import pipeline as pl


class Labelled(FakePipeline):
    """A fake pipeline whose answer says which system gave it."""

    def __init__(self, label: str):
        super().__init__()
        self.label = label

    def answer(self, image_path, question):
        super().answer(image_path, question)
        return pl.PipelineAnswer(text=f"{self.label}: Có.", verdict="yes", answered_by="rules", basis=["rules"],
                                 citations=[], proof=None, trace={}, cost_usd=0.0, seconds=0.5)


@pytest.fixture
def make(tmp_path):
    def _make(local=(True, "sẵn sàng"), yolo=True):
        s = Settings(database_url=f"sqlite:///{tmp_path / 'app.db'}", upload_dir=tmp_path / "up", heartbeat_s=0.2,
                     admin_password="s3cret-admin", site_users_file=tmp_path / "auth" / "users.htpasswd",
                     site_shared_user="signcite", site_shared_password="shared-pw",
                     rag_cache_dir=tmp_path / "ragcache")
        pipes = {"default": Labelled("signcite"), "b_qwen": Labelled("b_qwen"), "b_yolo": Labelled("b_yolo")}
        app = create_app(s, pipeline_factory=lambda: pipes["default"],
                         system_factories={"b_qwen": lambda: pipes["b_qwen"], "b_yolo": lambda: pipes["b_yolo"]},
                         local_probe=lambda: local, yolo_check=lambda: yolo)
        return TestClient(app), pipes
    return _make


def on(c):
    assert c.put("/v1/admin/compare", headers=ADMIN, json={"enabled": True}).status_code == 200


def test_systems_list_off_by_default(make):
    c, _ = make()
    r = c.get("/v1/systems").json()
    assert r["enabled"] is False
    by = {i["id"]: i for i in r["items"]}
    assert set(by) == {"signcite", "b_qwen", "b_yolo"} and by["signcite"]["default"]
    assert by["signcite"]["available"] and not by["b_qwen"]["available"] and not by["b_yolo"]["available"]


def test_default_question_is_signcite(make):
    c, pipes = make()
    r = ask(c)
    assert r.status_code == 200 and r.json()["system"] == "signcite" and r.json()["answer"].startswith("signcite")
    assert pipes["b_qwen"].calls == []


def test_b_systems_refused_while_off(make):
    c, pipes = make()
    r = ask(c, system="b_qwen")
    assert r.status_code == 409 and "chế độ so sánh" in r.json()["detail"]
    assert pipes["b_qwen"].calls == []


def test_each_system_answers_with_its_own_pipeline(make):
    c, pipes = make()
    on(c)
    for sid in ("b_qwen", "b_yolo", "signcite"):
        r = ask(c, system=sid)
        assert r.status_code == 200, r.text
        assert r.json()["system"] == sid and r.json()["answer"].startswith(sid)
        assert len(pipes["default" if sid == "signcite" else sid].calls) == 1
    turn = c.get(f"/v1/turns/{r.json()['turn_id']}").json()
    assert turn["system"] == "signcite"


def test_stream_names_the_system(make):
    c, _ = make()
    on(c)
    r = ask(c, path="/v1/ask/stream", system="b_yolo")
    ev = dict(sse_events(r.text))
    assert ev["turn"]["system"] == "b_yolo" and ev["answer"]["system"] == "b_yolo"


def test_unknown_system_refused(make):
    c, _ = make()
    assert ask(c, system="gpt").status_code == 400


def test_no_gpu_greys_out_the_b_systems(make):
    c, _ = make(local=(False, "chưa kết nối GPU (ConnectError)"))
    on(c)
    by = {i["id"]: i for i in c.get("/v1/systems").json()["items"]}
    assert not by["b_qwen"]["available"] and "GPU" in by["b_qwen"]["reason"]
    assert ask(c, system="b_qwen").status_code == 409
    assert ask(c).status_code == 200                    # SignCite still answers


def test_no_yolo_only_greys_out_b_yolo(make):
    c, _ = make(yolo=False)
    on(c)
    by = {i["id"]: i for i in c.get("/v1/systems").json()["items"]}
    assert by["b_qwen"]["available"] and not by["b_yolo"]["available"]
    assert ask(c, system="b_yolo").status_code == 409


def test_switch_needs_admin_and_survives_a_reset(make):
    c, _ = make()
    assert c.put("/v1/admin/compare", json={"enabled": True}).status_code == 401
    on(c)
    c.post("/v1/admin/settings/reset", headers=ADMIN)
    assert c.get("/v1/systems").json()["enabled"] is True


def test_rewrite_false_skips_the_followup_call(make):
    c, pipes = make()
    on(c)
    first = ask(c, question="Xe tải có được đi vào không?").json()
    r = ask(c, question="Xe tải có được đi vào không?", session_id=first["session_id"], system="b_qwen",
            rewrite="false")
    assert r.status_code == 200 and r.json()["understood_as"] is None
    assert pipes["b_qwen"].calls[-1][1] == "Xe tải có được đi vào không?"


def test_admin_rows_carry_the_system(make):
    c, _ = make()
    on(c)
    ask(c, system="b_qwen")
    rows = c.get("/v1/admin/turns", headers=ADMIN).json()["items"]
    assert rows[0]["system"] == "b_qwen"


# ---------------------------------------------------------------------- the runner and the probe
def test_runner_builds_each_pipeline_once_and_prepares_only_the_default():
    built, prepared = [], []

    def factory(label):
        def f():
            built.append(label)
            return Labelled(label)
        return f

    r = PipelineRunner(factory("default"), prepare=prepared.append, factories={"b_qwen": factory("b_qwen")})
    try:
        assert r.submit(__file__, "q", system="b_qwen").result(timeout=5).text.startswith("b_qwen")
        assert r.submit(__file__, "q", system="b_qwen").result(timeout=5)
        assert built == ["b_qwen"] and prepared == [] and not r.loaded
        assert r.submit(__file__, "q").result(timeout=5).text.startswith("default")
        assert built == ["b_qwen", "default"] and len(prepared) == 1 and r.loaded
        with pytest.raises(KeyError):
            r.submit(__file__, "q", system="nope")
    finally:
        r.shutdown()


def test_both_pipelines_share_the_prolog_lock():
    r = PipelineRunner(lambda: Labelled("a"), factories={"b": lambda: Labelled("b")})
    a, b = r.pipeline_for("default"), r.pipeline_for("b")
    assert a.engine.answer is not b.engine.answer                # each wrapped, around the same lock
    assert r._prolog.acquire(blocking=False)
    r._prolog.release()


def test_probe_checks_the_model_id(monkeypatch):
    monkeypatch.setenv("VQA_LOCAL_BASE_URL", "http://rag:8100/llm/v1")
    monkeypatch.setenv("VQA_LOCAL_MODEL", "qwen3.5-27b-q4_k_m")
    urls = []

    def get(url, timeout):
        urls.append(url)
        return SimpleNamespace(status_code=200, json=lambda: {"data": [{"id": "qwen3.5-27b-q4_k_m"}]})

    p = compare.LocalProbe(get=get)
    assert p() == (True, "sẵn sàng") and urls == ["http://rag:8100/llm/v1/models"]
    p()
    assert len(urls) == 1                                        # cached


def test_probe_reports_a_missing_model_or_server(monkeypatch):
    monkeypatch.setenv("VQA_LOCAL_BASE_URL", "http://rag:8100/llm/v1")
    monkeypatch.setenv("VQA_LOCAL_MODEL", "qwen3.5-27b-q4_k_m")
    ok, why = compare.LocalProbe(get=lambda u, t: SimpleNamespace(status_code=200, json=lambda: {"data": []}))()
    assert not ok and "qwen3.5-27b" in why

    def down(u, t):
        raise ConnectionError("refused")
    ok, why = compare.LocalProbe(get=down)()
    assert not ok and "GPU" in why
    monkeypatch.delenv("VQA_LOCAL_MODEL")
    assert compare.LocalProbe(get=down)()[0] is False


def test_profiles_are_the_ablations():
    assert compare.SYSTEMS["b_qwen"].profile == "system_b_qwen"
    assert compare.SYSTEMS["b_yolo"].profile == "system_b_yolo"
    from app.api.profiles import pipeline_config
    s = Settings(answer_fallback="rag")
    assert pipeline_config(s, "system_b_qwen", answer_fallback=False).answer_fallback is False
    assert pipeline_config(s).answer_fallback is True             # the API's own pipeline keeps its fallback
