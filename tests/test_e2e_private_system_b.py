"""System B's 3 private runs (eval/e2e_private_system_b.py): its own freeze record, sentinels and
files, the backend checks before the sentinel, aggregate only. A fake detector, a fake local server,
a fake judge, hand-made questions and images: no API call, no GPU and no dataset file."""

from __future__ import annotations

import json

import pytest

import eval.e2e_private as ep
import eval.e2e_private_system_b as eb
import eval.freeze as fz
from app.api.profiles import PROFILES
from vqa.perception.yolo import Detection

from tests.test_e2e_eval import QS, RoutedSDK, fake_set  # noqa: F401  (fake_set is a fixture)
from tests.test_system_b import MODEL_ID, PARSER, SCOPE, WRITER, KeyedServer, FakeDetector

CLEAN = lambda: {"commit": "c0ffee", "clean": True, "dirty": []}  # noqa: E731
SECRET_QS = [dict(q, id=f"private_secret_{i}", answer=f"{q['answer']} secret-gold-{i}") for i, q in enumerate(QS)]
TWO = {"questions": 2, "images": 2}
PROGS = {"Xe máy có bị cấm": {"out_of_scope": False, "missing_slots": [],
                              "program": {"intent": "forbidden", "action": "enter",
                                          "vehicle": {"vehicle_class": "motorbike"}}},
         "Biển trong ảnh": {"out_of_scope": False, "missing_slots": [],
                            "program": {"intent": "meaning", "sign": {"only": True}}}}


def parser_reply(req):
    user = json.dumps(req["messages"], ensure_ascii=False)
    return next(v for k, v in PROGS.items() if k in user)


def writer_reply(req):
    user = json.dumps(req["messages"], ensure_ascii=False)
    if '"verdict":"value"' in user.replace(" ", ""):
        return {"verdict": "value", "answer": "Cấm xe máy.", "cited_signs": ["s1"], "cited_rules": []}
    return {"verdict": "yes", "answer": "Có. Biển P.104 (Cấm xe máy).", "cited_signs": ["s1"],
            "cited_rules": ["r_prohibition"]}


@pytest.fixture
def env(fake_set, monkeypatch):
    """A local server, its env, and a System B freeze record written with that env."""
    server = KeyedServer({PARSER: parser_reply, WRITER: writer_reply, SCOPE: {"road_scene": True, "place": "đường"}})
    monkeypatch.setenv("VQA_LOCAL_BASE_URL", server.url)
    monkeypatch.setenv("VQA_LOCAL_MODEL", MODEL_ID)
    frozen = fake_set / "frozen_system_b.json"
    fz.write(frozen, "system_b")
    yield fake_set, frozen
    server.close()


def _run(env, run=1, **kw):
    fake_set, frozen = env
    sdk = kw.pop("sdk", None) or RoutedSDK(judge=[{"label": "correct", "reason": "same meaning"}] * 3)
    args = dict(run=run, confirm_frozen=True, sdk=sdk, questions=SECRET_QS, out_dir=fake_set / "agg",
                image_path=lambda i: fake_set / f"{i}.jpg", sentinel=fake_set / "private_system_b_ran.json",
                frozen=frozen, replay_root=fake_set / "private_run", git=CLEAN, ignored=lambda p: True,
                expected=TWO, detector=FakeDetector([Detection("No_motorcycles", 0.95, (100, 40, 160, 100))]))
    args.update(kw)
    return eb.run_private(1.0, **args), sdk


# ---------------------------------------------------------------- the profile and the record
def test_the_freeze_profile_is_the_api_profile():
    from vqa.pipeline import PipelineConfig
    assert fz.pipeline_config("system_b") == PipelineConfig(**PROFILES["system_b"])
    assert fz.LATER_SWITCHES["system_b"] == ("vlm_when_empty", "vlm_when_undecided", "vlm_first",
                                          "read_plates", "yolo_backup", "scope_always", "scope_version",
                                          "sign_meaning_template", "unread_plates", "ask_missing_fact", "missing_slot_guard",
                                          "complete_time_windows", "suspected_copies") and fz.EXCLUDED_SWITCHES["system_b"] == ("answer_fallback",)


def test_the_record_pins_the_weights_prompts_and_local_models(env, monkeypatch):
    _, frozen = env
    rec = fz.load(frozen)
    sb = rec["system_b"]
    assert rec["profile"] == "system_b" and rec["pipeline_config"]["perception_backend"] == "yolo"
    assert sb["yolo"]["classes"] == 92 and len(sb["yolo"]["sha256"]) == 64
    assert sb["reader_prompt"].startswith("yolo-reader/v1@") and sb["scope_prompt"].startswith("scope/v1@")
    assert set(sb["local_models"].values()) == {f"local:{MODEL_ID}"}
    assert "engine_code" in rec and fz.check(frozen) == []
    monkeypatch.setenv("VQA_LOCAL_PARSER_MODEL", "another-model")       # a different local parser
    assert any("local_models.parser" in d for d in fz.check(frozen))


def test_its_names_never_meet_system_a_records():
    assert eb.SENTINEL.name == "private_system_b_ran.json" and eb.SENTINEL != ep.SENTINEL
    assert eb.sentinel_for(2).name == "private_system_b_ran_2.json"
    assert not eb.AGGREGATE_PREFIX.startswith("private_aggregate_")      # A's run-once glob
    assert eb.OWNER_SHEET != ep.OWNER_SHEET and eb.RUN_PREFIX == "system-b-"


def test_the_estimate_reads_no_private_file():
    e = eb.estimate()
    assert e["questions"] == 146 and 0 < e["api_usd_three_runs_at_most"] < 2


# ---------------------------------------------------------------- guards
def test_it_refuses_without_confirm_frozen():
    with pytest.raises(SystemExit, match="confirm-frozen"):
        eb.run_private(1.0, run=1)


def test_only_runs_1_to_3(env):
    with pytest.raises(SystemExit, match="must be one of"):
        _run(env, run=4)


def test_a_dirty_tree_or_a_changed_config_is_refused_before_the_sentinel(env, monkeypatch):
    fake_set, _ = env
    with pytest.raises(SystemExit, match="not clean"):
        _run(env, git=lambda: {"commit": "x", "clean": False, "dirty": [" M vqa/pipeline.py"]})
    monkeypatch.setenv("VQA_LOCAL_MODEL", "some-other-model")
    with pytest.raises(SystemExit, match="differs from the freeze record"):
        _run(env)
    assert not (fake_set / "private_system_b_ran.json").exists()


def test_system_a_records_are_refused(env):
    with pytest.raises(SystemExit, match="system_b freeze only"):
        _run(env, frozen=fz.FROZEN_PHASE52)


def test_a_local_server_without_the_model_is_refused_before_the_sentinel(env, monkeypatch):
    fake_set, frozen = env
    rec = fz.load(frozen)
    new = fake_set / "frozen_other.json"
    monkeypatch.setenv("VQA_LOCAL_MODEL", "not-served")
    fz.write(new, "system_b")                                   # a record for a model the server lacks
    with pytest.raises(SystemExit, match="local parser model is not ready"):
        _run(env, frozen=new)
    assert not (fake_set / "private_system_b_ran.json").exists() and rec


# ---------------------------------------------------------------- the runs
def test_three_runs_in_order_each_once_aggregate_only(env):
    fake_set, _ = env
    with pytest.raises(SystemExit, match="run 1 has not run"):
        _run(env, run=2)
    out1, sdk = _run(env, run=1)
    assert set(sdk.created) == {"judge"}                         # System B made no Claude call
    mark = json.loads((fake_set / "private_system_b_ran.json").read_text())
    assert mark["status"] == "finished" and mark["report"] == out1.name and mark["run_id"].startswith("system-b-")
    with pytest.raises(SystemExit, match="already run"):
        _run(env, run=1)
    out2, _ = _run(env, run=2)
    out3, _ = _run(env, run=3)
    assert len({out1.name, out2.name, out3.name}) == 3
    rep = json.loads(out1.read_text())
    assert rep["system"] == "system_b_rules_only" and rep["questions"] == 2
    assert rep["backends"]["detector"] == FakeDetector.model_id
    assert set(rep["backends"]["local"]) == {"parser", "writer", "vision", "answer_fallback"}
    text = out1.read_text()
    assert "secret-gold" not in text and "private_secret" not in text   # no gold, no question id
    replay = fake_set / "private_run" / mark["run_id"]
    assert (replay / eb.OWNER_SHEET).exists()
    assert "secret-gold" not in (replay / "records.jsonl").read_text()


def test_a_stray_system_b_aggregate_blocks_the_next_run(env):
    fake_set, _ = env
    _run(env, run=1)
    (fake_set / "agg" / f"{eb.AGGREGATE_PREFIX}stray.json").write_text("{}")
    with pytest.raises(SystemExit, match="no earlier run wrote"):
        _run(env, run=2)


def test_system_a_aggregates_do_not_block_system_b(env):
    fake_set, _ = env
    (fake_set / "agg").mkdir()
    (fake_set / "agg" / "private_aggregate_a51605785ace.json").write_text("{}")
    _run(env, run=1)


# ---------------------------------------------------------------- System B v2 (owner, 2026-12-01: 3 v2 runs)
from tests.test_system_b import SCENE  # noqa: E402

P104_SCENE = {"signs": [{"code": "P.104", "shape": "circle", "border": "red", "background": "white", "rank": 1,
                         "side": "right", "confidence": "high", "plates": []}],
              "road": {"type": "urban"}, "vehicles": []}


class NoYolo:
    model_id = "yolo26m_vtsdb100@test"

    def detect(self, image):
        raise AssertionError("YOLO ran although the vision model read a sign")


@pytest.fixture
def env_b2(fake_set, monkeypatch):
    server = KeyedServer({PARSER: parser_reply, WRITER: writer_reply, SCENE: P104_SCENE,
                          SCOPE: {"road_scene": True, "place": "đường"}})
    monkeypatch.setenv("VQA_LOCAL_BASE_URL", server.url)
    monkeypatch.setenv("VQA_LOCAL_MODEL", MODEL_ID)
    frozen = fake_set / "frozen_system_b2.json"
    fz.write(frozen, "system_b2")
    yield fake_set, frozen, server
    server.close()


def _run_b2(env_b2, run=1, **kw):
    fake_set, frozen, _ = env_b2
    sdk = RoutedSDK(judge=[{"label": "correct", "reason": "same meaning"}] * 3)
    args = dict(run=run, confirm_frozen=True, sdk=sdk, questions=SECRET_QS, out_dir=fake_set / "agg",
                image_path=lambda i: fake_set / f"{i}.jpg", sentinel=fake_set / "private_system_b2_ran.json",
                frozen=frozen, replay_root=fake_set / "private_run", git=CLEAN, ignored=lambda p: True,
                expected=TWO, detector=NoYolo(), system="system_b2")
    args.update(kw)
    return eb.run_private(1.0, **args), sdk


def test_the_b2_freeze_profile_is_the_api_profile_and_its_names_are_its_own():
    from vqa.pipeline import PipelineConfig
    assert fz.pipeline_config("system_b2") == PipelineConfig(**PROFILES["system_b2"])
    b, b2 = eb.VARIANTS["system_b"], eb.VARIANTS["system_b2"]
    assert b["sentinel"] == eb.SENTINEL and b["prefix"] == eb.AGGREGATE_PREFIX     # v1's names unchanged
    for k in ("sentinel", "prefix", "run_prefix", "sheet", "frozen", "system", "profile"):
        assert b[k] != b2[k], k
    assert not b2["prefix"].startswith(b["prefix"]) and not b["prefix"].startswith(b2["prefix"])
    assert not b2["prefix"].startswith("private_aggregate_")


def test_three_b2_runs_vlm_first_aggregate_only(env_b2):
    fake_set, _, server = env_b2
    out1, sdk = _run_b2(env_b2, run=1)
    assert set(sdk.created) == {"judge"} and SCENE in server.requests       # the vision model read the photos
    mark = json.loads((fake_set / "private_system_b2_ran.json").read_text())
    assert mark["status"] == "finished" and mark["run_id"].startswith("system-b2-")
    rep = json.loads(out1.read_text())
    assert rep["system"] == "system_b2_rules_only" and out1.name.startswith("private_system_b2_aggregate_")
    assert rep["frozen_config"]["pipeline_config"]["vlm_first"] is True
    assert "secret-gold" not in out1.read_text() and "private_secret" not in out1.read_text()
    assert (fake_set / "private_run" / mark["run_id"] / "owner_grading_system_b2.csv").exists()
    with pytest.raises(SystemExit, match="already run"):
        _run_b2(env_b2, run=1)
    _run_b2(env_b2, run=2)
    _run_b2(env_b2, run=3)
    assert len(list((fake_set / "agg").glob("private_system_b2_aggregate_*.json"))) == 3


def test_b2_refuses_the_v1_record_and_ignores_v1_files(env_b2):
    fake_set, _, _ = env_b2
    with pytest.raises(SystemExit, match="system_b2 freeze only"):
        fz.write(fake_set / "frozen_v1.json", "system_b")
        _run_b2(env_b2, frozen=fake_set / "frozen_v1.json")
    (fake_set / "agg").mkdir(exist_ok=True)
    (fake_set / "agg" / "private_system_b_aggregate_system-b-old.json").write_text("{}")   # v1's run 1
    (fake_set / "private_system_b_ran.json").write_text("{}")
    _run_b2(env_b2, run=1)
