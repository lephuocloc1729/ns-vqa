"""The ablation on the private test (eval/e2e_private_ablation.py; plan part 7, owner 2026-12-05): its freeze
record, the stored parses and scenes, each row once, no Claude call but the judge, aggregate and paired report
only. Fake source runs, a fake local server, a fake detector and a fake judge: no API call, no GPU, no dataset."""

from __future__ import annotations

import json
import sys

import pytest

import eval.e2e_private_ablation as ab
import eval.freeze as fz
from app.api.profiles import PROFILES
from vqa.perception.yolo import Detection
from vqa.schemas import QueryProgram

from tests.test_e2e_eval import RoutedSDK, fake_set  # noqa: F401  (fake_set is a fixture)
from tests.test_e2e_private_system_b import CLEAN, P104_SCENE, SECRET_QS, TWO, writer_reply
from tests.test_perception_compare import READER2
from tests.test_system_b import MODEL_ID, SCENE, SCOPE, WRITER, FakeDetector, KeyedServer

PROGRAMS = [{"intent": "forbidden", "action": "enter", "vehicle": {"class": "motorbike"}},
            {"intent": "meaning", "sign": {"only": True}}]


def stored_program(p):
    q = QueryProgram.model_validate({"program": p, "out_of_scope": False, "missing_slots": []})
    return json.loads(json.dumps(q.model_dump(mode="json", by_alias=True, exclude_none=True)))


def write_records(folder, rows):
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "records.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))


class Env:
    pass


@pytest.fixture
def env(fake_set, monkeypatch):
    """Two fake source runs (B2_RUN with the 27B's parses and a scene cache filled by the fake server,
    A_RUN with answers), and the ablation's freeze record written from them."""
    from eval.compare_perception import NoClaude
    from vqa.pipeline import Pipeline

    server = KeyedServer({WRITER: writer_reply, SCENE: P104_SCENE, SCOPE: {"road_scene": True, "place": "đường"},
                          READER2: {"value": None, "plates": []}})
    monkeypatch.setenv("VQA_LOCAL_BASE_URL", server.url)
    monkeypatch.setenv("VQA_LOCAL_MODEL", MODEL_ID)
    e = Env()
    e.root, e.server, e.replay = fake_set, server, fake_set / "private_run"
    e.image = lambda i: fake_set / f"{i}.jpg"
    progs = [stored_program(p) for p in PROGRAMS]
    write_records(e.replay / ab.B2_RUN, [
        {"id": q["id"], "image_id": q["image_id"], "text": "b2 answer",
         "trace": {"parser": {"status": "ok", "attempts": 1, "errors": [], "program": progs[k]},
                   "perception": {"backend": "vlm_first", "vlm": {"ok": True}}}}
        for k, q in enumerate(SECRET_QS)])
    # B2_RUN's scene cache: the fake 27B reads each photo once
    b2 = Pipeline(fz.pipeline_config("system_b_qwen", cache_dir=e.replay / ab.B2_RUN / "scenes",
                                     answer_fallback=False), sdk=NoClaude())
    e.claude = {str(e.image(q["image_id"])): b2._perceive(e.image(q["image_id"])) for q in SECRET_QS}
    write_records(e.replay / ab.A_RUN, [
        {"id": q["id"], "image_id": q["image_id"], "question_type": q["question_type"],
         "text": ["Có. Biển P.104 cấm xe máy.", "Cấm xe máy."][k], "verdict": ["yes", "value"][k],
         "answered_by": "rules", "trigger": None, "engine_verdict": ["no", "value"][k], "parse_status": "ok",
         "trace": {"parser": {"status": "ok", "program": progs[k]}}}
        for k, q in enumerate(SECRET_QS)])
    (e.replay / ab.A_RUN / "scenes").mkdir()
    e.frozen = ab.write_frozen(fake_set / "frozen_ablation.json", e.replay)
    server.requests.clear()
    yield e
    server.close()


def stub_claude(e):
    def scenes(images, cache_dir):
        assert cache_dir.is_dir() and ab.A_RUN not in str(cache_dir)     # a copy, never the source folder
        return e.claude, 0
    return scenes


def _run(e, row, **kw):
    sdk = kw.pop("sdk", None) or RoutedSDK(judge=[{"label": "correct", "reason": "same meaning"}] * 3)
    args = dict(confirm_frozen=True, sdk=sdk, questions=SECRET_QS, out_dir=e.root / "agg", image_path=e.image,
                sentinel_dir=e.root, frozen=e.frozen, replay_root=e.replay, git=CLEAN, ignored=lambda p: True,
                expected=TWO, detector=FakeDetector([Detection("No_motorcycles", 0.95, (100, 40, 160, 100))]),
                scenes_for_claude=stub_claude(e))
    args.update(kw)
    return ab.run_row(row, 1.0, **args), sdk


# ---------------------------------------------------------------- the record and the names

def test_the_frozen_profiles_are_the_api_profiles():
    from vqa.pipeline import PipelineConfig
    for p in ("system_b_yolo", "system_b_qwen"):
        assert fz.pipeline_config(p) == PipelineConfig(**PROFILES[p])
    assert ab.PROFILE == {"yolo": "system_b_yolo", "qwen": "system_b_qwen", "claude": "system_b_qwen"}


def test_the_record_pins_both_profiles_and_both_source_runs(env):
    rec = json.loads(env.frozen.read_text())
    assert rec["profile"] == "ablation" and set(rec["rows"]) == {"yolo", "qwen"}
    assert rec["rows"]["yolo"]["system_b"]["text_reader_prompt"].startswith("yolo-reader/v3@")
    assert rec["rows"]["qwen"]["pipeline_config"]["yolo_backup"] is False
    assert set(rec["sources"]) == {ab.B2_RUN, ab.A_RUN}
    assert ab.check_frozen(env.frozen, env.replay) == []
    with open(env.replay / ab.A_RUN / "records.jsonl", "a") as f:     # a changed source run is refused
        f.write("\n")
    assert any("records_sha256" in d for d in ab.check_frozen(env.frozen, env.replay))
    with pytest.raises(SystemExit, match="exists"):
        ab.write_frozen(env.frozen, env.replay)


def test_its_names_never_meet_the_benchmark_records():
    for row in ab.ROWS:
        s = ab.sentinel_for(row).name
        assert s.startswith("private_ablation_") and s not in {"private_ran.json", "private_system_b_ran.json",
                                                                "private_system_b2_ran.json"}
    assert not ab.AGGREGATE_PREFIX.startswith(("private_aggregate_", "private_system_b"))
    assert ab.RUN_PREFIX == "ablation-"


def test_the_estimate_reads_no_private_file():
    est = ab.estimate()
    assert est["api_usd_all_rows_at_most"] <= 2.0 and est["rows"] == ["yolo", "qwen", "claude", "a"]


def test_it_refuses_without_confirm_frozen_or_an_unknown_row(env):
    with pytest.raises(SystemExit, match="confirm-frozen"):
        _run(env, "qwen", confirm_frozen=False)
    with pytest.raises(SystemExit, match="--row"):
        _run(env, "b3")


def test_a_dirty_tree_is_refused_before_the_sentinel(env):
    with pytest.raises(SystemExit, match="not clean"):
        _run(env, "qwen", git=lambda: {"commit": "x", "clean": False, "dirty": ["M a.py"]})
    assert not ab.sentinel_for("qwen", env.root).exists()


# ---------------------------------------------------------------- the stored parses and scenes

def test_the_parser_returns_each_questions_own_stored_parse_even_for_the_same_text():
    p = ab.IdParser({"a": {"status": "ok", "attempts": 1, "errors": [], "query": stored_program(PROGRAMS[0])},
                     "b": {"status": "out_of_scope", "attempts": 1, "errors": [], "query": None}})
    p.current = "a"
    assert p.parse("same text").query.program.intent == "forbidden"
    p.current = "b"
    r = p.parse("same text")
    assert r.status == "out_of_scope" and r.query is None


def test_a_question_without_a_stored_parse_stops_before_the_sentinel(env):
    rows = [json.loads(line) for line in (env.replay / ab.B2_RUN / "records.jsonl").read_text().splitlines()]
    del rows[0]["trace"]["parser"]["program"]
    write_records(env.replay / ab.B2_RUN, rows)
    with pytest.raises(SystemExit, match="no stored parse"):
        _run(env, "qwen", frozen=ab.write_frozen(env.root / "frozen2.json", env.replay))
    assert not ab.sentinel_for("qwen", env.root).exists()


def test_a_missing_qwen_scene_stops_before_the_sentinel_and_leaves_no_folder(env):
    import shutil
    shutil.rmtree(env.replay / ab.B2_RUN / "scenes")
    (env.replay / ab.B2_RUN / "scenes").mkdir()
    with pytest.raises(SystemExit, match="no stored scene"):
        _run(env, "qwen")
    assert not ab.sentinel_for("qwen", env.root).exists()
    assert not list(env.replay.glob("ablation-*"))
    assert SCENE not in env.server.requests                    # no photo was read again


def test_a_read_the_source_run_recorded_as_failed_stays_failed(env):
    import shutil
    from eval.compare_perception import NoClaude
    from vqa.pipeline import Pipeline

    shutil.rmtree(env.replay / ab.B2_RUN / "scenes")
    (env.replay / ab.B2_RUN / "scenes").mkdir()
    pipe = Pipeline(fz.pipeline_config("system_b_qwen", cache_dir=env.replay / ab.B2_RUN / "scenes",
                                       answer_fallback=False), sdk=NoClaude())
    images = {q["image_id"]: env.image(q["image_id"]) for q in SECRET_QS}
    scenes, missing = ab.qwen_scenes(pipe, images, failed_reads=set(images))
    assert missing == 0 and all(not r.ok and i["stored_failed_read"] for r, i in scenes.values())
    _, missing = ab.qwen_scenes(pipe, images, failed_reads=set())
    assert missing == 2


# ---------------------------------------------------------------- the four rows and the report

def test_four_rows_once_each_no_claude_call_but_the_judge_then_the_paired_report(env):
    out_q, sdk = _run(env, "qwen")
    assert set(sdk.created) <= {"judge"}
    assert SCENE not in env.server.requests and WRITER in env.server.requests   # stored scenes, live writer
    env.server.requests.clear()
    out_c, sdk = _run(env, "claude")
    assert set(sdk.created) <= {"judge"} and SCENE not in env.server.requests
    rep_c = json.loads(out_c.read_text())
    assert rep_c["sources"]["scenes"] == ab.A_RUN and "engine_check" in rep_c
    out_y, _ = _run(env, "yolo")
    assert READER2 in env.server.requests                                      # YOLO read live, the reader read
    env.server.requests.clear()
    out_a, sdk = _run(env, "a")
    assert env.server.requests == [] and set(sdk.created) <= {"judge"}         # row a: the judge only
    for row, out in (("qwen", out_q), ("claude", out_c), ("yolo", out_y), ("a", out_a)):
        text = out.read_text()
        assert out.name.startswith(f"{ab.AGGREGATE_PREFIX}{row}_ablation-{row}-")
        assert "secret-gold" not in text and "private_secret" not in text
        mark = json.loads(ab.sentinel_for(row, env.root).read_text())
        assert mark["status"] == "finished"
        folder = env.replay / mark["run_id"]
        assert (folder / ab.owner_sheet(row)).exists() and (folder / ab.GRADES).exists()
        assert "secret-gold" not in (folder / ab.GRADES).read_text()
        with pytest.raises(SystemExit, match="already run"):
            _run(env, row)
    assert (env.replay / ab.B2_RUN / "scenes").exists()                        # the sources are untouched
    out = ab.report(sentinel_dir=env.root, replay_root=env.replay, out_dir=env.root / "agg", grades="judge")
    rep = json.loads(out.read_text())
    assert rep["questions"] == 2 and set(rep["steps"]) == {"yolo->qwen", "qwen->claude", "claude->a"}
    assert "private_secret" not in out.read_text() and "secret-gold" not in out.read_text()
    for s in rep["steps"].values():
        lo, hi = s["ci95_bootstrap"]
        assert lo <= s["difference"] <= hi and s["better"] + s["worse"] + s["same"] == 2


def test_the_report_needs_every_row(env):
    _run(env, "a")
    with pytest.raises(SystemExit, match="hasn't run"):
        ab.report(sentinel_dir=env.root, replay_root=env.replay, out_dir=env.root / "agg")


# ---------------------------------------------------------------- the owner's blind grading (owner, 2026-12-05)

def _fake_rows(root, replay):
    """Four finished rows on three questions: q0 Yes/No, q1 and q2 Natural QA."""
    qs = [{"id": "q0", "question": "Q0?", "answer": "Có", "question_type": "Yes/No"},
          {"id": "q1", "question": "Q1?", "answer": "gold-1", "question_type": "Natural QA"},
          {"id": "q2", "question": "Q2?", "answer": "gold-2", "question_type": "Natural QA"}]
    texts = {"yolo": ("Có", "A", None), "qwen": ("Có", "A", "B"), "claude": ("Không", "C", "B"), "a": ("Có", "A", "D")}
    for row, (t0, t1, t2) in texts.items():
        run_id = f"ablation-{row}-x"
        ab.sentinel_for(row, root).write_text(json.dumps({"status": "finished", "run_id": run_id}))
        folder = replay / run_id
        folder.mkdir(parents=True)
        recs = [{"id": "q0", "text": t0}, {"id": "q1", "text": t1}, {"id": "q2", "text": t2 or ""}]
        (folder / "records.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs))
        grades = [{"id": "q0", "question_type": "Yes/No", "correct": t0 == "Có", "decided": True},
                  {"id": "q1", "question_type": "Natural QA", "correct": None, "decided": True},
                  {"id": "q2", "question_type": "Natural QA", "correct": None, "decided": t2 is not None}]
        (folder / ab.GRADES).write_text("".join(json.dumps(g) + "\n" for g in grades))
    return qs


def test_no_judge_runs_need_no_spend_flag_but_judged_ones_do(monkeypatch):
    called = {}
    monkeypatch.setattr(ab, "run_row", lambda row, spend, **kw: called.update(row=row, spend=spend, **kw))
    monkeypatch.setattr(sys, "argv", ["x", "run", "--row", "claude", "--confirm-frozen", "--no-judge"])
    ab.main()
    assert called["judge"] is False and called["spend"] == 0.0
    monkeypatch.setattr(sys, "argv", ["x", "run", "--row", "claude", "--confirm-frozen"])
    with pytest.raises(SystemExit, match="max-spend"):
        ab.main()


def test_the_blind_sheet_merges_and_hides_rows_and_the_import_maps_grades_back(tmp_path, capsys):
    import csv
    replay = tmp_path / "replay"
    qs = _fake_rows(tmp_path, replay)
    sheet = ab.blind_sheet(questions=qs, sentinel_dir=tmp_path, replay_root=replay)
    printed = capsys.readouterr().out
    assert "gold-" not in printed and "Q1?" not in printed                     # counts only
    with open(sheet, encoding="utf-8") as f:
        items = list(csv.DictReader(f))
    assert tuple(items[0]) == ab.SHEET_FIELDS and not any("row" in k for k in items[0])
    # q1: A (yolo, qwen, a) and C (claude); q2: B (qwen, claude) and D (a); yolo's q2 undecided
    assert sorted((i["question"], i["system_answer"]) for i in items) == [
        ("Q1?", "A"), ("Q1?", "C"), ("Q2?", "B"), ("Q2?", "D")]
    with pytest.raises(SystemExit, match="written once"):
        ab.blind_sheet(questions=qs, sentinel_dir=tmp_path, replay_root=replay)
    with pytest.raises(SystemExit, match="no grade"):
        ab.import_grades(sentinel_dir=tmp_path, replay_root=replay, out_dir=tmp_path / "agg")
    grade = {"A": "1", "C": "0", "B": "0.5", "D": "1"}
    for i in items:
        i["grade"] = grade[i["system_answer"]]
    with open(sheet, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=ab.SHEET_FIELDS)
        w.writeheader()
        w.writerows(items)
    out = ab.import_grades(sentinel_dir=tmp_path, replay_root=replay, out_dir=tmp_path / "agg")
    rep = json.loads(out.read_text())
    assert rep["grades"] == "owner" and rep["questions"] == 3
    overall = {r: v["overall_non_decided_wrong"] for r, v in rep["rows"].items()}
    assert overall == pytest.approx({"yolo": 2 / 3, "qwen": 2.5 / 3, "claude": 0.5 / 3, "a": 1.0})
    assert rep["rows"]["yolo"]["decided"] == 2 and rep["rows"]["a"]["accuracy_on_decided"] == 1.0
    assert "gold-" not in out.read_text() and "Q1?" not in out.read_text()


def test_a_no_judge_row_makes_no_claude_call_and_leaves_natural_qa_ungraded(env):
    out, sdk = _run(env, "a", judge=False, sdk=RoutedSDK())
    assert sdk.created == [] and env.server.requests == []
    rep = json.loads(out.read_text())
    assert rep["grading"].startswith("Yes/No by mapping") and rep["spent_usd"] == 0
    mark = json.loads(ab.sentinel_for("a", env.root).read_text())
    graded = [json.loads(x) for x in (env.replay / mark["run_id"] / ab.GRADES).read_text().splitlines()]
    assert all((g["correct"] is None) == (g["question_type"] == "Natural QA") for g in graded)


# ---------------------------------------------------------------- runs 2 and 3 (owner, 2026-12-05: "Approve, 3 runs")

def _later_sources(e):
    """Source runs 2 and 3: copies of run 1's, with System A's answers reworded per run."""
    import shutil
    for k in (2, 3):
        for kind in ("b2", "a"):
            src, dst = e.replay / ab.SOURCES[1][kind], e.replay / ab.SOURCES[k][kind]
            shutil.copytree(src, dst)
        recs = [json.loads(x) for x in (e.replay / ab.SOURCES[k]["a"] / "records.jsonl").read_text().splitlines()]
        for r in recs:
            r["text"] = f"{r['text']} (run {k})"
        (e.replay / ab.SOURCES[k]["a"] / "records.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs))
    return ab.write_frozen(e.root / "frozen_ablation_runs23.json", e.replay, runs=(2, 3), run1_record=e.frozen)


def test_runs_2_and_3_take_their_own_sources_sentinels_and_names(env):
    f23 = _later_sources(env)
    rec = json.loads(f23.read_text())
    assert set(rec["sources"]) == {ab.SOURCES[k][s] for k in (2, 3) for s in ("b2", "a")}
    out, sdk = _run(env, "a", run=2, frozen=f23, run1_record=env.frozen, judge=False, sdk=RoutedSDK())
    assert ab.sentinel_for("a", env.root, 2).name == "private_ablation_a_ran_2.json"
    mark = json.loads(ab.sentinel_for("a", env.root, 2).read_text())
    assert mark["run"] == 2 and mark["run_id"].startswith("ablation-a-r2-") and mark["sources"] == ab.SOURCES[2]
    texts = [json.loads(x)["text"] for x in (env.replay / mark["run_id"] / "records.jsonl").read_text().splitlines()]
    assert all(t.endswith("(run 2)") for t in texts)
    assert not ab.sentinel_for("a", env.root).exists()                      # run 1 is untouched and still open
    _run(env, "a", judge=False, sdk=RoutedSDK())                             # run 1's name isn't taken by run 2's
    with pytest.raises(SystemExit, match="already run"):
        _run(env, "a", run=2, frozen=f23, run1_record=env.frozen, judge=False, sdk=RoutedSDK())
    assert sdk.created == []


def test_runs_2_and_3_must_repeat_run_1s_configuration(env):
    rec = json.loads(env.frozen.read_text())
    rec["row_claude_perception"]["scene"] = "scene/v4@0000"
    other = env.root / "other_run1.json"
    other.write_text(json.dumps(rec))
    for k in (2, 3):
        for kind in ("b2", "a"):
            import shutil
            shutil.copytree(env.replay / ab.SOURCES[1][kind], env.replay / ab.SOURCES[k][kind])
    with pytest.raises(SystemExit, match="not run 1's"):
        ab.write_frozen(env.root / "f23.json", env.replay, runs=(2, 3), run1_record=other)


def _fake_row_runs(root, replay, run, texts):
    for row, (t0, t1, t2) in texts.items():
        run_id = f"{ab.run_tag(row, run)}{'0' * 12}"
        ab.sentinel_for(row, root, run).write_text(json.dumps({"status": "finished", "run_id": run_id}))
        folder = replay / run_id
        folder.mkdir(parents=True)
        recs = [{"id": "q0", "text": t0}, {"id": "q1", "text": t1}, {"id": "q2", "text": t2 or ""}]
        (folder / "records.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs))
        grades = [{"id": "q0", "question_type": "Yes/No", "correct": t0 == "Có", "decided": True},
                  {"id": "q1", "question_type": "Natural QA", "correct": None, "decided": True},
                  {"id": "q2", "question_type": "Natural QA", "correct": None, "decided": t2 is not None}]
        (folder / ab.GRADES).write_text("".join(json.dumps(g) + "\n" for g in grades))


def _fill(sheet, grade):
    import csv
    with open(sheet, encoding="utf-8") as f:
        items = list(csv.DictReader(f))
    for i in items:
        i["grade"] = grade[i["system_answer"]]
    with open(sheet, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=ab.SHEET_FIELDS)
        w.writeheader()
        w.writerows(items)
    return items


def test_the_runs_2_and_3_sheet_carries_run_1_grades_and_the_3_run_report(tmp_path, capsys):
    replay = tmp_path / "replay"
    qs = _fake_rows(tmp_path, replay)                                       # run 1: texts A, B, C, D
    sheet1 = ab.blind_sheet(questions=qs, sentinel_dir=tmp_path, replay_root=replay)
    _fill(sheet1, {"A": "1", "C": "0", "B": "0.5", "D": "1"})
    ab.import_grades(sheet1, sentinel_dir=tmp_path, replay_root=replay, out_dir=tmp_path / "agg")
    same = {"yolo": ("Có", "A", None), "qwen": ("Có", "A", "B"), "claude": ("Không", "C", "B"), "a": ("Có", "A", "D")}
    _fake_row_runs(tmp_path, replay, 2, same)                               # run 2: every answer seen in run 1
    _fake_row_runs(tmp_path, replay, 3, {**same, "a": ("Có", "E", "D"), "yolo": ("Có", "E", None)})  # E is new
    capsys.readouterr()
    sheet = ab.blind_sheet_23(questions=qs, sentinel_dir=tmp_path, replay_root=replay)
    printed = capsys.readouterr().out
    assert "gold-" not in printed and "Q1?" not in printed
    items = _fill(sheet, {"E": "0"})
    assert [(i["question"], i["system_answer"]) for i in items] == [("Q1?", "E")]   # only the new text
    out = ab.import_grades_23(sentinel_dir=tmp_path, replay_root=replay, out_dir=tmp_path / "agg")
    rep = json.loads(out.read_text())
    assert set(rep["runs"]) == {"1", "2", "3"} and rep["questions"] == 3
    yolo = rep["rows"]["yolo"]
    assert yolo["per_run"]["1"]["overall_non_decided_wrong"] == pytest.approx(2 / 3)
    assert yolo["per_run"]["3"]["overall_non_decided_wrong"] == pytest.approx(1 / 3)  # E graded 0
    assert yolo["overall"]["mean"] == pytest.approx((2 / 3 + 2 / 3 + 1 / 3) / 3) and yolo["overall"]["sd"] > 0
    assert rep["rows"]["qwen"]["overall"]["sd"] == 0
    s = rep["steps_on_mean_scores"]["yolo->qwen"]
    lo, hi = s["ci95_bootstrap"]
    assert lo <= s["difference"] <= hi and set(s["per_run_difference"]) == {"1", "2", "3"}
    assert "gold-" not in out.read_text() and "Q1?" not in out.read_text()
