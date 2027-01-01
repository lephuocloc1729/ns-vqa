"""eval/dev_scene_answers.py: loaders, programs, grading and the hand sheet (hand-made scenes and programs, no
dataset file); the full run only where the engine runs."""

import csv
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from eval import dev_scene_answers as S  # noqa: E402
from vqa.kb import load_catalog  # noqa: E402
from vqa.perception import direction_b as D  # noqa: E402

CAT = load_catalog()
LEFT_BAN = {"program": {"intent": "permitted", "action": "turn_left", "vehicle": {"vehicle_class": "car"}}}
MEANING = {"program": {"intent": "meaning", "sign": {"only": True}}}


def scene(sid="img_a", code="P.123a"):
    return D.assemble(sid, [{"id": "d1", "box": [10, 10, 50, 50], "code": code, "read": None}], (300, 200), CAT).scene


def test_scene_sources_three_forms(tmp_path):
    sc = scene().model_dump(mode="json")
    folder = tmp_path / "scenes"
    folder.mkdir()
    (folder / "img_a.json").write_text(json.dumps({"scene": sc, "issues": []}), encoding="utf-8")
    (folder / "img_b.json").write_text(json.dumps({**sc, "scene_id": "img_b"}), encoding="utf-8")
    (folder / "broken.json").write_text(json.dumps({"nothing": 1}), encoding="utf-8")
    assert sorted(S.load_scenes(folder)) == ["img_a", "img_b"]
    m = tmp_path / "m.json"
    m.write_text(json.dumps({"img_a": sc}), encoding="utf-8")
    assert list(S.load_scenes(m)) == ["img_a"]
    j = tmp_path / "run.jsonl"
    j.write_text("\n".join(json.dumps(r) for r in [{"id": "q1", "image_id": "img_a", "scene": sc},
                                                   {"id": "q2", "image_id": "img_a", "scene": None},
                                                   {"id": "q3", "image_id": "img_c", "scene": None}]), encoding="utf-8")
    assert list(S.load_scenes(j)) == ["img_a"]          # no scene stored = no scene


def test_program_sources_and_status(tmp_path):
    stored = S.to_query({"form": "wire", "raw": LEFT_BAN})[0].model_dump(mode="json", by_alias=True, exclude_none=True)
    j = tmp_path / "p.jsonl"
    j.write_text("\n".join(json.dumps(r) for r in [
        {"id": "q1", "program": LEFT_BAN},
        {"id": "q2", "trace": {"parser": {"status": "out_of_scope", "program": {"out_of_scope": True}}}},
        {"id": "q3", "trace": {"parser": {"status": "ok", "program": stored}}},
        {"id": "q4", "trace": {"parser": {"status": "invalid", "errors": ["bad"]}}}]), encoding="utf-8")
    p = S.load_programs(j)
    assert p["q1"]["form"] == "wire" and p["q3"]["form"] == "query"
    q1, st1, _ = S.to_query(p["q1"])
    assert st1 == "ok" and q1.program.intent == "permitted"
    assert S.to_query(p["q2"]) == (None, "out_of_scope", [])
    q3, st3, _ = S.to_query(p["q3"])
    assert st3 == "ok" and q3 == q1                   # a run's stored QueryProgram is used as stored
    assert S.to_query(p["q4"]) == (None, "parse_failed", ["bad"])
    assert S.to_query(p.get("q9")) == (None, "no_program", [])
    q, st, errs = S.to_query({"form": "wire", "raw": {"program": {"intent": "no_such"}}})
    assert (q, st) == (None, "invalid_program") and errs
    assert S.to_query({"form": "wire", "raw": {"out_of_scope": True, "out_of_scope_reason": "x"}})[1] == "out_of_scope"
    m = tmp_path / "p.json"
    m.write_text(json.dumps({"q1": LEFT_BAN}), encoding="utf-8")
    assert S.load_programs(m) == {"q1": {"form": "wire", "raw": LEFT_BAN}}


def test_strip_plates(tmp_path):
    src, dst = tmp_path / "a", tmp_path / "b"
    src.mkdir()
    sc = D.assemble("img_a", [{"id": "d1", "box": [10, 10, 50, 50], "code": "P.123a",
                               "read": json.dumps({"plates": [{"kind": "vehicle", "vehicles": ["truck"]}]})}],
                    (300, 200), CAT).scene
    assert sc.signs[0].plates
    (src / "img_a.json").write_text(json.dumps({"scene": sc.model_dump(mode="json"), "issues": ["x"]}), encoding="utf-8")
    assert S.strip_plates(src, dst) == {"images": 1, "signs_with_plates": 1, "plates": 1}
    out = S.load_scenes(dst)["img_a"]
    assert out.signs[0].plates == [] and out.signs[0].code == "P.123a"
    assert json.loads((dst / "img_a.json").read_text(encoding="utf-8"))["issues"] == ["x"]


def test_auto_grade_only_yes_no_pairs():
    assert S.auto_grade("Không, xe con không được rẽ trái.", "Không. Biển P.123a cấm rẽ trái.") == 1.0
    assert S.auto_grade("Có, được phép.", "Không được rẽ trái.") == 0.0
    assert S.auto_grade("Đây là biển cấm rẽ trái.", "Không.") is None       # free answer: by hand
    assert S.auto_grade("Không.", "Biển P.123a") is None


def rec(qid, sn, pn, text, decided=True, grade=None, why=None):
    return {"id": qid, "scenes": sn, "programs": pn, "text": text, "decided": decided, "auto_grade": grade,
            "verdict": "value", "why": why, "program_status": "ok"}


def test_hand_sheet_is_blind_and_merges_identical_answers():
    qs = {"q1": {"id": "q1", "image_id": "img_a", "question": "Biển gì?", "answer": "Cấm rẽ trái"},
          "q2": {"id": "q2", "image_id": "img_a", "question": "Được rẽ trái không?", "answer": "Không"}}
    rs = [rec("q1", "a", "p", "Biển cấm rẽ trái"), rec("q1", "b", "p", "Biển cấm rẽ trái"),
          rec("q1", "b", "g", "Biển cấm rẽ phải"), rec("q2", "a", "p", "Không", grade=1.0),
          rec("q2", "b", "p", "Chưa kết luận", decided=False, why="unknown")]
    rows, key = S.hand_rows(rs, qs, seed=3)
    assert [r["row"] for r in rows] == [1, 2] and all(set(r) == set(S.SHEET_FIELDS) for r in rows)
    assert all(r["grade"] == "" for r in rows)
    assert sorted((k["id"], k["text"], tuple(k["sources"])) for k in key.values()) == [
        ("q1", "Biển cấm rẽ phải", ("b×g",)), ("q1", "Biển cấm rẽ trái", ("a×p", "b×p"))]
    assert {r["system_answer"] for r in rows} == {k["text"] for k in key.values()}
    for r in rows:
        assert key[str(r["row"])]["text"] == r["system_answer"]
    orders = {tuple(r["system_answer"] for r in S.hand_rows(rs, qs, seed=k)[0]) for k in range(8)}
    assert len(orders) == 2                          # shuffled: the order depends on the seed only
    s = S.summarize(rs)
    assert s["a×p"] == {"questions": 2, "decided": 2, "auto_graded": 1, "auto_right": 1.0, "for_hand_grading": 1,
                        "not_decided_by_reason": {}, "no_scene": 0, "program_status": {"ok": 2}}
    assert s["b×p"]["not_decided_by_reason"] == {"unknown": 1}


def test_score_combines_hand_and_auto(tmp_path):
    qs = {"q1": {"id": "q1", "image_id": "img_a", "question": "Biển gì?", "answer": "Cấm rẽ trái"}}
    rs = [rec("q1", "a", "p", "Biển cấm rẽ trái"), rec("q1", "b", "p", "Biển cấm rẽ phải"),
          rec("q2", "a", "p", "Không", grade=1.0), rec("q2", "b", "p", "x", decided=False, why="unknown")]
    rows, key = S.hand_rows(rs, qs, seed=1)
    for r in rows:
        r["grade"] = "1" if r["system_answer"] == "Biển cấm rẽ trái" else "0,5"
    with (tmp_path / "hand_grading.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=S.SHEET_FIELDS)
        w.writeheader()
        w.writerows(rows)
    (tmp_path / "hand_grading_key.json").write_text(json.dumps({"seed": 1, "rows": key}), encoding="utf-8")
    (tmp_path / "answers.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rs), encoding="utf-8")
    out = S.score(tmp_path)
    assert out["a×p"]["points"] == 2.0 and out["a×p"]["accuracy_on_decided"] == 1.0
    assert out["b×p"] == {"questions": 2, "decided": 1, "points": 0.5, "accuracy_on_decided": 0.5, "points_over_all": 0.25}
    rows[0]["grade"] = ""
    with (tmp_path / "hand_grading.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=S.SHEET_FIELDS)
        w.writeheader()
        w.writerows(rows)
    with pytest.raises(SystemExit):
        S.score(tmp_path)


def test_named_sources():
    assert S._named(["a=x/y.json", "b=c=d"], "scenes") == {"a": Path("x/y.json"), "b": Path("c=d")}
    with pytest.raises(SystemExit):
        S._named(["nameless"], "scenes")
    with pytest.raises(SystemExit):
        S._named(["a=1", "a=2"], "scenes")


def test_no_api_client_is_imported():
    text = (ROOT / "eval" / "dev_scene_answers.py").read_text(encoding="utf-8")
    for banned in ("vqa.llm", "AnswerWriter", "AnswerFallback", "ClaudeParser", "judge"):
        assert banned not in text


def test_full_run_with_the_engine(tmp_path):
    pytest.importorskip("janus_swi")
    scenes = tmp_path / "scenes"
    scenes.mkdir()
    (scenes / "img_a.json").write_text(json.dumps({"scene": scene().model_dump(mode="json")}), encoding="utf-8")
    progs = tmp_path / "p.json"
    progs.write_text(json.dumps({"q1": LEFT_BAN, "q2": MEANING, "q3": {"out_of_scope": True}}), encoding="utf-8")
    qs = [{"id": "q1", "image_id": "img_a", "question": "Xe con có được rẽ trái không?", "answer": "Không được rẽ trái."},
          {"id": "q2", "image_id": "img_a", "question": "Đây là biển gì?", "answer": "Biển cấm rẽ trái."},
          {"id": "q3", "image_id": "img_a", "question": "Câu ngoài phạm vi?", "answer": "Có."},
          {"id": "q4", "image_id": "img_z", "question": "Ảnh không có scene?", "answer": "Có."}]
    out = S.run({"hand": scenes}, {"gold": progs}, questions=qs, out_dir=tmp_path / "out", label="t")
    recs = {r["id"]: r for r in map(json.loads, (out / "answers.jsonl").read_text(encoding="utf-8").splitlines())}
    assert recs["q1"]["decided"] and recs["q1"]["verdict"] == "no" and recs["q1"]["auto_grade"] == 1.0
    assert recs["q2"]["decided"] and recs["q2"]["auto_grade"] is None and "P.123a" in recs["q2"]["text"]
    assert not recs["q3"]["decided"] and recs["q3"]["why"] == "out_of_scope"
    assert not recs["q4"]["decided"] and recs["q4"]["why"] == "perception_failed"
    with (out / "hand_grading.csv").open(encoding="utf-8-sig") as f:
        sheet = list(csv.DictReader(f))
    assert [r["id"] for r in sheet] == ["q2"] and "sources" not in sheet[0]
    summ = json.loads((out / "summary.json").read_text(encoding="utf-8"))["summary"]["hand×gold"]
    assert (summ["decided"], summ["auto_right"], summ["for_hand_grading"], summ["no_scene"]) == (2, 1.0, 1, 1)


def write_sheet(d: Path, name: str, rows: list[dict], key: dict) -> None:
    d.mkdir(parents=True, exist_ok=True)
    with (d / f"{name}.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=S.SHEET_FIELDS)
        w.writeheader()
        w.writerows(rows)
    (d / f"{name}_key.json").write_text(json.dumps({"seed": 1, "rows": key}), encoding="utf-8")


def test_reused_grades_need_the_same_question_and_text(tmp_path):
    qs = {"q1": {"id": "q1", "image_id": "img_a", "question": "Biển gì?", "answer": "Cấm rẽ trái"},
          "q2": {"id": "q2", "image_id": "img_a", "question": "Biển gì nữa?", "answer": "Cấm rẽ trái"}}
    old = [rec("q1", "a", "p", "Biển cấm rẽ trái"), rec("q2", "a", "p", "Biển cấm rẽ phải")]
    rows, key = S.hand_rows(old, qs, seed=1)
    for r in rows:
        r["grade"] = "1" if r["id"] == "q1" else "0"
    write_sheet(tmp_path / "old", "hand_grading", rows, key)
    g = S.graded(tmp_path / "old")
    assert g == {("q1", "Biển cấm rẽ trái"): 1.0, ("q2", "Biển cấm rẽ phải"): 0.0}
    new = [rec("q1", "c", "p", "Biển cấm rẽ trái"),                 # same text: reused
           rec("q2", "c", "p", "Biển cấm rẽ trái"),                 # same text, other question: not reused
           rec("q1", "c", "g", "Biển cấm rẽ trái."),                # one character more: not reused
           rec("q2", "c", "g", "Không", grade=1.0)]                 # auto-graded: never on a sheet
    kept = S.reused_grades(new, g, "old")
    assert [(k["id"], k["text"], k["grade"]) for k in kept] == [("q1", "Biển cấm rẽ trái", 1.0)]


def test_score_with_reused_and_new_grades(tmp_path):
    qs = {"q1": {"id": "q1", "image_id": "img_a", "question": "Biển gì?", "answer": "Cấm rẽ trái"},
          "q2": {"id": "q2", "image_id": "img_a", "question": "Biển gì nữa?", "answer": "Cấm rẽ trái"}}
    rs = [rec("q1", "a", "p", "Biển cấm rẽ trái"), rec("q2", "a", "p", "Biển mới"), rec("q3", "a", "p", "Có", grade=0.0)]
    (tmp_path / "reused_grades.json").write_text(json.dumps(
        {"grades": [{"id": "q1", "text": "Biển cấm rẽ trái", "grade": 1.0, "from": "old"}]}), encoding="utf-8")
    rows, key = S.hand_rows([rs[1]], qs, seed=2)
    rows[0]["grade"] = "0.5"
    write_sheet(tmp_path, "hand_grading_new", rows, key)
    (tmp_path / "answers.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rs), encoding="utf-8")
    out = S.score(tmp_path)
    assert out["a×p"]["points"] == 1.5 and out["a×p"]["decided"] == 3


def test_full_run_reuses_grades_and_sheets_only_new_answers(tmp_path):
    pytest.importorskip("janus_swi")
    scenes = tmp_path / "scenes"
    scenes.mkdir()
    (scenes / "img_a.json").write_text(json.dumps({"scene": scene().model_dump(mode="json")}), encoding="utf-8")
    progs = tmp_path / "p.json"
    progs.write_text(json.dumps({"q2": MEANING}), encoding="utf-8")
    qs = [{"id": "q2", "image_id": "img_a", "question": "Đây là biển gì?", "answer": "Biển cấm rẽ trái."}]
    first = S.run({"hand": scenes}, {"gold": progs}, questions=qs, out_dir=tmp_path / "out", label="a")
    with (first / "hand_grading.csv").open(encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    rows[0]["grade"] = "1"
    write_sheet(first, "hand_grading", rows, json.loads((first / "hand_grading_key.json").read_text(encoding="utf-8"))["rows"])
    before = {p.name: p.read_bytes() for p in first.iterdir()}
    other = tmp_path / "scenes2"
    other.mkdir()
    (other / "img_a.json").write_text(json.dumps({"scene": scene(code="P.102").model_dump(mode="json")}), encoding="utf-8")
    second = S.run({"hand": scenes, "other": other}, {"gold": progs}, questions=qs, out_dir=tmp_path / "out2",
                   label="b", reuse=first)
    assert {p.name: p.read_bytes() for p in first.iterdir()} == before           # the graded run is only read
    assert not (second / "hand_grading.csv").exists()
    reused = json.loads((second / "reused_grades.json").read_text(encoding="utf-8"))["grades"]
    assert len(reused) == 1 and reused[0]["grade"] == 1.0
    with (second / "hand_grading_new.csv").open(encoding="utf-8-sig") as f:
        new = list(csv.DictReader(f))
    assert len(new) == 1 and "P.102" in new[0]["system_answer"] and "sources" not in new[0]
    new[0]["grade"] = "0"
    write_sheet(second, "hand_grading_new", new,
                json.loads((second / "hand_grading_new_key.json").read_text(encoding="utf-8"))["rows"])
    out = S.score(second)
    assert out["hand×gold"]["points"] == 1.0 and out["other×gold"]["points"] == 0.0


def test_grades_of_a_reuse_run_and_of_several_runs(tmp_path):
    qs = {"q1": {"id": "q1", "image_id": "img_a", "question": "Biển gì?", "answer": "Cấm rẽ trái"},
          "q2": {"id": "q2", "image_id": "img_a", "question": "Biển gì nữa?", "answer": "Cấm rẽ trái"}}
    first = tmp_path / "first"                                       # a plain graded run
    rows, key = S.hand_rows([rec("q1", "a", "p", "Biển A")], qs, seed=1)
    rows[0]["grade"] = "1"
    write_sheet(first, "hand_grading", rows, key)
    second = tmp_path / "second"                                     # a --reuse-grades run: reused + new sheet
    second.mkdir()
    (second / "reused_grades.json").write_text(json.dumps(
        {"grades": [{"id": "q1", "text": "Biển A", "grade": 1.0, "from": "first"}]}), encoding="utf-8")
    rows, key = S.hand_rows([rec("q2", "b", "p", "Biển B")], qs, seed=2)
    rows[0]["grade"] = "0.5"
    write_sheet(second, "hand_grading_new", rows, key)
    assert S.run_grades(second) == {("q1", "Biển A"): 1.0, ("q2", "Biển B"): 0.5}
    grades, source = S.merged_grades([first, second])
    assert grades == {("q1", "Biển A"): 1.0, ("q2", "Biển B"): 0.5}
    assert source == {("q1", "Biển A"): "first", ("q2", "Biển B"): "second"}
    third = tmp_path / "third"                                       # the same answer graded otherwise: stop
    rows, key = S.hand_rows([rec("q1", "a", "p", "Biển A")], qs, seed=3)
    rows[0]["grade"] = "0"
    write_sheet(third, "hand_grading", rows, key)
    with pytest.raises(SystemExit, match="graded"):
        S.merged_grades([first, third])
