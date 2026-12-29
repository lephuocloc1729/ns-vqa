"""Grading the fine-tuned system's private run (eval/finetune/grade_private.py), on made-up runs only."""

import json

import pytest

import eval.e2e_private_ablation as ab
from eval.finetune import grade_private as gp

QS = [{"id": i, "image_id": "img", "question_type": t, "question": f"Câu {i}?", "answer": f"gold-{i}"}
      for i, t in (("a", "Natural QA"), ("b", "Natural QA"), ("c", "Natural QA"), ("d", "Yes/No"), ("e", "Natural QA"))]


def _write(replay, run, texts, owner=None):
    """texts: id -> answer, None when undecided; the Yes/No question d is right by mapping when decided."""
    d = replay / run
    d.mkdir(parents=True)
    base = [{"id": q["id"], "question_type": q["question_type"], "decided": texts[q["id"]] is not None,
             "correct": 1.0 if q["question_type"] == "Yes/No" else None} for q in QS]
    (d / "records.jsonl").write_text("".join(json.dumps({"id": i, "text": t or "?"}) + "\n" for i, t in texts.items()))
    (d / ab.GRADES).write_text("".join(json.dumps(g) + "\n" for g in base))
    if owner is not None:
        (d / ab.OWNER_GRADES).write_text("".join(json.dumps(
            {**g, "correct": None if not g["decided"] else owner.get(g["id"], g["correct"])}) + "\n" for g in base))


@pytest.fixture
def world(tmp_path):
    replay = tmp_path / "private_run"
    for k in ab.RUNS:
        for row in ab.ORDER:
            run = f"{row}{k}"
            _write(replay, run, {"a": "same", "b": "qwen b", "c": None, "d": "Có.", "e": "qwen e"}, {"a": 1.0, "b": 0.0, "e": 1.0})
            ab.sentinel_for(row, tmp_path, k).write_text(json.dumps({"status": "finished", "run_id": run}))
    _write(replay, "private-ft-1", {"a": "same", "b": "ft b", "c": "ft c", "d": "Có.", "e": None})
    _write(replay, "private-untuned9b-1", {"a": None, "b": "ft b", "c": "un c", "d": None, "e": "qwen e"})
    marks = {}
    for row, run in (("ft", "private-ft-1"), ("untuned", "private-untuned9b-1")):
        marks[row] = tmp_path / f"{row}.json"
        marks[row].write_text(json.dumps({"status": "finished", "run_id": run}))
    return tmp_path, replay, marks


def test_chatgpt_then_the_owner_then_aggregates_only(world, capsys):
    root, replay, marks = world
    rep = gp.sheet(replay_root=replay, sentinels=marks, sentinel_dir=root, questions=QS)
    # a and e keep December's grades; both gave "ft b" (one row); B-Qwen's own answer to b is mixed in (it left c open)
    assert rep == {"rows": 4, "new_answers": 3, "check_rows": 1, "keep_an_earlier_grade": {"ft": 1, "untuned": 1},
                   "chatgpt_messages": 1}
    rows = json.loads((replay / gp.FOLDER / "key.json").read_text())["rows"]

    def line(want):
        return " ".join(f"{n}={want[r['answer']]}" for n, r in enumerate(rows, 1))

    with pytest.raises(SystemExit, match="ChatGPT's grades first"):
        gp.score(line({"ft b": 1, "ft c": 1, "un c": 0, "qwen b": 0}), replay_root=replay, sentinel_dir=root, out_dir=root)
    page = gp.regrade(line({"ft b": 1, "ft c": 1, "un c": 0, "qwen b": 0}), replay_root=replay, image_path=lambda i: root / f"{i}.jpg")
    text = page.read_text() + (replay / gp.FOLDER / "chatgpt_1.md").read_text()
    assert not [w for w in ("9B", "27B", "tuned", "Qwen", "system_b", "private-ft", "December", "check") if w in text]
    got = gp.score(line({"ft b": 1, "ft c": 0.5, "un c": 0, "qwen b": 1}), replay_root=replay, sentinel_dir=root, out_dir=root)
    f, u, q = got["rows"].values()
    assert (f["decided"], f["right"], f["overall_non_decided_wrong"]) == (4, 3.5, pytest.approx(0.7))
    assert (u["decided"], u["right"], u["overall_non_decided_wrong"]) == (3, 2.0, pytest.approx(0.4))
    assert (q["decided"], q["overall_non_decided_wrong"]) == (4, pytest.approx(0.6))   # the regraded check row changes nothing
    m = got["fine_tuned_minus_27b"]
    assert m["difference"] == pytest.approx(0.1) and (m["better"], m["worse"], m["same"]) == (2, 1, 2)
    m = got["fine_tuned_minus_untuned"]
    assert m["difference"] == pytest.approx(0.3) and (m["better"], m["worse"], m["same"]) == (3, 1, 1)
    assert got["with_chatgpts_grades"]["rows"][gp.LABEL["ft"]]["right"] == 4
    assert got["grading"]["owner_changed_chatgpts_grade"] == 2
    assert got["grading"]["check_rows_same_as_december"] == 0 and got["grading"]["check_rows_sum_now_and_december"] == [1.0, 0.0]
    said = capsys.readouterr().out + (root / f"{gp.REPORT_PREFIX}private-ft-1.json").read_text()
    assert "gold-" not in said and "Câu" not in said and "ft b" not in said
    with pytest.raises(SystemExit, match="scored once"):
        gp.score(line({"ft b": 1, "ft c": 1, "un c": 0, "qwen b": 0}), replay_root=replay, sentinel_dir=root, out_dir=root)


def test_nothing_is_made_before_the_run_or_twice(world):
    root, replay, marks = world
    with pytest.raises(SystemExit, match="hasn't been made"):
        gp.sheet(replay_root=replay, sentinels={**marks, "untuned": root / "none.json"}, sentinel_dir=root, questions=QS)
    gp.sheet(replay_root=replay, sentinels=marks, sentinel_dir=root, questions=QS)
    with pytest.raises(SystemExit, match="made once"):
        gp.sheet(replay_root=replay, sentinels=marks, sentinel_dir=root, questions=QS)


def test_the_full_prompt_page_keeps_the_first_pages_grades(world, capsys):
    root, replay, marks = world
    _write(replay, "private-ftfull-1", {"a": "same", "b": "ft b", "c": "full c", "d": "Có.", "e": "qwen e"})
    full = root / "full.json"
    full.write_text(json.dumps({"status": "finished", "run_id": "private-ftfull-1"}))
    kw = dict(replay_root=replay, sentinel_dir=root, folder="ft_grading_full", graded_runs=marks)
    with pytest.raises(SystemExit, match="import-grades"):                     # the first page isn't scored yet
        gp.sheet(sentinels={"ft_full": full}, questions=QS, **kw)
    for run, g in (("private-ft-1", {"a": 1.0, "b": 0.5, "c": 1.0}), ("private-untuned9b-1", {"b": 0.5, "c": 0.0, "e": 1.0})):
        base = [json.loads(x) for x in (replay / run / ab.GRADES).read_text().splitlines()]
        (replay / run / ab.OWNER_GRADES).write_text("".join(json.dumps(
            {**r, "correct": None if not r["decided"] else g.get(r["id"], r["correct"])}) + "\n" for r in base))
    before = (replay / "private-ft-1" / ab.OWNER_GRADES).read_text()
    rep = gp.sheet(sentinels={"ft_full": full}, questions=QS, **kw)
    assert rep["rows"] == rep["new_answers"] == 1 and rep["keep_an_earlier_grade"] == {"ft_full": 3}
    gp.regrade("1=1", replay_root=replay, image_path=lambda i: root / f"{i}.jpg", folder="ft_grading_full")
    got = gp.score("1=0", out_dir=root, **kw)
    assert [r["right"] for r in got["rows"].values()] == [3.5, 3.5, 1.5, 3.0]     # full, ft, untuned, 27B
    assert set(got) >= {"full_prompt_minus_ft", "full_prompt_minus_untuned", "full_prompt_minus_27b"}
    assert (replay / "private-ft-1" / ab.OWNER_GRADES).read_text() == before


def test_half_points_are_settled_as_right_or_wrong(world, capsys):
    root, replay, marks = world
    f = replay / "private-ft-1" / ab.OWNER_GRADES
    base = [json.loads(x) for x in (replay / "private-ft-1" / ab.GRADES).read_text().splitlines()]
    f.write_text("".join(json.dumps({**r, "correct": None if not r["decided"] else {"a": 1.0, "b": 0.5, "c": 0.5}.get(r["id"], r["correct"])}) + "\n" for r in base))
    before = f.read_text()
    assert gp.halves(replay_root=replay, sentinels=marks, questions=QS, image_path=lambda i: root / f"{i}.jpg") == 2
    page = (replay / gp.HALVES / "sheet.html").read_text()
    assert "ft b" in page and "ft c" in page and "same" not in page.split("<section", 1)[1]
    assert page.count("<button data-r=") == 4 and 'data-g="0.5"' not in page and gp.ga.RUBRIC["0.5"] not in page
    kw = dict(replay_root=replay, sentinel_dir=root, out_dir=root)
    with pytest.raises(SystemExit, match="1 or 0"):
        gp.score_halves("1=0.5 2=1", **kw)
    got = gp.score_halves("1=1 2=0", **kw)
    t, q = got["rows"].values()
    assert (t["right"], t["Yes/No"], t["Natural QA"], t["decided"], q["right"]) == (3.0, 1.0, 2.0, 4, 3.0)
    assert f.read_text() == before and got["half_points_settled"] == 2
    said = capsys.readouterr().out
    assert "gold-" not in said and "Câu" not in said and "ft b" not in said
    with pytest.raises(SystemExit, match="settled once"):
        gp.score_halves("1=1 2=0", **kw)


def test_the_9b_alone_is_compared_with_the_27b(world, capsys):
    root, replay, marks = world
    _write(replay, "private-alone-1", {"a": "same", "b": "ft b", "c": "alone c", "d": None, "e": None})
    marks["alone"] = root / "alone.json"
    marks["alone"].write_text(json.dumps({"status": "finished", "run_id": "private-alone-1"}))
    for run, own in (("private-ft-1", {"a": 1.0, "b": 1.0, "c": 0.0}), ("private-untuned9b-1", {"b": 1.0, "c": 0.0, "e": 1.0})):
        g = [json.loads(x) for x in (replay / run / ab.GRADES).read_text().splitlines()]
        (replay / run / ab.OWNER_GRADES).write_text("".join(json.dumps(
            {**r, "correct": None if not r["decided"] else own.get(r["id"], r["correct"])}) + "\n" for r in g))
    page = {"folder": "ft_grading_alone", "graded_runs": {k: marks[k] for k in ("ft", "untuned")}}
    rep = gp.sheet(replay_root=replay, sentinels={"alone": marks["alone"]}, sentinel_dir=root, questions=QS, **page)
    assert rep["new_answers"] == 1 and rep["keep_an_earlier_grade"] == {"alone": 2}             # a from December, b from the first page
    n = rep["rows"]
    gp.regrade(" ".join(f"{i}=1" for i in range(1, n + 1)), replay_root=replay, image_path=lambda i: root / f"{i}.jpg", folder=page["folder"])
    got = gp.score(" ".join(f"{i}=1" for i in range(1, n + 1)), replay_root=replay, sentinel_dir=root, out_dir=root, **page)
    f = got["rows"][gp.LABEL["alone"]]
    assert (f["decided"], f["right"], f["overall_non_decided_wrong"]) == (3, 3.0, pytest.approx(0.6))
    assert got["alone_minus_qwen"]["difference"] == pytest.approx(0.0) and "in perception" in got["what"]
    assert "gold-" not in capsys.readouterr().out


def test_the_last_half_points(world, capsys):
    root, replay, marks = world
    _write(replay, "private-ftfull-1", {"a": "same", "b": None, "c": "full c", "d": "Có.", "e": None})
    _write(replay, "private-both-1", {"a": "same", "b": "ft b", "c": "ft c", "d": "Có.", "e": "both e"})
    for r, run in (("ft_full", "private-ftfull-1"), ("both", "private-both-1")):
        marks[r] = root / f"{r}.json"
        marks[r].write_text(json.dumps({"status": "finished", "run_id": run}))
    own = {"private-ft-1": {"a": 1.0, "b": 1.0, "c": 0.5}, "private-untuned9b-1": {"b": 1.0, "c": 0.5, "e": 1.0},
           "private-ftfull-1": {"a": 1.0, "c": 0.0}, "private-both-1": {"a": 1.0, "b": 1.0, "c": 0.5, "e": 0.5}}
    for run, g in own.items():
        rows = [json.loads(x) for x in (replay / run / ab.GRADES).read_text().splitlines()]
        (replay / run / ab.OWNER_GRADES).write_text("".join(json.dumps(
            {**r, "correct": None if not r["decided"] else g.get(r["id"], r["correct"])}) + "\n" for r in rows))
    kw = dict(replay_root=replay, sentinels=marks, out_dir=root, questions=QS, image_path=lambda i: root / f"{i}.jpg")
    with pytest.raises(SystemExit, match="half points first"):
        gp.last_halves(**kw)
    gp.halves(replay_root=replay, sentinels=marks, questions=QS, image_path=lambda i: root / f"{i}.jpg")
    gp.score_halves("1=1", replay_root=replay, sentinel_dir=root, out_dir=root)
    assert gp.last_halves(**kw) == 2                                                # "un c" and "both e"; "ft c" was settled already
    page = (replay / gp.LAST_HALVES / "sheet.html").read_text()
    assert 'data-g="0.5"' not in page and "ft c" not in page and not [w for w in ("9B", "27B", "tuned", "private-ft", "private-both") if w in page]
    with pytest.raises(SystemExit, match="1 or 0"):
        gp.score_last_halves("1=0.5 2=1", replay_root=replay, sentinel_dir=root, out_dir=root)
    rep = gp.score_last_halves("1=0 2=1", replay_root=replay, sentinel_dir=root, out_dir=root)
    assert {k: v["right"] for k, v in rep["rows"].items()} == {"qwen": 3.0, "ft": 4.0, "ft_full": 2.0, "untuned": 2.0, "both": 5.0}
    assert rep["paired"]["both_minus_ft"]["better"] == 1 and "gold-" not in capsys.readouterr().out
