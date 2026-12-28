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
    (tmp_path / "ft.json").write_text(json.dumps({"status": "finished", "run_id": "private-ft-1"}))
    return tmp_path, replay


def test_chatgpt_then_the_owner_then_aggregates_only(world, capsys):
    root, replay = world
    rep = gp.sheet(replay_root=replay, sentinel=root / "ft.json", sentinel_dir=root, questions=QS)
    # a keeps December's grade; b and c are new; B-Qwen's own answer to b is mixed in (it left c open)
    assert rep == {"rows": 3, "new_answers": 2, "check_rows": 1, "keep_an_earlier_grade": 1, "chatgpt_messages": 1}
    rows = json.loads((replay / gp.FOLDER / "key.json").read_text())["rows"]

    def line(want):
        return " ".join(f"{n}={want[r['answer']]}" for n, r in enumerate(rows, 1))

    with pytest.raises(SystemExit, match="ChatGPT's grades first"):
        gp.score(line({"ft b": 1, "ft c": 1, "qwen b": 0}), replay_root=replay, sentinel_dir=root, out_dir=root)
    page = gp.regrade(line({"ft b": 1, "ft c": 1, "qwen b": 0}), replay_root=replay, image_path=lambda i: root / f"{i}.jpg")
    text = page.read_text() + (replay / gp.FOLDER / "chatgpt_1.md").read_text()
    assert not [w for w in ("9B", "27B", "tuned", "Qwen", "system_b", "private-ft", "December", "check") if w in text.replace("grades-private-ft-1", "")]
    got = gp.score(line({"ft b": 1, "ft c": 0.5, "qwen b": 1}), replay_root=replay, sentinel_dir=root, out_dir=root)
    assert (got["system_b_ft"]["decided"], got["system_b_ft"]["right"]) == (4, 3.5)
    assert got["system_b_ft"]["overall_non_decided_wrong"] == pytest.approx(0.7)
    assert got["b_qwen_run_1_overall"] == pytest.approx(0.6)            # the regraded check row changes nothing here
    m = got["minus_b_qwen_run_1"]
    assert m["difference"] == pytest.approx(0.1) and (m["better"], m["worse"], m["same"]) == (2, 1, 2)
    assert got["with_chatgpts_grades"]["right"] == 4 and got["grading"]["owner_changed_chatgpts_grade"] == 2
    assert got["grading"]["check_rows_same_as_december"] == 0 and got["grading"]["check_rows_sum_now_and_december"] == [1.0, 0.0]
    said = capsys.readouterr().out + (root / f"{gp.REPORT_PREFIX}private-ft-1.json").read_text()
    assert "gold-" not in said and "Câu" not in said and "ft b" not in said
    with pytest.raises(SystemExit, match="scored once"):
        gp.score(line({"ft b": 1, "ft c": 1, "qwen b": 0}), replay_root=replay, sentinel_dir=root, out_dir=root)


def test_nothing_is_made_before_the_run_or_twice(world):
    root, replay = world
    with pytest.raises(SystemExit, match="hasn't been made"):
        gp.sheet(replay_root=replay, sentinel=root / "none.json", sentinel_dir=root, questions=QS)
    gp.sheet(replay_root=replay, sentinel=root / "ft.json", sentinel_dir=root, questions=QS)
    with pytest.raises(SystemExit, match="made once"):
        gp.sheet(replay_root=replay, sentinel=root / "ft.json", sentinel_dir=root, questions=QS)
