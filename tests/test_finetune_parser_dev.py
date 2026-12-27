"""parser_dev (docs/plans/finetune-parser.md, part 3): kept apart from every other set."""

import json

import pytest

from eval.finetune import parser_dev as pd
from vqa.reasoning.engine import Engine

Q = [{"id": "train_a", "question": "Xe được chạy tối đa bao nhiêu?", "image_id": "x"}, {"id": "train_b", "question": "Đây là biển gì?", "image_id": "y"}]
D = [{"id": "train_a", "program": {"program": {"intent": "speed_limit"}}, "meaning": "max speed"},
     {"id": "train_b", "program": {"program": {"intent": "meaning", "sign": {"only": True}}}, "note": "look here"}]


def test_the_split_shares_no_question_with_another_set():
    d = pd._split("parser_dev")
    ids = set(d["questions"])
    assert len(ids) == len(d["questions"]) == pd.SIZE
    for other in ("train_validation", "train_dev", "train_dev2"):
        assert not ids & set(pd._split(other)["questions"])
    assert not set(d["images"]) & set(pd._split("train_validation")["images"])
    assert not ids & pd.fewshots()
    assert set(d) == {"what", "seed", "method", "pool", "questions", "images"}       # ids only, no question text


def test_pool_drops_taken_and_near_copies():
    qs = [{"id": i, "question": t} for i, t in (("1", "Xe máy có được rẽ trái ở đây không?"), ("2", "Đây là biển gì?"),
                                               ("3", "Đây là biển gì vậy?"), ("4", "Xe tải đi làn nào?"), ("5", "Xe tải đi làn nào"))]
    assert [q["id"] for q in pd.pool(qs, {"2"}, ["Xe máy có được rẽ trái ở đây không"])] == ["3", "4"]


def test_sheet_and_import():
    e = Engine()
    rows = pd.sheet(D, Q, e)
    assert [r["id"] for r in rows] == ["train_b", "train_a"]              # the doubtful ones first
    with pytest.raises(SystemExit, match="not marked y"):
        pd.imported(rows, e)
    out = pd.imported([{**r, "ok (y/n)": "y"} for r in rows], e)
    assert out[0]["program"] == D[1]["program"] and "question" not in json.dumps(out)
    with pytest.raises(SystemExit, match="differ"):
        pd.sheet(D[:1], Q, e)


def test_the_locked_programs_match_the_split_and_the_validator():
    rows, e = pd.programs(), Engine()
    assert sorted(r["id"] for r in rows) == sorted(pd._split("parser_dev")["questions"])
    assert not [x for r in rows for p in (r["program"], *r["also_accept"]) for x in pd.problems(p, e)]
    assert all(set(r) == {"id", "split", "program", "also_accept"} for r in rows)      # no question text
