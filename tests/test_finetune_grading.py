"""The owner's blind grading of new train_dev answers (eval/finetune/grade_answers.py)."""

import json

import pytest

from eval.finetune import grade_answers as ga


def _row(i, parsers):
    return {"id": i, "image_id": "img", "question": "Câu <hỏi>?", "reference": "Đáp án.", "answer": "Có.", "parsers": parsers}


def test_the_page_names_no_parser_and_escapes_the_text(tmp_path):
    out = ga.page([_row("a", ["fine-tuned 9B, mini"]), _row("b", ["untuned 27B, full"])], tmp_path, lambda i, s: tmp_path / f"{i}.jpg")
    assert out.count("<section") == 2 and "Câu &lt;hỏi&gt;?" in out and 'src="img.jpg"' in out
    assert not [w for w in ("9B", "27B", "tuned", "Claude") if w in out]


def test_every_row_needs_exactly_one_valid_grade():
    assert ga.read_grades("1=1 2=0.5 3=0", 3) == {1: 1.0, 2: 0.5, 3: 0.0}
    for bad in ("1=1 2=0.5", "1=1 1=0 2=1 3=0", "1=1 2=0.7 3=0", "1=1 2=1 3=1 4=0"):
        with pytest.raises(SystemExit, match="one grade"):
            ga.read_grades(bad, 3)


def test_a_result_without_a_sentence_is_spelled_out():
    t = ga.NO_WORDS + " Căn cứ: x."
    assert ga.spell_out(t, {"duties": ["dừng lại", "nhường đường"]}) == "Phải: dừng lại; nhường đường. Căn cứ: x."
    assert ga.spell_out(t, {"applies_to": ["truck"]}).startswith("Áp dụng cho: xe")
    assert ga.spell_out("Có.", None) == "Có."
    with pytest.raises(SystemExit, match="no wording"):
        ga.spell_out(t, {"other": 1})


# ---------------------------------------------------------------- the full self-hosted run

QS = {i: {"id": i, "image_id": "img", "question": f"Câu {i}?", "answer": "Đáp án."} for i in "abcd"}


def _run(path, system, answers, **head):
    """answers: id -> text, or None for a question the rules left open."""
    recs = [{"id": i, "decided": t is not None, "text": t} for i, t in answers.items()]
    top = {"system": system, "git": "c1", "vision_model": "v", "writer_model": "w", **head}
    path.write_text("".join(json.dumps(x) + "\n" for x in [top, *recs]), encoding="utf-8")
    return path


@pytest.fixture
def two(tmp_path):
    return (_run(tmp_path / "ft.jsonl", "system_b_ft", {"a": "Có.", "b": "Không.", "c": "40 km/h.", "d": None}),
            _run(tmp_path / "q.jsonl", "system_b_qwen", {"a": "Có. ", "b": "Có.", "c": None, "d": None}))


def test_both_systems_answers_are_graded_and_a_shared_answer_once(two):
    rows = ga.collect_full(ga.full_runs(two)[0], QS)
    assert sorted((r["id"], r["answer"], len(r["parsers"])) for r in rows) == \
        [("a", "Có.", 2), ("b", "Có.", 1), ("b", "Không.", 1), ("c", "40 km/h.", 1)]


def test_chatgpt_gets_every_row_once_with_the_pages_numbers():
    parts = ga.chatgpt_parts([_row(str(i), ["system_b_ft"]) for i in range(120)])
    assert len(parts) == 3 and "from 101 to 120" in parts[2]
    assert ga.re.findall(r"^### (\d+)$", "\n".join(parts), ga.re.M) == [str(i) for i in range(1, 121)]


def test_runs_that_differ_in_more_than_the_parser_are_refused(two, tmp_path):
    ft, q = two
    with pytest.raises(SystemExit, match="one run of each"):
        ga.full_runs([ft, ft])
    same = {"a": "x", "b": "x", "c": "x", "d": "x"}
    with pytest.raises(SystemExit, match="git"):
        ga.full_runs([ft, _run(tmp_path / "o.jsonl", "system_b_qwen", same, git="c2")])
    with pytest.raises(SystemExit, match="writer_model"):
        ga.full_runs([ft, _run(tmp_path / "o.jsonl", "system_b_qwen", same, writer_model="other")])
    with pytest.raises(SystemExit, match="same questions"):
        ga.full_runs([ft, _run(tmp_path / "o.jsonl", "system_b_qwen", {"a": "x"})])


def test_chatgpt_grades_first_then_the_owner_and_the_owners_count(two, tmp_path, monkeypatch, capsys):
    from eval import e2e_dev as ed

    out = tmp_path / "full"
    monkeypatch.setattr(ed, "load_questions", lambda **k: list(QS.values()))
    monkeypatch.setattr(ga, "OUT_FULL", out)
    monkeypatch.setattr(ga.gs, "image_path", lambda i, s: tmp_path / f"{i}.jpg")
    runs = ["--runs", *map(str, two)]
    ga.main(["sheet", *runs])
    with pytest.raises(SystemExit, match="already made"):
        ga.main(["sheet", *runs])
    rows = json.loads((out / "key.json").read_text())["rows"]

    def grades(name, want):
        f = tmp_path / name
        f.write_text(" ".join(f"{i}={want[(r['id'], r['answer'])]}" for i, r in enumerate(rows, 1)))
        return str(f)

    want = {("a", "Có."): "1", ("b", "Không."): "1", ("b", "Có."): "0", ("c", "40 km/h."): "0.5"}
    mine, gpt = grades("g.txt", want), grades("c.txt", {**want, ("c", "40 km/h."): "0"})
    with pytest.raises(SystemExit, match="ChatGPT's grades first"):
        ga.main(["score", mine, *runs])
    ga.main(["regrade", gpt, *runs])
    with pytest.raises(SystemExit, match="already imported"):
        ga.main(["regrade", mine, *runs])
    html = (out / "sheet.html").read_text()
    assert html.count("<section") == html.count("ChatGPT's grade</b>") == 4 and "grades-20261228" not in html
    assert 'class="on"' not in html                          # nothing is chosen for the owner
    for text in (html, (out / "chatgpt_1.md").read_text()):
        assert not [w for w in ("9B", "27B", "tuned", "system_b", "Qwen") if w in text]
        assert all(what in text for what in ga.RUBRIC.values())

    capsys.readouterr()
    ga.main(["score", mine, *runs])
    owner, chatgpt = capsys.readouterr().out.split("ChatGPT's grades, before")
    assert "| 3/4 | 2.5/3 | 62.5% |" in owner and "| 2/4 | 1/2 | 25.0% |" in owner
    assert "+37.5 points on 4 questions" in owner and "better on 2, worse on 0, the same on 2" in owner
    assert "| 3/4 | 2/3 | 50.0% |" in chatgpt and "kept 3 of 4 grades and changed 1" in chatgpt and "0 -> 0.5" in chatgpt
    two[0].write_text(two[0].read_text() + "\n")               # another file than the sheet's
    with pytest.raises(SystemExit, match="not the runs"):
        ga.main(["score", mine, *runs])
