"""The owner's blind grading of new train_dev answers (eval/finetune/grade_answers.py)."""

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
