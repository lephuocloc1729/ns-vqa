"""The parser's second version: its question sets, new question forms and test sheet (docs/plans/finetune-parser-v2.md)."""

import json
import random

import pytest

from eval.finetune import from_patterns as fp
from eval.finetune import patterns as pt
from eval.finetune import round3 as r3
from eval.finetune import version2 as v2
from eval.finetune.trial_data import reply_text
from vqa.reasoning.engine import Engine


@pytest.fixture(scope="module")
def engine():
    return Engine()


def ids(name):
    return set(v2.pd._split(name)["questions"])


def test_the_new_sets_share_no_question_with_any_other():
    from eval.finetune.checks import gold_rows

    dev, train = ids("parser_dev2"), ids("finetune_real2")
    assert len(dev) == 30 and len(train) == 27 and not dev & train
    for other in ("train_validation", "train_dev", "parser_dev", "finetune_real"):
        assert not (dev | train) & ids(other), other
    assert not (dev | train) & ({r["id"] for r in gold_rows()} | v2.pd.fewshots())
    assert not dev & ids("train_dev2")


def test_the_test_set_is_the_holdout_without_the_near_copy():
    assert len(v2.holdout_ids()) == 48 and not v2.holdout_ids() & v2.LEFT_OUT


@pytest.mark.parametrize("reply", [
    {"program": {"intent": "forbidden", "action": "park", "vehicle": {"vehicle_class": "truck", "load_gt": 2.5}, "when": {"day": 3, "month": 4}}},
    {"program": {"intent": "permitted", "action": "enter"}, "missing_slots": ["vehicle"]},
    {"program": {"intent": "permitted", "action": "enter", "vehicle": {"vehicle_class": "motor_vehicle", "priority": True}, "sign": {"only": True}}},
    {"program": {"intent": "multi", "parts": [{"intent": "meaning", "sign": {"only": True}}, {"intent": "meaning", "sign": {"only": True}, "aspect": "scope"}]}},
    {"program": {"intent": "choose", "options": [{"label": "a", "claim": {"intent": "speed_ok", "speed_kmh": 50}, "expect": False},
                                                 {"label": "b", "claim": {"intent": "speed_ok", "speed_kmh": 60}, "expect": False}]}},
    {"out_of_scope": True, "out_of_scope_reason": "fine amounts"}])
def test_a_stored_program_becomes_the_reply_that_gives_it(reply):
    from vqa.parsing.wire import from_wire, to_query

    q = to_query(from_wire(reply), v2.c.CONTEXT_YEAR)
    back = v2.as_reply(q.model_dump(mode="json", by_alias=True))
    assert to_query(from_wire(back), v2.c.CONTEXT_YEAR) == q


def test_the_sheet_keeps_the_owners_answers(tmp_path):
    f, row = tmp_path / "review.csv", dict.fromkeys(v2.pd.FIELDS, "")
    v2.write_sheet(f, [row])
    v2.write_sheet(f, [{**row, "ok (y/n)": "y"}])
    with pytest.raises(SystemExit):
        v2.write_sheet(f, [row])


def test_programs_are_locked_once(tmp_path):
    f = tmp_path / "p.jsonl"
    v2.lock(f, [{"id": "a", "program": {}}], lambda _: "train")
    assert json.loads(f.read_text()) == {"id": "a", "program": {}, "split": "train"}
    with pytest.raises(SystemExit):
        v2.lock(f, [], lambda _: "train")


def test_the_prompt_lists_every_new_item():
    text = r3.prompt()
    assert all(f" {k} [" in text for k in r3.ITEMS) and set(r3.ITEMS) <= set(pt.ITEMS)
    assert all(f"{{{b}}}:" in text for blanks, _ in r3.ITEMS.values() for b in blanks.split())


def test_twins_change_one_detail(engine):
    fill, kinds = fp.Fill(random.Random(2)), set()
    for item, t in (("permitted_time", "{giờ}, {xe} có được {hành_động} không?"), ("permitted_sign", "Theo {biển}, {xe} được {hành_động} không?")):
        for _ in range(80):
            values, wire = fill.make(item, t)
            two = r3.twin(fill, item, t, values, wire)
            if two is None:
                continue
            a, b = wire["program"], two[2]["program"]
            changed = {k for k in {*a, *b} if a.get(k) != b.get(k)}
            assert len(changed) == 1 and fp.write(t, values) != fp.write(two[0], two[1])
            reply_text(two[2], engine)                 # raises when the parser would refuse it
            kinds |= changed
    assert kinds == {"action", "when", "sign"}
