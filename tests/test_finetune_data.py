"""The training data of the fine-tuned parser (eval/finetune/gen_data.py, reword.py): every query
type, valid programs, no leak of held-out wordings or test questions. No GPU, no dataset file."""

from __future__ import annotations

import json
import re
from types import SimpleNamespace

import pytest

from eval.finetune import gen_data as g
from eval.finetune import reword as w
from eval.finetune.trial_data import reply_text
from vqa.parsing.wire import json_schema


@pytest.fixture(scope="module")
def data():
    return g.generate(scale=0.25)


def test_every_query_type_of_the_schema_is_generated(data):
    types = {d["properties"]["intent"]["const"] for d in json_schema()["$defs"].values() if "intent" in d.get("properties", {})}
    plain, held, _ = data
    assert len(types) == 43
    assert {r["type"] for r in plain} == {r["type"] for r in held} == types | {"out_of_scope"}
    for r in plain + held:
        top = json.loads(r["reply"])
        assert (top["program"]["intent"] if "program" in top else "out_of_scope") == r["type"]


def test_the_heldout_set_has_five_of_each_type_and_shares_no_question_with_training(data):
    plain, held, _ = data
    n = {t: sum(r["type"] == t for r in held) for t in {r["type"] for r in held}}
    assert min(n.values()) >= 5
    assert not {g.norm(r["question"]) for r in plain} & {g.norm(r["question"]) for r in held}


def test_every_sign_of_the_catalog_is_taught():
    plain, _, _ = g.generate()
    taught = {k for r in plain for k in re.findall(r'"meaning":"(\w+)"', r["reply"])}
    assert {k for k, _ in g.Gen(__import__("random").Random(0)).signs} <= taught


def test_generation_repeats_exactly(data):
    assert g.generate(scale=0.25)[0] == data[0]


def test_questions_close_to_a_test_question_are_dropped(data):
    victim = data[0][0]["question"]
    again, held, info = g.generate(scale=0.25, tests=[victim + " vậy"])
    assert victim not in {r["question"] for r in again + held}
    assert sum(info["dropped_near_a_test_question"].values()) >= 1


ROW = {"id": "plain_00001", "type": "forbidden", "template": "forbidden__time", "question": "Lúc 8:30 xe tải có bị cấm rẽ trái không?",
       "reply": "{}", "keep": ["xe tải", "rẽ trái", "8:30"], "ask": 2}


@pytest.mark.parametrize("text, why", [
    ("Mình lái xe tải, 8:30 mà rẽ trái ở đây thì có bị cấm không?", None),
    ("Lúc 8:30 xe tải có được rẽ trái không?", "ban or permission"),
    ("Lúc 9:30 xe tải có bị cấm rẽ trái không?", "lost a kept text"),
    ("Từ 8:30 đến 10:00 xe tải có bị cấm rẽ trái không?", "numbers"),
    ("Lúc 8:30 xe con có bị cấm rẽ trái không?", "lost a kept text"),
    ("Xe tải bị cấm rẽ trái lúc 8:30 ở những đâu?", "no longer yes/no"),
    ("Lúc 8:30 sáng xe tải có bị cấm rẽ trái không?", "added something"),
    ("Lúc 8:30 xe tải có bị cấm rẽ trái và quay đầu không?", "added something"),
    ("Theo biển này, lúc 8:30 xe tải có bị cấm rẽ trái không?", "topic"),
    ("lúc 8:30, xe tải có bị cấm rẽ trái không", "same")])
def test_a_rewording_that_changes_the_question_is_refused(text, why):
    assert w.problem(ROW, text) == why


def test_one_sign_may_not_become_several_and_the_topic_stays():
    row = {**ROW, "type": "meaning", "question": "Biển trong ảnh có ý nghĩa gì?", "keep": []}
    assert w.problem(row, "Cho hỏi biển trong ảnh có nghĩa là gì vậy?") is None
    assert w.problem(row, "Các biển trong ảnh có ý nghĩa gì?") == "topic"
    assert w.problem(row, "Trời đẹp không?") == "topic"


def test_an_open_question_may_not_become_yes_no():
    row = {**ROW, "type": "which_vehicles", "question": "Xe nào bị cấm rẽ trái?", "keep": ["rẽ trái"]}
    assert w.problem(row, "Có phải xe nào cũng bị cấm rẽ trái, đúng không?") == "became yes/no"


class FakeModel:
    """Two rewordings per call: one good, one that drops everything."""

    def __init__(self):
        self.calls = 0

    def json_reply(self, *, system, user, max_tokens, purpose, output_schema):
        self.calls += 1
        q = re.search(r"Câu gốc: (.*)\n", user)[1]
        return SimpleNamespace(data={"rewordings": [f"Cho mình hỏi chút nhé: {q}", "Trời đẹp không?"]})


def test_rewording_resumes_and_the_training_set_keeps_its_rules(data, tmp_path):
    plain, held, _ = data
    for name, rows in (("plain", plain), ("heldout", held)):
        (tmp_path / f"{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    llm = FakeModel()
    w.run("x", data=tmp_path, limit=30, llm=llm)
    w.run("x", data=tmp_path, llm=llm)
    assert llm.calls == len(w.jobs(plain))                       # nothing asked twice
    info = w.assemble(tmp_path, total=1200, tests=[])
    train = [json.loads(x) for x in (tmp_path / "train.jsonl").read_text(encoding="utf-8").splitlines()]
    assert info["sources"]["reworded"] > 0 and info["sources"]["plain"] > 0
    asked = [r["messages"][1]["content"].removeprefix("Question: ") for r in train]
    assert not {g.norm(q) for q in asked} & {g.norm(r["question"]) for r in held}
    assert "Trời đẹp không?" not in asked
    assert {r["type"] for r in train} == {r["type"] for r in plain}
    assert w.sample(tmp_path, n=20).exists()


def test_replies_pass_the_parsers_checks(data, engine):
    for r in data[0][::25]:
        wire = json.loads(r["reply"])
        assert reply_text(wire, engine) == r["reply"]


def test_no_doubled_words():
    from eval.finetune.gen_data import tidy

    assert tidy("Trong các xe xe khách và xe tải, xe nào được đỗ?") == "Trong các xe khách và xe tải, xe nào được đỗ?"
    assert tidy("Biển này là biển biển tên đường") == "Biển này là biển tên đường"
