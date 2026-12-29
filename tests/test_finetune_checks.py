"""The checks before fine-tuning (eval/finetune/, docs/runbooks/finetune-checks.md), against a fake
server: no GPU, no network, no Claude call, no dataset file."""

from __future__ import annotations

import json
import sys
import threading
import types
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
from PIL import Image

from eval.finetune import checks as k
from eval.finetune import common as c
from eval.finetune import train_lora as tl
from eval.finetune import trial_data as td
from tests.test_local_client import FakeServer, MODEL_ID

PROG = {"program": {"intent": "forbidden", "action": "enter", "vehicle": {"vehicle_class": "car"}}}
OTHER = {"program": {"intent": "permitted", "action": "park", "vehicle": {"vehicle_class": "truck"}}}


class LoraServer:
    """A llama-server with adapters: right answers only while the last one is on, alone."""

    def __init__(self, answers: dict[str, str], adapters=1, obeys=True):
        self.scales, self.obeys, self.systems, outer = [1.0] * adapters, obeys, set(), self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def send(self, body):
                data = json.dumps(body).encode()
                self.send_response(200)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self):
                self.send({"data": [{"id": MODEL_ID}]} if self.path == "/v1/models" else
                          [{"id": i, "path": f"/w/run1/epoch{i + 1}.gguf", "scale": x} for i, x in enumerate(outer.scales)])

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                if self.path == "/lora-adapters":
                    if outer.obeys:
                        for x in body:
                            outer.scales[x["id"]] = x["scale"]
                    return self.send({"success": True})
                outer.systems.add(body["messages"][0]["content"])
                q = body["messages"][1]["content"]
                text = answers[q] if outer.scales and outer.scales == [0.0] * (len(outer.scales) - 1) + [1.0] else json.dumps(OTHER)
                self.send({"id": "x", "model": MODEL_ID, "usage": {"prompt_tokens": 9, "completion_tokens": 5},
                           "choices": [{"finish_reason": "stop", "message": {"content": text}}]})

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), H)
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.httpd.server_port}/v1"


@pytest.fixture
def quiet_log(tmp_path, monkeypatch):
    monkeypatch.setenv("VQA_LOG_DIR", str(tmp_path / "logs"))


# ---------------------------------------------------------------- prompts and the parser

def test_the_prompt_sizes_shrink_and_only_mini_has_no_catalog():
    full, short, mini = (c.prompt_text(p) for p in c.PROMPTS)
    assert len(full) > 2 * len(short) > 4 * len(mini)
    assert "no_left_turn_for_cars" in full and "no_left_turn_for_cars" in short
    assert "no_left_turn_for_cars" not in mini
    assert full == c.system_prompt("v18")                       # the live prompt, unchanged


def test_the_brief_rules_name_every_intent_of_the_schema():
    from vqa.parsing.wire import json_schema

    intents = {d["properties"]["intent"]["const"] for d in json_schema()["$defs"].values()
               if "intent" in d.get("properties", {})}
    mini = c.prompt_text("mini")
    assert not [i for i in intents if i not in mini]


def test_a_parse_run_sends_the_chosen_prompt_and_stores_no_question_text(engine, tmp_path, quiet_log):
    srv = FakeServer([PROG, "not json", PROG])
    try:
        p = c.make_parser(MODEL_ID, "mini", srv.url, engine=engine)
        rows = c.parse_all(p, [{"id": "a", "split": "train", "question": "BÍ MẬT 1"},
                               {"id": "b", "split": "train", "question": "BÍ MẬT 2"}], threads=1)
    finally:
        srv.close()
    assert [r["status"] for r in rows] == ["ok", "ok"] and [r["attempts"] for r in rows] == [1, 2]
    assert srv.requests[0]["messages"][0]["content"] == c.prompt_text("mini")
    assert srv.requests[0]["response_format"]["type"] == "json_schema"
    out = c.write_run("parse_x", {"kind": "parse"}, rows, tmp_path)
    assert "BÍ MẬT" not in out.read_text(encoding="utf-8")


def test_a_run_stops_when_the_server_serves_another_model(engine, quiet_log):
    srv = FakeServer([PROG], served=("another-model",))
    try:
        with pytest.raises(SystemExit, match="another-model"):
            c.parse_all(c.make_parser(MODEL_ID, "mini", srv.url, engine=engine),
                        [{"id": "a", "question": "x"}], threads=1)
    finally:
        srv.close()


# ---------------------------------------------------------------- scores

def _run_file(tmp_path, kind, rows, **head):
    return c.write_run("r", {"kind": kind, "model": "m", "prompt": "full", "limit": None, **head}, rows, tmp_path)


def _gold(i, program, split="public_dev"):
    return {"id": i, "split": split, "program": program, "also_accept": []}


def _pred(i, wire):
    from vqa.parsing.wire import from_wire, to_query

    q = to_query(from_wire(wire), 2025)
    return {"id": i, "status": "out_of_scope" if q.out_of_scope else "ok", "attempts": 1, "seconds": 1.0,
            "input_tokens": 10, "query": q.model_dump(mode="json", by_alias=True)}


def test_parse_score_counts_in_scope_rows_apart(tmp_path):
    gold = [_gold("a", PROG), _gold("b", PROG, "train"), _gold("c", {"out_of_scope": True, "program": None})]
    path = _run_file(tmp_path, "parse", [_pred("a", PROG), _pred("b", OTHER), _pred("c", OTHER)])
    f = next(iter(k.parse_score([path], gold, claude=tmp_path / "none").values()))
    assert (f["all"]["right"], f["all"]["n"]) == (1, 3) and (f["in_scope"]["right"], f["in_scope"]["n"]) == (1, 2)
    assert f["wrong"] == ["b", "c"]


def test_a_limited_run_and_a_run_of_another_kind_are_refused(tmp_path):
    with pytest.raises(SystemExit, match="--limit 5"):
        k.parse_score([_run_file(tmp_path, "parse", [], limit=5)], [])
    with pytest.raises(SystemExit, match="not a parse run"):
        k.parse_score([_run_file(tmp_path, "signs", [])], [])


def test_dev_figures_give_a_range_until_new_answers_are_graded():
    rows = [{"id": "a", "decided": True, "same_as_a": True, "grade": 1.0, "cause": None},
            {"id": "b", "decided": True, "same_as_a": False, "grade": None, "cause": None},
            {"id": "c", "decided": False, "same_as_a": False, "grade": None, "cause": "unknown"},
            {"id": "d", "decided": True, "same_as_a": True, "grade": 0.5, "cause": None}]
    f = k.dev_figures(rows)
    assert (f["decided"], f["right_known"], f["answers_to_grade"]) == (3, 1.5, ["b"])
    assert (f["overall_at_least"], f["overall_at_most"]) == (0.375, 0.625)


# ---------------------------------------------------------------- sign reading

def test_a_failed_sign_read_is_recorded_and_the_run_goes_on(tmp_path, monkeypatch, quiet_log):
    from vqa.perception import prompt as sp

    monkeypatch.setattr(sp, "system_prompt", lambda v="v1": "system")
    monkeypatch.setattr(sp, "user_content", lambda image, v="v1": [{"type": "text", "text": "read"}, image])
    monkeypatch.setattr(sp, "prompt_id", lambda v="v1": f"scene/{v}@test")
    photo = tmp_path / "p.jpg"
    Image.new("RGB", (64, 64), "white").save(photo)
    srv = FakeServer([("finish", "length", "{"), {"signs": []}])
    try:
        out = k.signs(MODEL_ID, srv.url, images=[("a", "train"), ("b", "train")], out_dir=tmp_path,
                      image_path=lambda i, s: photo)
    finally:
        srv.close()
    head, *rows = c.jsonl(out)
    assert head["set"] == "T" and head["model"] == f"local:{MODEL_ID}"
    assert [r["ok"] for r in rows] == [False, True] and rows[0]["scene"] is None


# ---------------------------------------------------------------- the synthetic data

@pytest.fixture(scope="module")
def trial():
    return td.build(150, 38)


def test_the_synthetic_data_is_valid_and_heldout_wording_is_never_trained_on(trial):
    train, held = trial
    assert (len(train), len(held)) == (150, 38)
    q = lambda rows: {r["messages"][1]["content"] for r in rows}       # noqa: E731
    assert len(q(train)) == 150 and not q(train) & q(held)
    for r in train + held:
        assert r["messages"][0]["content"] == c.prompt_text("mini")
        assert k.canonical_reply(r["messages"][2]["content"]) is not None
    assert {r["template"] for r in held} == {r["template"] for r in train}


def test_replies_follow_the_schemas_field_order_so_the_grammar_can_produce_them(trial):
    from vqa.parsing.wire import json_schema

    defs = json_schema()["$defs"]
    order = {d["properties"]["intent"]["const"]: list(d["properties"]) for d in defs.values()
             if "intent" in d.get("properties", {})}

    def walk(x):
        if isinstance(x, list):
            [walk(v) for v in x]
        elif isinstance(x, dict):
            if "intent" in x:
                keys = [f for f in order[x["intent"]] if f in x]
                assert list(x) == keys
            [walk(v) for v in x.values()]
    for r in trial[0]:
        walk(json.loads(r["messages"][2]["content"]))


# ---------------------------------------------------------------- the trainer's own helpers

class CharTokenizer:
    def apply_chat_template(self, messages, tokenize, add_generation_prompt, enable_thinking):
        assert not tokenize and add_generation_prompt and enable_thinking is False
        return "".join(f"[{m['role']}]{m['content']}" for m in messages) + "[assistant]"

    def __call__(self, text, add_special_tokens):
        assert add_special_tokens is False
        return {"input_ids": [ord(ch) for ch in text]}


MESSAGES = [{"role": "system", "content": "S"}, {"role": "user", "content": "Q"},
            {"role": "assistant", "content": "{}"}]


def test_only_the_reply_is_learned():
    x = tl.encode(CharTokenizer(), MESSAGES, 200)
    learned = "".join(chr(t) for t, lab in zip(x["input_ids"], x["labels"]) if lab != -100)
    assert learned == "{}<|im_end|>\n" and len(x["labels"]) == len(x["input_ids"])
    with pytest.raises(ValueError, match="--max-len"):
        tl.encode(CharTokenizer(), MESSAGES, 10)


def test_padding_is_masked():
    pytest.importorskip("torch")
    b = tl.collate([{"input_ids": [1, 2, 3], "labels": [-100, 2, 3]}, {"input_ids": [4], "labels": [4]}], 0, "cpu")
    assert b["attention_mask"].tolist() == [[1, 1, 1], [1, 0, 0]] and b["labels"].tolist()[1] == [4, -100, -100]


# ---------------------------------------------------------------- the served adapter

def _trial_files(tmp_path, trial, spoil=0):
    held = trial[1]
    (tmp_path / "heldout.jsonl").write_text("".join(json.dumps(r) + "\n" for r in held), encoding="utf-8")
    (tmp_path / "hf.jsonl").write_text("".join(json.dumps(
        {"id": r["id"], "reply": json.dumps(OTHER) if n < spoil else r["messages"][2]["content"]}) + "\n"
        for n, r in enumerate(held)), encoding="utf-8")
    return {r["messages"][1]["content"]: r["messages"][2]["content"] for r in held}


def test_the_adapter_check_passes_when_it_helps_and_matches_the_trainer(tmp_path, trial, quiet_log):
    srv = LoraServer(_trial_files(tmp_path, trial))
    rep = k.lora(MODEL_ID, srv.url, tmp_path / "heldout.jsonl", tmp_path / "hf.jsonl", out_dir=tmp_path)
    assert rep["passed"] and rep["right_adapter_on"] == 38 and rep["right_adapter_off"] <= 1
    assert srv.systems == {c.prompt_text("mini")}               # the prompt it was trained with


def test_the_adapter_check_fails_when_the_served_model_differs_from_the_trained_one(tmp_path, trial, quiet_log):
    srv = LoraServer(_trial_files(tmp_path, trial, spoil=20))
    rep = k.lora(MODEL_ID, srv.url, tmp_path / "heldout.jsonl", tmp_path / "hf.jsonl", out_dir=tmp_path)
    assert not rep["passed"] and rep["served_same_as_trainer"] < 0.8 * 38


def test_a_server_without_the_adapter_or_that_ignores_the_switch_is_refused():
    with pytest.raises(SystemExit, match="expected 1"):
        k.set_adapter(LoraServer({}, adapters=0).url, 1.0)
    with pytest.raises(SystemExit, match="not {0: 0.0}"):
        k.set_adapter(LoraServer({}, obeys=False).url, 0.0)


def test_the_gold_is_locked_before_training(tmp_path, monkeypatch):
    other = tmp_path / "gold.jsonl"
    other.write_text("{}\n", encoding="utf-8")
    monkeypatch.setattr(k, "GOLD", other)
    with pytest.raises(SystemExit, match="locked before training"):
        k.gold_rows()


# ---------------------------------------------------------------- choosing on parser_dev

QS = [{"id": "q1", "question": "Ô tô có bị cấm đi vào không?"}, {"id": "q2", "question": "Có cấm ô tô không?"}]
GOLD2 = [{"id": q["id"], "split": "train", "program": PROG, "also_accept": []} for q in QS]


def test_every_loaded_adapter_is_scored_alone_on_the_same_questions(tmp_path, quiet_log):
    srv = LoraServer({f"Question: {q['question']}": json.dumps(PROG) for q in QS}, adapters=3)
    runs = k.choose(MODEL_ID, srv.url, untuned=True, out_dir=tmp_path, questions=QS)
    out = k.choose_score(runs, GOLD2)
    assert [(n.split(" / ")[2], f["all"]["right"]) for n, f in out.items()] == [
        ("untuned", 0), ("run1/epoch1.gguf", 0), ("run1/epoch2.gguf", 0), ("run1/epoch3.gguf", 2)]
    assert QS[0]["question"] not in runs[0].read_text(encoding="utf-8")
    with pytest.raises(SystemExit, match="not a parse run"):
        k.parse_score(runs, GOLD2, claude=None)                       # never mixed with the gold's scores
    with pytest.raises(SystemExit, match="exactly"):
        k.choose_score(runs, GOLD2[:1])
    short = k.choose(MODEL_ID, srv.url, out_dir=tmp_path, questions=QS, limit=1)
    with pytest.raises(SystemExit, match="--limit"):
        k.choose_score(short, GOLD2)


def test_choosing_needs_an_adapter_or_the_untuned_model(tmp_path, quiet_log):
    with pytest.raises(SystemExit, match="no LoRA adapter"):
        k.choose(MODEL_ID, LoraServer({}, adapters=0).url, out_dir=tmp_path, questions=QS)


@pytest.fixture
def approved(tmp_path, monkeypatch):
    f = tmp_path / "final_model.json"
    f.write_text(json.dumps({"adapter": "run1/epoch1.gguf", "model": "m", "prompt": "mini"}))
    monkeypatch.setattr(k, "FINAL_MODEL", f)


def test_the_gold_is_for_the_final_adapter_only(approved):
    plain, one, three = (LoraServer({}, adapters=n).url for n in (0, 1, 3))
    assert k.final_adapter(plain, False) is None and k.final_adapter(one, True) == "run1/epoch1.gguf"
    for url, final, why in ((one, False, "choose on parser_dev"), (three, True, "exactly one"), (plain, True, "no adapter")):
        with pytest.raises(SystemExit, match=why):
            k.final_adapter(url, final)


def test_the_final_run_refuses_any_model_but_the_approved_one(approved, tmp_path, monkeypatch):
    monkeypatch.setattr(c, "OUT", tmp_path)
    monkeypatch.setattr(k, "gold_questions", lambda: pytest.fail("the gold was read"))
    url = LoraServer({}).url
    for model, prompt in (("m", "full"), ("other", "mini")):
        with pytest.raises(SystemExit, match="--final is for m with the prompt mini"):
            k.main(["parse", "--model", model, "--prompt", prompt, "--final", "--base-url", url])
    k.FINAL_MODEL.write_text(json.dumps({"adapter": "run2/epoch1.gguf", "model": "m", "prompt": "mini"}))
    with pytest.raises(SystemExit, match="not the approved run2/epoch1.gguf"):
        k.main(["parse", "--model", "m", "--prompt", "mini", "--final", "--base-url", url])


def test_the_approved_model_is_recorded_in_full():
    d = json.loads((k.ROOT / "eval" / "finetune" / "final_model.json").read_text(encoding="utf-8"))
    assert d["prompt"] in c.PROMPTS and all(len(d[x]) == 64 for x in ("adapter_sha256", "model_sha256", "train_sha256"))


def test_the_final_model_runs_once(approved, tmp_path, monkeypatch):
    monkeypatch.setattr(c, "OUT", tmp_path)
    monkeypatch.setattr(k, "gold_questions", lambda: pytest.fail("the gold was read"))
    args = ["parse", "--model", "m", "--prompt", "mini", "--final", "--base-url", LoraServer({}).url]
    with pytest.raises(SystemExit, match="no --limit"):
        k.main([*args, "--limit", "1"])
    (tmp_path / "parse_final_m_mini_x.jsonl").write_text("{}")
    with pytest.raises(SystemExit, match="already had its one run"):
        k.main(args)


# ---------------------------------------------------------------- a whole training run, with stand-ins for the model

@pytest.fixture
def fake_training(tmp_path, monkeypatch):
    """transformers and peft replaced by a tiny model on the CPU; the training loop is the real one."""
    torch = pytest.importorskip("torch")

    class Tok(CharTokenizer):
        pad_token_id = 0

        def __call__(self, text, add_special_tokens, return_tensors=None):
            ids = [ord(ch) % 97 for ch in text]
            if return_tensors is None:
                return {"input_ids": ids}
            return type("Enc", (dict,), {"to": lambda self, d: self})(input_ids=torch.tensor([ids]))

        def convert_tokens_to_ids(self, t):
            return 1

        def decode(self, ids, skip_special_tokens):
            return "{}"

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.config, self.device = types.SimpleNamespace(), "cpu"
            self.emb, self.out = torch.nn.Embedding(97, 8), torch.nn.Linear(8, 97)

        def forward(self, input_ids, attention_mask, labels):
            x = self.out(self.emb(input_ids))
            return types.SimpleNamespace(loss=torch.nn.functional.cross_entropy(x.flatten(0, 1), labels.flatten(), ignore_index=-100))

        def save_pretrained(self, path):
            path.mkdir()
            torch.save(self.state_dict(), path / "adapter_model.bin")

        def generate(self, input_ids, **kw):
            return input_ids

        gradient_checkpointing_enable = gradient_checkpointing_disable = enable_input_require_grads = print_trainable_parameters = lambda self, **kw: None

    load = types.SimpleNamespace(from_pretrained=lambda *a, **kw: Model())
    monkeypatch.setitem(sys.modules, "transformers", types.SimpleNamespace(
        __version__="0", AutoModelForCausalLM=load, AutoTokenizer=types.SimpleNamespace(from_pretrained=lambda *a, **kw: Tok())))
    monkeypatch.setitem(sys.modules, "peft", types.SimpleNamespace(
        __version__="0", LoraConfig=lambda **kw: kw, get_peft_model=lambda m, cfg: m))
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda: 0)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda i: "none")
    rows = [{"id": f"r{i}", "messages": MESSAGES} for i in range(10)]
    for name in ("train", "heldout"):
        (tmp_path / f"{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")

    def run(*extra, out="run1"):
        monkeypatch.setattr(sys, "argv", ["train_lora.py", "--train", str(tmp_path / "train.jsonl"), "--heldout", str(tmp_path / "heldout.jsonl"),
                                          "--out", str(tmp_path / out), *extra])
        tl.main()
        return tmp_path / out, json.loads((tmp_path / out / "run.json").read_text())
    return run


def test_the_adapter_is_saved_after_every_epoch(fake_training, tmp_path):
    out, rec = fake_training("--epochs", "3")
    assert sorted(p.name for p in out.glob("adapter*")) == ["adapter", "adapter_epoch1", "adapter_epoch2", "adapter_epoch3"]
    import torch

    w = [torch.load(out / n / "adapter_model.bin")["out.weight"] for n in ("adapter_epoch1", "adapter_epoch2", "adapter_epoch3", "adapter")]
    assert not torch.equal(w[0], w[1]) and torch.equal(w[2], w[3])       # the last one is `adapter`
    assert [e["step"] for e in rec["epochs"]] == [2, 4, 6] and rec["steps"] == rec["steps_planned"] == 6      # 10 rows, 2 x 4 a step
    assert rec["train_sha256"] == tl.sha256(tmp_path / "train.jsonl") and rec["last_loss"] < rec["first_loss"]
    assert len((out / "hf_predictions.jsonl").read_text().splitlines()) == 10
    with pytest.raises(SystemExit, match="already holds adapters"):
        fake_training()


def test_a_run_cut_short_saves_no_epoch(fake_training):
    out, rec = fake_training("--max-steps", "1")
    assert [p.name for p in out.glob("adapter*")] == ["adapter"] and rec["epochs"] == [] and rec["steps"] == 1
