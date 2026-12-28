"""The parser's second try with the real sign names (prompts/parser-retry/), for a prompt that has no sign table.
Made-up questions, fake local servers: no GPU, no Claude call."""

from __future__ import annotations

import json

import pytest

import vqa.pipeline as pl
from app.api.profiles import PROFILES
from eval.finetune import checks, common
from tests.test_finetune_checks import MODEL_ID as NINE
from tests.test_finetune_checks import LoraServer, quiet_log  # noqa: F401
from tests.test_system_b import MODEL_ID, KeyedServer
from vqa.kb import load_catalog
from vqa.parsing.prompt import names_retry, sign_names
from vqa.parsing.wire import _MEANINGS

MINI = "You turn one Vietnamese question about road signs in a photo"
Q = "Đây có phải biển báo gờ giảm tốc không?"
GOOD, BAD = "duong_co_go_giam_toc", "bien_go_giam_toc"


def prog(name):
    return {"program": {"intent": "is_sign", "sign": {"only": True}, "meaning": name}}


def ask(reply, version):
    """The parse of Q and every request's messages."""
    seen = []

    def answer(req):
        seen.append(req["messages"])
        return reply(req["messages"])

    srv = KeyedServer({MINI: answer})
    try:
        return common.make_parser(MODEL_ID, "mini", srv.url, names_retry=version).parse(Q), seen
    finally:
        srv.close()


def finds_the_name(messages):
    """A model that can only copy a name it is shown."""
    return prog(GOOD if GOOD in messages[-1]["content"] else BAD)


def test_an_invented_name_is_put_right_once_the_real_names_are_shown():
    r, seen = ask(finds_the_name, "v1")
    assert (r.status, r.attempts, r.query.program.meaning) == ("ok", 2, GOOD)
    assert len(seen) == 2 and BAD in seen[1][-1]["content"]
    assert [m["content"] for m in seen[0]] == [m["content"] for m in seen[1][:2]]     # the question, asked again
    assert GOOD not in json.dumps(seen[0], ensure_ascii=False)                        # the first try is unchanged


def test_without_the_switch_the_second_try_is_as_before():
    r, seen = ask(finds_the_name, None)
    assert (r.status, r.attempts) == ("invalid", 2)
    assert seen[1][-1]["content"] == (f"That answer is not valid: invalid program: unknown sign meaning '{BAD}': use a key or tag "
                                      "exactly as written in the sign catalog table. Reply with only the corrected JSON object.")


def test_a_second_invented_name_is_still_invalid_and_no_sign_may_be_out_of_scope():
    r, seen = ask(lambda m: prog(BAD), "v1")
    assert (r.status, len(seen)) == ("invalid", 2)
    r, _ = ask(lambda m: prog(BAD) if len(m) == 2 else {"out_of_scope": True, "out_of_scope_reason": "no such sign"}, "v1")
    assert r.status == "out_of_scope"


def test_other_errors_keep_the_ordinary_message():
    r, seen = ask(lambda m: {"program": {"intent": "guide_claim", "about": "distance", "destination": "Huế"}}, "v1")
    assert r.status == "invalid" and "needs distance_m" in seen[1][-1]["content"] and GOOD not in seen[1][-1]["content"]
    assert names_retry(["invalid program: guide_claim about=distance needs distance_m"], "v18-mini", "v1") is None


def test_every_name_the_check_accepts_is_listed_and_no_other():
    listed = [x.split(" | ")[0] for x in sign_names("v18-mini").splitlines()]
    assert set(listed) == set(_MEANINGS) and len(listed) == len(set(listed))
    vi = {s.key: s.name_vi for s in load_catalog().signs}
    assert f"no_entry_one_way | {vi['no_entry_one_way']}" in sign_names("v18-mini").splitlines()
    text = names_retry([f"unknown sign meaning '{BAD}': x; unknown sign meaning 'b': x", f"unknown sign meaning '{BAD}': x"],
                       "v18-mini", "v1")
    assert f"do not exist: {BAD}, b." in text and "{" not in text


def test_no_profile_uses_it_yet(monkeypatch, tmp_path):
    monkeypatch.setenv("VQA_LOCAL_BASE_URL", "http://127.0.0.1:9/v1")
    monkeypatch.setenv("VQA_LOCAL_MODEL", MODEL_ID)
    p = pl.Pipeline(pl.PipelineConfig(**{**PROFILES["system_b_ft"], "cache_dir": tmp_path}))
    assert p.parser.names_retry_version is None


def test_the_check_script_records_the_switch(tmp_path, quiet_log):  # noqa: F811
    qs = [{"id": "q1", "question": Q}]
    srv = LoraServer({f"Question: {Q}": json.dumps(prog(GOOD))}, adapters=1)
    run, = checks.choose(NINE, srv.url, out_dir=tmp_path, questions=qs, names_retry="v1")
    old, = checks.choose(NINE, srv.url, out_dir=tmp_path, questions=qs)
    assert common.jsonl(run)[0]["names_retry"] == "v1" and "_names-v1_" in run.name
    assert "names_retry" not in common.jsonl(old)[0]
    with pytest.raises(SystemExit):
        checks.main(["dev-parse", "--model", MODEL_ID, "--prompt", "mini", "--names-retry", "v1"])
