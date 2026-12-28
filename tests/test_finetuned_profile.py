"""system_b_ft (docs/plans/finetune-parser.md): B-Qwen with the fine-tuned Qwen3.5-9B as its question
parser. Fake local servers: no GPU, no Claude call."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

import vqa.pipeline as pl
from app.api.profiles import FINETUNED_PARSER, PROFILES
from eval import compare_perception as cp
from eval.finetune import common
from tests.test_system_b import (MODEL_ID, PROG, Q, SCENE, VLM_SCENE, WRITER, WRITER_NO, KeyedServer, NoClaude,  # noqa: F401
                                 NoDetector, photo)
from vqa.llm.local_client import LocalCallError
from vqa.parsing.prompt import PROMPTS_DIR, SPEC_ONLY, examples, system_prompt

ROOT = Path(__file__).resolve().parents[1]
MINI = "You turn one Vietnamese question about road signs in a photo"      # the short prompt's start
FT_ID = FINETUNED_PARSER.removeprefix("local:")
QUESTION = {"id": "x", "image_id": "img", "question_type": "Yes/No", "question": Q}
CLEAN = {"clean": True, "dirty": [], "commit": "c"}


@pytest.fixture
def servers(tmp_path, monkeypatch):
    """The 27B's server and the parser's, set as the runbook sets them."""
    big = KeyedServer({SCENE: VLM_SCENE, WRITER: WRITER_NO})
    small = KeyedServer({MINI: PROG}, served=FT_ID)
    monkeypatch.setenv("VQA_LOCAL_BASE_URL", big.url)
    monkeypatch.setenv("VQA_LOCAL_MODEL", MODEL_ID)
    monkeypatch.setenv("VQA_LOCAL_PARSER_BASE_URL", small.url)
    yield big, small
    big.close()
    small.close()


def pipeline(tmp_path):
    p = pl.Pipeline(pl.PipelineConfig(**{**PROFILES["system_b_ft"], "cache_dir": tmp_path / "scenes",
                                         "answer_fallback": False}), sdk=NoClaude())
    p._detector = NoDetector()
    return p


def test_only_the_parser_differs_from_b_qwen():
    ft, qwen = PROFILES["system_b_ft"], PROFILES["system_b_qwen"]
    assert {k for k in ft if ft[k] != qwen.get(k)} == {"parser_model", "parser_version"} and set(ft) == set(qwen)


def test_the_prompt_is_the_one_it_was_trained_and_tested_with():
    final = json.loads((ROOT / "eval/finetune/final_model.json").read_text())
    assert final["prompt"] == "mini"
    assert system_prompt(PROFILES["system_b_ft"]["parser_version"]) == common.prompt_text("mini")
    assert len(system_prompt("v18-mini")) == 1958        # `prompt_chars` in the final run's record
    assert examples("v18-mini") == []


def test_every_other_prompt_still_has_its_catalog_and_examples():
    assert SPEC_ONLY == {"v18-mini"}
    for v in sorted(d.name for d in PROMPTS_DIR.iterdir() if d.is_dir() and d.name not in SPEC_ONLY):
        assert "\n\n## Sign catalog\n\n" in system_prompt(v) and "\n\n## Examples\n\n" in system_prompt(v), v


def test_the_parser_has_its_own_server_and_the_27b_does_the_rest(tmp_path, servers, photo):  # noqa: F811
    big, small = servers
    a = pipeline(tmp_path).answer(photo, Q)
    assert (a.answered_by, a.verdict) == ("rules", "no")
    assert small.requests == [MINI] and sorted(big.requests) == sorted([SCENE, WRITER])


def test_another_model_on_the_parsers_port_is_refused(tmp_path, servers, monkeypatch):
    big, _ = servers
    monkeypatch.setenv("VQA_LOCAL_PARSER_BASE_URL", big.url)          # the 27B, or an untuned 9B
    p = pipeline(tmp_path)
    with pytest.raises(LocalCallError, match=FT_ID):
        p.parser.llm.ensure_model()
    assert p.parser.parse(Q).status == "error" and big.requests == []


def test_the_train_dev_run_parses_live_or_from_its_own_programs(tmp_path, servers, photo):  # noqa: F811
    big, small = servers
    kw = dict(questions=[QUESTION], image_path=lambda i: photo, git=lambda: CLEAN, sdk=NoClaude())
    live = cp.run("system_b_ft", out_dir=tmp_path, cache_dir=tmp_path / "c1", **kw)
    head, rec = [json.loads(x) for x in live.read_text().splitlines()]
    assert head["programs"] == f"parsed live by {FINETUNED_PARSER}" and rec["decided"] and small.requests == [MINI]

    # one model at a time: the 9B parses to a file, then the 27B runs from it
    programs = tmp_path / "programs_ft.jsonl"
    cp.parse(system="system_b_ft", out=programs, questions=[QUESTION], git=lambda: CLEAN, sdk=NoClaude())
    assert small.requests == [MINI, MINI]
    split = cp.run("system_b_ft", programs=programs, out_dir=tmp_path, cache_dir=tmp_path / "c2", **kw)
    rec2 = json.loads(split.read_text().splitlines()[1])
    assert small.requests == [MINI, MINI]
    assert {k: v for k, v in rec.items() if k != "seconds"} == {k: v for k, v in rec2.items() if k != "seconds"}


def test_the_27bs_programs_are_never_used_or_overwritten(tmp_path):
    other = tmp_path / "programs.jsonl"
    other.write_text(json.dumps({"parser_model": f"local:{MODEL_ID}", "parser_version": "v18"}) + "\n")
    with pytest.raises(SystemExit, match="was not parsed by"):
        cp.run("system_b_ft", programs=other, questions=[], git=lambda: CLEAN)
    with pytest.raises(SystemExit, match="its own parser"):
        cp.parse(system="system_b_ft")
