"""The fine-tuned parser's one private run (eval/e2e_private_ft.py). Fake source runs and servers, made-up
questions: no GPU, no Claude call, no private file."""

from __future__ import annotations

import json

import pytest

import eval.e2e_private_ablation as ab
import eval.e2e_private_ft as ft
import eval.freeze as fz
from app.api.profiles import PROFILES
from tests.test_e2e_eval import fake_set  # noqa: F401
from tests.test_e2e_private_ablation import env  # noqa: F401
from tests.test_e2e_private_system_b import CLEAN, PROGS, SECRET_QS, TWO
from tests.test_finetuned_profile import FT_ID, MINI
from tests.test_system_b import PARSER, SCENE, WRITER, KeyedServer


@pytest.fixture
def e(env, monkeypatch):  # noqa: F811
    def program(req):
        text = req["messages"][1]["content"]                          # a retry's last message is the error
        return next(p for start, p in PROGS.items() if start in text)

    small = KeyedServer({MINI: program}, served=FT_ID)
    monkeypatch.setenv("VQA_LOCAL_PARSER_BASE_URL", small.url)
    env.small = small
    env.qwen = env.root / "qwen_ran.json"
    env.qwen.write_text(json.dumps({"run_id": "ablation-qwen-000000000000"}))
    env.frozen_ft = ft.write_frozen(env.root / "frozen_ft.json", env.replay, env.qwen)
    env.server.requests.clear()
    yield env
    small.close()


def _run(e, **kw):
    args = dict(confirm_frozen=True, questions=SECRET_QS, image_path=e.image, out_dir=e.root / "agg", frozen=e.frozen_ft,
                sentinel=e.root / "ft_ran.json", qwen_sentinel=e.qwen, replay_root=e.replay, git=CLEAN,
                ignored=lambda p: True, expected=TWO, adapter=lambda url: None)
    return ft.run(**{**args, **kw})


def test_the_frozen_profile_is_the_api_profile():
    import vqa.pipeline as pl
    assert fz.pipeline_config("system_b_ft") == pl.PipelineConfig(**PROFILES["system_b_ft"])


def test_it_runs_once_parses_live_reads_no_photo_and_writes_no_secret(e, capsys):
    out = _run(e)
    assert e.small.requests == [MINI] * len(SECRET_QS)                 # the tuned parser, once per question
    assert SCENE not in e.server.requests and WRITER in e.server.requests      # stored scenes, live writer
    mark = json.loads((e.root / "ft_ran.json").read_text())
    assert mark["status"] == "finished" and mark["run_id"].startswith("private-ft-")
    rep = json.loads(out.read_text())
    assert rep["questions"] == len(SECRET_QS) and rep["parse_status"] == {"ok": len(SECRET_QS)}
    said = capsys.readouterr().out + out.read_text() + (e.root / "ft_ran.json").read_text()
    for q in SECRET_QS:
        assert q["question"] not in said and q["answer"] not in said
    folder = e.replay / mark["run_id"]
    for name in ("records.jsonl", ab.GRADES):
        assert "secret-gold" not in (folder / name).read_text()
    with pytest.raises(SystemExit, match="runs once"):
        _run(e)


def test_the_untuned_row_differs_only_in_the_parser_and_has_its_own_files(e, monkeypatch):
    ft_row, un = ft.ROWS["ft"], ft.ROWS["untuned"]
    a, b, q = (fz.PROFILES[x] for x in ("system_b_ft", "system_b_9b", "system_b_qwen"))
    assert {k for k in b if b[k] != q[k]} == {"parser_model"} and b["parser_version"] == "v18"
    assert {k for k in a if a[k] != b[k]} == {"parser_model", "parser_version"}
    assert not {ft_row.frozen, ft_row.sentinel, ft_row.run_prefix, ft_row.aggregate_prefix} & \
        {un.frozen, un.sentinel, un.run_prefix, un.aggregate_prefix}
    nine = KeyedServer({PARSER: lambda req: next(p for s, p in PROGS.items() if s in req["messages"][1]["content"])},
                       served="qwen3.5-9b-q4_k_m")
    monkeypatch.setenv("VQA_LOCAL_PARSER_BASE_URL", nine.url)
    frozen = ft.write_frozen(e.root / "frozen_un.json", e.replay, e.qwen, row="untuned")
    rec = json.loads(frozen.read_text())
    assert rec["adapter"] is None and "final_model" not in rec
    try:
        out = _run(e, row="untuned", frozen=frozen, sentinel=e.root / "un_ran.json")
    finally:
        nine.close()
    assert nine.requests == [PARSER] * len(SECRET_QS) and out.name.startswith("private_untuned9b_aggregate_")
    assert not (e.root / "ft_ran.json").exists()


@pytest.mark.parametrize("kw, why", [({"confirm_frozen": False}, "confirm-frozen"),
                                     ({"git": lambda: {"clean": False, "dirty": ["x"], "commit": "c"}}, "not clean"),
                                     ({"ignored": lambda p: False}, "does not ignore")])
def test_a_guard_stops_it_before_the_sentinel(e, kw, why):
    with pytest.raises(SystemExit, match=why):
        _run(e, **kw)
    assert not (e.root / "ft_ran.json").exists() and not e.small.requests


def test_a_changed_configuration_or_a_wrong_server_stops_it_before_the_sentinel(e, monkeypatch):
    def off(url):
        raise SystemExit("must serve round2_b/epoch3.gguf")
    with pytest.raises(SystemExit, match="epoch3"):
        _run(e, adapter=off)
    monkeypatch.setenv("VQA_LOCAL_PARSER_BASE_URL", e.server.url)       # the 27B in the parser's place
    with pytest.raises(SystemExit, match="parser model is not ready"):
        _run(e)
    rec = json.loads(e.frozen_ft.read_text())
    rec["final_model"]["adapter_sha256"] = "0"
    e.frozen_ft.write_text(json.dumps(rec))
    with pytest.raises(SystemExit, match="adapter_sha256"):
        _run(e)
    assert not (e.root / "ft_ran.json").exists() and not e.small.requests


def test_a_photo_without_a_stored_scene_stops_it(e, monkeypatch):
    monkeypatch.setattr(ab, "qwen_scenes", lambda *a: ({}, 1))
    with pytest.raises(SystemExit, match="no stored scene"):
        _run(e)
    assert not (e.root / "ft_ran.json").exists()


def test_the_adapter_check(monkeypatch):
    import io
    want = json.loads(ft.FINAL_MODEL.read_text())["adapter"]
    for got, ok in (([{"path": f"/w/{want}", "scale": 1.0}], True), ([{"path": f"/w/{want}", "scale": 0.0}], False),
                    ([], False), ([{"path": "/w/round2_b/epoch2.gguf", "scale": 1.0}], False)):
        monkeypatch.setattr(ft.urllib.request, "urlopen", lambda *a, g=got, **k: io.BytesIO(json.dumps(g).encode()))
        if ok:
            ft.adapter_on("http://x/v1")
        else:
            with pytest.raises(SystemExit, match="must serve"):
                ft.adapter_on("http://x/v1")


def test_the_untuned_server_must_have_no_adapter(monkeypatch):
    import io
    for got, ok in (([], True), ([{"path": "x.gguf", "scale": 0.0}], False)):
        monkeypatch.setattr(ft.urllib.request, "urlopen", lambda *a, g=got, **k: io.BytesIO(json.dumps(g).encode()))
        if ok:
            ft.adapter_on("http://x/v1", False)
        else:
            with pytest.raises(SystemExit, match="no adapter"):
                ft.adapter_on("http://x/v1", False)


def test_the_training_overlap_counts_exact_and_near_questions(tmp_path, monkeypatch):
    import hashlib
    t = tmp_path / "train.jsonl"
    said = "Question: Đoạn đường này xe tải có được phép đi vào buổi tối hay không?"
    t.write_text(json.dumps({"messages": [{"role": "system", "content": "s"}, {"role": "user", "content": said}]}))
    fm = tmp_path / "final.json"
    fm.write_text(json.dumps({"train_sha256": hashlib.sha256(t.read_bytes()).hexdigest()}))
    monkeypatch.setattr(ft, "FINAL_MODEL", fm)
    got = ft.training_overlap(["đoạn đường này xe tải có được phép đi vào buổi tối hay không",
                               "Đoạn đường này xe tải có được phép đi vào buổi tối không?", "Biển gì?"], t)
    assert (got["word_for_word"], got["near_copies"]) == (1, 1)


def test_the_full_prompt_row_is_the_tuned_parser_with_only_the_prompt_changed(e, monkeypatch):
    a, b = fz.PROFILES["system_b_ft"], fz.PROFILES["system_b_ft_full"]
    assert {k for k in b if a[k] != b[k]} == {"parser_version"} and b["parser_version"] == "v18"
    rows = [(r.frozen, r.sentinel, r.run_prefix, r.aggregate_prefix) for r in ft.ROWS.values()]
    assert all(len(set(col)) == len(rows) for col in zip(*rows)) and ft.ROWS["ft_full"].adapter
    srv = KeyedServer({PARSER: lambda req: next(p for s, p in PROGS.items() if s in req["messages"][1]["content"])}, served=FT_ID)
    monkeypatch.setenv("VQA_LOCAL_PARSER_BASE_URL", srv.url)
    frozen = ft.write_frozen(e.root / "frozen_full.json", e.replay, e.qwen, row="ft_full")
    assert "final_model" in json.loads(frozen.read_text())
    try:
        out = _run(e, row="ft_full", frozen=frozen, sentinel=e.root / "full_ran.json")
    finally:
        srv.close()
    assert srv.requests == [PARSER] * len(SECRET_QS) and out.name.startswith("private_ft_full_aggregate_")
