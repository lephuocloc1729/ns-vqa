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
from tests.test_e2e_private_ablation import P104_SCENE, env  # noqa: F401
from tests.test_e2e_private_system_b import CLEAN, PROGS, SECRET_QS, TWO
from tests.test_finetuned_profile import FT_ID, MINI
from tests.test_system_b import MODEL_ID, PARSER, SCENE, WRITER, KeyedServer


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


# ---------------------------------------------------------------- the fine-tuned sign names (rows signs and both)

READER = {"adapter_sha256": "a" * 64, "prompt_sha256": "b" * 64, "listed": ["P.102", "P.104", "P.106a"]}


def _names(e, codes, name="names.jsonl", **head):
    ids = sorted({q["image_id"] for q in SECRET_QS})
    rows = [{**READER, **head}] + [{"id": i, "reply": json.dumps([{"code": x} for x in c])} for i, c in zip(ids, codes, strict=True)]
    (e.root / name).write_text("".join(json.dumps(r) + "\n" for r in rows))
    return e.root / name


@pytest.fixture
def j(e, monkeypatch):
    """The two compared runs: B-Qwen's (with full records) and the fine-tuned parser's own fake run."""
    _run(e)
    e.ft_sentinel = e.root / "ft_ran.json"
    ft_id = json.loads(e.ft_sentinel.read_text())["run_id"]
    qwen = e.replay / "ablation-qwen-000000000000"
    qwen.mkdir()
    (qwen / "records.jsonl").write_text((e.replay / ft_id / "records.jsonl").read_text())
    e.kw = {"ft_sentinel": e.ft_sentinel, "reader": READER}
    e.server.requests.clear()
    e.small.requests.clear()
    return e


def _joined(e, row, names, **kw):
    frozen = e.root / f"frozen_{row}.json"
    if not frozen.exists():
        ft.write_frozen(frozen, e.replay, e.qwen, row=row, **e.kw)
    return _run(e, row=row, frozen=frozen, sentinel=e.root / f"{row}_ran.json", names=names, **{**e.kw, **kw})


@pytest.mark.parametrize("row, base", [("signs", "ablation-qwen-"), ("both", "private-ft-")])
def test_only_photos_the_names_change_are_answered_again(j, row, base, capsys):
    out = _joined(j, row, _names(j, [["P.104"], ["P.104", "P.102"]]))              # the stored scenes hold one P.104
    rep = json.loads(out.read_text())
    assert rep["join"]["photos_changed"] == 1 and rep["join"]["added"] == 1 and rep["join"]["questions_answered_again"] == 1
    assert j.small.requests == [] and SCENE not in j.server.requests              # nothing is parsed, no photo is read
    assert set(j.server.requests) <= {WRITER} and len(j.server.requests) <= 2      # one answer; the writer may try twice
    rec = json.loads((j.root / f"frozen_{row}.json").read_text())
    assert rec["compared_with"]["run"].startswith(base) and rec["sign_names"]["adapter_sha256"] == "a" * 64
    run = json.loads((j.root / f"{row}_ran.json").read_text())["run_id"]
    got, was = (ab.source_records(r, j.replay) for r in (run, rec["compared_with"]["run"]))
    ids = sorted({q["image_id"] for q in SECRET_QS})
    same = next(q["id"] for q in SECRET_QS if q["image_id"] == ids[0])
    assert got[same] == was[same] and len(got) == len(SECRET_QS)
    said = capsys.readouterr().out + out.read_text()
    assert all(q["question"] not in said and q["answer"] not in said for q in SECRET_QS)
    with pytest.raises(SystemExit, match="runs once"):
        _joined(j, row, _names(j, [["P.104"], ["P.104"]]))


def test_names_that_change_nothing_keep_every_answer_without_a_call(j):
    rep = json.loads(_joined(j, "signs", _names(j, [["P.104"], ["P.104"]])).read_text())
    assert rep["join"]["photos_changed"] == 0 and j.server.requests == []


def test_wrong_names_or_a_changed_record_stop_before_the_sentinel(j):
    with pytest.raises(SystemExit, match="needs --names"):
        _joined(j, "signs", None)
    with pytest.raises(SystemExit, match="kept adapter"):
        _joined(j, "signs", _names(j, [[], []], adapter_sha256="c" * 64))
    short = _names(j, [["P.104"], ["P.104"]])
    short.write_text("".join(short.read_text().splitlines(keepends=True)[:-1]))
    with pytest.raises(SystemExit, match="each of the photos once"):
        _joined(j, "signs", short)
    with pytest.raises(SystemExit, match="differs from the freeze record"):
        _joined(j, "signs", _names(j, [[], []]), reader={**READER, "prompt_sha256": "d" * 64})
    assert not (j.root / "signs_ran.json").exists()


def test_the_photos_wait_for_both_freeze_records(j):
    from PIL import Image
    kw = dict(questions=SECRET_QS, image_path=j.image, folder=j.root / "out")
    with pytest.raises(SystemExit, match="freeze both rows"):
        ft.photos(frozen=[j.root / "none.json"], **kw)
    out = ft.photos(frozen=[j.frozen_ft], **kw)
    rows = [json.loads(x) for x in out.read_text().splitlines()]
    assert all(set(r) == {"id", "image"} for r in rows) and max(Image.open(j.root / "out" / rows[0]["image"]).size) == 1280


def test_check_joined_counts_only(j, capsys):
    rep = ft.check_joined(questions=SECRET_QS, image_path=j.image, replay_root=j.replay, qwen_sentinel=j.qwen, ft_sentinel=j.ft_sentinel)
    n = len(SECRET_QS)
    assert rep["signs"]["stored_parses"] == rep["both"]["stored_answers"] == n and "different_verdict" not in rep["signs"]["rules"]
    assert SECRET_QS[0]["question"] not in capsys.readouterr().out


# ---------------------------------------------------------------- the fine-tuned 9B reading alone

@pytest.fixture
def alone(j, monkeypatch):
    j.nine = KeyedServer({SCENE: P104_SCENE}, served=ft.NINE["model"])
    monkeypatch.setenv("VQA_LOCAL_VISION_MODEL", ft.NINE["model"])
    monkeypatch.setenv("VQA_LOCAL_VISION_BASE_URL", j.nine.url)
    j.frozen_alone = ft.write_frozen(j.root / "frozen_alone.json", j.replay, j.qwen, row="alone", **j.kw)
    j.read = lambda **kw: ft.read_alone(**{**dict(questions=SECRET_QS, image_path=j.image, replay_root=j.replay, adapter=lambda url: None,
                                                  frozen=j.frozen_alone, sentinel=j.root / "alone_ran.json", qwen_sentinel=j.qwen,
                                                  out_dir=j.root / "agg", git=CLEAN, ignored=lambda p: True, **j.kw), **kw})
    yield j
    j.nine.close()


def test_the_9b_alone_uses_no_27b_reading(alone, capsys):
    names = _names(alone, [["P.104"], ["P.104"]])
    run = lambda: _joined(alone, "alone", names)  # noqa: E731
    with pytest.raises(SystemExit, match="read-alone first"):
        run()
    alone.read()
    photos = len({q["image_id"] for q in SECRET_QS})
    assert alone.nine.requests == [SCENE] * photos
    with pytest.raises(SystemExit, match="reads them once"):
        alone.read()
    alone.nine.close()                                                            # the 9B isn't needed any more
    rep = json.loads(run().read_text())
    assert SCENE not in alone.server.requests and WRITER in alone.server.requests and alone.small.requests == []
    assert rep["join"]["questions_answered_again"] == len(SECRET_QS)              # nothing is kept from B-Qwen
    rec = json.loads(alone.frozen_alone.read_text())
    assert rec["scenes_from"]["read_by"] == ft.NINE and rec["compared_with"]["run"].startswith("ablation-qwen-")
    said = capsys.readouterr().out
    assert all(q["question"] not in said and q["answer"] not in said and q["image_id"] not in said for q in SECRET_QS)


def test_a_lost_server_stops_the_reading_and_it_goes_on_later(alone, monkeypatch):
    from vqa.pipeline import Pipeline
    real, n = Pipeline._perceive, []

    def lose(self, path, **kw):
        n.append(path)
        if len(n) == 2:
            res, info = real(self, path, **kw)
            res.scene = None
            return res, {**info, "error": "LocalCallError: local server: refused"}
        return real(self, path, **kw)
    monkeypatch.setattr(Pipeline, "_perceive", lose)
    with pytest.raises(SystemExit, match="start read-alone again"):
        alone.read()
    folder = alone.read()
    assert json.loads((folder / "reading.json").read_text()) == {"model": ft.NINE, "failed": {}, "no_boards": [], "finished": True}


def test_only_the_frozen_9b_may_read(alone, monkeypatch):
    monkeypatch.setenv("VQA_LOCAL_VISION_MODEL", MODEL_ID)
    with pytest.raises(SystemExit):
        alone.read()
    assert alone.nine.requests == []


def test_the_untuned_9b_alone_joins_no_names(alone, monkeypatch):
    un = KeyedServer({SCENE: P104_SCENE}, served=ft.UNTUNED_NINE["model"])
    monkeypatch.setenv("VQA_LOCAL_VISION_MODEL", ft.UNTUNED_NINE["model"])
    monkeypatch.setenv("VQA_LOCAL_VISION_BASE_URL", un.url)
    frozen = ft.write_frozen(alone.root / "frozen_alone_untuned.json", alone.replay, alone.qwen, row="alone_untuned", **alone.kw)
    rec = json.loads(frozen.read_text())
    assert "sign_names" not in rec and rec["scenes_from"]["read_by"]["adapter_gguf_sha256"] is None
    seen = []
    folder = alone.read(row="alone_untuned", frozen=frozen, sentinel=alone.root / "alone_untuned_ran.json", adapter=seen.append)
    assert folder.name == "alone-untuned-reading" and len(seen) == 1 and alone.nine.requests == []
    un.close()
    with pytest.raises(SystemExit, match="takes no --names"):
        _joined(alone, "alone_untuned", _names(alone, [["P.104"], ["P.104"]]))
    rep = json.loads(_joined(alone, "alone_untuned", None).read_text())
    assert rep["questions"] == len(SECRET_QS) and "join" not in rep and WRITER in alone.server.requests
    assert not (alone.root / "alone_ran.json").exists()


def test_an_unread_photo_and_a_stopped_run_finished_later(alone, monkeypatch):
    from vqa.perception.scene import PerceptionResult
    from vqa.pipeline import Pipeline
    un = KeyedServer({SCENE: P104_SCENE}, served=ft.UNTUNED_NINE["model"])
    monkeypatch.setenv("VQA_LOCAL_VISION_MODEL", ft.UNTUNED_NINE["model"])
    monkeypatch.setenv("VQA_LOCAL_VISION_BASE_URL", un.url)
    frozen = ft.write_frozen(alone.root / "frozen_alone_untuned.json", alone.replay, alone.qwen, row="alone_untuned", **alone.kw)
    real, bad = Pipeline._perceive, alone.image(SECRET_QS[-1]["image_id"])

    def unread(self, path, **kw):                                                  # nothing is stored for it, as in a real failure
        if str(path) == str(bad):
            return PerceptionResult(None, "x", "m", None, "p"), {"error": "LLMTruncated: cut off"}
        return real(self, path, **kw)
    with monkeypatch.context() as m:
        m.setattr(Pipeline, "_perceive", unread)
        folder = alone.read(row="alone_untuned", frozen=frozen, sentinel=alone.root / "alone_untuned_ran.json", adapter=lambda url: None)
    un.close()
    assert list(json.loads((folder / "reading.json").read_text())["failed"].values()) == ["LLMTruncated"]
    with pytest.raises(SystemExit, match="no stopped run"):
        _joined(alone, "alone_untuned", None, resume=True)

    answer, n = Pipeline.answer, []

    def stop(self, *a, **kw):
        n.append(1)
        if len(n) == 2:
            raise KeyError("stopped")
        return answer(self, *a, **kw)
    with monkeypatch.context() as m:
        m.setattr(Pipeline, "answer", stop)
        with pytest.raises(KeyError):
            _joined(alone, "alone_untuned", None)
    sentinel = alone.root / "alone_untuned_ran.json"
    first = json.loads(sentinel.read_text())
    kept = (alone.replay / first["run_id"] / "records.jsonl").read_text()
    with pytest.raises(SystemExit, match="runs once"):
        _joined(alone, "alone_untuned", None)
    answered = []
    with monkeypatch.context() as m:
        m.setattr(Pipeline, "answer", lambda self, *a, **kw: answered.append(1) or answer(self, *a, **kw))
        rep = json.loads(_joined(alone, "alone_untuned", None, resume=True).read_text())
    last = json.loads(sentinel.read_text())
    assert (last["run_id"], last["started"], last["answers_kept"], last["status"]) == (first["run_id"], first["started"], 1, "finished")
    assert len(answered) == len(SECRET_QS) - 1 and rep["questions"] == len(SECRET_QS) and rep["answers_kept"] == 1
    assert (alone.replay / first["run_id"] / "records.jsonl").read_text().startswith(kept)
    assert rep["fallback_by_trigger"]["perception_failed"] >= 1                    # the unread photo's question, undecided
    with pytest.raises(SystemExit, match="no stopped run"):
        _joined(alone, "alone_untuned", None, resume=True)
