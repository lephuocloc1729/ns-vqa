"""eval/nonroad_check.py: photo discovery, the pass rule and the summary, with a stub pipeline."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest
from PIL import Image

from eval import nonroad_check as nc


def folder(tmp_path):
    for kind, names in (("not_road", ["cat.jpg", "room.png", "notes.txt"]), ("road", ["street.jpg"])):
        (tmp_path / kind).mkdir(parents=True)
        for n in names:
            p = tmp_path / kind / n
            if n.endswith(".txt"):
                p.write_text("x")
            else:
                Image.new("RGB", (32, 32)).save(p)
    return tmp_path


def test_photos_come_from_the_two_folders_and_the_estimate_counts_them(tmp_path):
    f = folder(tmp_path)
    assert [(k, p.name) for k, p in nc.photos(f)] == [("not_road", "cat.jpg"), ("not_road", "room.png"),
                                                       ("road", "street.jpg")]
    est = nc.estimate(f)
    assert est["photos"] == {"not_road": 2, "road": 1} and est["estimate_usd"] > 0
    with pytest.raises(SystemExit):
        nc.photos(tmp_path / "missing")


def test_the_pass_rule():
    drive, sign_q = nc.QUESTIONS[0], nc.QUESTIONS[3]
    assert nc.verdict_ok("not_road", drive, "scope_check", ["not_road_image"])
    assert not nc.verdict_ok("not_road", drive, "rules") and not nc.verdict_ok("not_road", drive, "scope_check",
                                                                                 ["sign_chart_image"])
    assert nc.verdict_ok("chart", drive, "scope_check", ["sign_chart_image"]) and not nc.verdict_ok("chart", drive, "rules")
    assert nc.verdict_ok("chart", sign_q, "rules") and not nc.verdict_ok("chart", sign_q, "scope_check",
                                                                          ["sign_chart_image"])
    assert nc.verdict_ok("road", drive, "rules") and not nc.verdict_ok("road", drive, "scope_check")


def test_run_parses_each_question_once_and_flags_failures(tmp_path, monkeypatch):
    f = folder(tmp_path / "photos")
    parses = []

    class StubPipeline:
        def __init__(self, cfg, sdk=None):
            self.cfg = cfg
            self.parser = SimpleNamespace(parse=lambda q: parses.append(q) or SimpleNamespace(
                status="out_of_scope", attempts=1, errors=[], query=None))

        def _perceive(self, path, **kw):
            return SimpleNamespace(scene=SimpleNamespace(signs=[], guide_boards=[]), ok=True), {}

        def answer(self, path, q):
            self._perceive(path)
            by = "scope_check" if path.name in ("cat.jpg", "street.jpg") else "rules"   # room.png and street fail
            basis = ["not_road_image"] if by == "scope_check" else []
            return SimpleNamespace(answered_by=by, verdict="yes" if by == "rules" else None, text="t", basis=basis,
                                   trace={}, cost_usd=0.001)

    monkeypatch.setattr("vqa.pipeline.Pipeline", StubPipeline)
    out = nc.run(f, 0.5, out_dir=tmp_path / "out")
    head = json.loads(out.read_text().splitlines()[0])
    s = head["summary"]
    assert parses == nc.QUESTIONS                         # once each, not once per photo
    assert s["not_road"] == {"photos": 2, "all_questions_ok": 1} and s["road"] == {"photos": 1, "all_questions_ok": 0}
    assert s["chart"] == {"photos": 0, "all_questions_ok": 0}
    assert s["verdict_on_a_non_road_photo"] == len(nc.QUESTIONS)
    assert {x["photo"] for x in s["failures"]} == {"room.png", "street.jpg"}
