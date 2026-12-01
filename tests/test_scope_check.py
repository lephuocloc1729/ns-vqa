"""Committee Review 3 (owner, 2026-12-01; docs/plans/committee-review-3.md part 1).

A photo with no sign, guide board or signal: the rules don't answer "nothing forbids it, so yes"
(Engine), and with the phase53 switches the pipeline asks once whether the photo is a road at all.
A photo that isn't gets one fixed reply for every question; one that is gets the fixed
"no signs" answer, with no fallback and no writer. No API calls: a fake SDK and warmed caches.
"""

from __future__ import annotations

import json

import pytest

import vqa.pipeline as pl
from app.api.profiles import PROFILES
from vqa.perception import scope
from vqa.reasoning.engine import Engine
from vqa.schemas import (BanTimes, GuideBoard, GuideEntry, Present, Required, RulePermitted, SpeedOk,
                         Verdict, Verify, WhichVehicles)

from conftest import V, scene, sign
from test_pipeline import RoutedSDK, photo, warm  # noqa: F401  (photo is a fixture)
from vqa.schemas import Permitted

EMPTY_REPLY = json.dumps({"signs": [], "road": {"type": "unknown"}, "vehicles": []})
SIGN_REPLY = json.dumps({"signs": [{"code": "P.103a", "shape": "circle", "border": "red", "background": "white",
                                    "rank": 1, "side": "right", "confidence": "high", "plates": []}],
                         "road": {"type": "urban"}, "vehicles": []})
# the owner's failing case on signcite.xyz, 2026-12-01
Q = "xe ô tô có thể chạy vào được không?"
PROG = {"program": {"intent": "permitted", "action": "enter", "vehicle": {"vehicle_class": "car"}}}
CLASSROOM = {"road_scene": False, "place": "lớp học"}
STREET = {"road_scene": True, "place": "đường phố"}


@pytest.fixture(scope="module")
def eng():
    return Engine()


# ---------------------------------------------------------------- the rules
@pytest.mark.parametrize("program", [
    Verify(claim=Permitted(action="enter", vehicle=V("car"))),
    Verify(claim=Permitted(action="enter", vehicle=V("car")), expect=False),
    Verify(claim=SpeedOk(vehicle=V("car"), speed_kmh=50)),
    Verify(claim=Required(action="go_straight", vehicle=V("car"))),
    WhichVehicles(action="enter"),
    BanTimes(action="park", vehicle=V("car")),
], ids=["permitted", "forbidden", "speed_ok", "required", "which_vehicles", "ban_times"])
def test_no_sign_at_all_is_not_answered_from_the_signs(eng, program):
    a = eng.answer(scene(), program)
    assert a.verdict is Verdict.unknown and "no_signs_in_image" in a.basis
    assert a.citations == [] and a.note == Engine.NO_SIGNS_NOTE


def test_the_empty_scene_still_answers_whether_a_sign_is_there(eng):
    a = eng.answer(scene(), Verify(claim=Present(meaning="no_parking")))
    assert a.verdict is Verdict.no and "no_signs_in_image" not in a.basis


def test_general_rules_still_decide_on_their_own_facts(eng):
    """rule_permitted states the facts Law 36 needs; it doesn't rest on the photo."""
    other = eng.answer(scene(), RulePermitted(action="stop", place="tunnel", stop_reason="other"))
    assert other.verdict is Verdict.no and "no_signs_in_image" not in other.basis
    breakdown = eng.answer(scene(), RulePermitted(action="stop", place="tunnel", stop_reason="breakdown"))
    assert breakdown.verdict is Verdict.yes and "no_signs_in_image" not in breakdown.basis


def test_one_sign_or_board_is_enough_for_the_closed_world(eng):
    p = Verify(claim=Permitted(action="enter", vehicle=V("car")))
    assert eng.answer(scene(sign("s1", "W.227")), p).verdict is Verdict.yes        # a warning sign
    board = scene(guide_boards=[GuideBoard(entries=[GuideEntry(text="Hà Nội")])])
    assert eng.answer(board, p).verdict is Verdict.yes
    assert eng.answer(scene(sign("s1", "P.103a")), p).verdict is Verdict.no


# ---------------------------------------------------------------- the scope check's reply
def test_doubt_or_a_bad_reply_is_a_road():
    assert scope.read_reply({"road_scene": False, "place": "  lớp   học "})[:2] == (False, "lớp học")
    assert scope.read_reply({"road_scene": "no"})[0] is True
    assert scope.read_reply([])[0] is True
    assert scope.read_reply({"road_scene": False, "place": "x" * 99})[1] == "x" * scope.MAX_PLACE_CHARS


def test_the_not_road_text_names_the_place():
    assert scope.not_road_text("lớp học").startswith("Ảnh này là lớp học (không phải cảnh đường giao thông).")
    assert scope.not_road_text(None).startswith("Ảnh này không phải cảnh đường giao thông.")


# ---------------------------------------------------------------- the pipeline
def run(tmp_path, photo, sdk, reply=EMPTY_REPLY, **switches):
    cfg = pl.PipelineConfig(cache_dir=warm(tmp_path, photo, reply), cache_only=False, max_spend=1.0,
                            answer_fallback=False, **switches)
    p = pl.Pipeline(cfg, sdk=sdk)
    return p, p.answer(photo, Q)


def test_a_classroom_gets_the_fixed_reply_and_no_verdict(tmp_path, photo):
    sdk = RoutedSDK(parser=[PROG], perception=[CLASSROOM])
    p, a = run(tmp_path, photo, sdk, scope_check=True, no_signs_direct=True)
    assert sdk.roles() == ["parser", "perception"]                    # the scope call; no writer
    assert sdk.created[1][1]["system"][0]["text"].startswith("# Is this a road photo?")
    assert (a.answered_by, a.verdict, a.basis) == ("scope_check", None, ["not_road_image"])
    assert a.text == scope.not_road_text("lớp học") and a.citations == [] and a.proof is None
    assert a.trace["scope"]["road_scene"] is False and a.trace["scope"]["called"]
    # a follow-up on the same photo: the check is cached
    sdk2 = RoutedSDK(parser=[PROG])
    a2 = pl.Pipeline(p.config, sdk=sdk2).answer(photo, Q)
    assert sdk2.roles() == ["parser"] and a2.answered_by == "scope_check" and a2.trace["scope"]["cache_hit"]


def test_a_road_without_signs_gets_the_no_signs_answer_without_fallback_or_writer(tmp_path, photo):
    sdk = RoutedSDK(parser=[PROG], perception=[STREET])
    _, a = run(tmp_path, photo, sdk, scope_check=True, no_signs_direct=True)
    assert sdk.roles() == ["parser", "perception"]
    assert (a.answered_by, a.verdict, a.text) == ("rules", "unknown", pl.NO_SIGNS_TEXT)
    assert a.basis == ["rules", "no_signs_in_image"]
    assert a.trace["fallback"]["status"] == "skipped: no_signs_in_image"


def test_a_failed_check_is_read_as_a_road(tmp_path, photo):
    sdk = RoutedSDK(parser=[PROG], perception=["not json at all"])
    _, a = run(tmp_path, photo, sdk, scope_check=True, no_signs_direct=True)
    assert a.answered_by == "rules" and a.text == pl.NO_SIGNS_TEXT
    assert a.trace["scope"]["road_scene"] is True and a.trace["scope"]["issues"]


def test_a_photo_with_signs_never_pays_for_the_check(tmp_path, photo):
    sdk = RoutedSDK(parser=[PROG], writer=[{"verdict": "no", "answer": "Không.", "cited_signs": ["s1"],
                                             "cited_rules": []}])
    _, a = run(tmp_path, photo, sdk, reply=SIGN_REPLY, scope_check=True, no_signs_direct=True)
    assert sdk.roles() == ["parser", "writer"] and "scope" not in a.trace
    assert (a.answered_by, a.verdict) == ("rules", "no")


def test_switches_off_keep_the_phase52_route(tmp_path, photo):
    assert pl.PipelineConfig().scope_check is False and pl.PipelineConfig().no_signs_direct is False
    sdk = RoutedSDK(parser=[PROG])
    _, a = run(tmp_path, photo, sdk)
    assert sdk.roles() == ["parser"] and "scope" not in a.trace
    assert a.answered_by == "not_decided" and a.trace["fallback"]["trigger"] == "unknown"


def test_phase53_is_phase52_plus_the_two_switches():
    p52, p53 = PROFILES["phase52"], PROFILES["phase53"]
    assert "scope_check" not in p52 and "no_signs_direct" not in p52
    assert p53 == {**p52, "scope_check": True, "no_signs_direct": True}
