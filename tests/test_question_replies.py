"""Replies for undecided questions on the live server (owner, 2026-12-04): a question the rules can't
express or couldn't parse says so, and an answer left open by a missing fact names that fact."""

from __future__ import annotations

import vqa.pipeline as pl
from vqa.answer.digest import build
from vqa.answer.template import template_answer
from vqa.reasoning.engine import Engine
from vqa.schemas import Permitted, Plate, PlateKind, TimeWindow

from conftest import V, scene, sign
from test_pipeline import RoutedSDK, photo, pipeline_off, warm  # noqa: F401  (photo is a fixture)

ENGINE = Engine(reading_policy="higher_confidence")


def reply(sc, program, question="Xe có được đi vào không?"):
    a = ENGINE.answer(sc, program)
    d = build(a, sc, ENGINE.catalog, with_open_checks=True)
    return d, template_answer(d, question)


# ---------------------------------------------------------------- the missing fact, asked for (owner's wording)

def ask(sc, program, action):
    a = ENGINE.answer(sc, program)
    return template_answer(build(a, sc, ENGINE.catalog, with_open_checks=True, action=action), "?")


def plate(*windows):
    return [Plate(kind=PlateKind.time, text="x", time_windows=[TimeWindow(start=s, end=e) for s, e in windows])]


def test_a_time_plate_says_the_hours_and_asks_when():
    sc = scene(sign("s1", "P.131a", plates=plate(("06:00", "22:00"))))
    assert ask(sc, Permitted(action="park", vehicle=V("passenger_car")), "park") == \
        "Biển P.131a chỉ cấm đỗ xe từ 6:00 đến 22:00. Bạn đỗ lúc mấy giờ?"
    sc = scene(sign("s1", "P.106a", plates=plate(("06:00", "09:00"), ("16:30", "19:30"))))
    assert ask(sc, Permitted(action="enter", vehicle=V("truck")), "enter") == \
        "Biển P.106a chỉ cấm đi vào từ 6:00 đến 9:00 và từ 16:30 đến 19:30. Bạn đi vào lúc mấy giờ?"


def test_a_day_parity_sign_asks_for_the_day():
    assert ask(scene(sign("s1", "P.131b")), Permitted(action="park", vehicle=V("passenger_car")), "park") == \
        "Biển P.131b chỉ cấm đỗ xe vào ngày lẻ. Hôm nay là ngày chẵn hay ngày lẻ?"


def test_a_limit_sign_states_the_limit_and_asks_for_the_measure():
    assert ask(scene(sign("s1", "P.115", value=10, unit="t")), Permitted(action="enter", vehicle=V("truck")),
               "enter").endswith("trên 10 t. Xe của bạn nặng bao nhiêu (cả xe và hàng)?")
    assert "trên 3,5 m. Xe của bạn (kể cả hàng) cao bao nhiêu?" in ask(
        scene(sign("s1", "P.117", value=3.5, unit="m")), Permitted(action="enter", vehicle=V("truck")), "enter")


def test_a_vehicle_of_unknown_kind_asks_for_the_kind():
    assert ask(scene(sign("s1", "P.103a")), Permitted(action="enter", vehicle=V("vehicle")), "enter") == \
        "Biển P.103a chỉ cấm một số loại xe. Bạn đi loại xe gì?"


def test_without_an_action_the_question_says_đi():
    sc = scene(sign("s1", "P.131a", plates=plate(("06:00", "22:00"))))
    assert ask(sc, Permitted(action="park", vehicle=V("passenger_car")), None).endswith("Bạn đi lúc mấy giờ?")


def test_the_writers_digest_is_unchanged():
    sc = scene(sign("s1", "P.131b"))
    a = ENGINE.answer(sc, Permitted(action="park", vehicle=V("passenger_car")))
    assert "open_checks" not in build(a, sc, ENGINE.catalog)


def test_decided_answers_have_no_open_checks():
    d, text = reply(scene(sign("s1", "P.103a")), Permitted(action="enter", vehicle=V("passenger_car")))
    assert "open_checks" not in d and text.startswith("Không.")


# ---------------------------------------------------------------- out of scope and unparsed, fallback off

def test_an_out_of_scope_question_says_it_is_out_of_scope(tmp_path, photo):
    sdk = RoutedSDK(parser=[{"program": None, "out_of_scope": True, "out_of_scope_reason": "fines"}])
    a = pipeline_off(tmp_path, sdk, warm(tmp_path, photo)).answer(photo, "Vượt đèn đỏ bị phạt bao nhiêu tiền?")
    assert (a.answered_by, a.verdict, a.text) == ("not_decided", "unknown", pl.OUT_OF_SCOPE_TEXT)
    assert sdk.roles() == ["parser"]


def test_an_unparsed_question_asks_to_rephrase(tmp_path, photo):
    sdk = RoutedSDK(parser=["prose", "prose"])
    a = pipeline_off(tmp_path, sdk, warm(tmp_path, photo)).answer(photo, "?")
    assert (a.answered_by, a.text) == ("not_decided", pl.PARSE_FAILED_TEXT)
