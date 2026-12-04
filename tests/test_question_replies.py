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


# ---------------------------------------------------------------- the missing fact, named

def test_a_time_plate_asks_for_the_time():
    sc = scene(sign("s1", "P.106a", plates=[Plate(kind=PlateKind.time, text="6h - 22h",
                                                  time_windows=[TimeWindow(start="06:00", end="22:00")])]))
    d, text = reply(sc, Permitted(action="enter", vehicle=V("truck")))
    assert d["open_checks"] == {"s1": ["time"]}
    assert text.startswith("Chưa xác định được: câu trả lời còn tùy giờ đi (biển P.106a có biển phụ «6h - 22h»).")


def test_a_weight_limit_asks_for_the_weight():
    _, text = reply(scene(sign("s1", "P.115", value=10, unit="t")), Permitted(action="enter", vehicle=V("truck")))
    assert "so với số 10 t ghi trên biển P.115" in text


def test_a_day_parity_sign_asks_for_the_day():
    _, text = reply(scene(sign("s1", "P.131b")), Permitted(action="park", vehicle=V("passenger_car")))
    assert "ngày chẵn hay ngày lẻ (biển P.131b)" in text


def test_a_vehicle_of_unknown_kind_asks_for_the_kind():
    _, text = reply(scene(sign("s1", "P.103a")), Permitted(action="enter", vehicle=V("vehicle")))
    assert "loại xe cụ thể (biển P.103a" in text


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
