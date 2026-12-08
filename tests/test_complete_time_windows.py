"""Time windows a plate's text shows but the reading left out (owner, 2026-12-08, photo B: "6:00- 8:30
16:00-20:" read as 6:00-8:30 only, so a truck at 17:00 was told "Được")."""

import json

import pytest

import vqa.pipeline as pl
from vqa.perception.time_text import BASIS, complete, pairs
from vqa.schemas import Plate, PlateKind, TimeWindow

from conftest import scene, sign
from test_pipeline import RoutedSDK, photo, warm  # noqa: F401 (photo is a fixture)


def windows(text):
    return [(w.start, w.end, g) for w, g in pairs(text)]


@pytest.mark.parametrize("text, want", [
    ("6:00- 8:30 16:00-20:", [("06:00", "08:30", False), ("16:00", "20:00", True)]),
    ("6h-9h, 16h-19h", [("06:00", "09:00", False), ("16:00", "19:00", False)]),
    ("Từ 6g00 - 9g00", [("06:00", "09:00", False)]),
    ("6h30-8h", [("06:30", "08:00", False)]),
    ("22h-6h", [("22:00", "06:00", False)]),
    ("16:00-", []),                     # no end hour: nothing to guess
    ("3-5 tấn", []), ("ngày 15-20", []), ("6h-9,5", []), ("TRỪ XE BUÝT", []),
])
def test_pairs_read_from_the_plate_text(text, want):
    assert windows(text) == want


def half_read(**kw):
    return Plate(kind=PlateKind.time, text="6:00- 8:30 16:00-20:", time_windows=[TimeWindow(start="06:00",
                                                                                              end="08:30")], **kw)


def test_the_missing_window_is_added_and_reported():
    sc, added = complete(scene(sign("s1", "P.123a", plates=[half_read()])))
    assert [(w.start, w.end) for w in sc.signs[0].plates[0].time_windows] == [("06:00", "08:30"), ("16:00", "20:00")]
    assert added == [{"sign": "s1", "text": "6:00- 8:30 16:00-20:", "window": ["16:00", "20:00"],
                      "guessed_end": True}]


def test_a_fully_read_plate_is_unchanged():
    sc0 = scene(sign("s1", "P.103a", plates=[Plate(kind=PlateKind.time, text="6:00-22:00",
                                                   time_windows=[TimeWindow(start="06:00", end="22:00")])]))
    sc, added = complete(sc0)
    assert sc is sc0 and added == []


def test_text_and_local_plates_are_left_alone():
    # a local notice may give different hours to different vehicles (public 0029's board)
    sc0 = scene(sign("s1", "P.106a", plates=[Plate(kind=PlateKind.text, text="6h-9h")]),
                sign("s2", "P.104", plates=[Plate(kind=PlateKind.local, text="Xe tải 6H00 - 9H00, xe khách 6H00 - 21H00",
                                                  time_windows=[TimeWindow(start="06:00", end="09:00")])]))
    assert complete(sc0) == (sc0, [])


B_SCENE = json.dumps({"signs": [{"code": "P.123a", "shape": "circle", "border": "red", "background": "white",
                                 "rank": 1, "side": "right", "confidence": "high", "plates": [
                                     {"kind": "vehicle", "text": "truck pictogram", "vehicles": [{"class": "truck"}]},
                                     {"kind": "time", "text": "6:00- 8:30 16:00-20:", "code": "S.508a",
                                      "time_windows": [{"start": "06:00", "end": "08:30"}]}]}],
                      "road": {"type": "urban"}, "vehicles": []})
TRUCK_LEFT_17 = {"program": {"intent": "permitted", "action": "turn_left", "vehicle": {"vehicle_class": "truck"},
                             "when": {"time": "17:00"}}}


def ask(tmp_path, photo, writer, **kw):
    sdk = RoutedSDK(parser=[TRUCK_LEFT_17], writer=[writer])
    p = pl.Pipeline(pl.PipelineConfig(cache_dir=warm(tmp_path, photo, B_SCENE), cache_only=True, max_spend=1.0,
                                      **kw), sdk=sdk)
    return p.answer(photo, "Xe tải có được rẽ trái ở đây lúc 17 giờ không?")


def test_on_the_truck_at_17_is_told_no_and_the_guess_is_marked(tmp_path, photo):
    a = ask(tmp_path, photo, {"verdict": "no", "answer": "Không. Biển P.123a cấm xe tải rẽ trái từ 16:00 đến 20:00.",
                              "cited_signs": ["s1"], "cited_rules": []}, complete_time_windows=True)
    assert (a.answered_by, a.verdict) == ("rules", "no") and BASIS in a.basis
    assert a.trace["perception"]["completed_windows"][0]["window"] == ["16:00", "20:00"]


def test_off_the_answer_is_as_before(tmp_path, photo):
    a = ask(tmp_path, photo, {"verdict": "yes", "answer": "Được. Biển P.123a chỉ cấm từ 6:00 đến 8:30.",
                              "cited_signs": ["s1"], "cited_rules": []})
    assert (a.answered_by, a.verdict) == ("rules", "yes") and BASIS not in a.basis
    assert "completed_windows" not in a.trace["perception"]


def test_the_switch_is_on_in_phase54_only():
    from app.api.profiles import PROFILES
    assert pl.PipelineConfig().complete_time_windows is False and PROFILES["phase54"]["complete_time_windows"]
    assert "complete_time_windows" not in PROFILES["phase52"]
