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


# ---------------------------------------------------------------- "biển gì?": each sign with its plates (phase54)
import json  # noqa: E402

from vqa.answer.template import sign_meaning_answer  # noqa: E402
from vqa.schemas import Meaning, Selector, VehicleSpec  # noqa: E402

TWO_SIGNS = {"signs": [
    {"code": "P.107b", "shape": "circle", "border": "red", "background": "white", "rank": 1, "side": "left",
     "confidence": "high", "plates": [{"kind": "time", "text": "6:00-21:00",
                                       "time_windows": [{"start": "06:00", "end": "21:00"}]}]},
    {"code": "P.103a", "shape": "circle", "border": "red", "background": "white", "rank": 2, "side": "right",
     "confidence": "high", "plates": [{"kind": "vehicle", "text": "XE HỢP ĐỒNG DƯỚI 09 CHỖ NGỒI",
                                       "vehicles": [{"class": "passenger_car",
                                                     "conditions": [{"attr": "seats", "op": "lt", "value": 9}]}]}]}],
    "road": {"type": "urban"}, "vehicles": []}


def test_each_sign_is_named_with_its_plates_in_plain_words():
    """Owner, 2026-12-04: the plates folded into the sentence, times from the structured windows."""
    sc = scene(sign("s1", "P.107b", plates=plate(("06:00", "21:00"))),
               sign("s2", "P.103a", plates=[
                   Plate(kind=PlateKind.vehicle, text="XE HỢP ĐỒNG DƯỚI 09 CHỖ NGỒI 6:00 - 21:00",
                         vehicles=[VehicleSpec.model_validate({"class": "passenger_car"})]),
                   Plate(kind=PlateKind.time, text="XE HỢP ĐỒNG DƯỚI 09 CHỖ NGỒI 6:00 - 21:00",
                         time_windows=[TimeWindow(start="06:00", end="21:00")])]))
    a = ENGINE.answer(sc, Meaning(sign=Selector(only=True)))
    assert sign_meaning_answer(a.value, sc) == (
        "Trong ảnh có 2 biển. Biển P.107b (Cấm xe ô tô taxi) áp dụng từ 6:00 đến 21:00. "
        "Biển P.103a (Cấm xe ô tô) áp dụng cho xe hợp đồng dưới 09 chỗ ngồi, từ 6:00 đến 21:00.")


def test_an_exception_plate_reads_trừ():
    sc = scene(sign("s1", "P.131a", plates=[Plate(kind=PlateKind.exception, text="TRỪ XE BUÝT",
                                                  vehicles=[VehicleSpec.model_validate({"class": "city_bus"})])]))
    a = ENGINE.answer(sc, Meaning(sign=Selector(only=True)))
    assert sign_meaning_answer(a.value, sc) == "Biển P.131a (Cấm đỗ xe) trừ xe buýt."


def test_a_plate_read_only_as_text_is_quoted_not_interpreted():
    sc = scene(sign("s1", "P.106a", plates=[Plate(kind=PlateKind.text, text="XE HỢP ĐỒNG 6:00 - 21:00")]))
    a = ENGINE.answer(sc, Meaning(sign=Selector(only=True)))
    assert sign_meaning_answer(a.value, sc) == "Biển P.106a (Cấm xe ô tô tải) kèm biển phụ ghi «XE HỢP ĐỒNG 6:00 - 21:00»."


def test_a_sign_with_a_number_and_no_plate():
    sc = scene(sign("s1", "P.127", value=50, unit="km/h"))
    a = ENGINE.answer(sc, Meaning(sign=Selector(only=True)))
    assert sign_meaning_answer(a.value, sc) == "Biển P.127 (Tốc độ tối đa cho phép), ghi 50 km/h."


def test_with_the_switch_the_pipeline_writes_the_meaning_itself(tmp_path, photo):
    prog = {"program": {"intent": "meaning", "sign": {"only": True}}}
    sdk = RoutedSDK(parser=[prog])                                 # no writer reply: the writer must not be called
    p = pl.Pipeline(pl.PipelineConfig(cache_dir=warm(tmp_path, photo, json.dumps(TWO_SIGNS, ensure_ascii=False)),
                                      cache_only=True, max_spend=1.0, answer_fallback=False,
                                      sign_meaning_template=True), sdk=sdk)
    a = p.answer(photo, "Biển báo này là biển báo gì?")
    assert sdk.roles() == ["parser"] and a.answered_by == "rules" and a.trace["writer"]["status"].startswith("skipped")
    assert "Biển P.103a (Cấm xe ô tô) áp dụng cho xe hợp đồng dưới 09 chỗ ngồi." in a.text
    assert "Biển P.107b (Cấm xe ô tô taxi) áp dụng từ 6:00 đến 21:00." in a.text
    assert pl.PipelineConfig().sign_meaning_template is False          # off unless phase54 turns it on


# ---------------------------------------------------------------- a plate the rules can't use (phase54, unread_plates)

def _contract_plate(kind=PlateKind.text):
    return scene(sign("s1", "P.103a", plates=[Plate(kind=kind, text="XE HỢP ĐỒNG DƯỚI 09 CHỖ NGỒI 6:00 - 21:00")]))


def test_off_by_default_an_unusable_plate_is_ignored_as_before():
    assert Engine(reading_policy="higher_confidence").unread_plates is False
    a = ENGINE.answer(_contract_plate(), Permitted(action="enter", vehicle=V("passenger_car")))
    assert a.verdict.value == "no"
    assert pl.PipelineConfig().unread_plates is False


def test_on_an_unusable_plate_makes_the_signs_no_unknown_and_the_reply_names_it():
    e = Engine(reading_policy="higher_confidence", unread_plates=True)
    for kind in (PlateKind.text, PlateKind.local):
        a = e.answer(_contract_plate(kind), Permitted(action="enter", vehicle=V("passenger_car")))
        assert a.verdict.value == "unknown" and "uninterpreted_plate" in a.basis and a.uncertain_signs == ["s1"], kind
    sc = _contract_plate()
    a = e.answer(sc, Permitted(action="enter", vehicle=V("passenger_car")))
    text = template_answer(build(a, sc, e.catalog, with_open_checks=True, action="enter"), "?")
    assert text.startswith("Biển P.103a có biển phụ ghi «XE HỢP ĐỒNG DƯỚI 09 CHỖ NGỒI 6:00 - 21:00» "
                           "mà hệ thống chưa hiểu được, nên chưa kết luận được.")


def test_on_plates_the_rules_can_use_still_decide():
    e = Engine(reading_policy="higher_confidence", unread_plates=True)
    car = Permitted(action="enter", vehicle=V("passenger_car"))
    assert e.answer(scene(sign("s1", "P.103a")), car).verdict.value == "no"                       # no plate
    sun = scene(sign("s1", "P.103a", plates=[Plate(kind=PlateKind.text, text="TRỪ CHỦ NHẬT")]))  # excepted days
    assert e.answer(sun, car).verdict.value != "unknown" or "uninterpreted_plate" not in e.answer(sun, car).basis
    taxi = scene(sign("s1", "P.103a", plates=[Plate(kind=PlateKind.local, text="CẤM TAXI")]))   # vehicle words
    assert "uninterpreted_plate" not in e.answer(taxi, Permitted(action="enter", vehicle=V("taxi"))).basis
    # a yes isn't touched: the plate can only narrow the sign
    assert e.answer(_contract_plate(), Permitted(action="enter", vehicle=V("moped"))).verdict.value == "yes"


def test_a_slogan_plate_does_not_unsettle_the_sign():
    """Replay, 2026-12-05: a civic slogan under P.101 isn't a condition; the "no" stands."""
    e = Engine(reading_policy="higher_confidence", unread_plates=True)
    sc = scene(sign("s1", "P.101", plates=[Plate(kind=PlateKind.local, text="NGƯỜI CÓ VĂN HÓA GIAO THÔNG KHÔNG RẼ "
                                                 "TRÁI ĐI NGƯỢC CHIỀU VI PHẠM LUẬT GIAO THÔNG ĐƯỜNG BỘ")]))
    a = e.answer(sc, Permitted(action="enter", vehicle=V("passenger_car")))
    assert a.verdict.value == "no" and "uninterpreted_plate" not in a.basis


# ---------------------------------------------------------------- the missing fact, asked before the fallback (phase54)
# owner, 2026-12-08 (dress rehearsal): "it should keep unknown and ask the user what time rather than
# call the rag fallback"

CAR_ENTER = {"program": {"intent": "permitted", "action": "enter", "vehicle": {"vehicle_class": "car"}}}


def asking(tmp_path, sdk, cache_dir, **kw):
    return pl.Pipeline(pl.PipelineConfig(cache_dir=cache_dir, cache_only=True, max_spend=1.0,
                                         ask_missing_fact=True, **kw), sdk=sdk)


def test_the_switch_is_off_by_default_and_on_in_phase54():
    from app.api.profiles import PROFILES
    assert pl.PipelineConfig().ask_missing_fact is False
    assert PROFILES["phase54"]["ask_missing_fact"] is True
    assert "ask_missing_fact" not in PROFILES["phase52"] and "ask_missing_fact" not in PROFILES["system_b_qwen"]


def test_off_a_missing_time_still_goes_to_the_fallback(tmp_path, photo):
    sdk = RoutedSDK(parser=[CAR_ENTER], fallback=[{"verdict": "unknown", "answer": "Tùy giờ."}])
    a = pl.Pipeline(pl.PipelineConfig(cache_dir=warm(tmp_path, photo), cache_only=True, max_spend=1.0),
                    sdk=sdk).answer(photo, "Ô tô có được đi vào không?")
    assert a.answered_by == "fallback" and "fallback" in sdk.roles()


def test_on_a_missing_time_is_asked_for_by_the_rules_with_no_fallback_and_no_writer(tmp_path, photo):
    sdk = RoutedSDK(parser=[CAR_ENTER])                     # no fallback or writer reply: neither may be called
    a = asking(tmp_path, sdk, warm(tmp_path, photo)).answer(photo, "Ô tô có được đi vào không?")
    assert sdk.roles() == ["parser"]
    assert (a.answered_by, a.verdict) == ("rules", "unknown") and a.basis[:2] == ["rules", "missing_fact"]
    assert a.text == "Biển P.103a chỉ cấm đi vào từ 6:00 đến 22:00. Bạn đi vào lúc mấy giờ?"
    assert a.trace["fallback"] == {"trigger": "unknown", "status": "skipped: missing_fact"}
    assert a.proof["verdict"] == "unknown" and a.citations


def test_on_an_unreadable_sign_still_goes_to_the_fallback(tmp_path, photo):
    unread = json.dumps({"signs": [{"code": "UNKNOWN", "shape": "circle", "border": "red", "background": "white",
                                    "rank": 1, "side": "right", "confidence": "low", "plates": []}],
                         "road": {"type": "urban"}, "vehicles": []})
    sdk = RoutedSDK(parser=[CAR_ENTER], fallback=[{"verdict": "unknown", "answer": "Chưa đọc được biển."}])
    # no re-read of the low-confidence sign: it would build the scene prompt, whose pictograms CI lacks
    a = asking(tmp_path, sdk, warm(tmp_path, photo, unread), scene_rerun=False, scene_fallback=False).answer(
        photo, "Ô tô có được đi vào không?")
    assert a.answered_by == "fallback" and a.trace["fallback"]["trigger"] == "unreadable_sign"


def test_on_a_decided_answer_is_unchanged(tmp_path, photo):
    from test_pipeline import PROG_YES, Q_YES, WRITER_YES
    sdk = RoutedSDK(parser=[PROG_YES], writer=[WRITER_YES])
    a = asking(tmp_path, sdk, warm(tmp_path, photo)).answer(photo, Q_YES)
    assert (a.answered_by, a.verdict) == ("rules", "yes") and "missing_fact" not in a.basis


# ---------------------------------------------------------------- the parser's missing slots (phase54)
# owner, 2026-12-08: public_natural_0077, "Xe máy … làn đường chính giữa?": the parser put "lane" in
# missing_slots, and the rules must not answer as if no lane had been asked

LANE_MISSING = {"program": {"intent": "permitted", "action": "enter", "vehicle": {"vehicle_class": "motorbike"}},
                "missing_slots": ["lane"]}


def test_the_guard_is_off_by_default_and_on_in_phase54():
    from app.api.profiles import PROFILES
    assert pl.PipelineConfig().missing_slot_guard is False and PROFILES["phase54"]["missing_slot_guard"] is True


def test_a_missing_lane_goes_to_the_fallback_not_the_rules_yes(tmp_path, photo):
    """Owner, 2026-12-08 (train_dev replay): the fallback answers these better than a question back."""
    sdk = RoutedSDK(parser=[LANE_MISSING], fallback=[{"verdict": "unknown", "answer": "Tùy làn."}])
    a = asking(tmp_path, sdk, warm(tmp_path, photo), missing_slot_guard=True).answer(photo, "Xe máy đi làn giữa được không?")
    assert a.answered_by == "fallback" and a.trace["fallback"]["trigger"] == "missing_slot"


def test_without_ask_a_missing_slot_goes_to_the_fallback(tmp_path, photo):
    sdk = RoutedSDK(parser=[LANE_MISSING], fallback=[{"verdict": "unknown", "answer": "Tùy làn."}])
    a = pl.Pipeline(pl.PipelineConfig(cache_dir=warm(tmp_path, photo), cache_only=True, max_spend=1.0,
                                      missing_slot_guard=True), sdk=sdk).answer(photo, "Xe máy đi làn giữa được không?")
    assert a.answered_by == "fallback" and a.trace["fallback"]["trigger"] == "missing_slot"


def test_with_the_fallback_off_a_missing_lane_is_asked_for(tmp_path, photo):
    sdk = RoutedSDK(parser=[LANE_MISSING])                  # no writer or fallback reply
    a = asking(tmp_path, sdk, warm(tmp_path, photo), missing_slot_guard=True,
               answer_fallback=False).answer(photo, "Xe máy đi làn giữa được không?")
    assert sdk.roles() == ["parser"] and a.answered_by == "not_decided"
    assert a.text == "Câu hỏi chưa rõ làn nào. Bạn đi làn thứ mấy, đếm từ trái sang?"


def test_off_the_rules_answer_as_before(tmp_path, photo):
    from test_pipeline import WRITER_YES
    sdk = RoutedSDK(parser=[LANE_MISSING], writer=[{**WRITER_YES, "answer": "Có. Biển P.103a không áp dụng cho xe máy."}])
    a = asking(tmp_path, sdk, warm(tmp_path, photo)).answer(photo, "Xe máy đi làn giữa được không?")
    assert (a.answered_by, a.verdict) == ("rules", "yes")


def test_unknown_slots_get_the_generic_question():
    from vqa.answer.template import SLOT_ASK_GENERIC_VI, missing_slot_question
    assert missing_slot_question(["weather"]) == SLOT_ASK_GENERIC_VI
    assert missing_slot_question(["lane", "lane"]).count("làn") == 2         # one sentence, not repeated


def test_an_out_of_scope_program_with_a_missing_slot_asks_for_it_when_the_fallback_is_off(tmp_path, photo):
    """Live check, 2026-12-08: "Xe máy có được đi làn giữa không?" came back out of scope with
    missing_slots ["lane"], and the user was told the question was outside SignCite's scope."""
    oos = {"program": None, "out_of_scope": True, "out_of_scope_reason": "no DSL intent fits",
           "missing_slots": ["lane"]}
    sdk = RoutedSDK(parser=[oos])
    a = asking(tmp_path, sdk, warm(tmp_path, photo), missing_slot_guard=True,
               answer_fallback=False).answer(photo, "Xe máy có được đi làn giữa không?")
    assert sdk.roles() == ["parser"] and a.trace["fallback"]["trigger"] == "missing_slot"
    assert a.text == "Câu hỏi chưa rõ làn nào. Bạn đi làn thứ mấy, đếm từ trái sang?"


def test_a_multiple_choice_question_missing_a_fact_goes_to_the_fallback(tmp_path, photo):
    """train_dev replay, 2026-12-08: "xe nào bị phạt?" was asked "Bạn đi làn nào?"; a question comparing
    options isn't about the user's own trip."""
    choose = {"program": {"intent": "choose", "options": [
        {"label": "ô tô", "claim": {"intent": "permitted", "action": "enter", "vehicle": {"vehicle_class": "car"}},
         "expect": False},
        {"label": "xe máy", "claim": {"intent": "permitted", "action": "enter",
                                      "vehicle": {"vehicle_class": "motorbike"}}, "expect": False}]}}
    sdk = RoutedSDK(parser=[choose], fallback=[{"verdict": "unknown", "answer": "Tùy giờ."}])
    a = asking(tmp_path, sdk, warm(tmp_path, photo)).answer(photo, "Xe nào bị cấm đi vào?")
    assert a.answered_by == "fallback" and "missing_fact" not in a.basis


def test_out_of_scope_without_a_missing_slot_is_unchanged(tmp_path, photo):
    sdk = RoutedSDK(parser=[{"program": None, "out_of_scope": True, "out_of_scope_reason": "fines"}])
    a = asking(tmp_path, sdk, warm(tmp_path, photo), missing_slot_guard=True,
               answer_fallback=False).answer(photo, "Vượt đèn đỏ bị phạt bao nhiêu tiền?")
    assert (a.answered_by, a.text) == ("not_decided", pl.OUT_OF_SCOPE_TEXT)
