"""The undecided reply asks the vehicle's kind first when the question names a vehicle broader than
every class the sign addresses (owner, 2026-12-08: "Xe có được đi vào đường này không?" under P.106b
was asked for the load, though the first thing missing is whether it is a truck at all)."""

import pytest

from vqa.answer.digest import build
from vqa.answer.template import missing_fact_question
from vqa.schemas import Permitted, Verdict

from conftest import V, scene, sign, times

KIND = "Bạn đi loại xe gì?"
LOAD = "Xe của bạn chở bao nhiêu hàng?"


def ask(engine, sc, cls, *, parents=True):
    a = engine.answer(sc, Permitted(action="enter", vehicle=V(cls)))
    assert a.verdict == Verdict.unknown
    d = build(a, sc, engine.catalog, with_open_checks=True, action="enter",
              parents=engine.vehicle_parents() if parents else None)
    return d, missing_fact_question(d)


@pytest.mark.parametrize("cls", ["vehicle", "motor_vehicle", "car"])
def test_a_vehicle_broader_than_the_truck_ban_is_asked_its_kind(engine, cls):
    d, text = ask(engine, scene(sign("s1", "P.106b", value=3.5)), cls)
    assert text == f"Biển P.106b cấm xe có khối lượng chuyên chở trên 3,5 t. {KIND}"
    assert d["open_facts"][0]["kind_open"] is True


def test_a_truck_is_still_asked_its_load(engine):
    d, text = ask(engine, scene(sign("s1", "P.106b", value=3.5)), "truck")
    assert text.endswith(LOAD) and "kind_open" not in d["open_facts"][0]


def test_without_the_hierarchy_the_reply_is_as_before(engine):
    _, text = ask(engine, scene(sign("s1", "P.106b", value=3.5)), "motor_vehicle", parents=False)
    assert text.endswith(LOAD)


def test_a_time_question_is_unchanged(engine):
    # P.103a bans cars; a car with no time is asked the time, not its kind
    _, text = ask(engine, scene(sign("s1", "P.103a", plates=[times(("06:00", "22:00"))])), "car")
    assert text == "Biển P.103a chỉ cấm đi vào từ 6:00 đến 22:00. Bạn đi vào lúc mấy giờ?"
