"""Perception profile b2 (owner, 2026-12-31): an UNKNOWN sign taken as a guide board carries
`board_family`; only the group question uses it. Hand-made scenes; no dataset photo, no API call."""

from __future__ import annotations

import pytest

from vqa.reasoning.engine import Engine
from vqa.schemas import Meaning, Permitted, Position, QueryProgram, SceneGraph, Selector, Sign, Verdict


@pytest.fixture(scope="module")
def engine():
    return Engine()


def S(sid, code, rank=1, family=None, shape="rectangle", border=None, background="blue"):
    return Sign(id=sid, code=code, shape=shape, border=border, background=background, board_family=family,
                position=Position(rank_top_down=rank, side="right"))


def ONLY(aspect):
    return Meaning(sign=Selector(only=True), aspect=aspect)


def test_board_read_as_guide_board_is_in_the_guide_group(engine):
    scene = SceneGraph(scene_id="x", signs=[S("s1", "UNKNOWN", family="IE", background="green")])
    a = engine.answer(scene, ONLY("group"))
    assert a.verdict is Verdict.value and a.value == {"group": "biển chỉ dẫn"}
    assert a.uncertain_signs == [] and "board_family_by_perception" in a.basis


def test_with_a_readable_guide_sign_one_group(engine):
    scene = SceneGraph(scene_id="x", signs=[S("s1", "UNKNOWN", family="I"), S("s2", "I.409", rank=2)])
    a = engine.answer(scene, ONLY("group"))
    assert a.verdict is Verdict.value and a.value == {"group": "biển chỉ dẫn"}


def test_mixed_groups_stay_unknown(engine):
    scene = SceneGraph(scene_id="x", signs=[S("s1", "UNKNOWN", family="I"),
                                            S("s2", "P.102", rank=2, shape="circle", border="red", background="red")])
    a = engine.answer(scene, ONLY("group"))
    assert a.verdict is Verdict.unknown


def test_other_unreadable_signs_still_listed(engine):
    scene = SceneGraph(scene_id="x", signs=[S("s1", "UNKNOWN", family="I"), S("s2", "UNKNOWN", rank=2)])
    a = engine.answer(scene, ONLY("group"))
    assert a.value == {"group": "biển chỉ dẫn"} and a.uncertain_signs == ["s2"]


def test_without_the_family_nothing_changes(engine):
    scene = SceneGraph(scene_id="x", signs=[S("s1", "UNKNOWN")])
    a = engine.answer(scene, ONLY("group"))
    assert a.verdict is Verdict.unknown


def test_no_code_is_named_and_other_answers_are_as_without_the_family(engine):
    """Only the group question reads the family: naming the sign, permissions and speed give exactly
    what the same scene gives without it."""
    with_f = SceneGraph(scene_id="x", signs=[S("s1", "UNKNOWN", family="IE", background="green")])
    without = SceneGraph(scene_id="x", signs=[S("s1", "UNKNOWN", background="green")])
    name = engine.answer(with_f, ONLY("name"))
    assert name.verdict is Verdict.unknown or all(not v.get("known") for v in (name.value or []))
    progs = [QueryProgram(program=Permitted.model_validate({"action": "enter", "vehicle": {"class": c}}))
             for c in ("motorcycle", "passenger_car", "truck")]
    for prog in progs + [ONLY("name"), ONLY("conduct")]:
        assert engine.answer(with_f, prog).model_dump() == engine.answer(without, prog).model_dump()
    assert with_f.road.type.value == "unknown"          # nothing sets the road type


def test_field_left_out_of_the_dump_when_none():
    s = Sign(id="s1", code="P.102")
    assert "board_family" not in s.model_dump(mode="json", exclude_defaults=True)
