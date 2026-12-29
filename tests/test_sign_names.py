"""Joining the fine-tuned 9B's sign names to a scene (vqa/perception/sign_names.py)."""

from __future__ import annotations

import pytest

from vqa.kb import load_catalog
from vqa.perception.sign_names import join, number_kind
from vqa.schemas import SceneGraph

CAT = load_catalog()
LISTED = {"P.102", "P.106a", "P.115", "P.123a", "P.123b", "P.124a", "P.127", "P.130", "P.131a", "W.203a", "W.203b", "W.207b"}


def scene(*signs):
    return SceneGraph.model_validate({"scene_id": "s", "signs": [{"id": f"s{n}", **s} for n, s in enumerate(signs, 1)]})


def codes(sg):
    return [s.code for s in sg.signs]


def test_the_same_names_change_nothing():
    sg = scene({"code": "P.102"}, {"code": "W.203(a,b,c)"})
    out, n = join(sg, ["W.203b", "P.102", "other", "I.408"], LISTED, CAT)
    assert out is sg and n == {"renamed": 0, "added": 0}


def test_a_sign_that_looks_the_same_takes_the_name_and_keeps_its_plates():
    plate = {"kind": "local", "text": "6h - 9h"}
    sg = scene({"code": "P.123a", "plates": [plate], "position": {"side": "right"}, "alternatives": [{"code": "P.124a"}]})
    out, n = join(sg, ["P.123b"], LISTED, CAT)
    s = out.signs[0]
    assert (s.code, s.plates[0].text, s.position.side.value, s.alternatives) == ("P.123b", "6h - 9h", "right", [])
    assert n == {"renamed": 1, "added": 0} and codes(sg) == ["P.123a"]           # the given scene isn't touched


def test_another_shape_is_another_sign():
    out, n = join(scene({"code": "P.102"}), ["W.207b"], LISTED, CAT)
    assert codes(out) == ["P.102", "W.207b"] and n == {"renamed": 0, "added": 1}
    assert out.signs[1].value is None and out.signs[1].shape.value == "triangle" and out.signs[1].id == "n1"


def test_a_number_keeps_its_sign():
    assert (number_kind("P.127", CAT), number_kind("P.115", CAT), number_kind("P.102", CAT)) == ("speed", "gross_t", None)
    out, n = join(scene({"code": "P.127", "value": 50}), ["P.115"], LISTED, CAT)
    assert codes(out) == ["P.127"] and not any(n.values())                       # 50 is no tonnage, and no second sign
    out, _ = join(scene({"code": "P.127"}), ["P.115"], LISTED, CAT)
    assert codes(out) == ["P.115"]


def test_boards_stay_and_an_unreadable_sign_can_get_a_name():
    red = {"shape": "circle", "border": "red", "background": "white"}
    out, n = join(scene({"code": "I.408"}, {"code": "UNKNOWN", **red}), ["P.106a"], LISTED, CAT)
    assert codes(out) == ["I.408", "P.106a"] and n["renamed"] == 1
    out, n = join(scene({"code": "UNKNOWN"}), ["P.106a"], LISTED, CAT)
    assert codes(out) == ["UNKNOWN", "P.106a"] and n["added"] == 1               # it looks like nothing: both stay


def test_each_name_is_used_once_and_ids_stay_unique():
    sg = SceneGraph.model_validate({"scene_id": "s", "signs": [{"id": "n1", "code": "P.102"}]})
    out, n = join(sg, ["P.102", "P.102", "P.102"], LISTED, CAT)
    assert codes(out) == ["P.102"] * 3 and n["added"] == 2
    assert SceneGraph.model_validate(out.model_dump(mode="json", by_alias=True)).signs == out.signs


@pytest.mark.parametrize("named", [[], ["other"]])
def test_no_names(named):
    sg = scene({"code": "P.102"})
    assert join(sg, named, LISTED, CAT)[0] is sg
