"""One sign listed twice by perception (owner, 2026-12-19): a live P.124a with the plate "6:00 - 9:00
16:00 - 19:30" was also listed as a low-confidence P.124a with no plate, so a U-turn got "Không" at any hour."""

import json

import pytest

import vqa.pipeline as pl
from vqa.kb import load_catalog
from vqa.perception.copies import BASIS, drop_entries, suspected
from vqa.reasoning.engine import Engine
from vqa.schemas import Meaning, Permitted, Selector, When

from conftest import V, scene, sign, times
from test_pipeline import RoutedSDK, photo, warm  # noqa: F401 (photo is a fixture)

REAL, COPY, APART = (134, 128, 228, 243), (84, 70, 162, 216), (400, 70, 480, 216)
HOURS = (("06:00", "09:00"), ("16:00", "19:30"))


def S(sid, conf, box, code="P.124a", **kw):
    s = sign(sid, code, confidence=conf, **kw)
    return s.model_copy(update={"position": s.position.model_copy(update={"box": box})})


def real(conf="medium", **kw):
    return S("s3", conf, REAL, plates=[times(*HOURS)], **kw)


@pytest.mark.parametrize("other, want", [
    (S("s2", "low", COPY), ["s2"]),
    (S("s2", "low", APART), []),                    # a real second sign stands apart
    (S("s2", "low", None), []),                     # no box, no evidence
    (S("s2", "medium", COPY), []),                  # no reason to distrust either reading
    (S("s2", "low", COPY, code="P.123a"), []),      # another sign on the same post
])
def test_what_counts_as_a_suspected_copy(other, want):
    assert suspected(scene(other, real()), load_catalog()) == want


def test_two_low_signs_and_different_values_are_kept():
    cat = load_catalog()
    assert suspected(scene(S("s2", "low", COPY), real("low")), cat) == []
    assert suspected(scene(S("s1", "low", COPY, code="P.127", value=60),
                           S("s2", "high", REAL, code="P.127", value=80)), cat) == []


@pytest.fixture(scope="module")
def policy_a():
    return Engine(reading_policy="higher_confidence")


@pytest.mark.parametrize("time, want, marked", [(None, "unknown", True), ("07:00", "no", False), ("12:00", "yes", True)])
def test_the_copy_does_not_decide_and_a_difference_is_marked(policy_a, time, want, marked):
    sc = scene(S("s2", "low", COPY), real())
    q = Permitted(action="u_turn", vehicle=V("motor_vehicle"), when=When(time=time) if time else None)
    assert policy_a.answer(sc, q).verdict.value == "no"            # without the switch
    a = policy_a.answer(sc, q, copies=["s2"])
    assert a.verdict.value == want and (BASIS in a.basis) is marked
    assert "s2" not in {r.sign_id for r in a.reasons} | set(a.uncertain_signs)


def test_a_list_that_only_names_the_copy_too_is_not_marked(policy_a):
    """Modelled on train_99: the same sign listed twice in "what must drivers do here?"."""
    sc = scene(S("s1", "low", COPY, code="W.245a"), S("s2", "high", REAL, code="W.245a"))
    a = policy_a.answer(sc, Meaning(sign=Selector(only=True), aspect="conduct"), copies=["s1"])
    assert [o["sign_id"] for o in a.value["conduct"]] == ["s2"] and BASIS not in a.basis


def test_entries_about_the_copy_are_dropped_from_a_value():
    value = {"signs": ["s2", "s3"], "conduct": [{"sign_id": "s2"}, {"sign_id": "s3", "conduct": ["s"]}], "n": 2}
    assert drop_entries(value, ["s2"]) == {"signs": ["s3"], "conduct": [{"sign_id": "s3", "conduct": ["s"]}], "n": 2}


def _wire(conf, box, plates):
    return {"code": "P.124a", "shape": "circle", "border": "red", "background": "white", "rank": 1,
            "side": "left", "confidence": conf, "box": list(box), "plates": plates}


SCENE = json.dumps({"signs": [
    _wire("low", COPY, []),
    _wire("medium", REAL, [{"kind": "time", "text": "6:00 - 9:00 16:00 - 19:30", "code": "S.508a",
                            "time_windows": [{"start": a, "end": b} for a, b in HOURS]}])],
    "road": {"type": "urban"}, "vehicles": []})
U_TURN = {"program": {"intent": "permitted", "action": "u_turn", "vehicle": {"vehicle_class": "motor_vehicle"}}}


def ask(tmp_path, photo, **kw):
    writer = [{"verdict": "no", "answer": "Không. Biển P.124a cấm quay đầu xe.", "cited_signs": ["s1"], "cited_rules": []}]
    p = pl.Pipeline(pl.PipelineConfig(cache_dir=warm(tmp_path, photo, SCENE), cache_only=True, max_spend=1.0,
                                      scene_fallback=False, ask_missing_fact=True, **kw),
                    sdk=RoutedSDK(parser=[U_TURN], writer=writer))
    return p.answer(photo, "Tại đây có được quay đầu không?")


def test_on_a_cached_scene_the_time_is_asked_for(tmp_path, photo):
    a = ask(tmp_path, photo, suspected_copies=True)
    assert (a.answered_by, a.verdict) == ("rules", "unknown") and {"missing_fact", BASIS} <= set(a.basis)
    assert "mấy giờ" in a.text and len(a.trace["perception"]["suspected_copies"]) == 1


def test_off_the_answer_is_as_before(tmp_path, photo):
    a = ask(tmp_path, photo)
    assert a.verdict == "no" and BASIS not in a.basis and "suspected_copies" not in a.trace["perception"]


def test_the_switch_is_on_in_phase54_only():
    from app.api.profiles import PROFILES
    assert pl.PipelineConfig().suspected_copies is False
    assert [p for p, c in PROFILES.items() if c.get("suspected_copies")] == ["phase54"]
