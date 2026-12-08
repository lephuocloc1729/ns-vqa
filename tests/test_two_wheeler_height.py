"""The interpretation two_wheeler_height (proposed 2026-12-08, owner to review): Law 36/2024/QH15
art. 33(5) caps a two-wheeler's load at 2 m above the road, so a motorbike or moped whose height
isn't stated is at most 2 m high. Found by replaying the public test through phase54's
ask_missing_fact: under P.117 (4.5 m) "xe máy" got "Xe của bạn (kể cả hàng) cao bao nhiêu?"."""

from vqa.reasoning.explain import walk
from vqa.schemas import Permitted, Verdict

from conftest import V, articles, scene, sign


def height_limit(metres):
    return scene(sign("s1", "P.117", value=metres, unit="m", shape="circle", border="red", background="white"))


def enter(engine, metres, veh):
    return engine.answer(height_limit(metres), Permitted(action="enter", vehicle=veh))


def cited_rules(a):
    return {n.rule for r in a.reasons if r.proof for n in walk(r.proof) if n.type == "cite"}


def test_a_motorbike_passes_a_4_5_m_limit_with_the_interpretation_shown(engine):
    for cls in ("motorbike", "moped", "motorcycle"):
        a = enter(engine, 4.5, V(cls))
        assert a.verdict == Verdict.yes, cls
        assert "r_two_wheeler_height" in cited_rules(a), cls
    a = enter(engine, 4.5, V("motorbike"))
    assert "33" in articles(a) or "interpretation" not in {c.law_id for c in a.citations}


def test_a_limit_below_2_m_stays_unknown_and_2_m_passes(engine):
    assert enter(engine, 1.8, V("motorbike")).verdict == Verdict.unknown       # a lawful load may be 1.8-2 m
    assert enter(engine, 2.0, V("motorbike")).verdict == Verdict.yes           # P.117 bans "above" 2 m


def test_a_stated_height_wins(engine):
    a = enter(engine, 4.5, V("motorbike", height_m=5))
    assert a.verdict == Verdict.no and "r_two_wheeler_height" not in cited_rules(a)


def test_other_vehicles_are_unchanged(engine):
    for cls in ("truck", "sidecar", "motor_tricycle", "passenger_car"):
        a = enter(engine, 4.5, V(cls))
        assert a.verdict == Verdict.unknown and "r_two_wheeler_height" not in cited_rules(a), cls


def test_no_height_sign_no_interpretation(engine):
    a = engine.answer(scene(sign("s1", "P.103a")), Permitted(action="enter", vehicle=V("motorbike")))
    assert a.verdict == Verdict.yes and "r_two_wheeler_height" not in cited_rules(a)
