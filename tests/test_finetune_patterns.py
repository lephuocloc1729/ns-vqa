"""Training questions from question patterns (eval/finetune/patterns.py, from_patterns.py): each
item's program is valid and uses the values written in the question. Hand-made patterns only."""

import json
import random
import re
from collections import Counter

import pytest

from eval.finetune import from_patterns as fp
from eval.finetune import patterns as pt
from eval.finetune.trial_data import reply_text
from vqa.reasoning.engine import Engine

SPECIAL = {"multi": "{biển} nghĩa là gì, thuộc nhóm nào?", "multi_speed_lane": "Tối đa bao nhiêu, {xe} đi làn nào?"}


@pytest.fixture(scope="module")
def engine():
    return Engine()


def pattern(item):
    return SPECIAL.get(item) or " ".join(f"{{{b}}}" for b in pt.ITEMS[item][0].split()) + " thế nào?"


@pytest.mark.parametrize("item", list(pt.ITEMS))
def test_every_item_fills_its_blanks_and_makes_a_valid_program(item, engine):
    fill, t = fp.Fill(random.Random(1)), pattern(item)
    for _ in range(12):
        values, wire = fill.make(item, t)
        assert "{" not in fp.write(t, values)
        reply_text(wire, engine)                       # raises when the parser would refuse it


def test_two_part_questions_keep_their_order():
    fill = fp.Fill(random.Random(1))
    parts = lambda t, item: [(p["intent"], p.get("aspect")) for p in fill.make(item, t)[1]["program"]["parts"]]
    assert parts("{biển} nghĩa gì, thuộc nhóm nào?", "multi") == [("meaning", None), ("meaning", "group")]
    assert parts("{biển} thuộc nhóm nào, báo gì?", "multi") == [("meaning", "group"), ("meaning", None)]
    assert parts("{xe} được đi làn nào và tốc độ tối đa là bao nhiêu?", "multi_speed_lane")[0][0] == "lanes_for"
    assert parts("Làn đường nào dành cho {xe} và tốc độ tối đa là bao nhiêu?", "multi_speed_lane")[0][0] == "lanes_for"
    assert parts("Tốc độ tối đa là bao nhiêu và {xe} được đi làn nào?", "multi_speed_lane")[0][0] == "speed_limit"


def test_one_driver_does_not_drive_every_vehicle():
    fill = fp.Fill(random.Random(1))
    got = {fill.make("permitted", "Người điều khiển {xe} có được {hành_động} không?")[1]["program"]["vehicle"]["vehicle_class"] for _ in range(300)}
    assert "every_vehicle" not in got and "hand_cart" in got


def test_two_vehicles_are_different_kinds():
    assert fp.overlap("car", "passenger_car") and fp.overlap("motor_vehicle", "truck") and fp.overlap("bicycle", "rudimentary")
    assert not fp.overlap("truck", "coach") and not fp.overlap("motor_vehicle", "bicycle") and not fp.overlap("motorcycle", "moped")
    fill = fp.Fill(random.Random(1))
    for _ in range(200):
        a, b = (o["claim"]["vehicle"]["vehicle_class"] for o in fill.make("choose", "{xe} hay {xe2} được {hành_động}?")[1]["program"]["options"])
        assert not fp.overlap(a, b)


def test_nobody_rides_a_hand_cart():
    fill = fp.Fill(random.Random(1))
    got = {fill.make("permitted", "Đi {xe} thì {hành_động} được không?")[1]["program"]["vehicle"]["vehicle_class"] for _ in range(300)}
    assert not got & {"hand_cart", "animal_cart", "rudimentary", "every_vehicle"}


@pytest.mark.parametrize("item,text,want", [
    ("permitted", "Ở đây {xe} {hành_động} được không?", []), ("permitted", "Ở đây {xe} được không?", ["blanks"]),
    ("permitted", "{xe} {hành_động} ở đâu?", ["not yes/no"]), ("meaning", "{biển} là biển cấm đúng không?", ["became yes/no"]),
    ("speed_limit", "{xe} chạy 60 được bao nhiêu?", ["a number of its own"]), ("nothing", "?", ["unknown item"])])
def test_pattern_checks(item, text, want):
    assert pt.problems(item, text) == want


def test_held_out_patterns_are_not_trained_on(engine):
    rows = [{"ma_muc": "permitted", "cau_hoi": t} for t in (
        "Ở đây {xe} {hành_động} được không?", "Ở đây {xe} có {hành_động} được không?", "Luật có cho {xe} {hành_động} chỗ này không?")]
    (train, held), = fp.split(rows).values()
    assert held == ["Luật có cho {xe} {hành_động} chỗ này không?"] and len(train) == 2
    plain, heldout, info = fp.generate(rows, engine=engine, tests=[])
    mine = [r["question"] for r in plain if r["source"] == "chatgpt_pattern"]
    assert mine and not any(q.startswith("Luật có cho") for q in mine)
    assert not {r["question"] for r in plain} & {r["question"] for r in heldout}
    assert {r["source"] for r in plain + heldout} == {"chatgpt_pattern"} and {r["template"] for r in plain + heldout} == {"permitted"}
    assert info["forms"] >= 1
    assert all(json.loads(r["reply"]) for r in plain)


@pytest.mark.parametrize("item,text,want", [
    ("permitted", "Cho em hỏi {xe} có được {hành_động} không ạ?", "{xe} có được {hành_động} không?"),
    ("permitted", "{xe} {hành_động} được không vậy ta?", "{xe} {hành_động} được không?"),
    ("permitted", "Ở đây {xe} có được {hành_động} không?", "Ở đây {xe} có được {hành_động} không?")])
def test_chatty_first_and_last_words_are_dropped(item, text, want):
    assert fp.formal(item, text) == want


def test_the_photo_is_mentioned_without_naming_one_sign():
    # "theo biển trong ảnh" before a named act would add `sign: {only: true}` (parser v18)
    assert fp.with_photo("permitted", "Ở đây {xe} có được {hành_động} không?") == "Theo các biển trong ảnh, {xe} có được {hành_động} không?"
    assert fp.with_photo("speed_limit", "{xe} chạy tối đa bao nhiêu?") == "Theo biển trong ảnh, {xe} chạy tối đa bao nhiêu?"
    assert fp.with_photo("permitted", "Tại đây, {xe} được {hành_động} không?") == "Theo các biển trong ảnh, {xe} được {hành_động} không?"
    assert fp.with_photo("count_is_min", "Có ít nhất {số} {nhóm_biển} không?") == "Có ít nhất {số} {nhóm_biển} trong ảnh không?"
    assert fp.with_photo("count_is_min", "Số {nhóm_biển} có bằng {số} không?") == "Số {nhóm_biển} có bằng {số} không?"
    for item, t in (("speed_limit", "Trong ảnh, {xe} chạy tối đa bao nhiêu?"), ("lanes_for", "Căn cứ vào quy định, {xe} đi làn nào?"), ("rule_permitted", "{xe} có được {hành_động} {nơi} không?"),
                    ("permitted_sign", "Theo {biển}, {xe} có được {hành_động} không?")):
        assert fp.with_photo(item, t) == t


def test_few_questions_are_chatty(engine):
    rows = [{"ma_muc": "permitted", "cau_hoi": t} for t in (
        "Ở đây {xe} {hành_động} được không?", "Quy định có cho phép {xe} {hành_động} không?", "{xe} có được {hành_động} tại đây không?",
        "Mình thấy {xe} {hành_động} được phải hông?", "{xe} {hành_động} được hả các bác?")]
    (_, held), = fp.split(rows).values()
    assert not any(fp.CHATTY.search(t) for t in held)
    plain, heldout, _ = fp.generate(rows, engine=engine, tests=[])
    mine = [r["question"] for r in plain if r["source"] == "chatgpt_pattern"]
    assert 0 < sum(bool(fp.CHATTY.search(q)) for q in mine) < .25 * len(mine)


def test_every_sign_is_taught_a_few_times(engine):
    rows = [{"ma_muc": i, "cau_hoi": t} for i, ts in {
        "present": ("Trong ảnh có biển {tên_biển} không?", "Có biển {tên_biển} trong ảnh không?", "Ảnh này có xuất hiện biển {tên_biển} không?"),
        "is_sign": ("Đây có phải biển {tên_biển} không?", "Biển này là biển {tên_biển} phải không?", "Biển trong ảnh có phải biển {tên_biển} không?")}.items() for t in ts]
    plain, _, _ = fp.generate(rows, engine=engine, tests=[])
    named = Counter(m for r in plain for m in re.findall(r'"meaning":"(\w+)"', r["reply"]))
    assert min(named[k] for k, _ in fp.Fill(random.Random(1)).g.signs) >= fp.SIGN_ROWS


@pytest.mark.parametrize("item,text,bad", [
    ("rule_speed_road", "Trên {loại_đường}, {xe} có được chạy {tốc_độ} không?", True),
    ("rule_speed_road", "Ngoài khu dân cư, trên {loại_đường}, {xe} có được chạy {tốc_độ} không?", False),
    ("count_max", "Trong ảnh có {số} {nhóm_biển} không?", True), ("count_max", "Có không quá {số} {nhóm_biển} phải không?", False),
    ("oos_pedestrian", "Có phải nhường người đi bộ không?", False), ("oos_pedestrian", "Khi nào phải nhường người đi bộ?", False)])
def test_words_an_item_cannot_lose(item, text, bad):
    assert bool(pt.problems(item, text)) == bad


def test_lists_read_naturally():
    assert fp.listed(["a", "b", "c"], "Trong các mức {x}, mức nào đúng?", "x") == "a, b và c"
    assert fp.listed(["a", "b", "c"], "Chạy {x} thì đúng?", "x", " km/h") == "a, b hay c km/h"


def test_nobody_yields_to_their_own_road():
    fill = fp.Fill(random.Random(1))
    for _ in range(100):
        p = fill.make("must_yield_from", "Tôi {đường_tôi}, có phải nhường {xe_khác} không?")[1]["program"]
        assert (p["my_road"], p["other_from"]) not in (("main", "main_road"), ("branch", "branch_road"))


def test_a_vehicle_named_before_the_speed_keeps_its_speed():
    fill = fp.Fill(random.Random(1))
    for t, both in (("{xe} đi làn nào và tốc độ tối đa là bao nhiêu?", True), ("Tốc độ tối đa là bao nhiêu và {xe} đi làn nào?", False)):
        _, wire = fill.make("multi_speed_lane", t)
        speed, lanes = (next(p for p in wire["program"]["parts"] if p["intent"] == i) for i in ("speed_limit", "lanes_for"))
        assert (speed.get("vehicle") == lanes["vehicle"]) is both


@pytest.mark.parametrize("item", ["permitted_sign", "forbidden_sign", "which_vehicles_sign", "which_vehicles_allowed_sign", "ban_times_sign",
                                  "sign_applies", "sign_applies_both"])
def test_bans_and_permissions_name_a_sign_that_can_give_them(item):
    fill = fp.Fill(random.Random(3))
    picked = [json.dumps(fill.make(item, pattern(item))[1]) for _ in range(150)]
    named = {m for p in picked for m in re.findall(r'"meaning": "(\w+)"', p)}
    assert named and named <= fill.orders and not {"tram_dung_nghi", "cho"} & fill.orders
    assert not any(re.search('"warning"|"information"|"triangle"|"yellow"', p) for p in picked)


@pytest.mark.parametrize("item,text", [
    ("count_is", "Ở đây có chính xác {số} {nhóm_biển} không?"), ("which_vehicles", "Chỗ này người ta cấm những xe nào {hành_động}?"),
    ("forbidden", "Đi {xe} thì có bị cấm {hành_động} ngay chỗ này không?")])
def test_the_place_is_not_said_twice(item, text):
    assert fp.with_photo(item, text) == text


def test_the_spoken_is_sign_form_counts_as_chatty():
    assert fp.CHATTY.search("Có phải biển {tên_biển} đây không?") and not fp.CHATTY.search("Đây có phải biển {tên_biển} không?")
