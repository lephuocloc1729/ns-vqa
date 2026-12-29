"""Training questions from question patterns (eval/finetune/patterns.py, from_patterns.py): each
item's program is valid and uses the values written in the question. Hand-made patterns only."""

import json
import random
import re
from collections import Counter

import pytest

from eval.finetune import from_patterns as fp
from eval.finetune import patterns as pt
from eval.finetune import real_train as rt
from eval.finetune import round2 as r2
from eval.finetune.trial_data import reply_text
from vqa.reasoning.engine import Engine

SPECIAL = {"multi": "{biển} nghĩa là gì, thuộc nhóm nào?", "multi_speed_lane": "Tối đa bao nhiêu, {xe} đi làn nào?"}


@pytest.fixture(scope="module")
def engine():
    return Engine()


def classes(wire):
    """Every vehicle class of a program."""
    return re.findall(r'"vehicle_class": "(\w+)"', json.dumps(wire))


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
    got = {k for _ in range(300) for k in classes(fill.make("permitted", "Người điều khiển {xe} có được {hành_động} không?")[1])}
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
    got = {k for _ in range(300) for k in classes(fill.make("permitted", "Đi {xe} thì {hành_động} được không?")[1])}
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
        "present": ("Trong ảnh có biển {tên_biển} không?", "Có biển {tên_biển} trong ảnh không?", "Ảnh này có xuất hiện biển {tên_biển} không?",
                    "Có nhìn thấy biển {tên_biển} không?", "Biển {tên_biển} có xuất hiện không?", "Đoạn đường này có đặt biển {tên_biển} không?",
                    "Có thể thấy biển {tên_biển} không?", "Liệu có biển {tên_biển} ở đoạn này không?"),
        "is_sign": ("Đây có phải biển {tên_biển} không?", "Biển này là biển {tên_biển} phải không?", "Biển trong ảnh có phải biển {tên_biển} không?",
                    "Có đúng đây là biển {tên_biển} không?", "Biển báo này có tên là {tên_biển}, đúng hay sai?", "Tên của biển này có phải là {tên_biển} không?",
                    "Biển đang xét có phải biển {tên_biển} không?", "Có thể gọi biển này là biển {tên_biển} không?")}.items() for t in ts]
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


def programs(item, t, n=400):
    fill = fp.Fill(random.Random(3))
    return [(fp.write(t, v), w["program"]) for v, w in (fill.make(item, t) for _ in range(n))]


def test_two_acts_asked_together_are_two_claims():
    got = [(q, p) for q, p in programs("permitted", "Ở đây {xe} có được {hành_động} không?") if p["intent"] == "all_of"]
    assert got and all(len(p["claims"]) == 2 for _, p in got)
    q, p = next((q, p) for q, p in got if "dừng, đỗ" in q)
    assert [k["action"] for k in p["claims"]] == ["stop", "park"]


def test_a_plain_vehicle_word_names_no_vehicle():
    got = [q for q, p in programs("speed_limit", "Ở đây, {xe} chạy tối đa bao nhiêu?") if "vehicle" not in p]
    assert got and set(got) == {"Ở đây, xe chạy tối đa bao nhiêu?"}
    assert all("vehicle" in p for _, p in programs("speed_limit", "Các loại {xe} chạy tối đa bao nhiêu?"))


def test_a_sign_described_by_look(engine):
    r = random.Random(2)
    for _ in range(300):
        s, sel = r2.look(r)
        for word, colour in r2.COLOURS.items():
            assert (f"nền {word}" in s) == (sel.get("background") == colour) and (f"viền {word}" in s) == (sel.get("border") == colour)
        assert ("shape" in sel) == any(w in s.split(" có hình ")[0] for w in ("tròn", "tam giác", "chữ nhật", "vuông"))
    assert r2.picture(random.Random(1), True)[1] == {"only": True} and "meaning" in r2.picture(random.Random(1), False)[1]


def test_weights_sizes_and_seats():
    r = random.Random(2)
    field = {"trên": "gt", "dưới": "lt"}
    for _ in range(500):
        s, w = r2.vehicle(r, fp.g.ONE)
        (f, n), = ((k, v) for k, v in w.items() if k != "vehicle_class")
        assert r2.number(n) in s and all((f"{word} " in s) == f.endswith(end) for word, end in field.items())
        if "tấn" in s or re.search(r"\d[tT]\b", s):
            assert f.startswith("gross" if re.search("tổng|toàn bộ|xe nặng", s) else "load")


def test_everyday_sign_names(tmp_path):
    f = tmp_path / "names.csv"
    f.write_text("khoa,ten\na,biển đường trơn\na,Cấm vượt\nb,đường trơn\nb,chỗ hay trượt\nx,lạ\n", encoding="utf-8")
    # the name of two signs, another sign's official name and an unknown key are refused
    assert r2.other_names(f, [("a", "Đường trơn trượt"), ("b", "Trơn"), ("c", "Cấm vượt")]) == {"b": ["chỗ hay trượt"]}


def test_real_questions_stay_apart():
    ids = set(rt.pd._split("finetune_real")["questions"])
    assert len(ids) == 150
    for other in ("train_validation", "train_dev", "parser_dev"):
        assert not ids & set(rt.pd._split(other)["questions"]), other
    from eval.finetune.checks import gold_rows
    assert not ids & {r["id"] for r in gold_rows()}


def test_a_list_of_vehicles_asked_yes_or_no_is_all_of():
    for q, p in programs("vehicles_each", "{các_xe} có được {hành_động} không?", 50):
        assert p["intent"] == "all_of" and len(p["claims"]) >= 2 and " và " in q and " hay " not in q


def test_drafts_of_the_27b_become_sheet_rows(engine):
    reply = '{"program": {"intent": "speed_limit", "sign": null}}'
    good, bad = rt.drafts([{"id": "a", "query": {"x": 1}, "raw": ["not json", reply]}, {"id": "b", "query": None, "raw": ["?"]}])
    assert good == {"id": "a", "program": {"program": {"intent": "speed_limit"}}, "note": ""} and bad["note"]
    rows = rt.pd.sheet([good, bad], [{"id": "a", "question": "q"}, {"id": "b", "question": "r"}], engine)
    assert [r["id"] for r in rows] == ["b", "a"]               # the ones with a note come first


def test_vehicle_lists_have_two_to_five_names():
    n = Counter(len(p["options"]) for _, p in programs("choose_violators", "{các_xe} cùng {hành_động}, xe nào vi phạm?"))
    assert set(n) == {2, 3, 4, 5} and n[3] == max(n.values())


def test_chatgpt_replies_become_drafts(engine):
    qs = {f"q00{n}": {"id": f"t{n}", "question": "?"} for n in range(1, 7)}
    limit = {"program": {"intent": "speed_limit"}}
    text = "\n".join(["```", json.dumps({"q": "q001", "reply": limit, "nghia": "x", "chua_chac": False}), json.dumps({"q": "q002", "reply": limit, "chua_chac": True}),
                      json.dumps({"q": "q003", "reply": {"program": {"intent": "is_sign", "sign": {"only": True}, "meaning": "no_such_sign"}}}),
                      json.dumps({"q": "q004", "reply": {"program": {"intent": "nonsense"}}}), json.dumps({"q": "q005", "reply": limit}), "{broken", "```"])
    got, info = rt.read([text], engine, qs, known={"t1": {"program": {"intent": "speed_limit", "kind": "max"}}, "t5": {"program": {"intent": "signal_meaning"}}})
    notes = {r["id"]: r["note"] for r in got}
    assert notes["t1"] == "" and "sure" in notes["t2"] and notes["t3"].startswith("refused") and notes["t4"].startswith("refused")
    assert "differs" in notes["t5"] and "no program" in notes["t6"]
    assert info == {"answered": 5, "of": 6, "unreadable_lines": 1, "same_as_reviewed": "1/2", "with_a_note": 5}
    assert len(rt.pd.sheet(got, list(qs.values()), engine)) == 6


def test_the_rules_file_holds_no_dataset_question():
    if not (fp.g.OUT / "plain.jsonl").exists():
        pytest.skip("the made-up data is local")
    text = rt.rules()
    assert "## Sign catalog" in text and not [q["id"] for q in rt.pd.train_questions() if q["question"] in text]
    assert not [r["id"] for r in rt.c.jsonl(rt.c.ROOT / "prompts/parser/v18/fewshot.jsonl") if r["question"] in text]


def test_two_habits_of_the_drafts_are_flagged(engine):
    qs = {"q001": {"id": "a", "question": "?"}, "q002": {"id": "b", "question": "?"}}
    text = '{"q": "q001", "reply": {"program": {"intent": "speed_limit", "vehicle": {"vehicle_class": "vehicle"}}}}\n{"q": "q002", "reply": {"out_of_scope": true, "out_of_scope_reason": "x"}}'
    a, b = rt.read([text], engine, qs)[0]
    assert "leave the vehicle out" in a["note"] and "no query type fits" in b["note"]


def test_empty_fields_of_a_draft_are_dropped(engine):
    text = '{"q": "q001", "reply": {"program": {"intent": "required", "action": "turn_right", "lane": null}, "missing_slots": ["lane"]}}'
    (r,), _ = rt.read([text], engine, {"q001": {"id": "a", "question": "?"}})
    assert r["note"] == "" and r["program"] == {"program": {"intent": "required", "action": "turn_right"}, "missing_slots": ["lane"]}


def test_flagged_drafts_go_back_to_chatgpt_without_the_reviewed_program(engine):
    qs = {"q001": {"id": "a", "question": "Xe đi được không?"}, "q002": {"id": "b", "question": "Biển gì?"}, "q003": {"id": "c", "question": "Tốc độ?"}}
    first = """{"q": "q001", "reply": {"program": {"intent": "speed_limit", "vehicle": {"vehicle_class": "vehicle"}}}}
{"q": "q002", "reply": {"program": {"intent": "meaning", "sign": {}}}}
{"q": "q003", "reply": {"program": {"intent": "speed_limit"}}}"""
    known = {"b": {"program": {"intent": "meaning", "sign": {"shape": "octagon"}}}}
    blocks = rt.again([first], engine, qs, known)
    assert [b[:4] for b in blocks] == ["q001", "q002"] and "octagon" not in "".join(blocks)
    fixed = '{"q": "q001", "reply": {"program": {"intent": "speed_limit"}}}'
    a, b, _ = rt.read([first], engine, qs, known, [fixed])[0]
    assert a["program"] == {"program": {"intent": "speed_limit"}} and a["note"].startswith("changed in the second pass")
    assert "changed" not in b["note"]


def test_a_reworded_out_of_scope_reason_is_not_a_change(engine):
    line = '{{"q": "q001", "reply": {{"out_of_scope": true, "out_of_scope_reason": "{}"}}}}'
    (r,), _ = rt.read([line.format("one")], engine, {"q001": {"id": "a", "question": "?"}}, None, [line.format("two")])
    assert "changed" not in r["note"] and r["program"]["out_of_scope_reason"] == "two"


def test_a_question_left_out_is_not_used_and_the_others_keep_their_code():
    d = rt.pd._split("finetune_real")
    used = {q["id"] for q in rt.questions()}
    assert used == set(d["questions"]) - set(d["left_out"]) and len(used) == 145
    codes = rt.codes()
    assert all(codes[f"q{n:03d}"]["id"] == i for n, i in enumerate(d["questions"], 1) if i in used)


def test_the_photo_is_not_named_twice():
    t = "Ảnh này có xuất hiện biển {tên_biển} không?"
    assert fp.with_photo("present", t) == t
