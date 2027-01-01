"""vqa/perception/direction_b.py: direction B's scene assembly (no model, no dataset)."""

import json

from vqa.kb import load_catalog
from vqa.perception import direction_b as D

CAT = load_catalog()


def item(i, box, code, read):
    return {"id": i, "box": box, "code": code, "read": read if read is None or isinstance(read, str) else json.dumps(read)}


def test_prompt_has_no_dataset_example():
    p = D.read_prompt()
    assert "not from any photo" in p and len(D.prompt_sha256()) == 64
    rows = [json.loads(l) for l in (D.PROMPT_DIR / "examples.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    assert rows and all("not from any photo" in r["note"] for r in rows)
    assert "train_" not in p


def test_parse_read():
    assert D.parse_read('{"kind": "sign"}') == {"kind": "sign"}
    assert D.parse_read('```json\n{"value": 50}\n``` thêm') == {"value": 50}
    assert D.parse_read('<think>x</think> {"a": 1} {"b": 2}') == {"a": 1}
    assert D.parse_read("no json") is None
    assert D.parse_read('{"a": ') is None
    assert D.parse_read("[1, 2]") is None
    assert D.parse_read(None) is None


def test_other_and_unparsed_become_unknown_with_read_look():
    a = D.assemble("x", [item("d1", [10, 10, 50, 50], "OTHER", {"shape": "circle", "border": "red", "background": "white"}),
                         item("d2", [100, 10, 150, 50], None, None)], (300, 200), CAT)
    s1, s2 = a.scene.signs
    assert s1.code == s2.code == "UNKNOWN"
    assert (s1.shape.value, s1.border.value) == ("circle", "red")
    assert s2.shape is None and s2.plates == []


def test_bad_json_leaves_the_sign_bare():
    a = D.assemble("x", [item("d1", [10, 10, 50, 50], "P.127", "giá trị là 50")], (300, 200), CAT)
    s = a.scene.signs[0]
    assert a.unread == ["d1"]
    assert s.code == "P.127" and s.value is None and s.plates == []
    assert s.shape.value == "circle"                       # the catalog's look, not a guess


def test_value_only_for_codes_that_take_one():
    a = D.assemble("x", [item("d1", [10, 10, 50, 50], "P.127", {"value": "60"}),
                         item("d2", [100, 10, 150, 50], "P.102", {"value": 30}),
                         item("d3", [200, 10, 250, 50], "P.106b", {"value": 10, "unit": "t"}),
                         item("d4", [10, 100, 50, 140], "OTHER", {"value": 40})], (300, 200), CAT)
    v = [(s.code, s.value, s.unit) for s in a.scene.signs]
    assert v == [("P.127", 60.0, "km/h"), ("P.102", None, None), ("P.106b", 10.0, "t"), ("UNKNOWN", None, None)]


def test_plates_validated_invalid_dropped():
    a = D.assemble("x", [item("d1", [10, 10, 50, 50], "P.123a", {"plates": [
        {"kind": "time", "time_windows": [{"start": "06:00", "end": "22:00"}]},
        {"kind": "exception", "vehicles": ["city_bus"]},
        {"kind": "magic"}]})], (300, 200), CAT)
    s = a.scene.signs[0]
    assert [p.kind.value for p in s.plates] == ["time", "exception"]
    assert s.plates[1].vehicles[0].cls.value == "city_bus"
    assert len(a.dropped) == 1


def test_lanes_only_for_lane_codes():
    lanes = [{"lane": 1, "vehicles": ["car"], "max_speed": 80}, {"lane": 2, "vehicles": ["truck"], "max_speed": 60}]
    a = D.assemble("x", [item("d1", [10, 10, 90, 60], "R.415a", {"lanes": lanes}),
                         item("d2", [150, 10, 200, 60], "P.102", {"lanes": lanes})], (300, 200), CAT)
    s1, s2 = a.scene.signs
    assert [(r.lane, r.max_speed) for r in s1.lanes] == [(1, 80.0), (2, 60.0)]
    assert s2.lanes == []


def test_guide_board_from_reading_and_its_speed_disc():
    board = {"entries": [{"text": "HÀ NỘI", "distance": "5 KM", "direction": "left"}], "speeds": [{"kind": "max", "value": 80}]}
    a = D.assemble("x", [item("d1", [10, 10, 200, 100], "OTHER", {"kind": "guide_board", "shape": "rectangle",
                                                                   "border": "white", "background": "blue", "board": board}),
                         item("d2", [210, 10, 260, 60], "P.102", {"kind": "sign", "board": board})], (300, 200), CAT)
    sc = a.scene
    assert len(sc.guide_boards) == 1                        # P.102's stray board is not used
    assert sc.guide_boards[0].entries[0].distance_m == 5000
    assert [(s.code, s.value) for s in sc.signs if s.id.startswith("g")] == [("P.127", 80.0)]
    assert sc.schema_version == "1.3"


def test_rank_and_side_from_boxes():
    a = D.assemble("x", [item("d1", [400, 200, 440, 240], "P.127", None),
                         item("d2", [402, 100, 438, 140], "P.102", None),
                         item("d3", [20, 100, 60, 140], "W.207a", None)], (600, 400), CAT)
    pos = [(s.position.rank_top_down, s.position.side.value) for s in a.scene.signs]
    assert pos == [(2, "right"), (1, "right"), (1, "left")]


def test_scene_goes_through_the_engine_facts():
    from vqa.reasoning.facts import scene_facts
    a = D.assemble("x", [item("d1", [10, 10, 50, 50], "P.127", {"value": 50, "plates": [
        {"kind": "time", "time_windows": [{"start": "06:00", "end": "18:00"}]}]}),
        item("d2", [100, 10, 150, 50], "OTHER", {"shape": "circle", "border": "red", "background": "white"})], (300, 200), CAT)
    facts = [str(f) for f in scene_facts(a.scene, CAT)]
    assert any("sign_value" in f for f in facts) and any("plate_time" in f for f in facts)
    assert any("unread_sign" in f for f in facts)


# ---------------------------------------------------------------- boards outside the code list (rule fixed 2026-12-31)
BLUE = {"shape": "rectangle", "border": "white", "background": "blue"}


def test_other_lane_board_with_vehicles_or_speeds_is_r415a():
    rows = [{"lane": 1, "vehicles": ["car"], "max_speed": 80}, {"lane": 2, "vehicles": ["truck"], "max_speed": 60}]
    a = D.assemble("x", [item("d1", [10, 10, 90, 60], "OTHER", {"kind": "lane_board", **BLUE, "lanes": rows})], (300, 200), CAT)
    s = a.scene.signs[0]
    assert s.code == "R.415a" and [(r.lane, r.max_speed) for r in s.lanes] == [(1, 80.0), (2, 60.0)]
    assert a.boards == [{"id": "d1", "as": "lane_board", "code": "R.415a"}]


def test_other_lane_board_with_directions_only_is_r411():
    rows = [{"lane": 1, "directions": ["left"]}, {"lane": 2, "directions": ["straight", "right"]}]
    a = D.assemble("x", [item("d1", [10, 10, 90, 60], None, {"kind": "lane_board", **BLUE, "lanes": rows})], (300, 200), CAT)
    s = a.scene.signs[0]
    assert s.code == "R.411" and [r.directions for r in s.lanes] == [["left"], ["straight", "right"]]


def test_other_lane_board_invalid_content_stays_unknown():
    cases = [
        {"kind": "lane_board", **BLUE, "lanes": [{"lane": 1, "vehicles": ["car"]}]},                     # one row
        {"kind": "lane_board", **BLUE, "lanes": [{"lane": 1, "vehicles": ["car"]}, {"lane": 3, "vehicles": ["truck"]}]},  # not 1..n
        {"kind": "lane_board", **BLUE, "lanes": [{"lane": 1, "max_speed": "fast"}, {"lane": 2}]},          # invalid row
        {"kind": "lane_board", **BLUE, "lanes": [{"lane": 1}, {"lane": 2}]},                               # nothing per lane
        {"kind": "lane_board", "shape": "rectangle", "background": "green", "lanes": [{"lane": 1, "vehicles": ["car"]}, {"lane": 2, "vehicles": ["truck"]}]},
        {"kind": "sign", **BLUE, "lanes": [{"lane": 1, "vehicles": ["car"]}, {"lane": 2, "vehicles": ["truck"]}]},
    ]
    for read in cases:
        a = D.assemble("x", [item("d1", [10, 10, 90, 60], "OTHER", read)], (300, 200), CAT)
        s = a.scene.signs[0]
        assert s.code == "UNKNOWN" and s.lanes == [] and a.boards == [], read


def test_other_guide_board_blue_is_i_green_is_ie_and_kept():
    board = {"entries": [{"text": "TRUNG TÂM", "direction": "straight"}]}
    for bg, fam in (("blue", "I"), ("green", "IE")):
        a = D.assemble("x", [item("d1", [10, 10, 200, 100], "OTHER", {"kind": "guide_board", "shape": "rectangle",
                                                                       "border": "white", "background": bg, "board": board})], (300, 200), CAT)
        s = a.scene.signs[0]
        assert s.code == "UNKNOWN" and s.background.value == bg
        assert len(a.scene.guide_boards) == 1 and a.boards == [{"id": "d1", "as": "guide_board", "family": fam}]
        from vqa.reasoning.facts import scene_facts
        assert not any("unread_sign" in str(f) for f in scene_facts(a.scene, CAT))      # a read board, not unread


def test_other_guide_board_invalid_or_wrong_colour_stays_bare_unknown():
    cases = [
        {"kind": "guide_board", "shape": "rectangle", "background": "blue", "board": {"entries": [{"text": ""}]}},
        {"kind": "guide_board", "shape": "rectangle", "background": "white", "board": {"entries": [{"text": "A"}]}},
        {"kind": "guide_board", "shape": "circle", "background": "blue", "board": {"entries": [{"text": "A"}]}},
        {"kind": "guide_board", "shape": "rectangle", "background": "blue", "board": "A"},
    ]
    for read in cases:
        a = D.assemble("x", [item("d1", [10, 10, 200, 100], "OTHER", read)], (300, 200), CAT)
        assert a.scene.guide_boards == [] and a.boards == [] and a.scene.signs[0].code == "UNKNOWN", read


def test_known_code_never_reassigned():
    rows = [{"lane": 1, "vehicles": ["car"]}, {"lane": 2, "vehicles": ["truck"]}]
    a = D.assemble("x", [item("d1", [10, 10, 90, 60], "P.102", {"kind": "lane_board", **BLUE, "lanes": rows})], (300, 200), CAT)
    assert a.scene.signs[0].code == "P.102" and a.scene.signs[0].lanes == [] and a.boards == []


# ---------------------------------------------------------------- the reading adapter (owner, 2026-12-31)
def test_read_ft_routing_rule():
    assert D.uses_read_ft("P.127", CAT) and D.uses_read_ft("P.106b", CAT) and D.uses_read_ft("W.207a", CAT)
    assert not D.uses_read_ft("OTHER", CAT) and not D.uses_read_ft(None, CAT) and not D.uses_read_ft("", CAT)
    assert not D.uses_read_ft("R.415a", CAT) and not D.uses_read_ft("R.411", CAT)     # lane codes: base model
    assert not D.uses_read_ft("IE.452", CAT) and not D.uses_read_ft("I.419", CAT)    # guide boards: base model


def test_coded_sign_takes_value_and_plates_from_the_adapter():
    base = {"kind": "sign", "value": 50, "plates": [{"kind": "text", "text": "BỊA"}]}
    ft = {"value": 60, "unit": "km/h", "plates": [{"kind": "time", "text": "6h-22h",
                                                  "time_windows": [{"start": "06:00", "end": "22:00"}]}],
          "shape": "triangle", "kind": "guide_board", "board": {"entries": [{"text": "X"}]}}
    it = {**item("d1", [10, 10, 50, 50], "P.127", base), "read_ft": json.dumps(ft)}
    a = D.assemble("x", [it], (300, 200), CAT)
    s = a.scene.signs[0]
    assert s.value == 60 and [p.kind.value for p in s.plates] == ["time"]
    assert s.shape.value == "circle"                         # the catalog look; the adapter gives no look
    assert not a.scene.guide_boards                          # nothing but value, unit and plates is taken


def test_adapter_bad_json_leaves_the_coded_sign_bare_without_base_fallback():
    base = {"kind": "sign", "value": 50, "plates": [{"kind": "text", "text": "CHỢ"}]}
    it = {**item("d1", [10, 10, 50, 50], "P.127", base), "read_ft": '{"value": 60, '}
    a = D.assemble("x", [it], (300, 200), CAT)
    s = a.scene.signs[0]
    assert s.code == "P.127" and s.value is None and s.plates == [] and a.unread == ["d1"]


def test_other_and_boards_keep_the_base_reading_even_with_read_ft():
    base = {"kind": "sign", "shape": "circle", "border": "red", "background": "white",
            "plates": [{"kind": "text", "text": "CHỢ"}]}
    it = {**item("d1", [10, 10, 50, 50], "OTHER", base), "read_ft": '{"value": 1, "plates": []}'}
    a = D.assemble("x", [it], (300, 200), CAT)
    s = a.scene.signs[0]
    assert s.code == "UNKNOWN" and [p.text for p in s.plates] == ["CHỢ"] and s.border.value == "red"


def test_without_read_ft_nothing_changes():
    base = {"kind": "sign", "value": 50, "plates": []}
    a = D.assemble("x", [item("d1", [10, 10, 50, 50], "P.127", base)], (300, 200), CAT)
    assert a.scene.signs[0].value == 50


def test_read_ft_prompt_is_the_training_prompt():
    import sys
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]
    sys.path[:0] = [str(root / "finetune"), str(root / "tools" / "annotate_boxes")]
    import read_ft_data as R
    for code in ("P.127", "P.106b", "W.207a", "R.306"):
        assert D.read_ft_prompt(code, CAT) == R.prompt_for(code, CAT)


# ---------------------------------------------------------------- perception profile b2 (owner, 2026-12-31)
def test_b2_drops_boxes_under_18_px_before_anything_else():
    assert D.keep_box([0, 0, 18, 40], "b2") and not D.keep_box([0, 0, 17.9, 40], "b2")
    assert D.keep_box([0, 0, 5, 5], "b1")
    items = [item("d1", [10, 10, 60, 60], "P.102", {"kind": "sign"}), item("d2", [100, 10, 112, 22], "P.123a", None)]
    a1 = D.assemble("x", items, (300, 200), CAT, profile="b1")
    a2 = D.assemble("x", items, (300, 200), CAT, profile="b2")
    assert len(a1.scene.signs) == 2 and [s.code for s in a2.scene.signs] == ["P.102"]


def test_b2_records_the_guide_family_of_an_other_board_and_b1_does_not():
    board = {"kind": "guide_board", "shape": "rectangle", "background": "green", "border": "white",
             "board": {"entries": [{"text": "LỐI RA", "direction": "right"}]}}
    items = [item("d1", [10, 10, 200, 120], "OTHER", board)]
    s1 = D.assemble("x", items, (300, 200), CAT, profile="b1").scene.signs[0]
    s2 = D.assemble("x", items, (300, 200), CAT, profile="b2").scene.signs[0]
    assert s1.code == s2.code == "UNKNOWN"
    assert s1.board_family is None and s2.board_family == "IE"


def test_b2_bad_json_still_left_out():
    a = D.assemble("x", [item("d1", [10, 10, 60, 60], "P.127", '{"value": ')], (300, 200), CAT, profile="b2")
    assert a.scene.signs[0].value is None and a.unread == ["d1"]


def test_plates_source_adapter_keeps_only_the_adapters_plates():
    """Owner, 2027-01-01: plates_source = adapter. OTHER, guide boards and lane boards keep what the base model read
    (text, directions, lanes) but none of its plates; coded signs keep the reading adapter's plates."""
    plate = [{"kind": "text", "text": "CHỢ"}]
    board = {"entries": [{"text": "THÀNH PHỐ A", "direction": "left"}]}
    lanes = [{"lane": 1, "vehicles": ["car"], "max_speed": 80}, {"lane": 2, "vehicles": ["truck"], "max_speed": 60}]
    ft = {"value": 60, "unit": "km/h", "plates": [{"kind": "time", "text": "6h-22h",
                                                  "time_windows": [{"start": "06:00", "end": "22:00"}]}]}
    items = [
        {**item("d1", [10, 10, 50, 50], "P.127", {"kind": "sign", "value": 50, "plates": plate}), "read_ft": json.dumps(ft)},
        item("d2", [60, 10, 100, 50], "OTHER", {"kind": "sign", "shape": "circle", "border": "red", "background": "white",
                                                "plates": plate}),
        item("d3", [110, 10, 250, 100], "OTHER", {"kind": "guide_board", "shape": "rectangle", "border": "white",
                                                  "background": "blue", "board": board, "plates": plate}),
        item("d4", [10, 110, 90, 160], "OTHER", {"kind": "lane_board", **BLUE, "lanes": lanes, "plates": plate}),
        item("d5", [110, 110, 150, 150], "P.106b", {"kind": "sign", "value": 10, "plates": plate}),   # no read_ft reply
    ]
    a = D.assemble("x", items, (300, 200), CAT, profile="b2", plates_source="adapter")
    s = {x.id: x for x in a.scene.signs}
    assert s["s1"].value == 60 and [p.kind.value for p in s["s1"].plates] == ["time"]          # the adapter's plate
    assert s["s2"].code == "UNKNOWN" and s["s2"].plates == [] and s["s2"].border.value == "red"  # look kept, plate gone
    assert s["s3"].plates == [] and [e.text for e in a.scene.guide_boards[0].entries] == ["THÀNH PHỐ A"]
    assert s["s4"].code == "R.415a" and s["s4"].plates == [] and [r.lane for r in s["s4"].lanes] == [1, 2]
    assert s["s5"].value == 10 and s["s5"].plates == []                  # read by the base model only: no plate
    everything = D.assemble("x", items, (300, 200), CAT, profile="b2")               # default "all": as before
    assert [x.id for x in everything.scene.signs if x.plates] == ["s1", "s2", "s4", "s5"]   # a guide board never has plates
    nothing = D.assemble("x", items, (300, 200), CAT, profile="b2", plates_source="none")
    assert not any(x.plates for x in nothing.scene.signs) and nothing.scene.signs[0].value == 60
    import pytest
    with pytest.raises(ValueError):
        D.assemble("x", items, (300, 200), CAT, plates_source="readft")
