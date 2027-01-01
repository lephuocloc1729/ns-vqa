"""finetune/read_ft_data.py: the short reading fine-tune's data (prompt, targets, plate share, real rows,
checkpoint formula). Image tests need the Roboflow frames and law_db; they skip without them."""

import json
import random
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "finetune"), str(ROOT / "tools" / "annotate_boxes")]

pytest.importorskip("PIL")
import read_ft_data as R  # noqa: E402


def test_prompt_has_no_example_number():
    t = R.prompt_template()
    assert "{code}" in t and "{name}" in t
    assert not re.search(r"\d", t)                 # owner: no example number in the prompt
    p = R.prompt_for("P.127")
    assert "P.127" in p and "{" in p               # the JSON braces survive the format
    assert "train_" not in t


def test_read_area_is_test3s():
    from eval import vlsp_test3 as T3
    assert (R.READ_SIDE_MARGIN, R.READ_UP, R.READ_DOWN) == (T3.READ_SIDE_MARGIN, T3.READ_UP, T3.READ_DOWN)
    for box in ([10, 20, 60, 70], [0, 0, 30, 90], [500, 300, 640, 480]):
        assert R.read_area(box, 640, 480) == T3.read_area(box, 640, 480)


def test_at_least_60_percent_without_plates_in_every_block():
    for seed in (R.SEED, R.DEV_SEED):
        for start in range(0, 400, R.PLATE_BLOCK):
            n = sum(R.has_plates(k, seed) for k in range(start, start + R.PLATE_BLOCK))
            assert n == R.PLATES_PER_BLOCK
    assert 1 - R.PLATES_PER_BLOCK / R.PLATE_BLOCK >= 0.60
    assert sum(R.has_plates(k, R.SEED) for k in range(R.PREVIEW_N)) / R.PREVIEW_N <= 0.40


def test_values_are_posted_values_and_formatted():
    assert set(R.VALUES) == set(R.VALUE_SPEC) == set(R.UNITS) == set(R.VALUE_WEIGHTS)
    assert abs(sum(R.VALUE_WEIGHTS.values()) - 1) < 1e-9
    assert R.fmt_number(3.5) == "3,5" and R.fmt_number(80) == "80" and R.fmt_number(4.75) == "4,75"
    assert R.json_number(80.0) == 80 and isinstance(R.json_number(80.0), int) and R.json_number(2.5) == 2.5
    from vqa.kb import load_catalog
    from vqa.perception.direction_b import takes_value, value_unit
    cat = load_catalog()
    for code, unit in R.UNITS.items():
        assert takes_value(code, cat) and value_unit(code, cat) == unit
    for code, *_ in R.PLAIN:
        assert not takes_value(code, cat), code     # plain signs have value null


def test_plate_contents_and_targets():
    from vqa.perception import wire
    from vqa.schemas import Plate
    rng = random.Random(1)
    for kind in R.PLATE_KINDS:
        for _ in range(30):
            lines, t = R.plate_content(kind, rng)
            assert t["kind"] == kind and t["text"] and lines
            Plate.model_validate({**t, "vehicles": wire._vehicles(t.get("vehicles", []))})
            if kind == "time":
                assert t["time_windows"] and all(re.fullmatch(r"\d\d:\d\d", w[x]) for w in t["time_windows"]
                                                  for x in ("start", "end"))
            if kind in ("vehicle", "exception"):
                assert len(set(t["vehicles"])) == len(t["vehicles"])
                assert t["text"].startswith("TRỪ ") == (kind == "exception")
            if kind == "distance":
                assert t["distance_m"] > 0
    assert R.wrap(["ĐOẠN ĐƯỜNG HAY XẢY RA TAI NẠN"]) == ["ĐOẠN ĐƯỜNG HAY", "XẢY RA TAI NẠN"]
    assert R.wrap(["CHỢ"]) == ["CHỢ"]


def test_plate_font_has_vietnamese_letters():
    fonts = [f for f in R.PLATE_FONTS if f.is_file()]
    if not fonts:
        pytest.skip("no plate font on this machine")
    assert R.plate_fonts() and all(R.has_vietnamese(f) for f in R.plate_fonts())


def test_plate_target_from_a_label():
    assert R.plate_target({"box": [1, 2, 3, 4], "kind": "time"}) is None             # not filled
    assert R.plate_target({"box": [1, 2, 3, 4]}) is None
    assert R.plate_target({"kind": "time", "text": "6h-22h", "time_windows": [{"start": "06:00", "end": "22:00"}],
                           "box": [0, 0, 1, 1]}) == {"kind": "time", "text": "6h-22h",
                                                     "time_windows": [{"start": "06:00", "end": "22:00"}]}
    assert R.plate_target({"kind": "exception", "vehicles": [{"class": "city_bus"}]}) == \
        {"kind": "exception", "vehicles": ["city_bus"]}
    assert R.plate_target({"kind": "text", "text": "ĐƯỜNG CỤT"}) == {"kind": "text", "text": "ĐƯỜNG CỤT"}


def rec(boxes, size=(640, 480)):
    return {"image_size": list(size), "boxes": boxes, "done": True}


def test_real_rows_rules(monkeypatch):
    import hashlib
    monkeypatch.setattr(R, "LANE_SPEED_IMAGE_SHA256", hashlib.sha256(b"img_lane").hexdigest())
    recs = {
        "img_a": rec([{"box": [10, 10, 60, 60], "code": "P.127", "value": "50", "unit": "km/h"},
                      {"box": [100, 10, 150, 60], "code": "P.106b", "value": 2.5, "unit": "t",
                       "plates": [{"box": [1, 1, 2, 2], "kind": "time", "text": "6h-22h",
                                   "time_windows": [{"start": "06:00", "end": "22:00"}]}]},
                      {"box": [200, 10, 250, 60], "code": "P.102",
                       "plates": [{"box": [1, 1, 2, 2], "unreadable": True, "kind": "time"}]},
                      {"box": [300, 10, 400, 60], "code": "I.414a", "guide_board": {"entries": []}},
                      {"box": [10, 100, 60, 150], "code": "P.102", "unreadable": True},
                      {"box": [100, 100, 160, 150], "code": "W.239a"}]),
        "img_lane": rec([{"box": [10, 10, 60, 60], "code": "P.127", "value": 80,
                                  "lanes": [{"lane": 1, "max_speed": 80}]}]),
    }
    rows, info = R.real_rows(recs, ({"img_a"}, {"img_lane"}))
    got = {r["label_code"]: r for r in rows}
    assert set(got) == {"P.127", "P.106b", "W.239a"}
    assert got["P.127"]["target"] == {"value": 50, "unit": "km/h", "plates": []}
    assert got["P.106b"]["target"]["plates"][0]["kind"] == "time" and got["P.106b"]["target"]["value"] == 2.5
    assert got["W.239a"]["target"] == {"value": None, "unit": None, "plates": []}
    assert info["skipped"]["unreadable plate (owner)"] == 1
    assert info["skipped"]["speeds per lane, one image (owner)"] == 1
    assert info["skipped"]["guide board (base model)"] == 1 and info["skipped"]["unreadable sign"] == 1
    assert all(r["split"] == "dev" for r in rows)
    assert got["P.127"]["crop_box"] == list(R.read_area([10, 10, 60, 60], 640, 480))


def test_real_split_is_round_2s_and_not_train_dev():
    import server as S
    if not (S.SETS["vlsp_train_clean"][1] / "boxes.jsonl").is_file():
        pytest.skip("labels not on this machine")
    recs, (dev, train) = R.load_real()
    assert (len(train), len(dev)) == (44, 26) and not dev & train
    train_dev = set(json.loads((ROOT / "data/splits/train_dev.json").read_text(encoding="utf-8")).get("images", []))
    assert not (dev | train) & train_dev
    assert (dev | train) <= set(S.set_images("vlsp_train_clean"))


def test_checkpoint_formula_fixed():
    good = {"json": 1.0, "value": 0.9, "plates": 0.6, "invented": 0.02}
    synth = {"json": 1.0, "value": 0.95, "plates": 0.8, "invented": 0.0}
    s = R.checkpoint_score(good, synth)
    assert s == {"score": round((0.9 + 0.6 + 0.95 + 0.8) / 4 - 0.01, 4), "eligible": True}
    inventive = {**good, "plates": 0.9, "invented": 0.10}
    assert R.checkpoint_score(inventive, synth)["eligible"] is False
    cps = [{"name": "a", "step": 1, "real": inventive, "synth": synth},
           {"name": "b", "step": 2, "real": good, "synth": synth},
           {"name": "c", "step": 3, "real": good, "synth": synth}]
    assert R.choose(cps)["name"] == "b"            # c ties b: the earlier wins
    assert (R.INVENT_CAP, R.JSON_FLOOR) == (0.05, 0.98)


def test_score_reply():
    t = {"value": 50, "unit": "km/h", "plates": []}
    assert R.score_reply({"value": 50, "plates": []}, t) == {"json": True, "value": True, "invented": False}
    assert R.score_reply({"value": "60", "plates": [{"kind": "text", "text": "X"}]}, t) == \
        {"json": True, "value": False, "invented": True}
    assert R.score_reply(None, t) == {"json": False, "value": False, "invented": False}
    tp = {"value": None, "unit": None, "plates": [{"kind": "text", "text": "CHỢ"}]}
    assert R.score_reply({"value": None, "plates": [{"kind": "text", "text": "chợ"}]}, tp)["plates"] is True


def test_samples_are_drawn_on_train_frames_only():
    if not (R.SY.YOLO_DIR / "index.jsonl").is_file():
        pytest.skip("Roboflow frames not on this machine")
    try:
        R.SY.figure_dir()
    except Exception:
        pytest.skip("law_db not on this machine")
    frames = R.SY.train_frames()
    assert all(f["split"] == "train" for f in frames)
    for k in range(6):
        s = R.make_sample(k, frames)
        assert s.background in {f["image"] for f in frames}
        assert set(s.target) == {"value", "unit", "plates"}
        assert bool(s.target["plates"]) == (R.has_plates(k, R.SEED) or s.under == "own_panel")
        assert (s.under == "plate") == (R.has_plates(k, R.SEED) and s.code != "P.127a")
        assert (s.target["value"] is None) == (s.code not in R.VALUE_SPEC)
        if s.target["value"] is not None:
            assert s.target["value"] in R.VALUES[s.code] and s.target["unit"] == R.UNITS[s.code]
        assert R.make_sample(k, frames).target == s.target         # same seed, same sample


# ---------------------------------------------------------------- additions (owner, 2026-12-31, after the preview)
def test_local_plates_are_a_quarter_and_label_kind_and_text_only():
    assert abs(sum(R.PLATE_KINDS.values()) - 1) < 1e-9 and R.PLATE_KINDS["local"] == R.LOCAL_SHARE == 0.25
    rng = random.Random(1)
    lines, t = R.plate_content("local", rng)
    assert set(t) == {"kind", "text"} and t["kind"] == "local" and t["text"] in R.LOCAL_PLATES
    from vqa.schemas import Plate
    for text in R.LOCAL_PLATES:
        Plate.model_validate({"kind": "local", "text": text})
    # two plates never share a kind; the kinds follow the weights
    rng = random.Random(7)
    picks = [R.plate_kinds(rng, 2) for _ in range(500)]
    assert all(a != b for a, b in picks)
    one = [R.plate_kinds(rng, 1)[0] for _ in range(4000)]
    assert 0.22 < one.count("local") / len(one) < 0.28


def test_no_synthetic_phrase_comes_from_train_dev():
    if not R.ROOT.joinpath("data/annotations/vlsp_boxes_v1/boxes.jsonl").is_file():
        pytest.skip("no train_dev labels here")
    texts = R.train_dev_texts()
    assert texts
    for p in R.LOCAL_PLATES + R.TEXT_PLATES + R.AD_WORDS:
        assert R.phrase_clash(p, texts) is None, p
    assert R.phrase_clash("PHỐ CÁT LINH ĐANG THI CÔNG", ["PHỐ CÁT LINH ĐANG THI CÔNG CẤM CÁC PHƯƠNG TIỆN"])  # the guard works


def test_value_codes_are_the_scene_value_codes_but_p107a():
    from vqa.kb import load_catalog
    from vqa.perception.direction_b import takes_value
    cat = load_catalog()
    value_codes = {c.code for c in cat.signs if takes_value(c.code, cat)}
    assert "P.127a" in R.VALUES and "P.107a" not in R.VALUES
    assert not takes_value("DP.134", cat) and not takes_value("R.307", cat)     # the scene keeps no number there
    # every value code has a figure here except P.107a (owner: left out) and R.412c (a lane board: base model)
    assert value_codes - set(R.VALUES) == {"P.107a", "R.412c"}
    assert set(R.VALUES) <= value_codes


def test_real_rows_are_repeated_in_train_only():
    assert R.REAL_TRAIN_REPEAT == 4
    assert R.TRAINING["checkpoints"] == 3


def test_scorer_equals_test3_plate_comparison():
    from eval import vlsp_test3 as T3
    import read_ft_scorer as S
    label = [{"kind": "time", "text": "6h-22h", "time_windows": [{"start": "06:00", "end": "22:00"}]},
             {"kind": "exception", "text": "TRỪ XE BUÝT", "vehicles": ["city_bus"]},
             {"kind": "local", "text": "CẤM ĐỖ XE NGÀY LẺ"}]
    replies = [
        {"plates": label},
        {"plates": label[:2]},
        {"plates": [{**label[0], "time_windows": [{"start": "6:00", "end": "22:00"}]}, *label[1:]]},
        {"plates": [label[0], {**label[1], "vehicles": [{"class": "city_bus"}]}, {"kind": "local", "text": "cấm đỗ xe ngày lẻ"}]},
        {"plates": [label[0], {**label[1], "vehicles": ["bus_xyz"]}, label[2]]},
        {"plates": [label[0], label[1], {"kind": "local"}]},
        {"plates": "none"}, {}, None,
        {"plates": [{"kind": "distance", "text": "100 m", "distance_m": "100"}]},
    ]
    for r in replies:
        for lab in (label, label[:1], [{"kind": "distance", "distance_m": 100}]):
            assert S.plates_right(lab, S.read_plates(r)) == T3.plates_right(lab, T3.read_plates(r))
    from vqa.perception.direction_b import parse_read
    for t in ['{"value": 5}', '<think>x</think>```json\n{"a": 1}\n```', "no", '[1]', '{"bad": ']:
        assert S.parse_read(t) == parse_read(t)


def test_pack_estimate_is_under_six_hours_for_the_planned_set():
    sizes = [(120, 280)] * 100
    e = R.estimate(sizes, len(R.prompt_for("P.127")), 60, R.N_TRAIN + R.REAL_TRAIN_REPEAT * 57, R.N_DEV + 70)
    assert e["steps"] % R.TRAINING["checkpoints"] == 0
    assert e["total_hours"] < 6


def test_p127a_carries_its_time_panel_as_a_time_plate():
    if not (SY_FIG := R.SY.figure_dir()).is_dir():
        pytest.skip("no law_db here")
    rng = random.Random(3)
    for _ in range(200):
        code, sign, value, own = R.choose_sign(rng)
        if code == "P.127a":
            assert value in R.SY.NIGHT_SPEEDS and len(own) == 1 and own[0]["kind"] == "time"
            from vqa.schemas import Plate
            Plate.model_validate(own[0])
            return
    pytest.fail("no P.127a in 200 draws")


def test_every_template_cuts_as_declared():
    try:
        if not R.SY.figure_dir().is_dir():
            pytest.skip("law_db not on this machine")
    except Exception:                  # no annotate_boxes server module or no dataset path
        pytest.skip("law_db not on this machine")
    for _, fig, i, of in R.PLAIN:
        R.cut(fig, i, of)
    for t in R.VALUE_SPEC.values():
        R.cut(t.figure, t.index, t.of)


def test_a_label_plate_that_does_not_validate_leaves_the_sign_out():
    recs = {"train_x": {"image_size": [640, 480], "boxes": [
        {"code": "P.124b", "box": [100, 100, 160, 160],
         "plates": [{"kind": "time", "text": "10\"00-12:00", "time_windows": [{"start": "10\"00", "end": "12:00"}]}]},
        {"code": "P.124b", "box": [300, 100, 360, 160],
         "plates": [{"kind": "time", "text": "10:00-12:00", "time_windows": [{"start": "10:00", "end": "12:00"}]}]}]}}
    rows, info = R.real_rows(recs, (set(), {"train_x"}))
    assert [r["id"] for r in rows] == ["train_x_2"] and info["invalid_label_plates"] == ["train_x #1 P.124b"]
