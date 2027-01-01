"""eval/vlsp_test3.py: the pure parts (no dataset image, no label file, no model)."""

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "eval"))
sys.path.insert(0, str(ROOT / "tools" / "annotate_boxes"))

pytest.importorskip("PIL")
from eval import vlsp_test3 as T3  # noqa: E402


def det(boxes_by_image):
    return {"images": sorted(boxes_by_image), "weights_sha256": T3.WEIGHTS_SHA256, "conf": T3.CONF, "imgsz": 640,
            "detections": {i: [{"box": b, "score": s} for b, s in v] for i, v in boxes_by_image.items()}}


def test_threshold_and_weights_fixed():
    assert T3.CONF == 0.25
    manifest = (ROOT / "models/yolo26m_roboflow_sign_v2.yaml").read_text(encoding="utf-8")
    assert T3.WEIGHTS_SHA256 in manifest


def test_rows_are_opaque_and_index_has_no_answer():
    d = det({"train_0_2": [([10, 10, 50, 60], 0.9), ([0, 0, 20, 20], 0.3)], "train_0_4": [([5, 5, 100, 90], 0.5)]})
    rows = T3.rows_of(d)
    assert [r["id"] for r in rows] == ["d001", "d002", "d003"]
    assert [r["small"] for r in rows] == [False, True, False]
    index = T3.make_index(rows, d)
    assert T3.check_index(index) == []
    assert all(set(b) == set(T3.BOX_FIELDS) for b in index["boxes"])
    bad = json.loads(json.dumps(index))
    bad["boxes"][0]["code"] = "P.102"
    assert T3.check_index(bad)
    bad = json.loads(json.dumps(index))
    bad["what"] += " P.127"
    assert T3.check_index(bad)


def test_crop_rule_is_test1s():
    import inspect
    src = inspect.getsource(T3.cut_crops)
    assert "T1.crop_area" in src and "T1.JPEG_QUALITY" in src and "read_area" in src


def test_read_area_reaches_below_and_is_clipped():
    assert T3.read_area([100, 100, 200, 140], 1000, 1000) == (85, 96, 215, 188)
    assert T3.read_area([0, 0, 100, 100], 120, 150) == (0, 0, 115, 150)


def test_right_answer():
    codes82 = {"P.102", "R.420"}
    assert T3.right_answer({"code": "P.102", "unreadable": False}, codes82) == "P.102"
    assert T3.right_answer({"code": "R.306", "unreadable": False}, codes82) == T3.OTHER
    assert T3.right_answer({"code": "", "unreadable": True}, codes82) == T3.OTHER
    assert T3.right_answer({"code": "P.102", "unreadable": True}, codes82) == T3.OTHER
    assert T3.right_answer({"code": "NOT_IN_CATALOG", "unreadable": False}, codes82) == T3.OTHER


def test_severity():
    from vqa.kb import load_catalog
    cat = load_catalog()
    assert T3.severity("P.102", None, cat) == "mất mã"
    assert T3.severity("P.102", T3.OTHER, cat) == "mất mã"
    assert T3.severity("P.102", "P.127", cat) == "nguy hiểm"     # a ban
    assert T3.severity("P.102", "I.408", cat) == "nguy hiểm"     # permits parking
    assert T3.severity("P.102", "W.207a", cat) == "nhẹ"          # warning: advice only
    assert T3.severity("P.102", "S.505a", cat) == "nhẹ"          # plate / not a rule row


def test_plates_right_compares_kind_and_key_field():
    from vqa.schemas import Plate
    lab = [{"kind": "distance", "distance_m": 300}, {"kind": "text", "text": "Đường cong nguy hiểm"}]
    good = [Plate(kind="distance", distance_m=300.0), Plate(kind="text", text="ĐƯỜNG CONG  NGUY HIỂM.")]
    assert T3.plates_right(lab, good)
    assert not T3.plates_right(lab, [Plate(kind="distance", distance_m=500.0), good[1]])
    assert not T3.plates_right(lab, good[:1])
    assert not T3.plates_right(lab, good + [Plate(kind="exception", vehicles=[{"class": "city_bus"}])])
    assert T3.plates_right([{"kind": "exception", "vehicles": [{"class": "city_bus"}]}],
                           T3.read_plates({"plates": [{"kind": "exception", "vehicles": ["city_bus"]}]}))
    assert T3.read_plates({"plates": [{"kind": "bogus"}, "x"]}) == []
    assert T3.read_plates(None) == []


def test_criteria_fixed():
    assert T3.CRITERIA == {"value_share": 0.90, "plates_right": 5, "plates_of": 7, "json_share": 0.95}
    status = (ROOT / "docs/status.md").read_text(encoding="utf-8")
    assert "criteria for the base model's reading, fixed before the run" in status
    assert "judged **on the signs YOLO found**" in status


def test_evaluate_lost_at_yolo_and_qwen_and_extras():
    gts = {"train_0_2": {"signs": [{"box": [10, 10, 50, 50], "unreadable": False, "code": "P.102", "kind": "in55"},
                                   {"box": [100, 100, 140, 140], "unreadable": False, "code": "R.306", "kind": "other"},
                                   {"box": [200, 200, 240, 240], "unreadable": False, "code": "P.127", "kind": "in55"}],
                         "ignore": [[300, 300, 340, 320]], "size": (400, 400)}}
    d = det({"train_0_2": [([11, 11, 50, 50], 0.9), ([101, 100, 140, 141], 0.8), ([300, 300, 340, 320], 0.7),
                           ([0, 350, 30, 390], 0.6)]})
    rows = T3.rows_of(d)
    preds = {"d001": {"pred": "P.102"}, "d002": {"pred": "P.127"}, "d003": {"pred": T3.OTHER}, "d004": {"pred": "P.102"}}
    gts["train_0_2"]["signs"][2]["code"] = "P.127"
    from vqa.kb import load_catalog
    res = T3.evaluate(d, rows, preds, gts, {"P.102", "P.127"}, load_catalog())
    assert (res["signs"], res["found"], res["right"]) == (3, 2, 1)
    assert (res["lost_at_yolo"], res["lost_at_qwen"]) == (1, 1)
    assert res["qwen_wrong_by_severity"] == {"nguy hiểm": 1}           # R.306 read as P.127
    assert res["extra"]["boxes"] == 1 and res["extra"]["answers"] == {"mã": 1}
    assert res["on_ignored_boxes"] == {"boxes": 1, "answers": {"OTHER": 1}}
    assert {x["what"] for x in res["dangerous"]} == {"biển thật, sai mã", "khung thừa, gán mã"}
    # content: the speed sign P.127 (third label) was missed by YOLO; P.102 has a plate the reading gets right
    labels = {"train_0_2": [{"code": "P.102", "plates": [{"kind": "time", "time_windows": [{"start": "06:00", "end": "22:00"}]}]},
                            {"code": "R.306", "value": "30"},
                            {"code": "P.127", "value": "50"}]}
    reads = {"d001": json.dumps({"kind": "sign", "shape": "circle", "border": "none", "background": "red",
                                 "plates": [{"kind": "time", "time_windows": [{"start": "06:00", "end": "22:00"}]}]}),
             "d002": json.dumps({"kind": "sign", "value": 40}), "d003": "not json",
             "d004": json.dumps({"kind": "none", "plates": [{"kind": "exception", "vehicles": ["truck"]}]})}
    c = T3.evaluate_content(res["per_sign"], res["extras"], labels, reads, rows, preds, load_catalog(), {"train_0_2": (400, 400)})
    assert c["criteria"]["json"]["valid"] == 3 and c["criteria"]["json"]["replies"] == 4
    assert (c["value"]["right"], c["value"]["WRONG"], c["value"]["missed_by_yolo"]) == (0, 1, 1)
    assert c["plates"]["right"] == 1 and c["criteria"]["plates"]["pass"]          # 1 of 1 found (>= 5/7)
    assert c["criteria"]["value"]["of_found"] == 1 and not c["criteria"]["value"]["pass"]   # P.127 missed by YOLO: not counted
    assert c["criteria"]["value"]["all_signs"] == {"right": 0, "of": 2, "missed_by_yolo": 1}
    assert c["plates"]["invented_kinds"] == {"exception": 1}
    # R.306 named P.127 keeps the read 40 (P.127 takes a number), not the sign's 30; the extra box keeps a truck plate
    assert {d["what"] for d in c["dangerous"]} == {"số sai được giữ trong scene", "biển phụ không có thật được giữ trong scene"}
    assert c["kind"]["extra_boxes"] == 1 and c["kind"]["extra_read_as_none"] == 1


def test_notebook_reuses_round2_cells_and_has_no_labels():
    r2 = json.loads(T3.NOTEBOOK_R2.read_text(encoding="utf-8"))
    meta = {"question": "Q", "codes": [f"P.{100 + i}" for i in range(82)]}
    nb = T3.notebook(meta, "a" * 64, r2, 148)
    src = ["".join(c["source"]) for c in nb["cells"]]
    r2src = ["".join(c["source"]) for c in r2["cells"]]
    assert src[2] == r2src[2] and src[4] == r2src[4] and src[5] == r2src[5] and src[8] == r2src[8]
    code = "\n".join(src[1:])
    assert "N_BOXES = 148" in code and 'predict("base")' not in code
    # reading runs before the adapter is attached (adapter off), codes after it
    assert src.index(src[7]) < src.index(src[8]) < src.index(src[9])
    assert "read_all()" in src[7] and "lora_" in src[7] and "predict()" in src[9]
    assert "READ_PROMPT_SHA256" in src[1] and "read_crop" in src[3]
    assert 'b["code"]' not in code and "index[\"labels\"]" not in code
    assert "assert not images" in code


def test_notebook_file_matches_generator_when_built():
    path = T3.NOTEBOOK
    index_path = T3.RUN / "index.json"
    if not (path.exists() and index_path.exists() and T3.T1R2.META2.exists()):
        pytest.skip("Test 3 not packed on this machine")
    n = json.loads(index_path.read_text(encoding="utf-8"))["count"]
    nb = T3.notebook(T3.T1R2.load_meta2(), T3.T1R2.adapter_sha_from_manifest(),
                     json.loads(T3.NOTEBOOK_R2.read_text(encoding="utf-8")), n)
    assert json.loads(path.read_text(encoding="utf-8")) == nb


def test_profile_b2_writes_its_own_outputs():
    assert T3.output_paths("b1", False) == (T3.SCENES, T3.SUMMARY)
    assert T3.output_paths("b1", True) == (T3.SCENES_FT, T3.SUMMARY_FT)
    assert T3.output_paths("b2", False) == (T3.SCENES_B2, T3.SUMMARY_B2)
    b2ft = T3.output_paths("b2", True)
    assert len({T3.SCENES, T3.SCENES_FT, T3.SCENES_B2, b2ft[0]}) == 4
    assert len({T3.SUMMARY, T3.SUMMARY_FT, T3.SUMMARY_B2, b2ft[1]}) == 4
    ad = T3.output_paths("b2", True, "adapter")                          # plates_source adapter: its own outputs
    assert ad[0].name == "scenes_b2_readft_plates_adapter" and ad[1].name == "vlsp_test3_b2_readft_plates_adapter.json"
    assert T3.output_paths("b2", True, "all") == b2ft


def test_profile_b2_scene_numbers_follow_the_kept_boxes():
    """Under b2 the rows are filtered before evaluation, so scene sign s{k} is the k-th kept box."""
    from vqa.kb import load_catalog
    d = det({"train_0_2": [([10, 10, 50, 50], 0.9), ([0, 350, 12, 362], 0.6), ([200, 200, 240, 240], 0.8)]})
    from vqa.perception import direction_b as DB
    rows = [r for r in T3.rows_of(d) if DB.keep_box(list(map(float, r["box"])), "b2")]
    assert [r["id"] for r in rows] == ["d001", "d003"]
    preds = {"d001": {"pred": "P.102"}, "d003": {"pred": "P.127"}}
    gts = {"train_0_2": {"signs": [{"box": [10, 10, 50, 50], "unreadable": False, "code": "P.102", "kind": "in55"},
                                   {"box": [200, 200, 240, 240], "unreadable": False, "code": "P.127", "kind": "in55"}],
                         "ignore": [], "size": (400, 400)}}
    cat = load_catalog()
    res = T3.evaluate(d, rows, preds, gts, {"P.102", "P.127"}, cat)
    assert (res["found"], res["right"], res["extra"]["boxes"]) == (2, 2, 0)
    labels = {"train_0_2": [{"code": "P.102"}, {"code": "P.127", "value": "50"}]}
    reads = {"d001": json.dumps({"kind": "sign"}), "d003": json.dumps({"kind": "sign", "value": 50})}
    c = T3.evaluate_content(res["per_sign"], res["extras"], labels, reads, rows, preds, cat, {"train_0_2": (400, 400)},
                            profile="b2")
    assert c["value"]["right"] == 1 and c["value"]["WRONG"] == 0
