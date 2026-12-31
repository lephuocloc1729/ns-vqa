"""eval/score_detection.py (Test 2, detection): matching and counting, on hand-made boxes. No
model runs and no image is read."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

pytest.importorskip("yaml")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "eval"))

import score_detection as SD  # noqa: E402


def _gt(signs, ignore=(), size=(400, 300), unreadable=()):
    return {"signs": [{"box": list(b), "unreadable": k in unreadable} for k, b in enumerate(signs)],
            "ignore": [list(b) for b in ignore], "size": size}


def _p(box, score):
    return {"box": list(box), "score": score, "label": "x"}


def test_iou():
    assert SD.iou([0, 0, 10, 10], [0, 0, 10, 10]) == 1
    assert SD.iou([0, 0, 10, 10], [10, 10, 20, 20]) == 0
    assert SD.iou([0, 0, 10, 10], [5, 0, 15, 10]) == pytest.approx(50 / 150)


def test_a_detection_finds_one_sign_at_iou_half_and_the_rest_are_extra():
    gt = _gt([(0, 0, 100, 100), (200, 0, 300, 100)])
    preds = [_p((0, 0, 100, 100), 0.9), _p((5, 5, 100, 100), 0.8),     # a second hit on sign 1: extra
             _p((260, 0, 360, 100), 0.7)]                               # IoU 0.25 with sign 2: extra
    m = SD.match(gt, preds, conf=0.1)
    assert m["found"] == [True, False] and len(m["extra"]) == 2


def test_below_the_threshold_a_detection_does_not_count():
    gt = _gt([(0, 0, 100, 100)])
    assert SD.match(gt, [_p((0, 0, 100, 100), 0.2)], conf=0.25)["found"] == [False]


def test_a_detection_on_an_ignored_box_is_neither_found_nor_extra():
    gt = _gt([(0, 0, 100, 100)], ignore=[(200, 0, 300, 50)])
    m = SD.match(gt, [_p((200, 0, 300, 50), 0.9)], conf=0.1)
    assert m == {"found": [False], "extra": [], "ignored": 1}


def test_ground_truth_skips_local_notices_and_plates_and_keeps_unreadable_signs():
    rec = {"image_size": [400, 300], "boxes": [
        {"box": [0, 0, 50, 50], "code": "P.127", "unreadable": False,
         "plates": [{"box": [0, 55, 50, 70], "kind": "time"}]},
        {"box": [100, 0, 150, 50], "code": "UNKNOWN", "unreadable": True},
        {"box": [200, 0, 300, 80], "code": "NOT_IN_CATALOG", "local_notice": "CẤM ĐỖ XE"},
        {"box": [300, 0, 350, 50], "code": "NOT_IN_CATALOG"}]}       # no text: an unknown sign, scored
    gt = SD.ground_truth(rec)
    assert [s["box"] for s in gt["signs"]] == [[0, 0, 50, 50], [100, 0, 150, 50], [300, 0, 350, 50]]
    assert [s["unreadable"] for s in gt["signs"]] == [False, True, False]
    assert gt["ignore"] == [[0, 55, 50, 70], [200, 0, 300, 80]]
    assert SD.ground_truth({**rec, "no_signs": True})["signs"] == []


def test_records_are_train_dev_pass_one_done_and_the_latest_or_the_annotator_asked():
    latest = {("a", "An"): {"image_id": "a", "annotator": "An", "done": True, "saved_at": "2026-12-22T10:00"},
              ("a", "Bình"): {"image_id": "a", "annotator": "Bình", "done": True, "saved_at": "2026-12-22T11:00"},
              ("b", "An"): {"image_id": "b", "annotator": "An", "done": False, "saved_at": "2026-12-22T12:00"},
              ("public_0", "An"): {"image_id": "public_0", "annotator": "An", "done": True, "saved_at": "x"}}
    got = SD.choose_records(latest, {"a", "b"})
    assert list(got) == ["a"] and got["a"]["annotator"] == "Bình"
    assert SD.choose_records(latest, {"a", "b"}, "An")["a"]["annotator"] == "An"


def test_dedupe_merges_one_sign_read_as_two_classes():
    preds = [_p((0, 0, 100, 100), 0.6), _p((2, 2, 100, 100), 0.9), _p((300, 0, 350, 50), 0.5)]
    kept = SD.dedupe(preds)
    assert [p["score"] for p in kept] == [0.9, 0.5]


def test_score_counts_recall_extras_empty_images_and_sizes():
    gts = {"near": _gt([(0, 0, 300, 250)], size=(400, 300)),                  # 0.75 of the image
           "far": _gt([(0, 0, 10, 10), (50, 0, 80, 30)], size=(1000, 600), unreadable=(0,)),
           "none": _gt([], size=(400, 300))}
    preds = {"near": [_p((0, 0, 300, 250), 0.9)],
             "far": [_p((500, 500, 600, 600), 0.9)],
             "none": [_p((0, 0, 10, 10), 0.3), _p((50, 50, 60, 60), 0.1)]}
    s = SD.score(gts, preds, conf=0.25)
    assert (s["signs"], s["found"], s["recall"]) == (3, 1, round(1 / 3, 4))
    assert s["extra"] == 2                                  # one on "far", one on "none" (0.1 < 0.25)
    assert s["images_with_signs"] == 2 and s["none_found"] == ["far"]
    assert s["unreadable_signs"] == {"found": 0, "of": 1, "recall": 0.0}
    assert s["by_share_of_image"] == {"0-0.05": {"found": 0, "of": 2, "recall": 0.0},
                                      "0.4+": {"found": 1, "of": 1, "recall": 1.0}}
    assert s["by_long_side_px"]["256+"] == {"found": 1, "of": 1, "recall": 1.0}


def test_kind_sorts_codes_into_the_classifier_list_guide_boards_lane_boards_and_others():
    c55 = {"P.127", "I.409"}
    assert [SD.kind(c, c55) for c in ("P.127", "I.409", "I.414a", "IE.452", "R.411", "R.412f", "R.415a",
                                      "R.306", "R.420", "", "NOT_IN_CATALOG")] == \
        ["in55", "in55", "guide", "guide", "lane", "lane", "lane", "other", "other", "no_code", "no_code"]


def test_score_splits_recall_by_kind_and_lists_each_missed_sign_with_its_size_and_code():
    gt = _gt([(0, 0, 40, 20), (200, 0, 300, 100)], size=(400, 300), unreadable=(1,))
    gt["signs"][0].update(code="R.306", kind="other")
    gt["signs"][1].update(code="P.127", kind="in55")
    s = SD.score({"a": gt}, {"a": [_p((200, 0, 300, 100), 0.9)]}, 0.25)
    assert s["by_kind"]["in55"] == {"found": 1, "of": 1, "recall": 1.0}
    assert s["by_kind"]["other"] == {"found": 0, "of": 1, "recall": 0.0}
    assert s["unreadable_signs"] == {"found": 1, "of": 1, "recall": 1.0}
    assert s["missed"] == [{"image": "a", "code": "R.306", "unreadable": False, "w": 40, "h": 20, "share": 0.1}]


def test_ground_truth_gives_each_sign_its_code_and_kind():
    rec = {"image_size": [400, 300], "boxes": [{"box": [0, 0, 10, 10], "code": "I.414a"},
                                                {"box": [20, 0, 30, 10], "code": "P.127", "unreadable": True}]}
    g = SD.ground_truth(rec, {"P.127"})
    assert [(s["code"], s["kind"], s["unreadable"]) for s in g["signs"]] == \
        [("I.414a", "guide", False), ("P.127", "in55", True)]
