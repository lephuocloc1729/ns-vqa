"""finetune/extra_boxes.py: filtering and grouping the candidates, the review records and the probe
figures. Hand-made detections; no model runs and no image is opened."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "finetune"))

import extra_boxes as X  # noqa: E402

BOARD, LANE, BILL = X.BOARD_PROMPTS[0], "lane direction sign board", "advertising billboard"


def _d(box, score, prompt=BOARD):
    return {"box": list(box), "score": score, "prompt": prompt}


def test_board_candidates_keep_board_prompts_above_the_threshold_off_existing_boxes():
    existing = [[100, 100, 200, 200]]
    dets = [_d((100, 100, 200, 200), 0.9),             # the existing box again: dropped
            _d((110, 110, 220, 210), 0.8),             # IoU with it ~0.6: dropped
            _d((150, 150, 260, 260), 0.8),             # IoU ~0.15: kept
            _d((400, 50, 600, 150), 0.04),             # below the threshold
            _d((400, 300, 600, 400), 0.5, "vehicle"),  # not a board prompt
            _d((700, 300, 705, 340), 0.9),             # 5 px wide: too small
            _d((800, 50, 900, 120), 0.6, LANE)]
    out = X.board_candidates(dets, existing, conf=0.1)
    assert [c["box"] for c in out] == [[150, 150, 260, 260], [800, 50, 900, 120]]
    assert [c["lane"] for c in out] == [False, True] and {c["kind"] for c in out} == {"board"}


def test_keep_iou_is_strictly_below_point_three():
    existing = [[0, 0, 100, 100]]
    at = X.board_candidates([_d((0, 0, 100, 30), 0.9)], existing, 0.1)          # IoU 0.30 exactly
    below = X.board_candidates([_d((0, 0, 100, 29), 0.9)], existing, 0.1)
    assert at == [] and len(below) == 1


def test_prompts_for_one_board_merge_and_a_stronger_overlapping_distractor_removes_it():
    dets = [_d((10, 10, 110, 60), 0.5), _d((12, 11, 112, 61), 0.4, LANE),       # one board, two prompts
            _d((300, 10, 400, 60), 0.3), _d((300, 10, 402, 61), 0.7, BILL)]      # a billboard scored higher
    assert [c["box"] for c in X.board_candidates(dets, [], 0.1)] == [[10, 10, 110, 60]]
    assert len(X.board_candidates(dets, [], 0.1, use_distractors=False)) == 2


def test_sign_candidates_and_signs_inside_a_board_candidate():
    existing = [[0, 0, 40, 40]]
    dets = [{"box": [1, 1, 40, 40], "score": 0.9}, {"box": [200, 200, 230, 230], "score": 0.25},
            {"box": [300, 300, 330, 330], "score": 0.15}, {"box": [500, 10, 600, 60], "score": 0.5}]
    s = X.sign_candidates(dets, existing, conf=0.2)
    assert sorted(c["box"] for c in s) == [[200, 200, 230, 230], [500, 10, 600, 60]]
    boards = [{"box": [498, 8, 602, 62]}]
    assert [c["box"] for c in X.drop_signs_inside_boards(s, boards)] == [[200, 200, 230, 230]]


def _c(image, box, kind="board", video="IMG_1-MOV"):
    return {"id": X.candidate_id(image, kind, box), "image": image, "video": video, "kind": kind, "box": box,
            "width": 1280}


def test_groups_follow_one_board_along_a_video_and_split_on_gaps_place_kind_and_video():
    f = lambda n: f"IMG_1-MOV_out{n:04d}_png_rf_x__frame"                         # noqa: E731
    a = [_c(f(10), [100, 100, 200, 160]), _c(f(14), [110, 100, 215, 165]), _c(f(20), [130, 95, 240, 170])]
    far_in_time = _c(f(60), [130, 95, 240, 170])
    elsewhere = _c(f(15), [900, 500, 1000, 560])
    sign = _c(f(14), [112, 100, 214, 165], kind="sign")
    other_video = _c("IMG_2-MOV_out0012_png_rf_y__frame", [100, 100, 200, 160], video="IMG_2-MOV")
    lone = _c("image_101_jpg_rf_z__frame", [100, 100, 200, 160], video="image_101")
    groups = X.group(a + [far_in_time, elsewhere, sign, other_video, lone])
    ids = sorted(sorted(c["id"] for c in g) for g in groups)
    assert sorted(c["id"] for c in a) in ids
    assert len(groups) == 6 and sum(map(len, groups)) == 8


def test_candidate_ids_are_stable_and_carry_the_box():
    assert X.candidate_id("f", "board", [10.4, 20.6, 30, 40]) == "f#board:10,21,30,40"


def test_build_candidates_covers_only_frames_with_detections_and_has_no_duplicate_ids():
    fr = [{"id": "a__frame", "video": "v", "split": "train", "size": [1280, 720], "boxes": [[0, 0, 10, 10]]},
          {"id": "b__frame", "video": "v", "split": "dev", "size": [1280, 720], "boxes": []}]
    cands, groups = X.build_candidates(fr, {"a__frame": [_d((100, 100, 200, 150), 0.5)]},
                                       {"a__frame": [{"box": [400, 400, 430, 430], "score": 0.3}]}, 0.1, 0.2)
    assert {c["image"] for c in cands} == {"a__frame"} and len({c["id"] for c in cands}) == 2
    assert sorted(c["kind"] for c in cands) == ["board", "sign"] and sum(map(len, groups)) == 2


def test_a_review_record_holds_ids_box_kind_and_verdict_only_clipped_to_the_frame(tmp_path):
    c = _c("a__frame", [100, 100, 200, 150])
    c["size"] = [1280, 720]
    cands = {c["id"]: c}
    r = X.clean_result({"candidate": c["id"], "verdict": "yes", "box": [-5, 90, 210, 800], "note": "x"}, cands)
    assert r == {"candidate": c["id"], "image": "a__frame", "box": [0.0, 90.0, 210.0, 720.0], "kind": "board",
                 "verdict": "yes", "by": "group"}
    assert X.clean_result({"candidate": c["id"], "verdict": "no", "by": "tile"}, cands)["by"] == "tile"
    assert X.clean_result({"candidate": c["id"], "verdict": "no", "kind": "sign"}, cands)["box"] == [100, 100, 200, 150]
    for bad in ({"candidate": "zz", "verdict": "yes"}, {"candidate": c["id"], "verdict": "maybe"},
                {"candidate": c["id"], "verdict": "yes", "kind": "car"},
                {"candidate": c["id"], "verdict": "yes", "box": [5, 5, 6, 6]},
                {"candidate": c["id"], "verdict": "yes", "by": "robot"}):
        with pytest.raises(ValueError):
            X.clean_result(bad, cands)
    f = tmp_path / "extra.jsonl"
    X.append(r, f)
    X.append({**r, "verdict": "no"}, f)
    assert len(f.read_text(encoding="utf-8").splitlines()) == 2 and X.latest_results(f)[c["id"]]["verdict"] == "no"


def test_the_results_file_is_appended_and_the_page_is_local():
    src = Path(X.__file__).read_text(encoding="utf-8")
    assert 'path.open("a"' in src and "RESULTS.write_text" not in src and X.HOST == "127.0.0.1"
    assert X.RESULTS.name == "roboflow_extra_boxes_v1.jsonl"
    assert "anthropic" not in src.lower() and "claude" not in src.lower().replace("no claude call", "")


def test_probe_metrics_and_the_reviewed_figures():
    dets = {"y1": [_d((0, 0, 50, 50), 0.3)], "y2": [_d((0, 0, 50, 50), 0.08)],
            "n1": [_d((0, 0, 50, 50), 0.2), _d((100, 100, 150, 150), 0.12)], "n2": []}
    sets = {"unboxed_board": ["y1", "y2"], "none": ["n1", "n2"]}
    m = {r["conf"]: r for r in X.probe_metrics(dets, {k: [] for k in dets}, sets, confs=(0.05, 0.1, 0.25))}
    assert (m[0.05]["board_frames_with_candidate"], m[0.05]["extra_on_none_frames"]) == (2, 2)
    assert (m[0.1]["board_frames_with_candidate"], m[0.1]["extra_on_none_frames"]) == (1, 2)
    assert (m[0.25]["board_frames_with_candidate"], m[0.25]["none_frames_with_candidate"]) == (1, 0)
    cands = [{"id": "c1", "image": "y1", "kind": "board", "score": 0.3},
             {"id": "c2", "image": "y2", "kind": "board", "score": 0.08},
             {"id": "c3", "image": "n1", "kind": "board", "score": 0.2}]
    t = {r["conf"]: r for r in X.probe_truth(cands, {"c1": {"verdict": "yes"}, "c2": {"verdict": "yes"},
                                                     "c3": {"verdict": "no"}}, sets, confs=(0.05, 0.25))}
    assert t[0.05] | {} == {**t[0.05], "accepted": 2, "reviewed": 3, "precision": 0.667,
                            "board_frames_with_accepted_board": 2, "none_frames_with_accepted_board": 0}
    assert t[0.25]["accepted"] == 1 and t[0.25]["board_frames_with_accepted_board"] == 1


def test_the_60_audit_frames_are_every_board_frame_and_30_none_frames_fixed_by_the_seed(tmp_path):
    a = tmp_path / "audit.jsonl"
    rows = [{"image": f"y{i}", "choice": "unboxed_board"} for i in range(3)] + \
           [{"image": f"n{i}", "choice": "none"} for i in range(50)] + [{"image": "y0", "choice": "none"}]
    a.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    s = X.audit_frames(a, n_none=30)
    assert s["unboxed_board"] == ["y1", "y2"] and len(s["none"]) == 30          # the last line wins for y0
    assert X.audit_frames(a, n_none=30) == s


def _f(n, video="IMG_1-MOV"):
    return f"{video}_out{n:04d}_png_rf_x__frame"


def test_a_track_follows_one_object_and_two_boards_side_by_side_stay_two_tracks():
    left = [_c(_f(n), [100 + 5 * k, 100, 200 + 6 * k, 160]) for k, n in enumerate((10, 13, 17, 22))]
    right = [_c(_f(n), [230 + 5 * k, 100, 330 + 6 * k, 160]) for k, n in enumerate((10, 13, 17, 22))]
    ts = X.tracks(left + right)
    assert sorted(sorted(c["id"] for c in t) for t in ts) == sorted([sorted(c["id"] for c in left),
                                                                     sorted(c["id"] for c in right)])
    assert all(len({c["image"] for c in t}) == len(t) for t in ts)          # one candidate per frame per track


def test_groups_come_dev_first_with_their_split_and_kind():
    cs = [{**_c(_f(5, "B-MOV"), [0, 0, 50, 50], video="B-MOV"), "split": "train"},
          {**_c(_f(9, "A-MOV"), [0, 0, 50, 50], kind="sign", video="A-MOV"), "split": "train"},
          {**_c(_f(3, "Z-MOV"), [0, 0, 50, 50], video="Z-MOV"), "split": "dev"}]
    gs = X.ordered_groups(cs)
    assert [(g["split"], g["video"], g["kind"]) for g in gs] == [("dev", "Z-MOV", "board"), ("train", "A-MOV", "sign"),
                                                                ("train", "B-MOV", "board")]


def test_a_decision_carries_over_to_a_new_candidate_on_the_same_box():
    old = X.candidate_id("f__frame", "board", [100, 100, 200, 150])
    new = [{"id": X.candidate_id("f__frame", "board", [101.4, 100.6, 201.4, 150.3]), "image": "f__frame",
            "kind": "board", "box": [101.4, 100.6, 201.4, 150.3]},
           {"id": X.candidate_id("f__frame", "sign", [100, 100, 200, 150]), "image": "f__frame", "kind": "sign",
            "box": [100, 100, 200, 150]},
           {"id": X.candidate_id("f__frame", "board", [300, 100, 400, 150]), "image": "f__frame", "kind": "board",
            "box": [300, 100, 400, 150]}]
    assert X.carry_over(new, {old: {"verdict": "yes"}}) == 1
    assert new[0]["id"] == old and new[1]["id"] != old and new[2]["id"] != old
    assert X.box_of_id(old) == ("f__frame", "board", [100.0, 100.0, 200.0, 150.0])


def test_the_figures_count_candidates_groups_and_review_time_per_split_and_kind():
    cs = [{**_c(_f(n), [100, 100, 200, 160]), "split": "dev"} for n in (1, 3)] + \
         [{**_c(_f(n, "T-MOV"), [10, 10, 30, 30], kind="sign", video="T-MOV"), "split": "train"} for n in (1, 40)]
    groups = [g["ids"] for g in X.ordered_groups(cs)]
    fr = [{"split": "dev"}] * 5 + [{"split": "train"}] * 7
    f = X.candidate_figures(cs, groups, {cs[0]["id"]: {"verdict": "yes"}}, fr, sec_per_candidate=3600, sec_per_group=3600)
    assert f["dev_board"] == {"candidates": 2, "groups": 1, "already_decided": 1, "frames_with_candidate": 2,
                              "frames": 5, "review_hours_by_candidate": 1.0, "review_hours_by_group": 1.0}
    assert f["train_sign"]["groups"] == 2 and f["train_board"]["candidates"] == 0


def test_the_page_never_overwrites_a_saved_decision_and_asks_before_leaving_an_open_group():
    page = (Path(X.__file__).with_name("extra_boxes_page.html")).read_text(encoding="utf-8")
    assert "const keeps = id => !!ST[id];" in page and "else if (keeps(id)) continue;" in page
    assert "confirm(" in page and 'if (ask && !leaveOk()) return;' in page
    assert 'by: "tile"' in page and 'by: edited ? "edit" : "tile"' in page and 'by: "group"' in page
    assert 'id="fsplit"' in page and 'id="fkind"' in page
