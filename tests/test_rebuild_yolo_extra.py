"""finetune/rebuild_yolo_extra.py: which boxes are added and which train frames leave, on hand-made
candidates and decisions. No image is read and nothing is written."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "finetune"))

import rebuild_yolo_extra as R  # noqa: E402


def _c(image, kind, box):
    return {"id": R.X.candidate_id(image, kind, box), "image": image, "kind": kind, "box": box}


def _yes(c, box=None, verdict="yes"):
    return {c["id"]: {"candidate": c["id"], "image": c["image"], "box": box or c["box"], "kind": c["kind"],
                      "verdict": verdict}}


SPLIT = {"t1__frame": "train", "t2__frame": "train", "t3__frame": "train", "d1__frame": "dev"}


def test_accepted_boxes_are_added_and_train_frames_with_an_undecided_board_leave():
    a = _c("t1__frame", "board", [10, 10, 110, 60])            # accepted, redrawn
    b = _c("t1__frame", "sign", [300, 300, 330, 330])          # rejected
    c = _c("t2__frame", "board", [10, 10, 110, 60])            # undecided board in train: t2 leaves
    s = _c("t3__frame", "sign", [10, 10, 40, 40])              # undecided sign in train: ignored
    d = _c("d1__frame", "board", [5, 5, 50, 50])               # undecided in dev
    dec = {**_yes(a, box=[12, 10, 112, 62]), **_yes(b, verdict="no")}
    fd = R.decide_frames([a, b, c, s, d], dec, SPLIT)
    assert fd["extra"] == {"t1__frame": [{"box": [12, 10, 112, 62], "kind": "board", "candidate": a["id"]}]}
    assert fd["drop_train"] == {"t2__frame"}
    assert fd["dev_undecided"] == {"boards": 1, "signs": 0, "frames": 1}
    assert fd["train_signs_undecided_ignored"] == 1
    assert fd["counts"] == {"train_board_boxes_added": 1, "train_frames_with_added_box": 1}


def test_a_decision_outside_the_candidate_file_still_counts_and_duplicates_merge():
    old = _c("t1__frame", "board", [10, 10, 110, 60])          # decided in the probe, under conf 0.2 now
    twin = _c("t1__frame", "board", [11, 10, 111, 61])         # the same board decided again
    fd = R.decide_frames([], {**_yes(old), **_yes(twin)}, SPLIT)
    assert len(fd["extra"]["t1__frame"]) == 1 and fd["drop_train"] == set()


def test_apply_moves_frame_boxes_to_source_pixels_and_drops_whole_images():
    p = {"images": [
        {"key": "train/A_png.rf.x.jpg", "w": 2560, "h": 1440, "boxes": [(0, 0, 10, 10)], "split": "train"},
        {"key": "train/B_png.rf.y.jpg", "w": 1280, "h": 720, "boxes": [], "split": "train"},
        {"key": "dev/C_png.rf.z.jpg", "w": 1280, "h": 720, "boxes": [], "split": "dev"}]}
    assert R.frame_id(p["images"][0]["key"]) == "A_png_rf_x__frame"
    fd = {"extra": {"A_png_rf_x__frame": [{"box": [100, 50, 200, 100], "kind": "board"}],
                    "C_png_rf_z__frame": [{"box": [1270, 700, 1300, 730], "kind": "sign"}]},
          "drop_train": {"B_png_rf_y__frame"}}
    p2, ch = R.apply(p, fd, 1280)
    assert [i["key"] for i in p2["images"]] == ["train/A_png.rf.x.jpg", "dev/C_png.rf.z.jpg"]
    assert p2["images"][0]["boxes"] == [(0, 0, 10, 10), (200.0, 100.0, 400.0, 200.0)]   # frame was half size
    assert p2["images"][1]["boxes"] == [(1270.0, 700.0, 1280.0, 720.0)]                  # clipped to the image
    assert ch == {"frames_dropped": {"train": 1}, "boxes_added": {"train_board": 1, "dev_sign": 1}}
    with pytest.raises(SystemExit):
        R.apply(p, {"extra": {}, "drop_train": {"C_png_rf_z__frame"}}, 1280)          # never a dev frame


def test_the_build_needs_a_reviewed_dev_and_never_overwrites_the_current_set():
    src = Path(R.__file__).read_text(encoding="utf-8")
    assert "--allow-dev-undecided" in src and 'raise SystemExit("dev still has undecided candidates' in src
    assert "--out must not be the current set" in src and R.OUT.name == "roboflow59_yolo_v2"
    assert "if not (args.build or args.dev_only):" in src
