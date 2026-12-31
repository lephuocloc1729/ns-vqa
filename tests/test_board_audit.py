"""finetune/board_audit.py: the sample of Roboflow train frames, the append-only results and the
estimate. Hand-made index rows; no image is opened."""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "finetune"))

import board_audit as B  # noqa: E402


def _index(tmp_path, per_video):
    rows = []
    for v, n in per_video.items():
        for k in range(n):
            for split, kind in (("train", "frame"), ("train", "zoom"), ("dev", "frame")):
                rows.append({"image": f"images/{split}/{v}_{k}__{kind}.jpg", "split": split, "kind": kind,
                             "video": v, "group": v, "size": [1280, 720], "boxes": [[1, 2, 30, 40]]})
    p = tmp_path / "index.jsonl"
    p.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return p


def test_only_train_frames_are_sampled_spread_over_videos_and_fixed_by_the_seed(tmp_path):
    frames = B.train_frames(_index(tmp_path, {"a": 30, "b": 3, "c": 1, "d": 2}))
    assert len(frames) == 36 and all(f["id"].endswith("__frame") and "/train/" in f["image"] for f in frames)
    s = B.sample(frames, n=7)
    per = Counter(f["video"] for f in s)
    assert per == {"a": 2, "b": 2, "c": 1, "d": 2}           # every video once before any twice
    assert all(f["video_sampled"] == per[f["video"]] for f in s)
    assert {f["video"]: f["video_frames"] for f in s} == {"a": 30, "b": 3, "c": 1, "d": 2}
    assert B.sample(frames, n=7) == s and len({f["id"] for f in s}) == 7


def test_the_real_sample_is_200_train_frames_from_every_video():
    if not (B.YOLO / "index.jsonl").exists():
        pytest.skip("data/external/roboflow59_yolo not on this machine")
    frames = B.train_frames()
    s = B.sample(frames)
    assert len(s) == 200 and len({f["id"] for f in s}) == 200
    assert {f["video"] for f in s} == {f["video"] for f in frames} or len({f["video"] for f in frames}) > 200
    assert max(Counter(f["video"] for f in s).values()) <= 2


def test_results_hold_the_image_id_and_the_choice_only_and_are_appended(tmp_path):
    f = tmp_path / "audit.jsonl"
    allowed = {"x__frame", "y__frame"}
    B.append(B.clean({"image": "x__frame", "choice": "none", "note": "dropped"}, allowed), f)
    B.append(B.clean({"image": "x__frame", "choice": "unboxed_board"}, allowed), f)
    lines = [json.loads(line) for line in f.read_text(encoding="utf-8").splitlines()]
    assert lines == [{"image": "x__frame", "choice": "none"}, {"image": "x__frame", "choice": "unboxed_board"}]
    assert B.latest(f) == {"x__frame": "unboxed_board"}                       # the last line wins
    for bad in ({"image": "z__frame", "choice": "none"}, {"image": "x__frame", "choice": "yes"}):
        with pytest.raises(ValueError):
            B.clean(bad, allowed)


def test_the_results_file_is_appended_never_opened_for_writing():
    src = (Path(B.__file__)).read_text(encoding="utf-8")
    assert 'path.open("a"' in src and "RESULTS.write_text" not in src
    assert B.RESULTS.name == "roboflow_board_audit_v1.jsonl" and B.HOST == "127.0.0.1"
    assert B.OUT.parts[-2:] == ("reports", "roboflow_board_audit")


def test_the_estimate_weights_each_frame_by_its_videos_size_and_sets_unsure_apart():
    picked = [{"id": "a1", "video": "a", "video_frames": 30, "video_sampled": 1},
              {"id": "b1", "video": "b", "video_frames": 2, "video_sampled": 2},
              {"id": "b2", "video": "b", "video_frames": 2, "video_sampled": 2},
              {"id": "c1", "video": "c", "video_frames": 8, "video_sampled": 1}]
    s = B.summarize(picked, {"a1": "unboxed_board", "b1": "none", "b2": "none", "c1": "unsure"}, 40, rounds=200)
    assert s["counts"] == {"unboxed_board": 1, "none": 2, "unsure": 1} and s["checked"] == 4 and s["left"] == 0
    assert s["share_of_decided"] == pytest.approx(1 / 3, abs=1e-4)
    assert s["weighted_share_of_decided"] == pytest.approx(30 / 32, abs=1e-4)      # a: 30, b: 1 + 1
    assert s["unsure_as_no_or_yes"] == [pytest.approx(30 / 40, abs=1e-4), pytest.approx(38 / 40, abs=1e-4)]
    assert s["estimated_frames_with_unboxed_board"] == round(30 / 32 * 40)
    assert s["images_with_unboxed_board"] == ["a1"] and s["images_unsure"] == ["c1"]
    lo, hi = s["weighted_95"]
    assert 0 <= lo <= hi <= 1
