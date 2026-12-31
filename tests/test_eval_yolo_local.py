"""finetune/eval_yolo_local.py: checkpoint checks from best.pt alone, the notebook's matching, the
dev extraction and resuming. No model is loaded (ultralytics is not needed)."""

from __future__ import annotations

import json
import zipfile
from pathlib import Path

import pytest

from finetune import eval_yolo_local as E


def _ck(**kw):
    ck = {"version": "8.4.253", "date": "2026-12-23T10:09:23+00:00",
          "train_metrics": {"metrics/mAP50(B)": 0.97585, "fitness": 0.97585},
          "train_results": {"epoch": [1, 2, 3, 4], "metrics/mAP50(B)": [0.9, 0.97585, 0.95, 0.97585]}}
    ck.update(kw)
    return ck


def test_the_chosen_epoch_is_the_last_with_the_highest_map50():
    got = E.checkpoint_checks(_ck())
    assert got["best_epoch_from_train_results"] == 4 and got["epochs_run"] == 4
    assert got["fitness_is_map50_at_every_epoch"].startswith("not checkable")
    assert "best.pt only" in got["basis"]


@pytest.mark.parametrize("bad, msg", [
    ({"version": "8.4.254"}, "ultralytics"),
    ({"train_metrics": {"metrics/mAP50(B)": 0.97585, "fitness": 0.82}}, "criterion did not apply"),
    ({"train_metrics": {"metrics/mAP50(B)": 0.95, "fitness": 0.95}}, "not the best epoch"),
    ({"train_results": {}}, "no per-epoch"),
])
def test_a_checkpoint_that_does_not_show_the_map50_choice_is_refused(bad, msg):
    with pytest.raises(SystemExit, match=msg):
        E.checkpoint_checks(_ck(**bad))


def test_matching_is_the_notebook_s():
    nb = json.loads((E.ROOT / "finetune/kaggle_yolo_signs.ipynb").read_text(encoding="utf-8"))
    src = "\n".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code")
    for line in ("            best = max(((iou(box, g), k) for k, g in enumerate(gts) if k not in used), default=(0, None))",
                 "        preds = sorted((p for p in PRED[name] if p[1] >= conf), key=lambda p: -p[1])",
                 "    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter",
                 "PRED_BATCH = 16", "THRESHOLDS = (0.1, 0.25, 0.4, 0.5)", "MATCH_IOU = 0.5", "IMGSZ = 640",
                 "BATCH = 12"):
        assert line in src, line
    assert (E.IMGSZ, E.BATCH, E.PRED_BATCH, E.THRESHOLDS, E.MATCH_IOU) == (640, 12, 16, (0.1, 0.25, 0.4, 0.5), 0.5)
    # one sign, two boxes on it: one found, the second is a false detection; the low one is cut by conf
    gt = {"a__frame_1.jpg": [[0, 0, 10, 10]], "b__zoom_1.jpg": [[0, 0, 10, 10], [20, 20, 30, 30]]}
    pred = {"a__frame_1.jpg": [([0, 0, 10, 10], 0.9), ([1, 1, 10, 10], 0.8)],
            "b__zoom_1.jpg": [([0, 0, 10, 9], 0.3), ([20, 20, 30, 30], 0.05)]}
    got = E.at_thresholds(gt, pred)
    assert got["dev"][0] == {"conf": 0.1, "precision": 0.6667, "recall": 0.6667, "found": 2, "signs": 3, "detections": 3}
    assert got["dev_zoom"][1] == {"conf": 0.25, "precision": 1.0, "recall": 0.5, "found": 1, "signs": 2, "detections": 1}
    assert got["dev_frame"][3]["found"] == 1 and got["dev_frame"][3]["detections"] == 2
    assert E.iou([0, 0, 10, 10], [5, 0, 15, 10]) == pytest.approx(1 / 3)


def test_dev_only_is_extracted_with_the_notebook_s_lists(tmp_path):
    from PIL import Image
    z = tmp_path / "y.zip"
    with zipfile.ZipFile(z, "w") as f:
        for split, names in (("train", ["t__frame_0"]), ("dev", ["d__frame_0", "d__zoom_0"])):
            for n in names:
                img = tmp_path / f"{n}.jpg"
                Image.new("RGB", (40, 20)).save(img)
                f.write(img, f"images/{split}/{n}.jpg")
                f.writestr(f"labels/{split}/{n}.txt", "0 0.5 0.5 0.5 0.5\n")
        f.writestr("stats.json", json.dumps({"splits": {"dev_frame": {"images": 1}, "dev_zoom": {"images": 1}}}))
    data = tmp_path / "work" / "data"
    got = E.extract_dev(z, data)
    assert got["dev_images"] == 2 and not (data / "images" / "train").exists()
    assert (data / "dev_frame.txt").read_text().strip().endswith("d__frame_0.jpg")
    assert "val: dev_zoom.txt" in (data / "dev_zoom.yaml").read_text()
    assert E.truth(data / "images" / "dev" / "d__zoom_0.jpg", (40, 20)) == [[10.0, 5.0, 30.0, 15.0]]
    E.extract_dev(z, data)                                       # again: nothing breaks, nothing rewritten


def test_predictions_resume_and_a_cut_line_runs_again(tmp_path):
    p = tmp_path / "pred.jsonl"
    p.write_text(json.dumps({"name": "a.jpg", "boxes": [[[0, 0, 1, 1], 0.5]]}) + "\n" + '{"name": "b.jpg", "bo',
                 encoding="utf-8")
    assert E.load_preds(p) == {"a.jpg": [([0, 0, 1, 1], 0.5)]}
    assert E.load_preds(tmp_path / "none.jsonl") == {}
