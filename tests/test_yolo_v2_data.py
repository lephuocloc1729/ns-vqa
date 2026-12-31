"""finetune/yolo_v2_data.py: the pure parts (no dataset, no law_db)."""

import random
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools" / "annotate_boxes"))

PIL = pytest.importorskip("PIL")
from PIL import Image  # noqa: E402

from finetune import yolo_v2_data as V  # noqa: E402


def test_code_kind():
    assert V.code_kind("I.407a") == "guide"
    assert V.code_kind("IE.452") == "guide"
    assert V.code_kind("R.411") == "lane"
    assert V.code_kind("R.415b") == "lane"
    assert V.code_kind("R.412a") is None
    assert V.code_kind("P.127") is None
    assert V.code_kind("W.207a") is None


def test_vlsp_boxes_keeps_unreadable_drops_notice_and_plates():
    rec = {"boxes": [
        {"box": [1, 2, 30, 40], "code": "P.127", "plates": [{"box": [1, 41, 30, 50], "code": "S.H,6"}]},
        {"box": [50, 2, 80, 40], "code": "UNKNOWN", "unreadable": True},
        {"box": [90, 2, 120, 40], "code": "NOT_IN_CATALOG"},
        {"box": [130, 2, 200, 60], "code": "NOT_IN_CATALOG", "local_notice": "CẤM XE TẢI"},
    ]}
    boxes, left = V.vlsp_boxes(rec)
    assert boxes == [[1, 2, 30, 40], [50, 2, 80, 40], [90, 2, 120, 40]]
    assert left == {"plates (not boxes)": 1, "local_notice": 1}


def test_synth_budget_is_at_most_the_share():
    for n in (1, 100, 3614, 5000):
        s = V.synth_budget(n)
        assert s / (n + s) <= V.SYNTH_SHARE + 1e-12
        assert (s + 1) / (n + s + 1) > V.SYNTH_SHARE
    assert V.synth_budget(3614) == 637


def test_time_estimate_reproduces_round_1():
    e = V.time_estimate(V.R1["train_images"], V.R1["dev_images"], V.R1["epochs"])
    assert e["minutes"] == pytest.approx(V.R1["minutes"])


def test_window_box_clips_scales_and_drops_outside():
    assert V.window_box((10, 10, 20, 20), (0, 0, 100, 100), (100, 100), (2, 2)) == (20, 20, 40, 40)
    assert V.window_box((150, 10, 160, 20), (0, 0, 100, 100), (100, 100), (1, 1)) is None
    assert V.window_box((95, 10, 110, 20), (0, 0, 100, 100), (100, 100), (1, 1)) == (95, 10, 100, 20)


def _fake(tmp_path):
    frame = Image.new("RGB", (640, 360), (90, 120, 90))
    (tmp_path / "images" / "train").mkdir(parents=True)
    frame.save(tmp_path / "images" / "train" / "f__frame.jpg")
    sign = Image.new("RGBA", (60, 60), (0, 0, 0, 0))
    sign.paste(Image.new("RGBA", (40, 40), (0, 80, 200, 255)), (10, 10))
    t = {"id": "x#0", "group": "guide", "figure": "x.jpg", "codes": ["I.407a"], "image": sign}
    frames = [{"image": "images/train/f__frame.jpg", "split": "train", "video": "v", "boxes": [[300, 100, 330, 130]]}]
    return {"guide": [t]}, frames


def test_make_synth_deterministic_and_boxes_valid(tmp_path):
    templates, frames = _fake(tmp_path)
    weights = {"guide": 1.0}
    kinds = set()
    for k in range(12):
        a = V.make_synth(k, templates, frames, tmp_path, weights=weights)
        b = V.make_synth(k, templates, frames, tmp_path, weights=weights)
        assert a["boxes"] == b["boxes"] and a["kind"] == b["kind"]
        assert a["image"].tobytes() == b["image"].tobytes()
        kinds.add(a["kind"])
        w, h = a["image"].size
        assert len(a["boxes"]) == len(a["mine"])
        for x0, y0, x1, y1 in a["boxes"]:
            assert 0 <= x0 < x1 <= w + 1e-6 and 0 <= y0 < y1 <= h + 1e-6
        if a["kind"] == "frame":       # the old box is kept, one new box per pasted sign
            assert a["mine"].count(False) == 1 and a["mine"].count(True) == len(a["pasted"])
        assert sum(a["mine"]) == sum(q["box_out"] is not None for q in a["pasted"])
        for q in a["pasted"]:
            if a["kind"] == "frame":   # the box is the opaque part of the pasted sign
                x0, y0, x1, y1 = q["box"]
                assert x1 - x0 >= 1 and y1 - y0 >= 1
    assert kinds == {"frame", "zoom"}


def test_pasted_sign_never_covers_an_old_box(tmp_path):
    templates, frames = _fake(tmp_path)
    old = frames[0]["boxes"][0]
    for k in range(20):
        s = V.make_synth(k, templates, frames, tmp_path, weights={"guide": 1.0})
        for q in s["pasted"]:
            b = q["box"]
            assert b[2] < old[0] or b[0] > old[2] or b[3] < old[1] or b[1] > old[3]


def test_main_zip_refuses_vlsp_names():
    src = Path(V.__file__).read_text(encoding="utf-8")
    assert '"train_vlsp" in n' in src and "VLSP files in the main zip" in src


def test_backgrounds_are_v2_train_frames_only(tmp_path):
    import json
    rows = [{"image": "images/train/a__frame.jpg", "split": "train", "kind": "frame", "boxes": [[1, 1, 9, 9]]},
            {"image": "images/train/a__zoom0.jpg", "split": "train", "kind": "zoom", "boxes": []},
            {"image": "images/dev/b__frame.jpg", "split": "dev", "kind": "frame", "boxes": []}]
    (tmp_path / "index.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    (tmp_path / "stats.json").write_text(json.dumps({"extra_boxes": {"dropped_frames": ["c__frame"]}}), encoding="utf-8")
    assert [f["image"] for f in V.v2_train_frames(tmp_path)] == ["images/train/a__frame.jpg"]
    rows.append({"image": "images/train/c__frame.jpg", "split": "train", "kind": "frame", "boxes": []})
    (tmp_path / "index.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    with pytest.raises(AssertionError):
        V.v2_train_frames(tmp_path)


def test_budget_holds_with_and_without_vlsp():
    rf = 3541
    s = V.synth_budget(rf)
    assert s == 624
    assert s / (rf + s) <= V.SYNTH_SHARE and s / (rf + V.VLSP_IMAGES + s) <= V.SYNTH_SHARE


def _notebook():
    import json
    nb = json.loads((ROOT / "finetune" / "kaggle_yolo_signs_v2.ipynb").read_text(encoding="utf-8"))
    return "\n".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code")


def test_notebook_v2_settings():
    src = _notebook()
    assert "SMOKE_TEST = True " in src and "USE_VLSP = None " in src and "USE_SYNTH = True " in src
    assert 'PRETRAINED = "yolo26m.pt"' in src and "EPOCHS = 60" in src and "BATCH = 12 " in src
    assert "IMGSZ = 640 " in src and "SEED = 20261222" in src and "PATIENCE = 20 " in src
    assert "scale=0.7" in src and "multi_scale=0.2" in src and "close_mosaic=15" in src
    assert "um.Metric.fitness = lambda self: float(self.map50)" in src
    assert 'DATA_DIR = "/tmp/data"' in src and 'VLSP_DIR = "/tmp/vlsp"' in src and "MAX_OUTPUT_FILES = 500" in src


def test_notebook_saves_during_training_and_keeps_vlsp_out_of_output():
    src = _notebook()
    assert src.count('model.add_callback("on_fit_epoch_end", save_live)') == 2       # new run and resume
    assert src.index('add_callback("on_fit_epoch_end", log_epoch)') < src.index('add_callback("on_fit_epoch_end", save_live)')
    for f in ("results.csv", "fitness_log.jsonl", "last.pt", "best.pt"):
        assert f'"{f}"' in src.split("def save_live")[1].split("def ")[0] or f in src.split("def save_live")[1][:900]
    assert "plots=not USE_VLSP" in src
    assert 'rglob("train_batch*")' in src and "assert n_files < MAX_OUTPUT_FILES" in src
    assert 'assert n < MAX_OUTPUT_FILES' in src
    # the main zip may hold no VLSP file; train_synth is not one
    import re
    pat = re.search(r're\.match\(r"(train_\\d\+_\\d\+)", p\.name\)', src)
    assert pat and not re.match(r"train_\d+_\d+", "train_synth") and re.match(r"train_\d+_\d+", "train_0_14.jpg")
    assert '31fa3e3e5cb25671289dd8e2c5026b41256887a50d54a20e203cac1fd9bf70cb' in src


def test_make_nb_v2_regenerates_the_notebook(tmp_path):
    """finetune/make_nb_v2.py, run on round 1's notebook, gives the v2 notebook byte for byte."""
    import shutil
    import subprocess
    (tmp_path / "finetune").mkdir()
    shutil.copy(ROOT / "finetune/kaggle_yolo_signs.ipynb", tmp_path / "finetune/kaggle_yolo_signs.ipynb")
    subprocess.run([sys.executable, str(ROOT / "finetune/make_nb_v2.py"), str(tmp_path)], check=True,
                   capture_output=True)
    made = (tmp_path / "finetune/kaggle_yolo_signs_v2.ipynb").read_bytes()
    assert made == (ROOT / "finetune/kaggle_yolo_signs_v2.ipynb").read_bytes()


def test_check_vlsp_command_is_wired():
    src = (ROOT / "finetune/yolo_v2_data.py").read_text(encoding="utf-8")
    assert 'sub.add_parser("check-vlsp")' in src and '"check-vlsp": cmd_check_vlsp' in src
    # the zip's labels end lines with \r\n (written on Windows); the check compares the text only
    assert '.replace("\\r\\n", "\\n") != lines' in src
