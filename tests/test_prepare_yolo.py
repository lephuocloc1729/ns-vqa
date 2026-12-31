"""finetune/prepare_yolo.py: the one-class detector set keeps the crops' split by video and
near-duplicate group, and holds no VLSP file.

The first tests use made-up images. The last ones read the built set (data/external/roboflow59_yolo,
gitignored) and are skipped when it has not been built on this machine."""

from __future__ import annotations

import json
import random
import re
import zipfile
from collections import defaultdict
from pathlib import Path

import pytest

pytest.importorskip("PIL")
pytest.importorskip("numpy")

from finetune import prepare_yolo as Y  # noqa: E402
from finetune.prepare_crops import DROP_BOXES, DROP_LABELS, DROP_SCENES  # noqa: E402


# ------------------------------------------------------------------ the review's boxes
def test_a_box_dropped_for_its_code_stays_a_sign():
    (src, cls), = [k for k, v in DROP_LABELS.items() if k[0] == "IMG_4140-MOV"]
    assert Y.box_fate(src, "x", cls, [0, 0, 1, 1])[0] == "keep"
    reads = next(k for k, v in DROP_BOXES.items() if v.startswith("reads"))
    blurred = next(k for k, v in DROP_BOXES.items() if "too blurred or covered" in v)
    for stem, cls, bbox in (reads, blurred):
        assert Y.box_fate("IMG_x-MOV", stem, cls, list(bbox))[0] == "keep"


def test_a_box_of_doubtful_place_or_unwritten_reason_takes_its_image_out():
    scene = next(iter(DROP_SCENES))
    assert Y.box_fate(scene, "x", "P.127", [0, 0, 1, 1])[0] == "drop_image"
    assert Y.box_fate("single_293", "x", "P.130", [0, 0, 1, 1])[0] == "drop_image"
    off = next(k for k, v in DROP_BOXES.items() if "off the sign" in v)
    eye = next(k for k, v in DROP_BOXES.items() if v.startswith("D #"))
    for stem, cls, bbox in (off, eye):
        assert Y.box_fate("whatever", stem, cls, list(bbox))[0] == "drop_image"
    assert Y.box_fate("IMG_1-MOV", "IMG_1-MOV_out0001_png", "P.127", [1, 2, 3, 4]) == ("keep", "")


def test_boxes_are_clipped_to_the_image_and_slivers_dropped():
    assert Y.clip([-10, 5, 30, 20], 100, 50) == (0, 5, 20, 25)
    assert Y.clip([95, 0, 30, 10], 100, 50) == (95, 0, 100, 10)
    assert Y.clip([99, 0, 30, 10], 100, 50) is None
    assert Y.yolo_line((0, 0, 50, 25), 100, 50) == "0 0.250000 0.250000 0.500000 0.500000"


# ------------------------------------------------------------------ close-ups
def test_a_close_up_holds_its_sign_and_never_cuts_one_to_a_sliver():
    rng = random.Random(1)
    w, h = 1920, 1080
    for _ in range(300):
        boxes = []
        for _ in range(rng.randint(1, 5)):
            s = rng.uniform(8, 300)
            x, y = rng.uniform(0, w - s), rng.uniform(0, h - s)
            boxes.append((x, y, x + s, y + s * rng.uniform(0.7, 1.3)))
        boxes = [(a, b, c, min(d, h)) for a, b, c, d in boxes]
        got = Y.zoom_crop(boxes, w, h, rng)
        if got is None:
            assert all(max(b[2] - b[0], b[3] - b[1]) < Y.ZOOM_MIN_TARGET for b in boxes)
            continue
        win, inside, side = got
        assert 0 <= win[0] < win[2] <= w + 1e-6 and 0 <= win[1] < win[3] <= h + 1e-6
        assert Y.ZOOM_SIDE[0] <= side <= Y.ZOOM_SIDE[1]
        assert inside, "the chosen sign is in its window"
        cw, ch = win[2] - win[0], win[3] - win[1]
        for b in inside:
            assert -1e-6 <= b[0] < b[2] <= cw + 1e-6 and -1e-6 <= b[1] < b[3] <= ch + 1e-6
        for b in boxes:   # every sign the window touches keeps at least ZOOM_MIN_VISIBLE
            ix = max(0, min(b[2], win[2]) - max(b[0], win[0]))
            iy = max(0, min(b[3], win[3]) - max(b[1], win[1]))
            if ix * iy > 0:
                assert ix * iy / ((b[2] - b[0]) * (b[3] - b[1])) >= Y.ZOOM_MIN_VISIBLE - 1e-9


def test_some_close_up_lets_one_sign_fill_most_of_the_picture():
    rng = random.Random(2)
    fills = []
    for _ in range(200):
        win, inside, _ = Y.zoom_crop([(800, 400, 900, 500)], 1920, 1080, rng)
        fills.append(100 / max(win[2] - win[0], win[3] - win[1]))
    assert min(fills) >= Y.ZOOM_FILL[0] - 1e-6 and max(fills) > 0.6


# ------------------------------------------------------------------ the plan
def _images():
    def im(split, file, boxes):
        return {"split": split, "file": file, "path": Path(file), "w": 1920, "h": 1080,
                "stem": file.split(".rf.")[0], "boxes": boxes}
    images = [im("train", "A-MOV_out0001_png.rf.1.jpg", [0]), im("valid", "A-MOV_out0002_png.rf.2.jpg", [1]),
              im("test", "B-MOV_out0001_png.rf.3.jpg", [2]), im("train", "C-MOV_out0001_png.rf.4.jpg", [3]),
              im("train", "empty.rf.5.jpg", [])]
    boxes = [{"cls": "P.127", "bbox": [10, 10, 50, 50]}] * 4
    sources = {"train/A-MOV_out0001_png.rf.1.jpg": {"video": "A-MOV", "group": "A-MOV", "split": "train"},
               "valid/A-MOV_out0002_png.rf.2.jpg": {"video": "A-MOV", "group": "A-MOV", "split": "train"},
               "test/B-MOV_out0001_png.rf.3.jpg": {"video": "B-MOV", "group": "B-MOV", "split": "dev"},
               "train/C-MOV_out0001_png.rf.4.jpg": {"video": "C-MOV", "group": "C-MOV", "split": None}}
    return images, boxes, sources


def test_the_plan_keeps_the_crops_split_and_puts_units_without_crops_in_train():
    images, boxes, sources = _images()
    p = Y.plan(images, boxes, sources, excluded={})
    got = {i["key"]: i["split"] for i in p["images"]}
    assert got == {"train/A-MOV_out0001_png.rf.1.jpg": "train", "valid/A-MOV_out0002_png.rf.2.jpg": "train",
                   "test/B-MOV_out0001_png.rf.3.jpg": "dev", "train/C-MOV_out0001_png.rf.4.jpg": "train"}


def test_the_plan_refuses_a_unit_in_both_splits_or_an_image_it_cannot_place():
    images, boxes, sources = _images()
    sources["valid/A-MOV_out0002_png.rf.2.jpg"]["split"] = "dev"
    with pytest.raises(SystemExit, match="both"):
        Y.plan(images, boxes, sources, excluded={})
    images, boxes, sources = _images()
    del sources["test/B-MOV_out0001_png.rf.3.jpg"]
    with pytest.raises(SystemExit, match="not in sources"):
        Y.plan(images, boxes, sources, excluded={})


def test_a_group_left_out_for_a_vlsp_match_stays_out():
    images, boxes, sources = _images()
    p = Y.plan(images, boxes, sources, excluded={"B-MOV": "matched a VLSP image"})
    assert "test/B-MOV_out0001_png.rf.3.jpg" not in {i["key"] for i in p["images"]}
    assert p["left_out"]["VLSP match (VLSP_EXCLUDED)"] == 1


# ------------------------------------------------------------------ the built set
BUILT = Y.OUT
needs_built = pytest.mark.skipif(not (BUILT / "index.jsonl").exists(), reason="the YOLO set is not built here")


@pytest.fixture(scope="module")
def rows():
    return [json.loads(x) for x in (BUILT / "index.jsonl").read_text(encoding="utf-8").splitlines()]


@needs_built
def test_no_video_or_group_is_in_both_splits(rows):
    for key in ("video", "group", "source_image"):
        where = defaultdict(set)
        for r in rows:
            where[r[key]].add(r["split"])
        assert not [k for k, s in where.items() if len(s) > 1], key


@needs_built
def test_the_split_is_the_crops_split(rows):
    crops = Y.CROPS
    sources = json.loads((crops / "sources.json").read_text(encoding="utf-8"))
    for r in rows:
        want = sources[r["source_image"]]["split"]
        assert r["split"] == (want or "train"), r["source_image"]
    crop_dev = {json.loads(x)["group"] for x in (crops / "crops.jsonl").read_text(encoding="utf-8").splitlines()
                if json.loads(x)["split"] == "dev"}
    assert {r["group"] for r in rows if r["split"] == "dev"} == crop_dev


@needs_built
def test_every_label_is_one_class_and_inside_its_image(rows):
    for r in rows:
        lines = (BUILT / r["image"].replace("images/", "labels/", 1).replace(".jpg", ".txt")).read_text(
            encoding="utf-8").splitlines()
        assert len(lines) == len(r["boxes"]) > 0
        for line in lines:
            c, *v = line.split()
            assert c == "0" and len(v) == 4
            x, y, w, h = map(float, v)
            assert 0 < w <= 1 and 0 < h <= 1
            assert x - w / 2 >= -1e-5 and x + w / 2 <= 1 + 1e-5 and y - h / 2 >= -1e-5 and y + h / 2 <= 1 + 1e-5


@needs_built
def test_the_zip_is_the_built_folder_with_no_vlsp_file():
    if not Y.ZIP.exists():
        pytest.skip("the zip is not built here")
    names = set(zipfile.ZipFile(Y.ZIP).namelist())
    on_disk = {p.relative_to(BUILT).as_posix() for p in BUILT.rglob("*") if p.is_file()}
    assert names == on_disk
    assert not [n for n in names if Y.VLSP_MARK in n or "train_images" in n or n.startswith("train_")]
    assert "data.yaml" in names and "stats.json" in names


# ------------------------------------------------------------------ the notebook
def test_the_notebook_chooses_by_map50_and_reports_the_four_thresholds():
    """Owner, 2026-12-22: best.pt by dev mAP50, checked against results.csv; precision and recall
    at 0.1/0.25/0.4/0.5 for the chosen checkpoint; from the official yolo26m.pt, pinned ultralytics."""
    nb = json.loads((Path(Y.ROOT) / "finetune/kaggle_yolo_signs.ipynb").read_text(encoding="utf-8"))
    src = "\n".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code")
    assert "um.Metric.fitness = lambda self: float(self.map50)" in src
    assert src.index("um.Metric.fitness") < src.index("model.train(")
    # the stripped best.pt has best_fitness = None (Kaggle smoke run, 2026-12-22): it is never read
    # from there; a per-epoch callback log is checked instead, ties going to the later epoch
    assert ".get(\"best_fitness\")" not in src and "get('best_fitness')" not in src
    assert 'model.add_callback("on_fit_epoch_end", log_epoch)' in src
    assert src.count('model.add_callback("on_fit_epoch_end", log_epoch)') == 2      # new run and resume
    assert 'BEST_EPOCH = max(e for e, r in ep.items() if r["map50"] == top)' in src
    assert 'abs(r["fitness"] - r["map50"]) < 1e-6' in src and "saved_best == BEST_EPOCH" in src
    assert 'phase"] == "final_val_best"' in src and "< 0.01" in src
    assert "BATCH = 12" in src
    assert "THRESHOLDS = (0.1, 0.25, 0.4, 0.5)" in src and "MATCH_IOU = 0.5" in src
    assert '"dev_at_thresholds"' in src and '"map50_95"' in src
    assert 'PRETRAINED = "yolo26m.pt"' in src and 'ULTRALYTICS = "8.4.253"' in src
    assert "vtsdb100" not in src.lower()


def _nb_code() -> list[str]:
    nb = json.loads((Path(Y.ROOT) / "finetune/kaggle_yolo_signs.ipynb").read_text(encoding="utf-8"))
    return ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]


def test_the_notebook_predicts_in_small_batches_after_freeing_the_trainer():
    """Kaggle full run, 2026-12-23: final.predict(<list of 1279 dev paths>) asked for 31.23 GiB at warmup.
    Ultralytics 8.4.253 makes a list of paths ONE batch (LoadPilAndNumpy, bs = len(list)); the trainer
    still held 7.4 GB."""
    src = "\n".join(_nb_code())
    assert "PRED_BATCH = 16" in src
    assert "for r in final.predict([str(p) for p in dev_imgs]" not in src         # the whole list at once
    assert "chunk = paths[i:i + PRED_BATCH]" in src and "final.predict(chunk," in src
    assert "assert final.predictor.dataset.bs == len(chunk)" in src
    assert "assert set(PRED) == set(GT)" in src
    # the training model is freed before scoring, and again after val
    train_cell = next(s for s in _nb_code() if "model.train(" in s)
    assert "del model" in train_cell and "gc.collect()" in train_cell and "torch.cuda.empty_cache()" in train_cell
    assert train_cell.index("del model") > train_cell.rindex("model.train(")
    val_cell = next(s for s in _nb_code() if "final.val(" in s)
    assert val_cell.rstrip().endswith("torch.cuda.empty_cache()")
    assert "assert isinstance(IMGSZ, int)" in src
    # no hard-coded device or input path left: one DEVICE, one INPUT, one WORK
    assert "device=0" not in src and src.count("device=DEVICE") == 3
    code = [line.split("#")[0] for line in src.splitlines() if "print(" not in line]
    paths = [m for line in code for m in re.findall(r'"(/kaggle/[^"]*)"', line)]
    assert paths == ["/kaggle/input", "/kaggle/working"]


def test_eval_only_takes_the_finished_run_from_the_input_and_never_trains():
    cells = _nb_code()
    cfg, train = cells[0], next(s for s in cells if "model.train(" in s)
    assert "EVAL_ONLY = False" in cfg
    # EVAL_ONLY: exactly one previous output with yolo_signs/<RUN>, a finished last.pt, the logs and best.pt
    assert 'assert len(prev) == 1, f"EVAL_ONLY' in train
    assert 'assert finished, f"EVAL_ONLY' in train
    assert '("results.csv", "fitness_log.jsonl", "weights/best.pt")' in train
    assert train.index("if EVAL_ONLY:\n    assert finished") < train.index("model.train(")
    assert "elif finished:" in train                 # the EVAL_ONLY branch comes first, so it never reaches train()
    # the dataset input is never a previous output's copy of it, and must be the data that run trained on
    data_cell = next(s for s in cells if "STATS_SHA =" in s)
    assert "not any(r in Path(p).parents for r in PREV_ROOTS)" in data_cell
    assert "assert prev_sha == STATS_SHA" in data_cell
    # the four checkpoint checks still run on the copied results.csv and fitness_log.jsonl
    src = "\n".join(cells)
    assert "saved_best == BEST_EPOCH" in src and 'phase"] == "final_val_best"' in src
    # train_run.json says how it was made; time from results.csv, no made-up VRAM
    assert '"eval_only": EVAL_ONLY' in src and '"trained_in": PREV_OUTPUT or "this version"' in src
    assert "TRAIN_SECONDS = sum(per_epoch)" in src
    assert "PEAK_VRAM_GB = torch.cuda.max_memory_reserved() / 2**30 if TRAINED_HERE" in src
    assert '"eval_peak_vram_gb"' in src


def test_the_data_copy_lives_outside_the_kaggle_output():
    """Kaggle full run, 2026-12-23: the output kept only 500 files, all from the data copy in
    /kaggle/working/data; results.csv, fitness_log.jsonl and last.pt were lost."""
    cells = _nb_code()
    assert 'DATA_DIR = "/tmp/data"' in cells[0]
    data_cell = next(s for s in cells if "STATS_SHA =" in s)
    assert "DATA = Path(DATA_DIR)" in data_cell and 'Path(WORK) / "data"' not in data_cell
    assert 'assert Path(WORK) not in DATA.parents' in data_cell
    src = "\n".join(cells)
    assert 'shutil.copy2(DATA / "stats.json", out / "stats.json")' in src
    assert 'shutil.copy2(DATA / "stats.json", run_dir / "stats.json")' in src
    assert "n_files > 500" in src
