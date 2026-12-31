"""eval/vlsp_signcode_test1.py: reading the labels, cutting the crops, the one resize, the parse,
the Kaggle zip (crops + index only) and the report. No model is loaded. The checks against the Roboflow crops and the Kaggle zip's
question are skipped where data/external/ is missing (it is gitignored); no VLSP file is read."""

from __future__ import annotations

import json

import pytest
from PIL import Image

from eval import vlsp_signcode_test1 as t
from finetune.prepare_crops import crop_box

EXTERNAL = (t.META.exists() and (t.META.parent / "train.jsonl").exists()
            and (t.META.parent / "dev.jsonl").exists())
needs_external = pytest.mark.skipif(not EXTERNAL, reason="data/external/ not built here")
PARAMS = {"factor": 32, "min_pixels": 65536, "max_pixels": 16777216}


def _rec(image_id, boxes, who="An", saved="2026-12-23T10:00:00+07:00"):
    return {"image_id": image_id, "annotator": who, "saved_at": saved, "image_size": [400, 300],
            "no_signs": False, "done": True, "boxes": boxes}


def _box(box, code, unreadable=False, aux=False):
    return {"box": box, "code": code, "aux_plate": aux, "unreadable": unreadable}


def test_the_last_line_of_the_annotator_wins(tmp_path):
    p = tmp_path / "boxes.jsonl"
    lines = [_rec("img_1", [_box([0, 0, 50, 50], "P.102")]),
             _rec("img_1", [_box([0, 0, 50, 50], "P.103a")], who="Bao"),
             _rec("img_1", [_box([0, 0, 50, 50], "P.127")])]
    p.write_text("".join(json.dumps(r) + "\n" for r in lines) + "\n", encoding="utf-8")
    got = t.latest(p, "An")
    assert list(got) == ["img_1"] and got["img_1"]["boxes"][0]["code"] == "P.127"


def test_unreadable_empty_and_not_in_catalog_boxes_are_left_out():
    recs = {"img_1": _rec("img_1", [
        _box([10, 10, 60, 60], "P.102"),
        _box([70, 10, 120, 60], "I.408", unreadable=True),
        _box([130, 10, 180, 60], ""),
        _box([190, 10, 240, 60], t.NOT_IN_CATALOG),
        _box([250, 10, 300, 40], "R.306", aux=True),
        _box([310, 10, 330, 25], "P.127"),
    ])}
    rows, skipped = t.select_boxes(recs, {"P.102", "P.127"})
    assert [r["id"] for r in rows] == ["img_1#1", "img_1#5", "img_1#6"]
    assert skipped == {"unreadable": 1, "no code": 1, t.NOT_IN_CATALOG: 1}
    assert [r["in55"] for r in rows] == [True, False, True]
    # "has a plate below" is a flag on the main sign's box: the main box stays
    assert rows[1]["has_plate_below"] and rows[1]["code"] == "R.306"
    assert [r["small"] for r in rows] == [False, True, True]          # 30 px and 15 px high
    assert rows[0]["key"] == "img_1#1@10,10,60,60"


def test_plate_boxes_are_never_sign_boxes():
    main = _box([10, 10, 60, 60], "P.130", aux=True)
    main["plates"] = [{"box": [10, 62, 60, 80], "kind": "time"}]
    rows, _ = t.select_boxes({"img_1": _rec("img_1", [main])}, {"P.130"})
    assert [r["box"] for r in rows] == [[10, 10, 60, 60]]


def test_the_crop_is_the_training_crop_on_the_tool_s_corner_boxes():
    assert t.MARGIN == 0.10
    assert t.crop_area([100, 50, 200, 90], 400, 300) == crop_box((100, 50, 100, 40), 400, 300) == (90, 46, 210, 94)
    # clipped to the image
    assert t.crop_area([0, 0, 30, 30], 400, 300) == (0, 0, 33, 33)
    assert t.crop_area([380, 280, 400, 300], 400, 300) == (378, 278, 400, 300)


def test_a_training_crop_box_is_reproduced():
    # data/external/roboflow59_crops/crops.jsonl, first row: bbox -> crop_box as written
    assert crop_box([817, 640, 47.76, 50.28], 1920, 1080) == (812, 634, 870, 696)


def test_crops_are_cut_once_and_a_moved_box_gets_a_new_crop(tmp_path, monkeypatch):
    monkeypatch.setattr(t, "RUN", tmp_path / "run")
    images = tmp_path / "images"
    images.mkdir()
    Image.new("RGB", (400, 300), (200, 30, 30)).save(images / "img_1.jpg")
    rec = _rec("img_1", [_box([100, 50, 200, 90], "P.102")])
    rows, _ = t.select_boxes({"img_1": rec}, {"P.102"})
    t.cut_crops(rows, images)
    p = t.crop_path(rows[0])
    assert p.name == "img_1_1_100_50_200_90.jpg" and rows[0]["crop_size"] == [120, 48]
    mtime = p.stat().st_mtime_ns
    t.cut_crops(rows, images)
    assert p.stat().st_mtime_ns == mtime                         # kept, not cut again
    rec["boxes"][0]["box"] = [100, 50, 210, 90]
    moved, _ = t.select_boxes({"img_1": rec}, {"P.102"})
    t.cut_crops(moved, images)
    assert t.crop_path(moved[0]) != p and moved[0]["crop_size"] == [132, 48]


def test_smart_resize_keeps_the_kaggle_sizes():
    # square and near-square crops: long side 256, multiples of 32, at least 65536 px
    assert t.target_size(100, 100, PARAMS) == (256, 256)
    # 90x100 -> 230x256 = 58880 px, under min_pixels: scaled up to 256x288 (Kaggle's "288x256")
    assert t.target_size(90, 100, PARAMS) == (256, 288)
    # a thin crop is scaled up to reach min_pixels
    w, h = t.target_size(200, 40, PARAMS)
    assert w % 32 == 0 and h % 32 == 0 and w * h >= 65536 and max(w, h) > 256


def test_the_processor_numbers_come_from_the_adapter_copy():
    if not (t.ADAPTER / "processor_config.json").exists():
        pytest.skip("models/ not here")
    assert t.processor_params() == PARAMS


@needs_external
def test_the_resize_gives_the_sizes_kaggle_recorded():
    """train_run.json: 2612 crops, 18 distinct sizes, long side 256..608, first five as listed."""
    folder = t.META.parent
    rows = [json.loads(line) for f in ("train.jsonl", "dev.jsonl")
            for line in (folder / f).read_text(encoding="utf-8").splitlines()]
    sizes = []
    for r in rows:
        with Image.open(folder / r["image"]) as im:
            w, h = t.target_size(*im.size, PARAMS)
        sizes.append((h, w))
    rec = json.loads((t.ROOT / "docs/finetune/stage1_signcode/train_run.json").read_text())["image_sizes"]["load_image"]
    assert len(sizes) == rec["images"]
    assert len(set(sizes)) == rec["distinct_sizes"]
    assert min(map(max, sizes)) == rec["long_side_min"] and max(map(max, sizes)) == rec["long_side_max"]
    assert [f"{h}x{w}" for h, w in sizes[:5]] == rec["examples"]


def test_parse_is_the_notebook_s():
    parse = t.make_parser(["P.103a", "W.207c", "DP.135", "P.127"])
    assert parse("P.103a") == "P.103a" and parse("<think>x</think>\nMã: w207c.") == "W.207c"
    assert parse("dp.135") == "DP.135" and parse("không rõ") is None and parse("P.999") is None
    assert parse("I.414a") is None                               # not listed
    assert t.any_code("Biển IE.452") == "IE.452" and t.any_code("i.414A") == "I.414a"
    assert t.family("W.207c") == "W.207" and t.family(None) is None


@needs_external
def test_the_question_is_the_one_every_kaggle_row_carries():
    meta = t.load_meta()
    assert len(meta["codes"]) == 55
    for f in ("train.jsonl", "dev.jsonl"):
        for line in (t.META.parent / f).read_text(encoding="utf-8").splitlines():
            user = json.loads(line)["messages"][0]
            assert [c["type"] for c in user["content"]] == ["image", "text"]
            assert user["content"][1]["text"] == meta["question"]


def test_the_kaggle_notebook_uses_the_training_prompt_parse_and_resize():
    nb = json.loads((t.ROOT / "finetune/kaggle_vlsp_test1.ipynb").read_text(encoding="utf-8"))
    src = "".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code")
    train = json.loads((t.ROOT / "finetune/kaggle_perception_crops.ipynb").read_text(encoding="utf-8"))
    train_src = "".join("".join(c["source"]) for c in train["cells"] if c["cell_type"] == "code")
    assert '[{"type": "image"}, {"type": "text", "text": QUESTION}]' in src
    assert "enable_thinking=False" in src and "do_sample=False" in src and 'padding_side = "left"' in src
    assert f'MODEL_REVISION = "{t.MODEL_REVISION}"' in src and f"MAX_NEW_TOKENS = {t.MAX_NEW_TOKENS}" in src
    assert f"IMG_SIDE = {t.IMG_SIDE}" in src
    for line in ('CODE_RE = re.compile(r"(?i)(?<![A-Za-z])(DP|[PRWIS])\\s*\\.?\\s*(\\d{3})([a-z]?)(?![A-Za-z0-9])")',
                 "    return img.resize(target_size(*img.size), Image.BICUBIC)",
                 "    th, tw = hf_smart_resize(max(1, round(h * s)), max(1, round(w * s)),",
                 "    text = re.sub(r\"(?s)<think>.*?</think>\", \"\", text).split(\"</think>\")[-1]"):
        assert line in src and line in train_src, line
    # the install cell is the training notebook's, unchanged
    install = next("".join(c["source"]) for c in train["cells"]
                   if c["cell_type"] == "code" and "".join(c["source"]).startswith("# ---------- Cài thư viện"))
    assert install in src
    # nothing prints a crop path
    assert not [line for line in src.splitlines() if "print(" in line and ("crop" in line or "DATA" in line)]


# ------------------------------------------------------------------ the Kaggle zip
def _packed(tmp_path, monkeypatch, n=3):
    monkeypatch.setattr(t, "RUN", tmp_path / "run")
    images = tmp_path / "images"
    images.mkdir(parents=True)
    Image.new("RGB", (400, 300), (200, 30, 30)).save(images / "img_1.jpg")
    rec = _rec("img_1", [_box([10 + 60 * i, 50, 60 + 60 * i, 100], "P.102" if i % 2 == 0 else "R.306")
                         for i in range(n)] + [_box([10, 200, 60, 250], "I.408", unreadable=True)])
    rows, _ = t.select_boxes({"img_1": rec}, {"P.102"})
    t.cut_crops(rows, images)
    index = t.make_index(rows, {"sha256": "ab" * 32, "lines": 7}, "Q")
    z = tmp_path / "out.zip"
    t.write_zip(z, index, t.RUN / "crops")
    return z, index, images


def test_the_zip_holds_only_the_crops_and_the_index(tmp_path, monkeypatch):
    import zipfile
    z, index, images = _packed(tmp_path, monkeypatch)
    (t.RUN / "crops" / "stale_1_0_0_9_9.jpg").write_bytes(b"old crop of a moved box")
    t.write_zip(z, index, t.RUN / "crops")
    with zipfile.ZipFile(z) as f:
        names = sorted(f.namelist())
        got = json.loads(f.read("index.json"))
    assert names == ["crops/img_1_1_10_50_60_100.jpg", "crops/img_1_2_70_50_120_100.jpg",
                     "crops/img_1_3_130_50_180_100.jpg", "index.json"]
    assert got["labels"]["sha256"] == "ab" * 32 and got["labels"]["annotator"] == "An"
    assert got["question_sha256"] == t.sha256(b"Q")
    assert got["counts"] == {"boxes": 3, "inside_55": 2, "outside_55": 1, "small": 0}
    assert [set(b) for b in got["boxes"]] == [set(t.INDEX_BOX_FIELDS)] * 3
    assert [(b["id"], b["code"], b["in55"]) for b in got["boxes"]] == [
        ("img_1#1", "P.102", True), ("img_1#2", "R.306", False), ("img_1#3", "P.102", True)]
    report = t.check_pack(z, t.RUN / "crops", vlsp={t.sha256((images / "img_1.jpg").read_bytes())})
    assert report["members"] == 4 and report["crops"] == 3


def test_the_pack_check_refuses_a_source_image(tmp_path, monkeypatch):
    import zipfile
    z, index, images = _packed(tmp_path, monkeypatch)
    vlsp = {t.sha256((images / "img_1.jpg").read_bytes())}
    with zipfile.ZipFile(z, "a") as f:
        f.writestr("img_1.jpg", (images / "img_1.jpg").read_bytes())
    with pytest.raises(SystemExit, match="members differ"):
        t.check_pack(z, t.RUN / "crops", vlsp)


def test_the_pack_check_refuses_a_member_equal_to_a_vlsp_file(tmp_path, monkeypatch):
    z, index, _ = _packed(tmp_path, monkeypatch)
    first = t.RUN / "crops" / index["boxes"][0]["crop"].split("/", 1)[1]
    with pytest.raises(SystemExit, match="bytes of a VLSP file"):
        t.check_pack(z, t.RUN / "crops", {t.sha256(first.read_bytes())})


def test_the_pack_check_refuses_extra_index_fields(tmp_path, monkeypatch):
    z, index, _ = _packed(tmp_path, monkeypatch)
    index["boxes"][0]["question"] = "x"
    t.write_zip(z, index, t.RUN / "crops")
    with pytest.raises(SystemExit, match="other fields"):
        t.check_pack(z, t.RUN / "crops", set())


def test_the_real_zip_if_built():
    import zipfile
    if not t.ZIP.exists():
        pytest.skip("data/external/kaggle_vlsp_test1.zip not built here")
    with zipfile.ZipFile(t.ZIP) as f:
        names = f.namelist()
        index = json.loads(f.read("index.json"))
    assert sorted(names) == sorted(["index.json"] + [b["crop"] for b in index["boxes"]])
    assert all(n == "index.json" or (n.startswith("crops/") and n.endswith(".jpg")) for n in names)
    assert len(index["labels"]["sha256"]) == 64 and set(index["boxes"][0]) == set(t.INDEX_BOX_FIELDS)


# ------------------------------------------------------------------ the report
CODES3 = ["P.102", "P.103a", "P.127"]


def _write_preds(path, index, replies):
    parse = t.make_parser(CODES3)
    lines = [{"id": b["id"], "key": b["key"], "variant": v, "raw": by_id[b["id"]], "pred": parse(by_id[b["id"]])}
             for v, by_id in replies.items() for b in index["boxes"]]
    path.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in lines), encoding="utf-8")


def test_the_report_splits_inside_and_outside_and_drops_small_boxes(tmp_path):
    rows, _ = t.select_boxes({"img_1": _rec("img_1", [
        _box([0, 0, 50, 50], "P.102"), _box([60, 0, 110, 50], "P.103a"), _box([120, 0, 140, 20], "P.102"),
        _box([150, 0, 200, 50], "IE.452"), _box([210, 0, 260, 50], "R.411")])}, set(CODES3))
    index = t.make_index(rows, {"sha256": "0" * 64, "lines": 1}, "Q")
    p = tmp_path / "predictions.jsonl"
    _write_preds(p, index, {
        "base": {"img_1#1": "P.103a", "img_1#2": "P.103a", "img_1#3": "không rõ", "img_1#4": "IE.452",
                 "img_1#5": "P.127"},
        "finetune": {"img_1#1": "P.102", "img_1#2": "P.103b", "img_1#3": "P.102", "img_1#4": "P.127",
                     "img_1#5": "P.127"}})
    s = t.summarize(index, t.read_predictions(p), CODES3)
    i, o = s["inside_55"], s["outside_55"]
    assert i["n"] == 3 and i["small"] == 1
    assert i["base"]["exact"]["correct"] == 1 and i["finetune"]["exact"]["correct"] == 2
    assert i["finetune"]["exact_without_small"] == {"n": 2, "correct": 1, "accuracy": 0.5}
    assert i["finetune"]["unparsed"] == 1                            # P.103b is not listed
    assert i["base"]["unparsed"] == 1
    assert i["per_code"]["P.102"] == {"n": 2, "base": 0, "finetune": 2}
    assert i["confusions"]["base"]["P.102"] == {"P.103a": 1, "None": 1}
    assert o["n"] == 2 and o["by_kind"] == {"guide": 1, "lane": 1}
    assert o["base"]["answered_a_listed_code"]["correct"] == 1
    assert o["finetune"]["answered_a_listed_code"]["correct"] == 2
    assert o["base"]["unlisted_code_in_reply"] == {"IE.452": 1}
    assert o["finetune"]["by_kind"]["lane"] == {"n": 1, "answered_a_listed_code": 1}
    assert [r["finetune"] for r in s["records"]] == ["P.102", None, "P.102", "P.127", "P.127"]
    assert "| exact, bỏ khung nhỏ |" in t.markdown(s)


def test_the_report_refuses_missing_misparsed_or_doubled_predictions(tmp_path):
    rows, _ = t.select_boxes({"img_1": _rec("img_1", [_box([0, 0, 50, 50], "P.102")])}, {"P.102"})
    index = t.make_index(rows, {"sha256": "0" * 64, "lines": 1}, "Q")
    p = tmp_path / "predictions.jsonl"
    one = {"id": "img_1#1", "key": rows[0]["key"], "variant": "base", "raw": "P.102", "pred": "P.102"}
    p.write_text(json.dumps(one) + "\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="without a prediction"):
        t.summarize(index, t.read_predictions(p), ["P.102"])
    p.write_text(json.dumps(one) + "\n" + json.dumps({**one, "variant": "finetune", "pred": "P.103a"}) + "\n",
                 encoding="utf-8")
    with pytest.raises(SystemExit, match="Kaggle parsed"):
        t.summarize(index, t.read_predictions(p), ["P.102", "P.103a"])
    p.write_text(json.dumps(one) + "\n" + json.dumps(one) + "\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="two predictions"):
        t.read_predictions(p)




def test_run_json_must_match_the_packed_index_and_the_setup(tmp_path):
    rows, _ = t.select_boxes({"img_1": _rec("img_1", [_box([0, 0, 50, 50], "P.102")])}, {"P.102"})
    index = t.make_index(rows, {"sha256": "0" * 64, "lines": 1}, "Q")
    run = {"model": t.MODEL_ID, "revision": t.MODEL_REVISION, "img_side": 256, "max_new_tokens": 12,
           "decoding": "greedy", "enable_thinking": False, "boxes": 1, "labels_sha256": "0" * 64,
           "question_sha256": t.sha256(b"Q"), "gpu": "Tesla T4", "peak_vram_gb": 9.1,
           "seconds_per_box": {"base": 1.5, "finetune": 1.7}, "versions": {"peft": "0.18.1"}}
    p = tmp_path / "run.json"
    p.write_text(json.dumps(run), encoding="utf-8")
    got = t.kaggle_run(p, index)
    assert got["peak_vram_gb"] == 9.1 and got["versions"] == {"peft": "0.18.1"} and "labels_sha256" not in got
    p.write_text(json.dumps({**run, "labels_sha256": "1" * 64}), encoding="utf-8")
    with pytest.raises(SystemExit, match="labels_sha256"):
        t.kaggle_run(p, index)
