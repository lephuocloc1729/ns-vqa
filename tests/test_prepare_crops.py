"""finetune/prepare_crops.py: no video and no near-duplicate group in both train and dev.

The checks on the real crops are skipped where data/external/ is missing (it is gitignored)."""

from __future__ import annotations

import json
import random
from collections import defaultdict

import pytest

pytest.importorskip("numpy")
pytest.importorskip("PIL")

from PIL import Image  # noqa: E402

from eval.find_duplicates import RULES, hamming  # noqa: E402
from finetune import prepare_crops as pc  # noqa: E402
from finetune.check_external import DATA, catalog_names, hash_all  # noqa: E402

needs_crops = pytest.mark.skipif(not (pc.OUT / "crops.jsonl").exists() or not DATA.is_dir(),
                                 reason="no local Roboflow crops")


def in_both(records, key) -> set:
    """Values of `key` that occur in both train and dev."""
    seen = defaultdict(set)
    for r in records:
        seen[r[key]].add(r["split"])
    return {k for k, s in seen.items() if {"train", "dev"} <= s}


def near(a, b) -> bool:
    dp, dd = hamming(a[0], b[0]), hamming(a[1], b[1])
    return any(dp <= p and dd <= d for p, d in RULES)


def image(name: str, video: str | None) -> dict:
    return {"file": name, "video": video}


# ------------------------------------------------------------------ the logic, on made-up data
def test_near_duplicates_join_their_videos_into_one_unit():
    ims = [image("A-MOV_out0001.jpg", "A-MOV"), image("A-MOV_out0002.jpg", "A-MOV"),
           image("B-MOV_out0001.jpg", "B-MOV"), image("C-MOV_out0001.jpg", "C-MOV"),
           image("image_1_jpg.jpg", None), image("image_2_jpg.jpg", None),
           image("image_9_jpg.jpg", None), image("image_5_jpg.jpg", None)]
    pc.group(ims, [(1, 2), (4, 5)], same_scene=[(2, 9)])
    assert ims[0]["unit"] == ims[1]["unit"] == ims[2]["unit"] != ims[3]["unit"]
    assert [im["source"] for im in ims[:3]] == ["A-MOV", "A-MOV", "B-MOV"]
    assert {im["source"] for im in ims[4:7]} == {"single_001"}
    assert ims[7]["source"] == "single_005"


def test_videos_of_one_road_share_a_unit_but_stay_separate_videos():
    ims = [image(f"{v}-MOV_out0001.jpg", f"{v}-MOV") for v in "ABC"]
    pc.group(ims, [], same_scene=[], same_road=[("A-MOV", "C-MOV")])
    assert ims[0]["unit"] == ims[2]["unit"] != ims[1]["unit"]
    assert [im["source"] for im in ims] == ["A-MOV", "B-MOV", "C-MOV"]


def test_corrections_apply_to_the_named_video_and_class_only():
    used = defaultdict(int)

    def fix(source, name, bbox=(0, 0, 50, 50), stem=""):
        return pc.corrected({"source": source, "stem": stem}, name, bbox, used)

    assert fix("IMG_4147-MOV", "W.207c") == "W.203c"
    assert fix("IMG_4147-MOV", "W.203c") == "W.203c"
    assert fix("IMG_4148-MOV", "W.207c") == "W.207c"
    assert fix("single_357", "P.117") is None
    assert fix("IMG_4140-MOV", "P.103b") is None and fix("IMG_4140-MOV", "P.130") == "P.130"
    for stem, name, bbox in pc.DROP_BOXES:
        assert fix("any", name, list(bbox), stem) is None
        assert fix("any", name, [0, 0, 40, 40], stem) == name
    for (stem, name, bbox), (new, _) in pc.BOX_RELABEL.items():
        assert fix("any", name, list(bbox), stem) == new


def test_the_split_keeps_units_whole_and_places_classes():
    rng = random.Random(0)
    rows = [{"code": c, "source": f"v{v}", "unit": f"u{v // 2}"}
            for c in ("P.102", "P.130", "P.127") for v in rng.sample(range(40), 12) for _ in range(5)]
    rows += [{"code": "I.425", "source": "v50", "unit": "u25"}] * 4          # one video only
    split = pc.split_units(rows)
    rows = [{**r, "split": split[r["unit"]]} for r in rows]
    assert not in_both(rows, "unit") and not in_both(rows, "source")
    assert {r["split"] for r in rows if r["code"] == "I.425"} == {"train"}
    for c in ("P.102", "P.130", "P.127"):
        assert {r["split"] for r in rows if r["code"] == c} == {"train", "dev"}


def test_limits_and_spread():
    cands = [{"code": "P.102", "source": f"v{v}", "frame": f, "box": v * 1000 + f, "area": 1}
             for v in range(60) for f in range(30)]
    got = pc.select(cands, random.Random(0))
    per = defaultdict(list)
    for c in got:
        per[c["source"]].append(c["frame"])
    assert len(got) == pc.PER_CLASS and len(per) == 60 and max(map(len, per.values())) == 5
    frames = sorted(c["frame"] for c in pc.spread(cands[:30], 8))
    assert len(frames) == 8 and min(b - a for a, b in zip(frames, frames[1:])) >= 3


def test_crops_stay_inside_the_image():
    assert pc.crop_box([100, 100, 50, 40], 1000, 1000) == (95, 96, 155, 144)
    assert pc.crop_box([0, 960, 100, 40.5], 1920, 1000) == (0, 955, 110, 1000)


def test_codes():
    cat = catalog_names()
    assert all(pc.to_code(a, cat) == b for a, b in pc.RENAME.items())
    assert pc.to_code("S.509a", cat) == "W.239b" and pc.to_code("sign", cat) is None
    with pytest.raises(SystemExit):
        pc.to_code("R.434x", cat)


def test_training_needs_a_clean_test_record(tmp_path):
    def record(body):
        (tmp_path / "t.xml").write_text(f'<testsuites><testsuite errors="0">{body}</testsuite></testsuites>')
        return pc.tests_check(tmp_path / "t.xml")

    ok = "".join(f'<testcase classname="tests.{n}" name="t"/>' for n in
                 ("test_prepare_crops", "test_make_split", "test_leakage_guard", "test_perception_image"))
    assert record(ok)["passed"]
    assert not record(ok + '<testcase classname="tests.test_leakage_guard" name="x"><error/></testcase>')["passed"]
    assert not record(ok + '<testcase classname="tests.test_make_split" name="x"><failure/></testcase>')["passed"]
    slow = record(ok + '<testcase classname="tests.test_perception_eval" name="x"><error/></testcase>')
    assert slow["passed"] and "tests/test_perception_eval.py" in slow["not_required_failing"]
    assert not record(ok + '<testcase classname="tests.test_leakage_guard" name="y"><skipped/></testcase>')["passed"]
    assert record(ok + '<testcase classname="tests.test_perception_eval" name="z"><skipped/></testcase>')["passed"]
    assert not record(ok.replace("test_make_split", "test_other"))["passed"]
    assert not pc.tests_check(tmp_path / "none.xml")["passed"]


def test_the_leak_check_itself_finds_a_leak():
    assert in_both([{"video": "A", "split": "train"}, {"video": "A", "split": "dev"}], "video") == {"A"}


# ------------------------------------------------------------------ the crops on disk
@pytest.fixture(scope="module")
def rows() -> list[dict]:
    return [json.loads(x) for x in (pc.OUT / "crops.jsonl").read_text(encoding="utf-8").splitlines()]


@pytest.fixture(scope="module")
def sources() -> dict:
    return json.loads((pc.OUT / "sources.json").read_text(encoding="utf-8"))


@needs_crops
def test_no_video_group_or_image_in_both_splits(rows, sources):
    assert {r["split"] for r in rows} == {"train", "dev"}
    for key in ("video", "group", "source_image"):
        assert not in_both(rows, key), key
    # the video is read again from the file name, not taken from the script's own field
    again = [{"v": r["source_image"].split("/")[1].split("_out")[0], "split": r["split"]}
             for r in rows if "-MOV_out" in r["source_image"]]
    assert again and not in_both(again, "v")
    assert all(sources[r["source_image"]]["split"] == r["split"] for r in rows)


@needs_crops
def test_no_near_duplicate_pair_crosses_the_split(sources):
    """Hashes every image with a box again and compares each train image with each dev image."""
    files = list(sources)
    h = dict(zip(files, hash_all([DATA / f for f in files], 4)))
    train = [f for f in files if sources[f]["split"] == "train"]
    dev = [f for f in files if sources[f]["split"] == "dev"]
    assert train and dev
    assert [(a, b) for a in train for b in dev if near(h[a], h[b])] == []


@needs_crops
def test_corrections_reached_the_crops(rows, sources):
    for (video, old), (new, _) in pc.RELABEL.items():
        mine = [r for r in rows if (r["video"], r["original_class"]) == (video, old)]
        assert mine and {r["code"] for r in mine} == {new}
    for r in rows:
        assert r["video"] not in pc.DROP_SCENES
        assert (r["video"], r["original_class"]) not in pc.DROP_LABELS
        stem = r["source_image"].split("/")[1].split(".rf.")[0]
        assert (stem, r["original_class"], tuple(r["bbox"])) not in pc.DROP_BOXES
        if (stem, r["original_class"], tuple(r["bbox"])) in pc.BOX_RELABEL:
            assert r["code"] == pc.BOX_RELABEL[stem, r["original_class"], tuple(r["bbox"])][0]
    for road in pc.SAME_ROAD:
        mine = [s for s in sources.values() if s["video"] in road]
        assert {s["video"] for s in mine} == set(road) and len({s["group"] for s in mine}) == 1


@needs_crops
def test_the_rows_follow_the_rules(rows):
    cat = catalog_names()
    per_video, per_class, videos = defaultdict(int), defaultdict(int), defaultdict(set)
    for r in rows:
        assert r["code"] in cat and r["original_class"] not in pc.DROP
        assert min(r["bbox"][2:]) >= pc.MIN_SIDE
        per_video[r["code"], r["video"]] += 1
        per_class[r["code"]] += 1
        videos[r["code"]].add(r["video"])
        with Image.open(pc.OUT / r["crop"]) as im:
            x0, y0, x1, y1 = r["crop_box"]
            assert im.size == (x1 - x0, y1 - y0)
    assert max(per_video.values()) <= pc.PER_VIDEO and max(per_class.values()) <= pc.PER_CLASS
    assert all(r["split"] == "train" for r in rows if len(videos[r["code"]]) < pc.MIN_VIDEOS)
    on_disk = {p.relative_to(pc.OUT).as_posix() for p in (pc.OUT / "crops").rglob("*.jpg")}
    assert on_disk == {r["crop"] for r in rows}
