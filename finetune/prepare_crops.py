"""Cut sign crops from the Roboflow set for a sign-code classifier. Trains nothing, and only
reads the source data.

Training is allowed only when both hold:
* the overlap check with the VLSP images (finetune/check_external.py, part 3, in
  reports/external_check/report.json) ran on train, train_dev, public and private, and every group
  holding a matched Roboflow image is listed in VLSP_EXCLUDED (the run stops otherwise);
* the test record (pytest --junitxml=reports/external_check/tests.xml) shows every file of
  REQUIRED_TESTS run with no failure or error, and no skip in the leakage and split tests.
summary.json says whether training is allowed, with the dates and results. Run the tests after
this script and then this script again, so the status reads the new record.

1. Images without boxes are dropped; train, valid and test are pooled.
2. Labels found wrong by eye are corrected or left out (RELABEL, DROP_SCENES, DROP_LABELS,
   DROP_BOXES). Then class names become catalog codes (RENAME, DROP); any other name must be in
   the catalog. All this happens before any crop is chosen.
3. Boxes with a side under 32 px are dropped. A crop is the box plus 10% of its width/height on
   each side, clipped to the image.
4. Per class: at most 8 crops from one video, taken from frames far apart, and at most 300 in all,
   dealt out evenly over the videos.
5. train/dev is about 80/20 by crops, split by unit. A unit is a set of videos (or of photos that
   are not from a video) joined by near-duplicate images or by SAME_ROAD, so no video or near-duplicate group is
   in both. Classes seen in 1-2 videos go to train only ("không đo được": can't be measured);
   classes seen in 3 or more must be in both, or they are reported.

"Video" also covers a scene of loose photos: photos image_<n>.jpg joined as near-duplicates
count as one video, named single_<lowest n>.

    python finetune/prepare_crops.py
        -> data/external/roboflow59_crops/{crops/, crops.jsonl, sources.json, summary.json}
           reports/external_check/{C,D}.html     (all gitignored)

C shows up to 12 crops per code, D every crop.
"""

from __future__ import annotations

import argparse
import base64
import datetime as dt
import html
import io
import json
import os
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from finetune.check_external import (  # noqa: E402
    DATA, catalog_names, components, hash_all, load_coco, near_pairs,
)

OUT = ROOT / "data/external/roboflow59_crops"
PAGE = ROOT / "reports/external_check/C.html"
CHECK = ROOT / "reports/external_check/report.json"
VLSP_SPLITS = ("train", "train_dev", "public", "private")
TESTS = ROOT / "reports/external_check/tests.xml"
# Required for training (owner, 2026-12-21). The perception tests are run and reported but not
# required; their fallback tests need the local pictogram copies, which are not built.
REQUIRED_TESTS = ("tests/test_prepare_crops.py", "tests/test_make_split.py", "tests/test_leakage_guard.py")
NO_SKIP = ("test_prepare_crops", "test_make_split", "test_leakage_guard")

# Roboflow groups (prepare_crops units) left out for matching VLSP images, fixed here so they stay
# out whatever the report says: unit -> reason. The checks of 2026-12-21 (before and after the
# last label fixes) found no Roboflow image matching any VLSP train, train_dev, public or private
# image, so nothing is left out.
VLSP_EXCLUDED: dict[str, str] = {}
SEED = 20261220

RENAME = {"R.434": "I.434a", "R.407a": "I.407a", "R.409": "I.409", "R.425": "I.425",
          "P.245a": "W.245a",
          "S.509a": "W.239b"}   # owner, 2026-12-21: the height-clearance triangle is W.239b
DROP = {"sign"}

# Labels checked box by box (2026-12-21): (video, class in the source) -> (class, reason).
# Every box of the pair shows the new sign; none was right as it stood.
RELABEL = {
    ("IMG_4147-MOV", "W.207c"): ("W.203c", "the sign shows a road narrowing on the right, not a side road"),
    ("IMG_4222-MOV", "W.205a"): ("W.207c", "a side road from the left, not a crossroads"),
    ("IMG_4071-MOV", "P.103a"): ("P.103b", "a right-turn arrow over a car: no right turn for cars"),
    ("IMG_4197-MOV", "W.202b"): ("W.202a", "the first bend goes left; the same sign is W.202a in other frames"),
    ("IMG_4104-MOV", "P.123a"): ("P.103c", "a car under the left-turn arrow: no left turn for cars"),
    ("IMG_4220-MOV", "W.205b"): ("W.205d", "a T-junction; the same sign is W.205d in other frames"),
    ("IMG_4096-MOV", "W.235"): ("W.225", "two children, not a divided road"),
}
# Left out by the owner (2026-12-21).
DROP_SCENES = {"single_357": "far, blurred signs with unreliable labels"}
DROP_LABELS = {
    ("IMG_4140-MOV", "P.103b"): "a truck under the arrow, not a car",
    ("IMG_4064-MOV", "W.207a"): "too blurred to read",
    ("IMG_4064-MOV", "W.245a"): "too blurred to read",
    ("single_293", "P.130"): "owner, by eye",
    ("single_175", "W.245a"): "owner, by eye",
}
# Single boxes, keyed by (source image without ".rf.<hash>", class in the source, bbox); the page
# D and E numbers are those of the D and E pages the owner reviewed on 2026-12-21. The P.106b boxes of
# IMG_4042, IMG_4167 and IMG_4168 were read one by one: those reading "<2,5t" or "\u22642,5t" are
# left out, those reading "2,5t" are kept.
BOX_RELABEL = {
    ('image_106_jpg', 'P.130', (756, 446, 88.59, 96.85)): ("P.131a", "D #1235: a no-parking sign, not no-stopping"),
}
DROP_BOXES = {
    ('IMG_4068-MOV_out0009_png', 'P.131a', (1208, 648, 47.09, 46.77)): "E #22: too blurred or covered",
    ('IMG_4071-MOV_out0006_png', 'P.131a', (810, 580, 37.02, 36.52)): "E #24: too blurred or covered",
    ('IMG_4186-MOV_out0054_png', 'P.131a', (874, 660, 106.54, 115.78)): "E #25: too blurred or covered",
    ('IMG_4032-MOV_out0016_png', 'W.203b', (612, 677, 37.14, 32.91)): "E #27: too blurred or covered",
    ('IMG_4022-MOV_out0064_png', 'W.245a', (921, 597, 43.84, 41.36)): "E #64: too blurred or covered",
    ('IMG_4022-MOV_out0095_png', 'W.245a', (1409, 597, 41.08, 36.68)): "E #67: too blurred or covered",
    ('IMG_4071-MOV_out0050_png', 'P.103a', (558, 402, 99.05, 103.11)): "D #303: owner, by eye",
    ('IMG_4186-MOV_out0069_png', 'P.127', (524, 100, 111.97, 112)): "D #884: owner, by eye",
    ('IMG_4051-MOV_out0025_png', 'P.130', (182, 685, 36.37, 37.96)): "D #1009: owner, by eye",
    ('IMG_4062-MOV_out0005_png', 'P.131a', (5, 773, 50.24, 76.02)): "D #1286: owner, by eye",
    ('IMG_4068-MOV_out0006_png', 'P.131a', (1203, 669, 43.4, 42.3)): "D #1304: owner, by eye",
    ('IMG_4071-MOV_out0004_png', 'P.131a', (783, 601, 34.13, 35.28)): "D #1310: owner, by eye",
    ('IMG_4186-MOV_out0052_png', 'P.131a', (822, 652, 112.05, 111.14)): "D #1509: owner, by eye",
    ('IMG_4032-MOV_out0014_png', 'W.203b', (386, 625, 37.14, 32.91)): "D #1870: owner, by eye",
    ('IMG_4221-MOV_out0014_png', 'W.207b', (163, 909, 44.05, 34.61)): "D #2129: owner, by eye",
    ('IMG_4221-MOV_out0015_png', 'W.207b', (111, 978, 34.4, 33.58)): "D #2130: owner, by eye",
    ('IMG_4224-MOV_out0002_png', 'W.207b', (306, 787, 40.29, 35.91)): "D #2139: owner, by eye",
    ('IMG_4224-MOV_out0006_png', 'W.207b', (105, 749, 40.29, 37.59)): "D #2140: owner, by eye",
    ('IMG_4216-MOV_out0003_png', 'W.224', (759, 430, 209.02, 180.57)): "D #2375: owner, by eye",
    ('IMG_4216-MOV_out0004_png', 'W.224', (749, 365, 228.59, 212.96)): "D #2376: owner, by eye",
    ('IMG_4216-MOV_out0005_png', 'W.224', (756, 338, 228.59, 212.96)): "D #2377: owner, by eye",
    ('IMG_4032-MOV_out0014_png', 'W.227', (478, 634, 37.31, 33.25)): "D #2480: owner, by eye",
    ('IMG_4022-MOV_out0061_png', 'W.245a', (357, 753, 34.53, 33.64)): "D #2526: owner, by eye",
    ('IMG_4022-MOV_out0094_png', 'W.245a', (1364, 633, 44.42, 38.16)): "D #2529: owner, by eye",
    ('IMG_4042-MOV_out0004_png', 'P.106b', (820, 300, 213.9, 231.75)): "reads \u2264/<2,5t",
    ('IMG_4042-MOV_out0005_png', 'P.106b', (754, 295, 223.61, 240.9)): "reads \u2264/<2,5t",
    ('IMG_4042-MOV_out0009_png', 'P.106b', (906, 283, 203.04, 221.47)): "reads \u2264/<2,5t",
    ('IMG_4042-MOV_out0010_png', 'P.106b', (1020, 272, 218.59, 240.35)): "reads \u2264/<2,5t",
    ('IMG_4042-MOV_out0011_png', 'P.106b', (1114, 284, 233.45, 255.21)): "reads \u2264/<2,5t",
    ('IMG_4167-MOV_out0001_png', 'P.106b', (169, 663, 159.02, 151.05)): "reads \u2264/<2,5t",
    ('IMG_4167-MOV_out0005_png', 'P.106b', (0, 891, 122.5, 168.34)): "reads \u2264/<2,5t",
    ('IMG_4167-MOV_out0014_png', 'P.106b', (0, 937, 254.5, 143.5)): "reads \u2264/<2,5t",
    ('IMG_4167-MOV_out0015_png', 'P.106b', (281, 751, 248.06, 259.36)): "reads \u2264/<2,5t",
    ('IMG_4167-MOV_out0016_png', 'P.106b', (529, 579, 258.93, 256.76)): "reads \u2264/<2,5t",
    ('IMG_4167-MOV_out0018_png', 'P.106b', (694, 367, 307.68, 298.01)): "reads \u2264/<2,5t",
    ('IMG_4167-MOV_out0020_png', 'P.106b', (652, 359, 330.53, 330.7)): "reads \u2264/<2,5t",
    ('IMG_4167-MOV_out0025_png', 'P.106b', (546, 353, 516.27, 534.01)): "reads \u2264/<2,5t",
    ('IMG_4167-MOV_out0026_png', 'P.106b', (512, 296, 589.05, 594.95)): "reads \u2264/<2,5t",
    ('IMG_4167-MOV_out0028_png', 'P.106b', (738, 0, 771.03, 736.99)): "reads \u2264/<2,5t",
    ('IMG_4168-MOV_out0001_png', 'P.106b', (586, 594, 150.99, 164.06)): "reads \u2264/<2,5t",
    ('IMG_4168-MOV_out0002_png', 'P.106b', (609, 557, 176.18, 193.39)): "reads \u2264/<2,5t",
    ('IMG_4168-MOV_out0006_png', 'P.106b', (513, 382, 176.49, 175.2)): "reads \u2264/<2,5t",
    ('IMG_4168-MOV_out0007_png', 'P.106b', (544, 367, 177.84, 184.11)): "reads \u2264/<2,5t",
    ('IMG_4168-MOV_out0012_png', 'P.106b', (906, 440, 211.83, 212.56)): "reads \u2264/<2,5t",
    ('IMG_4168-MOV_out0013_png', 'P.106b', (984, 405, 218.09, 241.38)): "reads \u2264/<2,5t",
    ('IMG_4168-MOV_out0014_png', 'P.106b', (1018, 363, 230.08, 230.82)): "reads \u2264/<2,5t",
    ('IMG_4168-MOV_out0018_png', 'P.106b', (839, 286, 266.84, 265.51)): "reads \u2264/<2,5t",
    ('IMG_4168-MOV_out0020_png', 'P.106b', (976, 343, 288.23, 315.8)): "reads \u2264/<2,5t",
    ('IMG_4168-MOV_out0021_png', 'P.106b', (1065, 362, 301.35, 303.03)): "reads \u2264/<2,5t",
    ('IMG_4168-MOV_out0022_png', 'P.106b', (1105, 337, 315.58, 317.14)): "reads \u2264/<2,5t",
    ('IMG_4168-MOV_out0024_png', 'P.106b', (928, 301, 351.69, 349.67)): "reads \u2264/<2,5t",
("image_229_jpg", "P.127", (675, 553, 55.64, 39.67)): "the box is off the sign, mostly sky"}

MIN_SIDE, MARGIN = 32, 0.10
PER_VIDEO, PER_CLASS = 8, 300
DEV_SHARE, MIN_VIDEOS = 0.2, 3

# Loose photos checked by eye: the same scene, although the hashes keep them in separate groups.
SAME_SCENE = [(175, 188), (214, 229), (229, 237), (357, 362)]
# Videos of one stretch of road (owner, 2026-12-21): separate videos, but always in the same split.
SAME_ROAD = [("IMG_4004-MOV", "IMG_4005-MOV", "IMG_4006-MOV", "IMG_4007-MOV")]


# ------------------------------------------------------------------ grouping
def number(im: dict) -> int:
    """Frame number in a video, or the number of a loose photo."""
    return int(re.search(r"_out(\d+)" if im["video"] else r"(\d+)", im["file"]).group(1))


def group(images: list[dict], pairs: list[tuple[int, int]],
          same_scene: list[tuple[int, int]] = SAME_SCENE,
          same_road: list[tuple[str, ...]] = SAME_ROAD) -> None:
    """Set im["source"] (video or photo scene) and im["unit"] (sources that must stay together)."""
    links = list(pairs)
    first: dict[str, int] = {}
    photo = {}
    for i, im in enumerate(images):
        if im["video"]:
            links.append((first.setdefault(im["video"], i), i))
        else:
            photo[number(im)] = i
    joined = [(photo[a], photo[b]) for a, b in same_scene if a in photo and b in photo]

    loose = [(i, j) for i, j in pairs if not images[i]["video"] and not images[j]["video"]]
    for g in components(len(images), loose + joined):
        low = min(number(images[i]) for i in g)
        for i in g:
            images[i]["source"] = images[i]["video"] or f"single_{low:03d}"
    road = [(first[r[0]], first[v]) for r in same_road for v in r[1:] if r[0] in first and v in first]
    for g in components(len(images), links + joined + road):
        name = min(images[i]["source"] for i in g)
        for i in g:
            images[i]["unit"] = name


# ------------------------------------------------------------------ choosing crops
def corrected(im: dict, name: str, bbox, used: Counter) -> str | None:
    """The box's class after the by-eye corrections, or None to leave it out. `used` counts the
    boxes each correction touched."""
    for key, table in ((im["source"], DROP_SCENES), ((im["source"], name), DROP_LABELS),
                       ((im["stem"], name, tuple(bbox)), DROP_BOXES)):
        if key in table:
            used[key] += 1
            return None
    if (im["stem"], name, tuple(bbox)) in BOX_RELABEL:
        used[im["stem"], name, tuple(bbox)] += 1
        return BOX_RELABEL[im["stem"], name, tuple(bbox)][0]
    if (im["source"], name) in RELABEL:
        used[im["source"], name] += 1
        return RELABEL[im["source"], name][0]
    return name


def to_code(name: str, catalog) -> str | None:
    if name in DROP:
        return None
    code = RENAME.get(name, name)
    if code not in catalog:
        raise SystemExit(f"class {name!r} -> {code!r} is not in the catalog")
    return code


def spread(cands: list[dict], k: int) -> list[dict]:
    """Up to k candidates in farthest-point order on the frame number; the first is the largest
    box. A second box from a frame already used comes last, as its distance is 0."""
    left = sorted(cands, key=lambda c: (-c["area"], c["frame"], c["box"]))
    out = []
    while left and len(out) < k:
        best = max(left, key=lambda c: min((abs(c["frame"] - o["frame"]) for o in out), default=0))
        left.remove(best)
        out.append(best)
    return out


def select(cands: list[dict], rng: random.Random) -> list[dict]:
    """Apply the per-video and per-class limits, one crop per video per round."""
    by = defaultdict(lambda: defaultdict(list))
    for c in cands:
        by[c["code"]][c["source"]].append(c)
    out = []
    for code in sorted(by):
        queues = [spread(v, PER_VIDEO) for _, v in sorted(by[code].items())]
        rng.shuffle(queues)
        rounds = [q[r] for r in range(PER_VIDEO) for q in queues if r < len(q)]
        out += rounds[:PER_CLASS]
    return out


def crop_box(bbox, w: int, h: int) -> tuple[int, int, int, int]:
    x, y, bw, bh = bbox
    mx, my = bw * MARGIN, bh * MARGIN
    return (max(0, int(np.floor(x - mx))), max(0, int(np.floor(y - my))),
            min(w, int(np.ceil(x + bw + mx))), min(h, int(np.ceil(y + bh + my))))


# ------------------------------------------------------------------ splitting
def split_units(rows: list[dict], restarts: int = 40) -> dict[str, str]:
    """unit -> train | dev. Units holding a class seen in fewer than MIN_VIDEOS videos are fixed
    to train. The others are flipped until no flip or swap helps: first every measurable class on
    both sides, then each class and the total near DEV_SHARE."""
    videos = defaultdict(set)
    for r in rows:
        videos[r["code"]].add(r["source"])
    units = sorted({r["unit"] for r in rows})
    classes = sorted(c for c in videos if len(videos[c]) >= MIN_VIDEOS)
    fixed = {r["unit"] for r in rows if len(videos[r["code"]]) < MIN_VIDEOS}
    ui, ci = {u: k for k, u in enumerate(units)}, {c: k for k, c in enumerate(classes)}
    x = np.zeros((len(units), len(classes) + 1))      # last column: all crops
    for r in rows:
        x[ui[r["unit"]], -1] += 1
        if r["code"] in ci:
            x[ui[r["unit"]], ci[r["code"]]] += 1
    total = x.sum(0)
    free = np.array([ui[u] for u in units if u not in fixed], dtype=int)

    def cost(dev: np.ndarray) -> np.ndarray:
        missing = ((dev[..., :-1] == 0) | (dev[..., :-1] == total[:-1])).sum(-1)
        off = (dev / total - DEV_SHARE) ** 2
        return 100 * missing + off[..., :-1].sum(-1) + 10 * off[..., -1]

    rng = np.random.default_rng(SEED)
    best, best_cost = np.zeros(len(units), dtype=bool), np.inf
    for _ in range(restarts if len(free) else 0):
        dev = np.zeros(len(units), dtype=bool)
        dev[free] = rng.random(len(free)) < DEV_SHARE
        cur = float(cost(x[dev].sum(0)))
        while True:
            now = x[dev].sum(0)
            delta = np.where(dev[free, None], -x[free], x[free])
            one = cost(now + delta)
            two = cost(now + delta[:, None] + delta[None])
            np.fill_diagonal(two, np.inf)
            a, b = np.unravel_index(two.argmin(), two.shape)
            flip = [free[one.argmin()]] if one.min() <= two[a, b] else [free[a], free[b]]
            new = float(min(one.min(), two[a, b]))
            if new >= cur - 1e-12:
                break
            dev[flip] = ~dev[flip]
            cur = new
        if cur < best_cost:
            best, best_cost = dev.copy(), cur
    return {u: "dev" if best[k] else "train" for k, u in enumerate(units)}


def class_table(rows: list[dict], names) -> list[dict]:
    out = []
    for code in sorted({r["code"] for r in rows}):
        rs = [r for r in rows if r["code"] == code]
        n = {s: sum(r["split"] == s for r in rs) for s in ("train", "dev")}
        v = {s: len({r["source"] for r in rs if r["split"] == s}) for s in ("train", "dev")}
        videos = len({r["source"] for r in rs})
        if videos < MIN_VIDEOS:
            note = "không đo được"
        elif not n["train"] or not n["dev"]:
            note = "KHÔNG CHIA ĐƯỢC: chỉ có ở một tập"
        else:
            note = ""
        out.append({"code": code, "name_vi": names[code][1], "crops_train": n["train"],
                    "crops_dev": n["dev"], "videos_train": v["train"], "videos_dev": v["dev"],
                    "note": note})
    return sorted(out, key=lambda r: (-r["crops_train"] - r["crops_dev"], r["code"]))


def vlsp_check(path: Path = CHECK) -> tuple[dict, set[str]]:
    """The VLSP overlap result and the Roboflow images that matched. Allowed only when every split
    was compared. Private appears as counts only."""
    if not path.exists():
        return {"allowed": False, "why": f"no overlap check ({path.name} is missing)"}, set()
    vlsp = json.loads(path.read_text(encoding="utf-8")).get("vlsp", {})
    missing = [s for s in VLSP_SPLITS if vlsp.get(s, {}).get("status") != "ok"]
    if missing:
        return {"allowed": False, "why": f"the overlap check did not run on {', '.join(missing)}"}, set()
    matched = set().union(*(vlsp[s]["roboflow_matches"] for s in VLSP_SPLITS))
    counts = {s: vlsp[s]["roboflow_images_with_copy"] for s in VLSP_SPLITS}
    if any(counts.values()) and not matched:
        return {"allowed": False, "why": "the report counts matches but names none (an old report?)"}, set()
    result = {s: {"vlsp_images": vlsp[s]["vlsp_images"], "vlsp_images_with_copy": vlsp[s]["vlsp_images_with_copy"],
                  "roboflow_images_with_copy": vlsp[s]["roboflow_images_with_copy"],
                  "closest_distance": vlsp[s].get("closest_distance")} for s in VLSP_SPLITS}
    return {"allowed": True, "checked": vlsp["checked"], "roboflow_images_compared": vlsp["roboflow_images"],
            "result": result}, matched


def tests_check(path: Path = TESTS) -> dict:
    """Did the required tests all run and pass? Reads the JUnit record pytest wrote."""
    import fnmatch
    import xml.etree.ElementTree as ET

    if not path.exists():
        return {"passed": False, "why": f"no test record ({path.name}); run pytest with --junitxml"}
    cases = list(ET.parse(path).getroot().iter("testcase"))   # collection errors are testcases too
    files = defaultdict(Counter)
    for c in cases:
        name = c.get("classname", "").replace(".", "/") + ".py"
        state = ("failed" if c.find("failure") is not None else "error" if c.find("error") is not None
                 else "skipped" if c.find("skipped") is not None else "passed")
        files[name][state] += 1
    missing = [g for g in REQUIRED_TESTS if not any(fnmatch.fnmatch(f, g) for f in files)]
    required = [f for f in files if any(fnmatch.fnmatch(f, g) for g in REQUIRED_TESTS)]
    bad = {f: dict(files[f]) for f in required if files[f]["failed"] or files[f]["error"]}
    others = {f: dict(n) for f, n in files.items() if f not in required and (n["failed"] or n["error"])}
    skipped = {f: n["skipped"] for f, n in files.items() if n["skipped"] and any(k in f for k in NO_SKIP)}
    result = {"run": dt.datetime.fromtimestamp(path.stat().st_mtime).isoformat(timespec="minutes"),
              "files": {f: dict(n) for f, n in sorted(files.items())},
              "not_required_failing": others}
    why = ([f"not run: {', '.join(missing)}"] if missing else []) + \
          ([f"failed: {', '.join(bad)}"] if bad else []) + \
          ([f"skipped where no skip is allowed: {', '.join(skipped)}"] if skipped else [])
    return {"passed": not why, **({"why": "; ".join(why)} if why else {}), **result}


# ------------------------------------------------------------------ page C
CSS = """body{font:15px/1.5 system-ui,sans-serif;margin:24px;background:#f4f4f2;color:#1c1c1a}
h2{font-size:18px;margin:28px 0 8px}h2 small{font-weight:400;color:#5c5c57}
div{display:flex;flex-wrap:wrap;gap:10px}figure{margin:0;background:#fff;border:1px solid #d5d5d0;
padding:6px;width:140px}img{width:140px;height:140px;object-fit:contain;background:#e8e8e4}
figcaption{font-size:12px;color:#5c5c57;overflow-wrap:anywhere}figcaption b{font-size:16px;color:#1c1c1a}"""


def write_page(path: Path, rows: list[dict], table: list[dict], out: Path, limit: int = 12) -> int:
    n, parts = 0, []
    for t in table:
        seen = {}
        for r in sorted((r for r in rows if r["code"] == t["code"]), key=lambda r: -r["area"]):
            seen.setdefault(r["source"], r)               # the largest crop of each video
        picks = random.Random(SEED).sample(sorted(seen.values(), key=lambda r: r["crop"]),
                                           min(limit, len(seen)))
        figs = []
        for r in sorted(picks, key=lambda r: (r["split"] == "dev", r["source"])):
            n += 1
            with Image.open(out / r["crop"]) as im:
                im.thumbnail((200, 200), Image.LANCZOS)
                buf = io.BytesIO()
                im.save(buf, "JPEG", quality=82)
            figs.append(f'<figure id="{n}"><img alt="Ảnh {n}: {t["code"]}" src="data:image/jpeg;base64,'
                        f'{base64.b64encode(buf.getvalue()).decode()}"><figcaption><b>#{n}</b> '
                        f'{t["code"]} · {r["split"]}<br>{html.escape(r["source"])}</figcaption></figure>')
        old = sorted({r["original_class"] for r in rows if r["code"] == t["code"]} - {t["code"]})
        parts.append(f'<h2>{t["code"]}: {html.escape(t["name_vi"])} <small>train {t["crops_train"]} ảnh / '
                     f'{t["videos_train"]} video, dev {t["crops_dev"]} ảnh / {t["videos_dev"]} video'
                     f'{"; gồm nhãn gốc " + ", ".join(old) if old else ""}'
                     f'{"; " + t["note"] if t["note"] else ""}</small></h2><div>{"".join(figs)}</div>')
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        '<!doctype html><html lang="vi"><meta charset="utf-8"><meta name="viewport" '
        f'content="width=device-width"><title>C: ảnh cắt theo mã biển</title><style>{CSS}</style>'
        f'<h1>C: ảnh cắt theo mã biển</h1><p>{n} ảnh, {len(table)} mã. Mỗi mã tối đa {limit} ảnh, mỗi ảnh '
        'từ một video khác nhau. Ghi lại số thứ tự (#) của ảnh không đúng mã hoặc không đọc được.</p>'
        + "".join(parts) + "</html>", encoding="utf-8")
    return n


def data_uri(im: Image.Image, side: int) -> str:
    im = im.convert("RGB")
    im.thumbnail((side, side), Image.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=80)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


CSS_D = CSS + """figure{width:100px;padding:4px}img{width:100px;height:100px}figcaption b{font-size:14px}
h3{font-size:13px;margin:10px 0 4px;color:#5c5c57}.fix{outline:3px solid #c25a00}
.big figure{width:200px}.big img{width:200px;height:200px}"""


def write_full_page(folder: Path, rows: list[dict], table: list[dict], out: Path, extra: list[tuple],
                    max_bytes: int = 20_000_000) -> list[Path]:
    """D.html: every crop, by code and then by video; D1.html and D2.html (and so on) over
    max_bytes. The last page ends with S.509a (`extra`), which is not in the data."""
    n, sections = 0, []
    for t in sorted(table, key=lambda t: t["code"]):
        mine = sorted((r for r in rows if r["code"] == t["code"]), key=lambda r: (r["source"], r["crop"]))
        parts, video = [], None
        for r in mine:
            if r["source"] != video:
                video = r["source"]
                parts.append(f'{"</div>" if parts else ""}<h3>{html.escape(video)} · {r["split"]}</h3><div>')
            n += 1
            fixed = RENAME.get(r["original_class"], r["original_class"]) != r["code"]
            with Image.open(out / r["crop"]) as im:
                src = data_uri(im, 100)
            parts.append(f'<figure id="{n}"{" class=fix" if fixed else ""}><img alt="Ảnh {n}: {t["code"]}" '
                         f'src="{src}"><figcaption><b>#{n}</b>'
                         f'{"<br>gốc: " + r["original_class"] if fixed else ""}</figcaption></figure>')
        sections.append(f'<h2>{t["code"]}: {html.escape(t["name_vi"])} <small>train {t["crops_train"]} ảnh / '
                        f'{t["videos_train"]} video, dev {t["crops_dev"]} ảnh / {t["videos_dev"]} video'
                        f'{"; " + t["note"] if t["note"] else ""}</small></h2>{"".join(parts)}</div>')

    largest: dict[str, tuple] = {}
    for im, bbox in sorted(extra, key=lambda e: -e[1][2] * e[1][3]):
        largest.setdefault(im["source"], (im, bbox))
    figs = []
    for k, (source, (im, bbox)) in enumerate(list(largest.items())[:12], 1):
        with Image.open(im["path"]) as photo:
            src = data_uri(photo.crop(crop_box(bbox, *photo.size)), 200)
        figs.append(f'<figure id="S{k}"><img alt="S.509a {k}" src="{src}"><figcaption><b>S{k}</b><br>'
                    f'{html.escape(source)}</figcaption></figure>')
    if figs:
        sections.append(f'<h2>Riêng: S.509a <small>chưa đưa vào dữ liệu; {len(figs)} ảnh, mỗi ảnh từ một video '
                        f'khác nhau</small></h2><div class="big">{"".join(figs)}</div>')

    pages, size = [[]], 0
    for s in sections:
        if pages[-1] and size + len(s.encode()) > max_bytes - 10_000:
            pages.append([])
            size = 0
        pages[-1].append(s)
        size += len(s.encode())
    for old in folder.glob("D*.html"):
        if re.fullmatch(r"D\d*\.html", old.name):
            old.unlink()
    paths = []
    for k, body in enumerate(pages, 1):
        name = "D" if len(pages) == 1 else f"D{k}"
        paths.append(folder / f"{name}.html")
        paths[-1].write_text(
            '<!doctype html><html lang="vi"><meta charset="utf-8"><meta name="viewport" '
            f'content="width=device-width"><title>{name}: toàn bộ ảnh cắt</title><style>{CSS_D}</style>'
            f'<h1>{name}: toàn bộ ảnh cắt</h1><p>Tổng {n} ảnh, {len(table)} mã, xếp theo mã rồi theo video. '
            'Viền cam: nhãn đã sửa so với nhãn gốc. Ghi lại số thứ tự (#) của ảnh sai mã hoặc không đọc '
            'được.</p>' + "".join(body) + "</html>", encoding="utf-8")
    return paths


def write_new_page(path: Path, new: list[dict], table: list[dict], out: Path) -> Path:
    """E.html: only the crops that an earlier run did not have, by code and then by video."""
    names = {t["code"]: t["name_vi"] for t in table}
    n, parts = 0, []
    for code in sorted({r["code"] for r in new}):
        figs = []
        for r in sorted((r for r in new if r["code"] == code), key=lambda r: (r["video"], r["crop"])):
            n += 1
            with Image.open(out / r["crop"]) as im:
                src = data_uri(im, 140)
            figs.append(f'<figure id="{n}"><img alt="Ảnh {n}: {code}" src="{src}"><figcaption><b>#{n}</b> {code}'
                        f' · {r["split"]}<br>{html.escape(r["video"])}'
                        f'{"<br>gốc: " + r["original_class"] if r["original_class"] != code else ""}</figcaption></figure>')
        parts.append(f'<h2>{code}: {html.escape(names[code])} <small>{len(figs)} ảnh mới</small></h2>'
                     f'<div>{"".join(figs)}</div>')
    css = CSS + "figure{width:140px}img{width:140px;height:140px}"
    path.write_text(
        '<!doctype html><html lang="vi"><meta charset="utf-8"><meta name="viewport" content="width=device-width">'
        f'<title>E: ảnh cắt mới</title><style>{css}</style><h1>E: ảnh cắt chưa có trong trang D cũ</h1>'
        f'<p>{n} ảnh, xếp theo mã rồi theo video.</p>' + "".join(parts) + "</html>", encoding="utf-8")
    return path


# ------------------------------------------------------------------ main
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=DATA)
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--page", type=Path, default=PAGE)
    ap.add_argument("--new-since", type=Path, help="an earlier crops.jsonl: page E shows the crops not in it")
    ap.add_argument("--workers", type=int, default=min(6, os.cpu_count() or 1))
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    if args.out.resolve().is_relative_to(args.data.resolve()):
        raise SystemExit("--out must not be inside the source data")

    names = catalog_names()
    every, boxes, _ = load_coco(args.data)
    images = [im for im in every if im["boxes"]]
    hashes = hash_all([im["path"] for im in images], args.workers)
    group(images, near_pairs(hashes))
    check, matched = vlsp_check()
    found = {im["unit"] for im in images if f"{im['split']}/{im['file']}" in matched}
    if found - VLSP_EXCLUDED.keys():
        raise SystemExit(f"groups with a VLSP match missing from VLSP_EXCLUDED: {sorted(found - VLSP_EXCLUDED.keys())}")
    images = [im for im in images if im["unit"] not in VLSP_EXCLUDED]
    tests = tests_check()

    dropped, used, cands = Counter(), Counter(), []
    for im, h in zip(images, hashes):
        for k in im["boxes"]:
            b = boxes[k]
            name = corrected(im, b["cls"], b["bbox"], used)
            if name is None:
                dropped["by-eye corrections"] += 1
                continue
            code = to_code(name, names)
            if code is None:
                dropped[f"class {b['cls']}"] += 1
            elif min(b["bbox"][2:]) < MIN_SIDE:
                dropped[f"side under {MIN_SIDE} px"] += 1
            else:
                cands.append({"code": code, "source": im["source"], "unit": im["unit"], "image": im,
                              "frame": number(im), "box": k, "area": b["bbox"][2] * b["bbox"][3],
                              "bbox": b["bbox"], "original_class": b["cls"], "size": h[2:4]})
    unused = (RELABEL.keys() | BOX_RELABEL.keys() | DROP_SCENES.keys() | DROP_LABELS.keys() | DROP_BOXES.keys()) - used.keys()
    if unused:
        raise SystemExit(f"corrections that match no box: {sorted(map(str, unused))}")
    chosen = select(cands, random.Random(SEED))
    split = split_units(chosen)

    args.out.mkdir(parents=True, exist_ok=True)
    index = args.out / "crops.jsonl"
    if index.exists():                # remove the crops of the previous run, and nothing else
        for line in index.read_text(encoding="utf-8").splitlines():
            (args.out / json.loads(line)["crop"]).unlink(missing_ok=True)
    per_image = defaultdict(list)
    for c in chosen:
        per_image[c["image"]["path"]].append(c)
    rows = []
    for path, cs in per_image.items():
        with Image.open(path) as im:
            im = im.convert("RGB")
            for c in cs:
                s = split[c["unit"]]
                rel = f"crops/{s}/{c['code']}/{c['source']}_{c['frame']:04d}_{c['box']}.jpg"
                area = crop_box(c["bbox"], *c["size"])
                (args.out / rel).parent.mkdir(parents=True, exist_ok=True)
                im.crop(area).save(args.out / rel, quality=95)
                rows.append({"crop": rel, "code": c["code"], "video": c["source"],
                             "source_image": f"{c['image']['split']}/{c['image']['file']}", "split": s,
                             "group": c["unit"], "original_class": c["original_class"],
                             "bbox": c["bbox"], "crop_box": area, "source": c["source"],
                             "area": c["area"]})
    rows.sort(key=lambda r: (r["split"] == "dev", r["code"], r["crop"]))
    internal = {"source", "area"}
    index.write_text("".join(json.dumps({k: v for k, v in r.items() if k not in internal},
                                        ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    # every image with a box, also those no crop was taken from, so the tests can check all of them
    (args.out / "sources.json").write_text(json.dumps(
        {f"{im['split']}/{im['file']}": {"video": im["source"], "group": im["unit"],
                                         "split": split.get(im["unit"])} for im in images},
        indent=1, ensure_ascii=False) + "\n", encoding="utf-8")

    table = class_table(rows, names)
    count = Counter(r["split"] for r in rows)
    if check["allowed"] and tests["passed"]:
        status = (f"ALLOWED to train: overlap check with VLSP train, train_dev, public and private run on "
                  f"{check['checked']} ({len(matched)} Roboflow images matched); required tests passed "
                  f"({tests['run']})")
    else:
        why = ([check["why"] + " (finetune/check_external.py, part 3)"] if not check["allowed"] else []) + \
              ([tests["why"]] if not tests["passed"] else [])
        status = "DO NOT TRAIN yet: " + "; ".join(why)
    summary = {"status": status,
               "vlsp_overlap": {**check, "groups_left_out": VLSP_EXCLUDED,
                                "reason": "fixed in VLSP_EXCLUDED (finetune/prepare_crops.py)" if VLSP_EXCLUDED
                                          else "no Roboflow image matched a VLSP image; nothing left out"},
               "tests": tests,
               "images_without_boxes_dropped": len(every) - len(images), "boxes_dropped": dict(dropped),
               "relabelled": [{"video": v, "from": a, "to": b, "boxes": used[v, a], "reason": why}
                              for (v, a), (b, why) in RELABEL.items()]
                             + [{"box": " ".join(map(str, k)), "from": k[1], "to": b, "boxes": used[k], "reason": why}
                                for k, (b, why) in BOX_RELABEL.items()],
               "left_out": [{"what": k if isinstance(k, str) else " ".join(map(str, k)),
                             "boxes": used[k], "reason": why}
                            for k, why in (DROP_SCENES | DROP_LABELS | DROP_BOXES).items()],
               "boxes_left": len(cands), "crops": dict(count),
               "videos": {s: len({r["source"] for r in rows if r["split"] == s}) for s in ("train", "dev")},
               "classes": table}
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
                                           encoding="utf-8")
    shown = write_page(args.page, rows, table, args.out)
    full = write_full_page(args.page.parent, rows, table, args.out, [])
    if args.new_since:
        old = {(r["source_image"], tuple(r["bbox"])) for r in map(json.loads,
               args.new_since.read_text(encoding="utf-8").splitlines())}
        new = [r for r in rows if (r["source_image"], tuple(r["bbox"])) not in old]
        full.append(write_new_page(args.page.parent / "E.html", new, table, args.out))

    print(json.dumps({k: v for k, v in summary.items() if k != "classes"}, indent=2, ensure_ascii=False))
    print(f"{'code':8} {'crops train':>11} {'dev':>4} {'videos train':>13} {'dev':>4}  note")
    for t in table:
        print(f"{t['code']:8} {t['crops_train']:11} {t['crops_dev']:4} {t['videos_train']:13} "
              f"{t['videos_dev']:4}  {t['note']}")
    print(f"dev share {count['dev'] / len(rows):.1%}; page: {shown} images, "
          f"{args.page.stat().st_size / 1e6:.1f} MB -> {args.page}")
    for p in full:
        print(f"every crop: {p.stat().st_size / 1e6:.1f} MB -> {p}")


if __name__ == "__main__":
    main()
