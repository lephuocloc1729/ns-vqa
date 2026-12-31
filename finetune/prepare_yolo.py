"""A one-class sign detector's data, from the Roboflow set (direction B, step 1: YOLO finds the
signs, Qwen names them). Trains nothing, and only reads the source data.

The images, the train/dev split and the VLSP overlap check are those of the sign crops
(finetune/prepare_crops.py), never new ones:
* only images with a box; the split of every image is read from roboflow59_crops/sources.json,
  which prepare_crops wrote by unit (videos and near-duplicate groups kept together);
* a unit with no crop (none was big enough, or its labels were left out) has no split there and goes
  to train: units never share a video or a near-duplicate image, so this leaks nothing;
* it refuses to run unless summary.json says training is allowed (clean VLSP check and passing
  required tests), and every image left out for a VLSP match stays out (VLSP_EXCLUDED).
No VLSP image is read.

Every class becomes the one class "sign". A detector learns from the boxes it is NOT shown too:
a real sign left unboxed teaches it to miss signs. So the by-eye corrections of prepare_crops count
differently here (BOX_FATE):
* a wrong or unreadable code (RELABEL, the P.106b "<2,5t" boxes, "too blurred or covered", a truck
  read as a car) is still a sign: the box is kept;
* a box whose place is wrong or whose reason was not written down (the scene single_357, a box off
  its sign, "owner, by eye") takes its whole image out, since the image may hold an unboxed sign.
Boxes are clipped to the image; a box under 2 px after clipping is dropped. Small boxes stay.

Frames are shrunk to MAX_SIDE on the long side (the detector trains at 640). Each image also gets
ZOOMS close-up copies, in train and in dev, like the VLSP photos (200-800 px, the sign filling much
of the picture); see zoom_crop and docs in finetune/KAGGLE_YOLO.md.

    python finetune/prepare_yolo.py
        -> data/external/roboflow59_yolo/{images,labels}/{train,dev}/, data.yaml, stats.json
           data/external/kaggle_yolo_signs.zip        (all gitignored)
"""

from __future__ import annotations

import argparse
import io
import json
import math
import random
import shutil
import sys
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from finetune.check_external import DATA, load_coco  # noqa: E402
from finetune.prepare_crops import (  # noqa: E402
    DROP_BOXES, DROP_LABELS, DROP_SCENES, OUT as CROPS, VLSP_EXCLUDED,
)

OUT = ROOT / "data/external/roboflow59_yolo"
ZIP = ROOT / "data/external/kaggle_yolo_signs.zip"
SEED = 20261222
MAX_SIDE = 1280
MIN_PX = 2                       # a box narrower or lower than this after clipping is dropped
ZOOMS = 1                        # close-up copies per image
ZOOM_FILL = (0.25, 0.85)         # the chosen sign's long side over the crop's long side
ZOOM_SIDE = (200, 800)           # the close-up's long side in px (log-uniform), as VLSP photos
ZOOM_MIN_TARGET = 32             # px: a smaller sign blown up to a close-up is only blur
ZOOM_MIN_VISIBLE = 0.6           # a sign the crop cuts must keep this share, or the crop is redrawn
SPLITS = ("train", "dev")
SIZE_BINS = ((0, 16), (16, 32), (32, 64), (64, 128), (128, 256), (256, 10**9))   # long side, px, after resizing
FRACTION_BINS = ((0, 0.05), (0.05, 0.15), (0.15, 0.4), (0.4, 1.01))             # long side / image long side
# Forbidden in the zip whatever happens: the VLSP folder's name.
VLSP_MARK = "VLSP2025-MLQA-Natural"


# ------------------------------------------------------------------ which boxes
def box_fate(source: str, stem: str, cls: str, bbox) -> tuple[str, str]:
    """("keep" | "drop_image", reason) for one source box after prepare_crops's by-eye review."""
    if source in DROP_SCENES:
        return "drop_image", f"scene {source}: {DROP_SCENES[source]}"
    if (source, cls) in DROP_LABELS:
        why = DROP_LABELS[source, cls]
        if why == "owner, by eye":                 # reason not written down: may not be a sign
            return "drop_image", f"{source} {cls}: {why}"
        return "keep", f"{source} {cls}: {why} (still a sign)"
    key = (stem, cls, tuple(bbox))
    if key in DROP_BOXES:
        why = DROP_BOXES[key]
        if "too blurred or covered" in why or why.startswith("reads"):
            return "keep", f"{why} (still a sign)"
        return "drop_image", why                   # "owner, by eye", "the box is off the sign"
    return "keep", ""


def clip(bbox, w: int, h: int) -> tuple[float, float, float, float] | None:
    """COCO [x, y, bw, bh] -> (x0, y0, x1, y1) inside the image, or None if under MIN_PX."""
    x, y, bw, bh = bbox
    x0, y0, x1, y1 = max(0.0, x), max(0.0, y), min(float(w), x + bw), min(float(h), y + bh)
    if x1 - x0 < MIN_PX or y1 - y0 < MIN_PX:
        return None
    return x0, y0, x1, y1


def yolo_line(box, w: float, h: float) -> str:
    x0, y0, x1, y1 = box
    return f"0 {(x0 + x1) / 2 / w:.6f} {(y0 + y1) / 2 / h:.6f} {(x1 - x0) / w:.6f} {(y1 - y0) / h:.6f}"


# ------------------------------------------------------------------ close-ups
def zoom_crop(boxes: list[tuple], w: int, h: int, rng: random.Random, tries: int = 30, target: tuple | None = None):
    """A close-up like a VLSP photo: a window around one sign so that the sign fills ZOOM_FILL of
    its long side, with a random aspect ratio, and a random output long side in ZOOM_SIDE.
    Returns ((x0, y0, x1, y1), boxes inside, in window coordinates, out_long_side) or None.
    A sign the window cuts must keep ZOOM_MIN_VISIBLE of its area (then it is clipped), or the
    window is drawn again: a sign cut to a sliver and left unboxed would teach the model to miss it.
    `target` (one of `boxes`) fixes the sign the window is drawn around (the synthetic close-ups of
    finetune/yolo_v2_data.py); by default it is drawn at random among the signs of ZOOM_MIN_TARGET px or more."""
    targets = [b for b in boxes if max(b[2] - b[0], b[3] - b[1]) >= ZOOM_MIN_TARGET]
    if target is not None:
        targets = [tuple(target)] if max(target[2] - target[0], target[3] - target[1]) >= ZOOM_MIN_TARGET else []
    if not targets:
        return None
    for _ in range(tries):
        t = rng.choice(targets)
        tw, th = t[2] - t[0], t[3] - t[1]
        side = max(tw, th) / rng.uniform(*ZOOM_FILL)
        aspect = math.exp(rng.uniform(math.log(0.75), math.log(1.5)))         # width / height
        cw, ch = side, side / aspect
        if aspect < 1:
            cw, ch = side * aspect, side
        cw, ch = min(max(cw, tw), w), min(max(ch, th), h)
        x0 = rng.uniform(max(0, t[2] - cw), min(t[0], w - cw))
        y0 = rng.uniform(max(0, t[3] - ch), min(t[1], h - ch))
        win = (x0, y0, x0 + cw, y0 + ch)
        inside, ok = [], True
        for b in boxes:
            ix0, iy0 = max(b[0], win[0]), max(b[1], win[1])
            ix1, iy1 = min(b[2], win[2]), min(b[3], win[3])
            if ix1 <= ix0 or iy1 <= iy0:
                continue
            seen = (ix1 - ix0) * (iy1 - iy0) / ((b[2] - b[0]) * (b[3] - b[1]))
            if seen < ZOOM_MIN_VISIBLE:
                ok = False
                break
            inside.append((ix0 - win[0], iy0 - win[1], ix1 - win[0], iy1 - win[1]))
        if ok:
            out = math.exp(rng.uniform(math.log(ZOOM_SIDE[0]), math.log(ZOOM_SIDE[1])))
            # never above the window (no detail to add), never under ZOOM_SIDE[0]: a small window is
            # blown up, like a low-resolution photo
            return win, inside, int(max(ZOOM_SIDE[0], min(out, max(cw, ch))))
    return None


# ------------------------------------------------------------------ plan
def load_sources(crops: Path = CROPS) -> tuple[dict, dict]:
    summary = json.loads((crops / "summary.json").read_text(encoding="utf-8"))
    if not summary["status"].startswith("ALLOWED"):
        raise SystemExit(f"prepare_crops says not to train: {summary['status']}")
    sources = json.loads((crops / "sources.json").read_text(encoding="utf-8"))
    return summary, sources


def plan(images: list[dict], boxes: list[dict], sources: dict, excluded: dict = VLSP_EXCLUDED) -> dict:
    """Which images go where with which boxes. Pure: reads no file."""
    out = {"images": [], "left_out": Counter(), "boxes_kept_by_review": Counter(),
           "boxes_dropped_tiny": 0, "unit_split": {}}
    for im in images:
        if not im["boxes"]:
            continue
        key = f"{im['split']}/{im['file']}"
        src = sources.get(key)
        if src is None:
            if not excluded:
                raise SystemExit(f"{key} has a box but is not in sources.json: run prepare_crops.py again")
            out["left_out"]["VLSP match (VLSP_EXCLUDED)"] += 1
            continue
        if src["group"] in excluded:
            out["left_out"]["VLSP match (VLSP_EXCLUDED)"] += 1
            continue
        fates = [box_fate(src["video"], im["stem"], boxes[k]["cls"], boxes[k]["bbox"]) for k in im["boxes"]]
        drop = [why for f, why in fates if f == "drop_image"]
        if drop:
            out["left_out"][drop[0]] += 1
            continue
        for f, why in fates:
            if why:
                out["boxes_kept_by_review"][why.split(":")[0] if why.startswith(("E #", "D #")) else why] += 1
        kept = []
        for k in im["boxes"]:
            c = clip(boxes[k]["bbox"], im["w"], im["h"])
            if c is None:
                out["boxes_dropped_tiny"] += 1
            else:
                kept.append(c)
        split = src["split"] or "train"
        out["unit_split"].setdefault(src["group"], split)
        if out["unit_split"][src["group"]] != split:
            raise SystemExit(f"unit {src['group']} is in both train and dev")
        out["images"].append({"key": key, "path": im["path"], "w": im["w"], "h": im["h"], "boxes": kept,
                              "split": split, "video": src["video"], "group": src["group"],
                              "from_crops_split": src["split"] is not None})
    return out


def bins(values, edges) -> dict:
    """Counts per [lo, hi) bin, labelled "lo-hi" ("lo+" for the open last bin)."""
    last = edges[-1]
    return {(f"{lo:g}+" if (lo, hi) == last else f"{lo:g}-{hi:g}"): int(sum(lo <= v < hi for v in values))
            for lo, hi in edges}


def write_image(im: Image.Image, path: Path, quality: int = 92) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    im.save(path, quality=quality)


def build(p: dict, out: Path, seed: int = SEED, zooms: int = ZOOMS, per_image_seed: bool = False,
          splits: tuple[str, ...] = SPLITS) -> list[dict]:
    """Write images and labels; return one row per written image.
    per_image_seed: each image draws its close-up (and JPEG quality) from its own generator,
    random.Random(f"{seed}:{key}"), so one image's close-up does not depend on which other images are
    in the set (the YOLO v2 set: dev stays fixed while the train review goes on). Off by default: the
    first set (data/external/roboflow59_yolo) drew everything from one generator in key order.
    splits: write only these splits (the generator stays per image only with per_image_seed)."""
    if tuple(splits) != SPLITS and not per_image_seed:
        raise ValueError("writing some splits only needs per_image_seed (the shared generator would drift)")
    rng = random.Random(seed)
    rows = []
    for item in sorted(p["images"], key=lambda r: r["key"]):
        if item["split"] not in splits:
            continue
        if per_image_seed:
            rng = random.Random(f"{seed}:{item['key']}")
        s, stem = item["split"], Path(item["key"]).stem.replace(".", "_")
        with Image.open(item["path"]) as src:
            src = src.convert("RGB")
            w, h = src.size
            if (w, h) != (item["w"], item["h"]):
                raise SystemExit(f"{item['key']}: size {w}x{h}, the COCO file says {item['w']}x{item['h']}")
            k = min(1.0, MAX_SIDE / max(w, h))
            full = src if k == 1 else src.resize((round(w * k), round(h * k)), Image.LANCZOS)
            fw, fh = full.size
            scaled = [tuple(v * k for v in b) for b in item["boxes"]]
            variants = [("frame", full, scaled, fw, fh)]
            for z in range(zooms):
                got = zoom_crop(item["boxes"], w, h, rng)
                if got is None:
                    continue
                win, inside, side = got
                px = tuple(round(v) for v in win)          # the crop is in whole pixels: move the boxes with it
                crop = src.crop(px)
                cw, ch = crop.size
                dx, dy = px[0] - win[0], px[1] - win[1]
                inside = [(max(0.0, b[0] - dx), max(0.0, b[1] - dy), min(cw, b[2] - dx), min(ch, b[3] - dy))
                          for b in inside]
                inside = [b for b in inside if b[2] - b[0] >= MIN_PX and b[3] - b[1] >= MIN_PX]
                r = side / max(cw, ch)
                small = crop.resize((max(1, round(cw * r)), max(1, round(ch * r))), Image.LANCZOS)
                sw, sh = small.size
                variants.append((f"zoom{z}", small, [tuple(v * sw / cw if i % 2 == 0 else v * sh / ch
                                                           for i, v in enumerate(b)) for b in inside], sw, sh))
            for kind, picture, bxs, iw, ih in variants:
                name = f"{stem}__{kind}"
                write_image(picture, out / "images" / s / f"{name}.jpg",
                            quality=92 if kind == "frame" else rng.randint(60, 92))
                lab = out / "labels" / s / f"{name}.txt"
                lab.parent.mkdir(parents=True, exist_ok=True)
                lab.write_text("".join(yolo_line(b, iw, ih) + "\n" for b in bxs), encoding="utf-8")
                rows.append({"image": f"images/{s}/{name}.jpg", "split": s, "kind": "frame" if kind == "frame" else "zoom",
                             "source_image": item["key"], "video": item["video"], "group": item["group"],
                             "size": [iw, ih], "boxes": [[round(v, 2) for v in b] for b in bxs]})
    return rows


def stats(rows: list[dict]) -> dict:
    out = {}
    for s in SPLITS:
        for kind in ("frame", "zoom"):
            rs = [r for r in rows if r["split"] == s and r["kind"] == kind]
            sides = [max(b[2] - b[0], b[3] - b[1]) for r in rs for b in r["boxes"]]
            frac = [max(b[2] - b[0], b[3] - b[1]) / max(r["size"]) for r in rs for b in r["boxes"]]
            out[f"{s}_{kind}"] = {
                "images": len(rs), "images_without_box": sum(not r["boxes"] for r in rs),
                "boxes": len(sides), "videos_or_scenes": len({r["video"] for r in rs}),
                "image_long_side_px": dict(zip(("min", "median", "max"),
                                               np.percentile([max(r["size"]) for r in rs], [0, 50, 100]).round().astype(int).tolist()))
                if rs else {},
                "box_long_side_px": dict(zip(("p5", "p25", "median", "p75", "p95"),
                                             np.percentile(sides, [5, 25, 50, 75, 95]).round(1).tolist())) if sides else {},
                "box_long_side_px_bins": bins(sides, SIZE_BINS),
                "box_share_of_image_long_side_bins": bins(frac, FRACTION_BINS),
            }
    return out


def write_zip(out: Path, zip_path: Path) -> list[str]:
    names = sorted(p.relative_to(out).as_posix() for p in out.rglob("*") if p.is_file())
    bad = [n for n in names if VLSP_MARK in n or "train_images" in n]
    if bad:
        raise SystemExit(f"VLSP files in the YOLO set: {bad[:5]}")
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_STORED) as z:   # jpg is compressed already
        for n in names:
            z.write(out / n, n)
    return names


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=DATA)
    ap.add_argument("--crops", type=Path, default=CROPS)
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--zip", type=Path, default=ZIP)
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    if args.out.resolve().is_relative_to(args.data.resolve()):
        raise SystemExit("--out must not be inside the source data")

    summary, sources = load_sources(args.crops)
    images, boxes, _ = load_coco(args.data)
    compared = summary["vlsp_overlap"]["roboflow_images_compared"]
    if compared != len(images):
        raise SystemExit(f"the VLSP check compared {compared} Roboflow images, the set has {len(images)}")
    p = plan(images, boxes, sources)

    if args.out.exists():
        shutil.rmtree(args.out)           # our own output folder only (checked above)
    rows = build(p, args.out)
    (args.out / "data.yaml").write_text(
        "# One class: every Roboflow sign class pooled (finetune/prepare_yolo.py)\n"
        "path: .\ntrain: images/train\nval: images/dev\nnames:\n  0: sign\n", encoding="utf-8")
    (args.out / "index.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
                                          encoding="utf-8")
    st = {
        "source": "Roboflow 'Vietnam-Traffic-Sign-Detection' v1 (License: Public Domain), "
                  "universe.roboflow.com/manha123a/vietnam-traffic-sign-detection-2i2j8-t8ohs",
        "split_from": "data/external/roboflow59_crops/sources.json (finetune/prepare_crops.py)",
        "crops_status": summary["status"],
        "vlsp_overlap": {"checked": summary["vlsp_overlap"]["checked"], "roboflow_images_compared": compared,
                         "matches": {s: r["roboflow_images_with_copy"] for s, r in summary["vlsp_overlap"]["result"].items()}},
        "images_with_box": sum(bool(im["boxes"]) for im in images),
        "images_without_box_left_out": sum(not im["boxes"] for im in images),
        "images_left_out": dict(p["left_out"]),
        "boxes_kept_after_review": dict(p["boxes_kept_by_review"]),
        "boxes_dropped_under_2px": p["boxes_dropped_tiny"],
        "units": {s: sum(v == s for v in p["unit_split"].values()) for s in SPLITS},
        "units_without_crop_put_in_train": sorted({i["group"] for i in p["images"] if not i["from_crops_split"]}),
        "max_side": MAX_SIDE, "zooms_per_image": ZOOMS, "zoom_fill": ZOOM_FILL, "zoom_side": ZOOM_SIDE,
        "seed": SEED,
        "splits": stats(rows),
    }
    (args.out / "stats.json").write_text(json.dumps(st, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    names = write_zip(args.out, args.zip)
    print(json.dumps({k: v for k, v in st.items() if k != "splits"}, indent=2, ensure_ascii=False))
    for k, v in st["splits"].items():
        print(k, json.dumps(v, ensure_ascii=False))
    print(f"{len(names)} files, {args.zip.stat().st_size / 1e6:.0f} MB -> {args.zip}")


if __name__ == "__main__":
    main()
