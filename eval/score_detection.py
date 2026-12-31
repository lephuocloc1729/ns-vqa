"""Test 2, detection only: how many hand-drawn sign boxes of VLSP train_dev a YOLO model finds.
Run locally on the CPU (owner, 2026-12-23): the VLSP images never leave the machine.

Ground truth is data/annotations/vlsp_boxes_v1/boxes.jsonl (tools/annotate_boxes), one record per
image: the images whose pass 1 is done (boxes and codes), train_dev only. Per image:
* every main-sign box is a sign to find, "không rõ" (unreadable) boxes included (counted apart too);
* a standalone local notice (NOT_IN_CATALOG with its text, `ignore_in_scoring` of export_signs)
  and every auxiliary-plate box are ignored: a detection on one is neither found nor extra;
* an image marked "no signs" has nothing to find, and every detection on it is extra.

A detection finds a sign when their IoU is >= 0.5 (greedy, highest score first, one sign per
detection). The model's classes are ignored: any class is "a sign" (the vtsdb100 model has 92), and
detections of a multi-class model that overlap (IoU >= DEDUPE_IOU) are merged into the best one,
so one sign read as two classes is one detection.

Reported per model and per confidence threshold: recall, extra detections, images where no sign
was found, recall by the sign's size (its long side over the image's long side, and in px), recall
by kind (a code inside the stage-1 classifier's 55 / guide board I., IE. / lane board R.411,
R.412, R.415 / other sign / no code), and every missed sign (image, box size, code).
Each image is also drawn with its boxes (local only), and --summary writes ids and figures only.

    python eval/score_detection.py --model new=/path/best.pt \\
        --model vtsdb100=models/yolo/yolo26m_vtsdb100_best.pt [--annotator An] [--imgsz 640] \\
        [--summary docs/finetune/yolo_stage1/vlsp_test2.json]
        -> eval/runs/test2_detection/<time>/{report.json, per_image.jsonl, images/}   (gitignored)

Needs the `yolo` extra (ultralytics). Reads train_dev images only.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TOOL = ROOT / "tools" / "annotate_boxes"
sys.path.insert(0, str(TOOL))

import content  # noqa: E402  (tools/annotate_boxes)
import server   # noqa: E402

IOU = 0.5
DEDUPE_IOU = 0.7
LOW_CONF = 0.05                       # predict once at this, then score at each threshold
THRESHOLDS = (0.1, 0.25, 0.4, 0.5)
SHARE_BINS = ((0, 0.05), (0.05, 0.15), (0.15, 0.4), (0.4, 1.01))
PX_BINS = ((0, 32), (32, 64), (64, 128), (128, 256), (256, 10**9))
OUT = ROOT / "eval" / "runs" / "test2_detection"
CODES_55 = ROOT / "data" / "external" / "roboflow59_crops" / "meta.json"   # the stage-1 classifier's codes
KINDS = ("in55", "guide", "lane", "other", "no_code")
DRAW_CONF = 0.25


def kind(code: str, codes55: set[str]) -> str:
    """in55 / guide (I., IE.) / lane (R.411, R.412, R.415) / other / no_code (unreadable, no code)."""
    if not code or code == content.NOT_IN_CATALOG:
        return "no_code"
    if code in codes55:
        return "in55"
    if re.match(r"IE?\.", code):
        return "guide"
    if re.match(r"R\.41[125]", code):
        return "lane"
    return "other"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


# ------------------------------------------------------------------ ground truth
def choose_records(latest: dict, allowed: set[str], annotator: str | None = None) -> dict[str, dict]:
    """image_id -> the record to score: pass 1 done, train_dev only. With `annotator`, only theirs;
    otherwise the most recently saved done record of the image."""
    out = {}
    for (image, who), r in sorted(latest.items(), key=lambda kv: kv[1].get("saved_at", "")):
        if image not in allowed or not r.get("done"):
            continue
        if annotator and who != annotator:
            continue
        out[image] = r
    return out


def ground_truth(record: dict, codes55: set[str] | None = None) -> dict:
    """{"signs": [{"box", "unreadable", "code", "kind"}], "ignore": [box, ...], "size": (w, h)}"""
    signs, ignore = [], []
    if not record.get("no_signs"):
        for b in record.get("boxes") or []:
            if content.is_notice(b):
                ignore.append([float(v) for v in b["box"]])
            else:
                code = b.get("code") or ""
                signs.append({"box": [float(v) for v in b["box"]], "unreadable": bool(b.get("unreadable")),
                              "code": code, "kind": kind(code, codes55 or set())})
            ignore += [[float(v) for v in p["box"]] for p in b.get("plates") or [] if p.get("box")]
    w, h = record["image_size"]
    return {"signs": signs, "ignore": ignore, "size": (w, h)}


# ------------------------------------------------------------------ matching
def iou(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def dedupe(preds: list[dict], thr: float = DEDUPE_IOU) -> list[dict]:
    """Class-agnostic: drop a detection that overlaps a higher-scored kept one by >= thr."""
    kept = []
    for p in sorted(preds, key=lambda p: -p["score"]):
        if all(iou(p["box"], k["box"]) < thr for k in kept):
            kept.append(p)
    return kept


def match(gt: dict, preds: list[dict], conf: float, thr: float = IOU) -> dict:
    """Greedy, highest score first. Returns found flags per sign and the extra detections."""
    found = [False] * len(gt["signs"])
    extra, ignored = [], 0
    for p in sorted((p for p in preds if p["score"] >= conf), key=lambda p: -p["score"]):
        best, best_iou = None, thr
        for k, s in enumerate(gt["signs"]):
            if not found[k]:
                v = iou(p["box"], s["box"])
                if v >= best_iou:
                    best, best_iou = k, v
        if best is not None:
            found[best] = True
        elif any(iou(p["box"], g) >= thr for g in gt["ignore"]):
            ignored += 1
        else:
            extra.append(p)
    return {"found": found, "extra": extra, "ignored": ignored}


def size_bin(box, size, bins, relative: bool) -> str:
    side = max(box[2] - box[0], box[3] - box[1])
    v = side / max(size) if relative else side
    for lo, hi in bins:
        if lo <= v < hi:
            return f"{lo:g}+" if (lo, hi) == bins[-1] else f"{lo:g}-{hi:g}"
    return "?"


def score(gts: dict[str, dict], preds: dict[str, list[dict]], conf: float) -> dict:
    """Aggregate over images. `preds` holds every image of `gts` (an empty list for none)."""
    n = tp = extra = ignored = 0
    missed_all, unread, missed = [], [0, 0], []
    by_share, by_px, by_kind = {}, {}, {}
    for image, gt in gts.items():
        m = match(gt, preds[image], conf)
        n += len(gt["signs"])
        tp += sum(m["found"])
        extra += len(m["extra"])
        ignored += m["ignored"]
        if gt["signs"] and not any(m["found"]):
            missed_all.append(image)
        for s, f in zip(gt["signs"], m["found"]):
            for table, bins, rel in ((by_share, SHARE_BINS, True), (by_px, PX_BINS, False)):
                cell = table.setdefault(size_bin(s["box"], gt["size"], bins, rel), [0, 0])
                cell[0] += f
                cell[1] += 1
            if s["unreadable"]:
                unread[0] += f
                unread[1] += 1
            cell = by_kind.setdefault(s.get("kind", "no_code"), [0, 0])
            cell[0] += f
            cell[1] += 1
            if not f:
                b = s["box"]
                missed.append({"image": image, "code": s.get("code", ""), "unreadable": s["unreadable"],
                               "w": round(b[2] - b[0]), "h": round(b[3] - b[1]),
                               "share": round(max(b[2] - b[0], b[3] - b[1]) / max(gt["size"]), 3)})
    with_signs = sum(bool(g["signs"]) for g in gts.values())

    def rate(a, b):
        return {"found": a, "of": b, "recall": round(a / b, 4) if b else None}

    order = lambda bins: [f"{lo:g}+" if (lo, hi) == bins[-1] else f"{lo:g}-{hi:g}" for lo, hi in bins]  # noqa: E731
    return {
        "conf": conf, "images": len(gts), "images_with_signs": with_signs,
        "signs": n, "found": tp, "recall": round(tp / n, 4) if n else None,
        "extra": extra, "extra_per_image": round(extra / len(gts), 3) if gts else None,
        "on_ignored_boxes": ignored,
        "images_with_signs_none_found": len(missed_all), "none_found": sorted(missed_all),
        "unreadable_signs": rate(*unread),
        "by_share_of_image": {k: rate(*by_share[k]) for k in order(SHARE_BINS) if k in by_share},
        "by_long_side_px": {k: rate(*by_px[k]) for k in order(PX_BINS) if k in by_px},
        "by_kind": {k: rate(*by_kind[k]) for k in KINDS if k in by_kind},
        "missed": missed,
    }


# ------------------------------------------------------------------ the models
def predict(weights: Path, images: dict[str, Path], imgsz: int, conf: float = LOW_CONF) -> dict[str, list[dict]]:
    from ultralytics import YOLO   # the `yolo` extra; AGPL-3.0

    model = YOLO(str(weights))
    out = {}
    for image, path in images.items():
        r = model.predict(str(path), conf=conf, imgsz=imgsz, verbose=False)[0]
        names = r.names
        out[image] = dedupe([{"box": [float(v) for v in b.xyxy[0].tolist()], "score": float(b.conf.item()),
                              "label": str(names[int(b.cls.item())])} for b in r.boxes])
    return out


def draw(path: Path, gt: dict, m: dict, preds: list[dict], out: Path) -> None:
    """The image with its boxes, at DRAW_CONF: found sign green, missed sign red, ignored box grey,
    extra detection orange, other detections blue (local only, under eval/runs/)."""
    from PIL import Image, ImageDraw
    with Image.open(path) as im:
        im = im.convert("RGB")
    d = ImageDraw.Draw(im)
    lw = max(2, round(max(im.size) / 400))
    for g in gt["ignore"]:
        d.rectangle(g, outline=(150, 150, 150), width=lw)
    extra = {id(p) for p in m["extra"]}
    for p in preds:
        if p["score"] >= DRAW_CONF:
            d.rectangle(p["box"], outline=(255, 140, 0) if id(p) in extra else (40, 110, 255), width=lw)
            d.text((p["box"][0] + 2, p["box"][3] + 2), f"{p['score']:.2f}", fill=(40, 110, 255))
    for s, f in zip(gt["signs"], m["found"]):
        d.rectangle(s["box"], outline=(0, 190, 0) if f else (230, 0, 0), width=lw)
        d.text((s["box"][0] + 2, max(0, s["box"][1] - 12)), s.get("code") or "?", fill=(0, 190, 0) if f else (230, 0, 0))
    out.parent.mkdir(parents=True, exist_ok=True)
    im.save(out, quality=90)


def summary(report: dict, records: dict, labels_sha: str, old: dict | None) -> dict:
    """ids and figures only (no image, no question)."""
    out = {k: report[k] for k in ("images_labelled", "of_train_dev", "annotators", "iou", "imgsz")}
    out["labels"] = {"file": "data/annotations/vlsp_boxes_v1/boxes.jsonl", "sha256": labels_sha,
                     "records": "last line per image" + (f", annotator {report['annotator']}" if report.get("annotator") else "")}
    out["scored"] = "signs: main-sign boxes, unreadable included; ignored: local notices (ignore_in_scoring) and plate boxes"
    out["models"] = report["models"]
    if old:
        out["reference_not_rerun"] = old
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", action="append", required=True, help="name=path/to/weights.pt (repeat)")
    ap.add_argument("--boxes", type=Path, default=server.BOXES)
    ap.add_argument("--annotator", help="score only this annotator's records")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--summary", type=Path, help="also write ids and figures only here (e.g. docs/finetune/yolo_stage1/vlsp_test2.json)")
    ap.add_argument("--no-draw", action="store_true", help="skip the per-image drawings")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")

    codes55 = set(json.loads(CODES_55.read_text(encoding="utf-8"))["codes"]) if CODES_55.exists() else set()
    if len(codes55) != 55:
        raise SystemExit(f"{CODES_55} missing or not 55 codes: the by-kind figures need the classifier's codes")
    allowed = set(server.dev_images())
    records = choose_records(server.latest(args.boxes), allowed, args.annotator)
    if not records:
        raise SystemExit("no train_dev image has pass 1 done yet")
    gts = {i: ground_truth(r, codes55) for i, r in records.items()}
    paths = {i: server.image_file(i, allowed) for i in sorted(gts)}
    models = dict(m.split("=", 1) for m in args.model)
    labels_sha = sha256_file(args.boxes)

    run = args.out / dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    run.mkdir(parents=True, exist_ok=True)
    report = {"images_labelled": len(gts), "of_train_dev": len(allowed), "annotators":
              sorted({r["annotator"] for r in records.values()}), "annotator": args.annotator, "iou": IOU,
              "imgsz": args.imgsz, "labels_sha256": labels_sha, "models": {}}
    per_image = []
    for name, weights in models.items():
        t0 = dt.datetime.now()
        preds = predict(Path(weights), paths, args.imgsz)
        secs = (dt.datetime.now() - t0).total_seconds()
        report["models"][name] = {"weights": weights, "weights_sha256": sha256_file(Path(weights)),
                                  "predict_seconds": round(secs, 1), "by_conf": [score(gts, preds, c) for c in THRESHOLDS]}
        for i in sorted(gts):
            m = match(gts[i], preds[i], DRAW_CONF)
            per_image.append({"model": name, "image": i, "signs": len(gts[i]["signs"]), "found": sum(m["found"]),
                              "extra": len(m["extra"]), "detections": preds[i]})
            if not args.no_draw:
                draw(paths[i], gts[i], m, preds[i], run / "images" / name / f"{i}.jpg")
    (run / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (run / "per_image.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in per_image),
                                         encoding="utf-8")
    if args.summary:
        old = {"model": "yolo26m_vtsdb100", "images_with_no_sign_found": "23/40",
               "note": "earlier check on 40 labelled train_dev images (docs/status.md); weights not on this machine, not run again"}
        args.summary.parent.mkdir(parents=True, exist_ok=True)
        args.summary.write_text(json.dumps(summary(report, records, labels_sha, old), indent=2, ensure_ascii=False) + "\n",
                                encoding="utf-8")

    print(f"{len(gts)}/{len(allowed)} train_dev images labelled; IoU >= {IOU}")
    print(f"{'model':12} {'conf':>5} {'recall':>8} {'found':>9} {'extra':>6} {'none found':>11}  by share of image")
    for name, m in report["models"].items():
        for s in m["by_conf"]:
            share = "  ".join(f"{k}: {v['found']}/{v['of']}" for k, v in s["by_share_of_image"].items())
            print(f"{name:12} {s['conf']:5.2f} {s['recall'] if s['recall'] is not None else '-':>8} "
                  f"{s['found']:>4}/{s['signs']:<4} {s['extra']:6} {s['images_with_signs_none_found']:>5}/"
                  f"{s['images_with_signs']:<5}  {share}")
    print(f"-> {run}")


if __name__ == "__main__":
    main()
