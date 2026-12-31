"""Rebuild the one-class YOLO set with the reviewed extra boxes (boards and far signs).

    python finetune/rebuild_yolo_extra.py            # plan only: what would change, nothing written
    python finetune/rebuild_yolo_extra.py --build    # write data/external/roboflow59_yolo_v2 and its Kaggle zip
    python finetune/rebuild_yolo_extra.py --dev-only # write only the v2 dev split (data/external/yolo_v2_dev.zip),
                                                     # to score round 1's detector on the new dev labels

Close-ups draw from one generator per image (prepare_yolo.build per_image_seed, 2026-12-29), so the dev
split does not change while the train review goes on: --dev-only now and --build later give the same
dev files (stats.json records their sha256).

Rules (owner, 2026-12-24):
- every candidate the owner accepted ("yes" in data/annotations/roboflow_extra_boxes_v1.jsonl, the last
  line per candidate) becomes a box of its frame, with the box as the owner left it; boards and signs
  are both class 0 "sign", as before;
- a TRAIN frame that still has an undecided BOARD candidate (reports/roboflow_extra_boxes/candidates.json)
  leaves train, its close-up with it: an unboxed board would teach "background" again;
- an undecided SIGN candidate in train is ignored (the frame stays);
- dev must be fully reviewed: --build refuses while a dev candidate is undecided, unless
  --allow-dev-undecided (dev is what the detector is chosen on).
Close-ups are cut again from the new labels with finetune/prepare_yolo.py's own rule and seed, so a
board can now be the close-up's target. The source images, the split by video and the left-out
images are prepare_yolo.py's, unchanged.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "finetune"))

import extra_boxes as X  # noqa: E402

OUT = ROOT / "data/external/roboflow59_yolo_v2"
ZIP = ROOT / "data/external/kaggle_yolo_signs_v2.zip"
DEV_OUT = ROOT / "data/external/roboflow59_yolo_v2_dev"
DEV_ZIP = ROOT / "data/external/yolo_v2_dev.zip"     # local scoring only, never uploaded
DUP_IOU = 0.7          # two accepted boxes on one frame overlapping this much are one object


def frame_id(key: str) -> str:
    """prepare_yolo's name for a source image's frame: <stem with dots as _>__frame."""
    return Path(key).stem.replace(".", "_") + "__frame"


def decide_frames(cands: list[dict], decisions: dict[str, dict], split_of: dict[str, str]) -> dict:
    """Pure. Accepted boxes per frame, train frames to drop, and what is still undecided."""
    extra: dict[str, list[dict]] = defaultdict(list)
    for cid, d in sorted(decisions.items()):
        if d["verdict"] != "yes" or d["image"] not in split_of:
            continue
        if all(X.iou(d["box"], e["box"]) < DUP_IOU for e in extra[d["image"]]):
            extra[d["image"]].append({"box": d["box"], "kind": d["kind"], "candidate": cid})
    undecided = [c for c in cands if c["id"] not in decisions]
    drop = {c["image"] for c in undecided if c["kind"] == "board" and split_of.get(c["image"]) == "train"}
    dev_open = [c for c in undecided if split_of.get(c["image"]) == "dev"]
    counts = Counter()
    for image, bs in extra.items():
        for b in bs:
            counts[f"{split_of[image]}_{b['kind']}_boxes_added"] += 1
    for image in extra:
        if image not in drop:
            counts[f"{split_of[image]}_frames_with_added_box"] += 1
    return {"extra": {k: v for k, v in extra.items() if v}, "drop_train": drop,
            "dev_undecided": {"boards": sum(c["kind"] == "board" for c in dev_open),
                              "signs": sum(c["kind"] == "sign" for c in dev_open),
                              "frames": len({c["image"] for c in dev_open})},
            "train_signs_undecided_ignored": sum(c["kind"] == "sign" and split_of.get(c["image"]) == "train"
                                                 for c in undecided),
            "counts": dict(counts)}


def apply(p: dict, fd: dict, max_side: int) -> tuple[dict, dict]:
    """prepare_yolo's plan with the extra boxes (frame px -> source px) and without the dropped frames."""
    images, dropped, added = [], Counter(), Counter()
    for item in p["images"]:
        fid = frame_id(item["key"])
        if fid in fd["drop_train"]:
            if item["split"] != "train":
                raise SystemExit(f"{fid}: only train frames are dropped")
            dropped[item["split"]] += 1
            continue
        boxes = list(item["boxes"])
        k = min(1.0, max_side / max(item["w"], item["h"]))
        for e in fd["extra"].get(fid, []):
            x0, y0, x1, y1 = (v / k for v in e["box"])
            b = (max(0.0, x0), max(0.0, y0), min(float(item["w"]), x1), min(float(item["h"]), y1))
            if b[2] - b[0] >= 2 and b[3] - b[1] >= 2:
                boxes.append(b)
                added[f"{item['split']}_{e['kind']}"] += 1
        images.append({**item, "boxes": boxes})
    return {**p, "images": images}, {"frames_dropped": dict(dropped), "boxes_added": dict(added)}


def dev_files_sha256(out: Path) -> str:
    """One sha256 over every dev image and label (name and bytes, sorted): --dev-only and --build must agree."""
    import hashlib
    h = hashlib.sha256()
    for p in sorted(q for q in out.rglob("*") if q.is_file() and q.parent.name == "dev"):
        h.update(p.relative_to(out).as_posix().encode() + b"\0" + p.read_bytes())
    return h.hexdigest()


def main() -> None:
    from finetune import prepare_yolo as PY        # numpy, Pillow: the eval extra

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--candidates", type=Path, default=X.OUT / "candidates.json")
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--dev-only", action="store_true", help="write only the dev split (local scoring)")
    ap.add_argument("--allow-dev-undecided", action="store_true")
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--zip", type=Path, default=ZIP)
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")

    cands = json.loads(args.candidates.read_text(encoding="utf-8"))["candidates"]
    decisions = X.latest_results()
    split_of = {f["id"]: f["split"] for f in X.frames()}
    fd = decide_frames(cands, decisions, split_of)

    summary, sources = PY.load_sources(PY.CROPS)
    images, boxes, _ = PY.load_coco(PY.DATA)
    p = PY.plan(images, boxes, sources)
    keys = {frame_id(i["key"]) for i in p["images"]}
    unknown = (set(fd["extra"]) | fd["drop_train"]) - keys
    if unknown:
        raise SystemExit(f"{len(unknown)} frames not in prepare_yolo's plan, e.g. {sorted(unknown)[:2]}")
    p2, changed = apply(p, fd, PY.MAX_SIDE)
    train_frames = sum(i["split"] == "train" for i in p["images"])
    report = {
        "candidates_file": str(args.candidates.relative_to(ROOT)) if args.candidates.is_relative_to(ROOT) else str(args.candidates),
        "decisions": len(decisions), "accepted": sum(d["verdict"] == "yes" for d in decisions.values()),
        "train_frames_before": train_frames,
        "train_frames_dropped": len(fd["drop_train"]),
        "train_frames_dropped_share": round(len(fd["drop_train"]) / train_frames, 4) if train_frames else None,
        "dev_frames": sum(i["split"] == "dev" for i in p["images"]),
        "dev_undecided": fd["dev_undecided"],
        "train_sign_candidates_undecided_ignored": fd["train_signs_undecided_ignored"],
        **changed,
    }
    print(json.dumps(report, indent=1, ensure_ascii=False))
    if not (args.build or args.dev_only):
        print("plan only: nothing written (--build to write the set)")
        return
    if fd["dev_undecided"]["frames"] and not args.allow_dev_undecided:
        raise SystemExit("dev still has undecided candidates: review them first (or --allow-dev-undecided)")
    if args.dev_only:
        args.out, args.zip = (DEV_OUT, DEV_ZIP) if args.out == OUT else (args.out, args.zip)
    if args.out.resolve() == PY.OUT.resolve():
        raise SystemExit("--out must not be the current set (data/external/roboflow59_yolo)")
    if args.out.exists():
        shutil.rmtree(args.out)
    rows = PY.build(p2, args.out, per_image_seed=True, splits=("dev",) if args.dev_only else PY.SPLITS)
    (args.out / "data.yaml").write_text(
        "# One class: every Roboflow sign class pooled, plus the reviewed extra boxes "
        "(finetune/rebuild_yolo_extra.py)\npath: .\ntrain: images/train\nval: images/dev\nnames:\n  0: sign\n",
        encoding="utf-8")
    (args.out / "index.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
                                          encoding="utf-8")
    old = json.loads((PY.OUT / "stats.json").read_text(encoding="utf-8"))
    st = {**{k: old[k] for k in ("source", "split_from", "crops_status", "vlsp_overlap") if k in old},
          "rebuilt_from": "finetune/prepare_yolo.py plan + finetune/rebuild_yolo_extra.py",
          "extra_boxes": {**report, "results_file": "data/annotations/roboflow_extra_boxes_v1.jsonl",
                          "results_sha256": X.sha256_file(X.RESULTS),
                          "dropped_frames": sorted(fd["drop_train"])},
          "max_side": PY.MAX_SIDE, "zooms_per_image": PY.ZOOMS, "seed": PY.SEED, "per_image_seed": True,
          "written_splits": ["dev"] if args.dev_only else list(PY.SPLITS),
          "dev_files_sha256": dev_files_sha256(args.out), "splits": PY.stats(rows)}
    (args.out / "stats.json").write_text(json.dumps(st, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    names = PY.write_zip(args.out, args.zip)
    print(f"{len(names)} files -> {args.zip}")


if __name__ == "__main__":
    main()
