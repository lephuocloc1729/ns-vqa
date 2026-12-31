"""Score the one-class sign detector (finetune/kaggle_yolo_signs.ipynb's best.pt) on the Roboflow dev
split, locally on the CPU, the way the notebook's scoring cells do.

Why (owner, 2026-12-23): the Kaggle full run trained (60 epochs) but stopped in the scoring cell
(CUDA OOM, a list of 1279 paths made one batch), and its output kept only 500 files of the data
copy: results.csv, fitness_log.jsonl and last.pt were lost. Only best.pt was downloaded.

What it does (run it in the WSL venv that has ultralytics==8.4.253):
1. dev images and labels, stats.json and data.yaml from data/external/kaggle_yolo_signs.zip into
   --work (outside git), with the notebook's dev_frame / dev_zoom lists;
2. checkpoint checks from best.pt alone: ultralytics version, train_metrics (fitness = mAP50),
   train_results (the per-epoch log Ultralytics keeps in the checkpoint: results.csv's content).
   With no fitness_log.jsonl, "fitness = mAP50 at every epoch" can be checked at the chosen epoch only;
3. validation on dev, dev frames and dev close-ups (imgsz 640, batch 12), each saved when done;
4. precision / recall at conf 0.1 / 0.25 / 0.4 / 0.5: one prediction at conf 0.05 in batches of 16
   (saved batch by batch), greedy matching at IoU >= 0.5, best score first, each sign once;
5. train_run.json (marked eval_local_cpu) in docs/finetune/yolo_stage1/.

Stopped runs resume: finished validations and predicted images are not run again.

    ~/venvs/yolo_eval/bin/python finetune/eval_yolo_local.py --weights models/yolo/yolo26m_roboflow_sign_best.pt --work ~/yolo_eval_run

Rescoring on another dev set (--rescore, 2026-12-29): the same validation and thresholds on the dev split
of another zip (data/external/yolo_v2_dev.zip: the v2 labels, with the reviewed boards and far signs), so
round 1's detector and v2's can be compared on one set of labels. It skips step 4's check (best.pt's own
dev mAP50 belongs to round 1's labels) and writes a small record (default
docs/finetune/yolo_stage1/dev_v2_labels.json) instead of train_run.json.

    ~/venvs/yolo_eval/bin/python finetune/eval_yolo_local.py --rescore --zip data/external/yolo_v2_dev.zip --work ~/yolo_eval_v2dev
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import platform
import time
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ZIP = ROOT / "data/external/kaggle_yolo_signs.zip"
OUT = ROOT / "docs/finetune/yolo_stage1/train_run.json"
RESCORE_OUT = ROOT / "docs/finetune/yolo_stage1/dev_v2_labels.json"
ULTRALYTICS = "8.4.253"
IMGSZ, BATCH, PRED_BATCH = 640, 12, 16        # the notebook's
THRESHOLDS = (0.1, 0.25, 0.4, 0.5)
MATCH_IOU = 0.5
PRED_CONF = 0.05
PARTS = (("dev", "data.yaml"), ("dev_frame", "dev_frame.yaml"), ("dev_zoom", "dev_zoom.yaml"))


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


# ------------------------------------------------------------------ data
def extract_dev(zip_path: Path, data: Path) -> dict:
    """dev images and labels plus stats.json; the notebook's yaml files and frame/zoom lists."""
    data.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path) as z:
        names = [n for n in z.namelist() if n.startswith(("images/dev/", "labels/dev/")) and not n.endswith("/")]
        for n in names + ["stats.json"]:
            target = data / n
            if not target.exists() or target.stat().st_size != z.getinfo(n).file_size:
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(z.read(n))
    # train is never read (split="val"); the key must exist for Ultralytics' dataset check
    (data / "data.yaml").write_text(f"path: {data}\ntrain: images/dev\nval: images/dev\nnames:\n  0: sign\n")
    for kind in ("frame", "zoom"):
        files = sorted(str(p) for p in (data / "images" / "dev").glob(f"*__{kind}*.jpg"))
        (data / f"dev_{kind}.txt").write_text("\n".join(files) + "\n")
        (data / f"dev_{kind}.yaml").write_text(
            f"path: {data}\ntrain: dev_{kind}.txt\nval: dev_{kind}.txt\nnames:\n  0: sign\n")
    stats = json.loads((data / "stats.json").read_text(encoding="utf-8"))
    imgs = sorted((data / "images" / "dev").glob("*.jpg"))
    want = stats["splits"]["dev_frame"]["images"] + stats["splits"]["dev_zoom"]["images"]
    if len(imgs) != want:
        raise SystemExit(f"{len(imgs)} dev images extracted, stats.json says {want}")
    return {"stats": stats, "stats_sha256": sha256_file(data / "stats.json"), "dev_images": len(imgs)}


# ------------------------------------------------------------------ checkpoint
def checkpoint_checks(ck: dict) -> dict:
    """What best.pt alone can show. results.csv and fitness_log.jsonl are lost; Ultralytics keeps
    results.csv's content in the checkpoint as train_results, and the chosen epoch's metrics as
    train_metrics."""
    tm, tr = ck.get("train_metrics") or {}, ck.get("train_results") or {}
    problems = []
    if ck.get("version") != ULTRALYTICS:
        problems.append(f"ultralytics {ck.get('version')}, not {ULTRALYTICS}")
    map50 = tm.get("metrics/mAP50(B)")
    if map50 is None or abs(tm.get("fitness", -1) - map50) > 1e-6:
        problems.append(f"train_metrics fitness {tm.get('fitness')} is not mAP50 {map50}: the mAP50 criterion did not apply")
    epochs, per_map50 = tr.get("epoch") or [], tr.get("metrics/mAP50(B)") or []
    if not epochs or len(epochs) != len(per_map50):
        problems.append("train_results has no per-epoch mAP50")
        best_epoch = None
    else:
        top = max(per_map50)
        best_epoch = max(int(e) for e, m in zip(epochs, per_map50) if m == top)   # ties: the later epoch
        if map50 is not None and abs(per_map50[[int(e) for e in epochs].index(best_epoch)] - map50) > 1e-4:
            problems.append(f"train_metrics mAP50 {map50} is not the best epoch's ({top}, epoch {best_epoch})")
    if problems:
        raise SystemExit("checkpoint check failed: " + "; ".join(problems))
    return {
        "basis": "train_metrics and train_results stored in best.pt only (results.csv, fitness_log.jsonl and "
                 "last.pt of the Kaggle run were lost)",
        "ultralytics_version": ck["version"], "date": ck.get("date"),
        "fitness_is_map50_at_chosen_epoch": True,
        "fitness_is_map50_at_every_epoch": "not checkable: fitness_log.jsonl lost",
        "best_epoch_from_train_results": best_epoch,
        "train_metrics_match_best_epoch": True,
        "epochs_run": len(epochs),
    }


# ------------------------------------------------------------------ the notebook's matching
def iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u > 0 else 0.0


def truth(img: Path, size: tuple[int, int]) -> list[list[float]]:
    w, h = size
    out = []
    for line in (img.parent.parent.parent / "labels" / img.parent.name / (img.stem + ".txt")).read_text().split("\n"):
        if line.strip():
            _, x, y, bw, bh = map(float, line.split())
            out.append([(x - bw / 2) * w, (y - bh / 2) * h, (x + bw / 2) * w, (y + bh / 2) * h])
    return out


def pr_at(names, conf, gt, pred):
    n_gt = tp = n_pred = 0
    for name in names:
        gts, used = gt[name], set()
        preds = sorted((p for p in pred[name] if p[1] >= conf), key=lambda p: -p[1])
        n_gt += len(gts); n_pred += len(preds)
        for box, _ in preds:
            best = max(((iou(box, g), k) for k, g in enumerate(gts) if k not in used), default=(0, None))
            if best[0] >= MATCH_IOU:
                used.add(best[1]); tp += 1
    return {"conf": conf, "precision": round(tp / n_pred, 4) if n_pred else None,
            "recall": round(tp / n_gt, 4) if n_gt else None, "found": tp, "signs": n_gt, "detections": n_pred}


def at_thresholds(gt: dict, pred: dict) -> dict:
    out = {}
    for part, keep in (("dev", lambda n: True), ("dev_frame", lambda n: "__frame" in n),
                       ("dev_zoom", lambda n: "__zoom" in n)):
        names = [n for n in gt if keep(n)]
        out[part] = [pr_at(names, t, gt, pred) for t in THRESHOLDS]
    return out


# ------------------------------------------------------------------ progress
def load_preds(path: Path) -> dict:
    pred = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                r = json.loads(line)
            except json.JSONDecodeError:          # a line cut by a kill: that image runs again
                continue
            pred[r["name"]] = [(b, c) for b, c in r["boxes"]]
    return pred


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", default=str(ROOT / "models/yolo/yolo26m_roboflow_sign_best.pt"))
    ap.add_argument("--zip", default=str(ZIP))
    ap.add_argument("--work", required=True, help="scratch folder outside git (dev data, progress)")
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--rescore", action="store_true", help="score on another dev set; write a small record")
    args = ap.parse_args()
    if args.rescore and args.out == str(OUT):
        args.out = str(RESCORE_OUT)

    import torch
    import ultralytics
    from PIL import Image
    from ultralytics import YOLO

    if ultralytics.__version__ != ULTRALYTICS:
        raise SystemExit(f"ultralytics {ultralytics.__version__}, the notebook pins {ULTRALYTICS}")
    t_start = time.time()
    work, weights = Path(args.work).expanduser(), Path(args.weights)
    prog = work / "progress"
    prog.mkdir(parents=True, exist_ok=True)
    data = extract_dev(Path(args.zip), work / "data")
    ck = torch.load(weights, map_location="cpu", weights_only=False)
    checks = checkpoint_checks(ck)
    print(f"best.pt: ultralytics {ck['version']}, {ck.get('date')}, best epoch {checks['best_epoch_from_train_results']}"
          f" of {checks['epochs_run']}; {data['dev_images']} dev images", flush=True)

    model = YOLO(str(weights))
    dev = {}
    timing = json.loads((prog / "timing.json").read_text()) if (prog / "timing.json").exists() else {}
    for name, yaml in PARTS:
        done = prog / f"val_{name}.json"
        if not done.exists():
            t0 = time.time()
            m = model.val(data=str(work / "data" / yaml), split="val", imgsz=IMGSZ, batch=BATCH, device=args.device,
                          plots=False, project=str(work / "val"), name=name, exist_ok=True, verbose=False)
            done.write_text(json.dumps({"precision": round(float(m.box.mp), 4), "recall": round(float(m.box.mr), 4),
                                        "map50": round(float(m.box.map50), 4), "map50_95": round(float(m.box.map), 4)}))
            timing[f"val_{name}_seconds"] = round(time.time() - t0, 1)
            (prog / "timing.json").write_text(json.dumps(timing))
        dev[name] = json.loads(done.read_text())
        print(name, dev[name], flush=True)

    # check 4 of the notebook: validating best.pt again gives the chosen epoch's dev mAP50 (here on the CPU, fp32)
    diff = abs(dev["dev"]["map50"] - ck["train_metrics"]["metrics/mAP50(B)"])
    if diff >= 0.01 and not args.rescore:
        raise SystemExit(f"dev mAP50 {dev['dev']['map50']} here, {ck['train_metrics']['metrics/mAP50(B)']} in best.pt")
    checks["revalidated_map50"] = {"here": dev["dev"]["map50"], "train_metrics": ck["train_metrics"]["metrics/mAP50(B)"],
                                   "difference": round(diff, 5), "limit": 0.01}

    dev_imgs = sorted((work / "data" / "images" / "dev").glob("*.jpg"))
    pred_file = prog / "pred.jsonl"
    pred = load_preds(pred_file)
    todo = [str(p) for p in dev_imgs if p.name not in pred]
    t0 = time.time()
    with pred_file.open("a", encoding="utf-8") as f:
        for i in range(0, len(todo), PRED_BATCH):
            chunk = todo[i:i + PRED_BATCH]
            for r in model.predict(chunk, conf=PRED_CONF, imgsz=IMGSZ, device=args.device, verbose=False):
                boxes = [(b.xyxy[0].tolist(), float(b.conf.item())) for b in r.boxes]
                pred[Path(r.path).name] = boxes
                f.write(json.dumps({"name": Path(r.path).name, "boxes": boxes}) + "\n")
            assert model.predictor.dataset.bs == len(chunk), model.predictor.dataset.bs
            f.flush()
            if (i // PRED_BATCH) % 10 == 0:
                print(f"predict {len(pred)}/{len(dev_imgs)}", flush=True)
    if todo:
        timing["predict_seconds"] = round(timing.get("predict_seconds", 0) + time.time() - t0, 1)
        (prog / "timing.json").write_text(json.dumps(timing))
    gt = {}
    for p in dev_imgs:
        with Image.open(p) as im:
            gt[p.name] = truth(p, im.size)
    if set(pred) != set(gt):
        raise SystemExit(f"predicted {len(pred)} images, dev has {len(gt)}")
    thr = at_thresholds(gt, pred)
    for part, rows in thr.items():
        for x in rows:
            print(f"{part:9} conf {x['conf']:.2f}  precision {x['precision']}  recall {x['recall']}  "
                  f"({x['found']}/{x['signs']}, {x['detections']} khung)")

    if args.rescore:
        rec = {"what": "a trained detector scored again on another dev set's labels (finetune/eval_yolo_local.py --rescore)",
               "weights": {"path": str(weights.name), "sha256": sha256_file(weights), "date": ck.get("date"),
                           "dev_map50_in_checkpoint": ck["train_metrics"]["metrics/mAP50(B)"],
                           "note": "the checkpoint's own figure is on the dev labels it was trained with"},
               "data": {"zip": Path(args.zip).name, "zip_sha256": sha256_file(Path(args.zip)),
                        "stats_sha256": data["stats_sha256"],
                        "dev_files_sha256": data["stats"].get("dev_files_sha256"),
                        "splits": {k: {kk: v[kk] for kk in ("images", "boxes")}
                                   for k, v in data["stats"]["splits"].items() if k.startswith("dev")}},
               "scored_on": {"device": args.device, "date": dt.date.today().isoformat(),
                             "ultralytics": ultralytics.__version__, "torch": torch.__version__, "seconds": timing},
               "dev": dev, "dev_at_thresholds": {"iou": MATCH_IOU, "predicted_at_conf": PRED_CONF, **thr}}
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(rec, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"wrote {out} ({time.time() - t_start:.0f} s this session)")
        return

    tr, ta = ck["train_results"], ck.get("train_args") or {}
    times = tr.get("time") or []
    per_epoch_s = [b - a if b >= a else b for a, b in zip([0] + times, times)]
    stats = data["stats"]
    run = {
        "run": "full", "eval_local_cpu": True,
        "why_local": "the Kaggle full run trained but failed in its scoring cell (CUDA OOM: a list of 1279 paths is "
                     "one batch in Ultralytics 8.4.253); its output kept only 500 files of the data copy, so "
                     "results.csv, fitness_log.jsonl and last.pt were lost. best.pt was downloaded and scored here.",
        "scored_on": {"device": args.device, "date": dt.date.today().isoformat(), "python": platform.python_version(),
                      "ultralytics": ultralytics.__version__, "torch": torch.__version__,
                      "script": "finetune/eval_yolo_local.py", "seconds": timing,
                      "scoring_seconds": round(sum(timing.values()), 1),   # validate x3 + predict, over all sessions
                      "total_seconds_this_session": round(time.time() - t_start, 1)},
        "trained_on": {"where": "Kaggle, 1 T4 (finetune/kaggle_yolo_signs.ipynb)", "ultralytics": ck["version"],
                       "date": ck.get("date"), "pretrained": ta.get("model"),
                       "pretrained_sha256": "not recorded (the Kaggle run's train_run.json was never written)"},
        "data": {"zip": "data/external/kaggle_yolo_signs.zip", "stats_sha256": data["stats_sha256"],
                 "units": stats["units"],
                 "splits": {k: {kk: v[kk] for kk in ("images", "boxes")} for k, v in stats["splits"].items()},
                 "licence": "Roboflow Vietnam-Traffic-Sign-Detection v1: Public Domain"},
        "settings": {k: ta.get(k) for k in ("epochs", "fraction", "imgsz", "batch", "seed", "patience", "amp",
                                             "scale", "multi_scale", "mosaic", "close_mosaic", "translate",
                                             "fliplr", "degrees", "shear", "mixup", "hsv_h", "hsv_s", "hsv_v")},
        "epochs_run": checks["epochs_run"], "best_epoch": checks["best_epoch_from_train_results"],
        "checkpoint_checks": checks,
        "train_metrics_at_best": ck["train_metrics"],
        "chosen_by": "highest mAP50 on the Roboflow dev split (owner, 2026-12-22): Ultralytics' fitness set to mAP50",
        "dev_at_best": dev,
        "dev_at_thresholds": {"iou": MATCH_IOU, "predicted_at_conf": PRED_CONF, "predict_batch": PRED_BATCH, **thr},
        "per_epoch": [{"epoch": int(e), "map50": m5, "map50_95": m595, "recall": r, "precision": p}
                      for e, m5, m595, r, p in zip(tr["epoch"], tr["metrics/mAP50(B)"], tr["metrics/mAP50-95(B)"],
                                                   tr["metrics/recall(B)"], tr["metrics/precision(B)"])],
        "train_minutes": round(times[-1] / 60, 1) if times else None,
        "train_minutes_from": "train_results.time in best.pt (cumulative seconds)",
        "minutes_per_epoch_median": round(sorted(per_epoch_s)[len(per_epoch_s) // 2] / 60, 2) if per_epoch_s else None,
        "peak_vram_gb": None,
        "peak_vram_note": "not recorded: the Kaggle run's train_run.json was never written",
        "best_pt": {"sha256": sha256_file(weights), "size_bytes": weights.stat().st_size},
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(run, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"wrote {out} ({time.time() - t_start:.0f} s this session)")


if __name__ == "__main__":
    main()
