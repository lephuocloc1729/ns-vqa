"""Machine proposes, person reviews: boxes the Roboflow YOLO labels miss (guide/lane boards, far signs).

The board audit (2026-12-23, `finetune/board_audit.py`): 30 of 200 train frames show a guide or lane board
with no box (~23% of train frames, weighted by video). Far ordinary signs are missed too. This tool
makes candidates on every Roboflow FRAME of data/external/roboflow59_yolo (train and dev; close-ups are
cut again later from the corrected labels) for the owner to accept or reject by eye:

- boards: YOLOE (Ultralytics' open-vocabulary YOLO, text prompts, no training), prompts in BOARD_PROMPTS;
  the DISTRACTOR_PROMPTS (billboards, shop signs, ...) only take away board detections they overlap;
- signs: our one-class detector models/yolo/yolo26m_roboflow_sign_best.pt at a low threshold.
A candidate is kept only if it overlaps no existing box (IoU < 0.3). No Claude call; no VLSP file.

    python finetune/extra_boxes.py probe   --model yoloe-26m-seg.pt --imgsz 1280   # WSL venv; the 60 audit frames
    python finetune/extra_boxes.py report-probe                                    # Windows or WSL; no model
    python finetune/extra_boxes.py probe-candidates                                # the 60 frames' candidates
    python finetune/extra_boxes.py serve --candidates candidates_probe.json        # review them first
    python finetune/extra_boxes.py detect yoloe ; detect signs                      # WSL venv; every frame, resumable
    python finetune/extra_boxes.py propose --board-conf 0.2                         # candidates from the stored detections
    python finetune/extra_boxes.py serve                                            # the review page

Model runs need the `yolo` venv (torch, ultralytics 8.4.253; WSL `~/venvs/yolo_eval`); run them from a
work folder outside the repo, since Ultralytics downloads weights into the current folder.
Licences: docs/finetune/extra_boxes.md.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import threading
import time
from collections import defaultdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlparse

ROOT = Path(__file__).resolve().parents[1]
YOLO_DATA = ROOT / "data" / "external" / "roboflow59_yolo"
AUDIT = ROOT / "data" / "annotations" / "roboflow_board_audit_v1.jsonl"
RESULTS = ROOT / "data" / "annotations" / "roboflow_extra_boxes_v1.jsonl"
OUT = ROOT / "reports" / "roboflow_extra_boxes"
SIGN_WEIGHTS = ROOT / "models" / "yolo" / "yolo26m_roboflow_sign_best.pt"
HOST = "127.0.0.1"
SEED = 20261223

BOARD_PROMPTS = [
    "blue road guide sign board with place names and arrows",
    "green road guide sign board with place names and arrows",
    "road direction sign board",
    "street name sign",
    "lane direction sign board",
    "overhead lane sign board with arrows",
]
LANE_PROMPTS = {"lane direction sign board", "overhead lane sign board with arrows"}
DISTRACTOR_PROMPTS = [
    "advertising billboard",
    "shop sign",
    "traffic light",
    "circular traffic sign",
    "triangular warning sign",
    "vehicle",
]
KEEP_IOU = 0.3            # a candidate must overlap every existing box less than this
DISTRACTOR_IOU = 0.5      # a distractor scoring higher over a board detection removes it
MIN_SIDE = 12             # px, on the original frame
GROUP_GAP = 12            # frame numbers apart, within one video
_lock = threading.Lock()


# ------------------------------------------------------------------ frames and boxes
def frames(index: Path | None = None) -> list[dict]:
    """Every original frame (train and dev) with its existing boxes."""
    out = []
    for line in (index or YOLO_DATA / "index.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            if r["kind"] == "frame":
                out.append({"id": Path(r["image"]).stem, "image": r["image"], "split": r["split"],
                            "video": r["video"], "size": r["size"], "boxes": r["boxes"]})
    return out


def frame_number(image_id: str) -> int | None:
    m = re.search(r"_out(\d+)_", image_id)
    return int(m.group(1)) if m else None


def iou(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def nms(dets: list[dict], thr: float = 0.5) -> list[dict]:
    kept = []
    for d in sorted(dets, key=lambda d: -d["score"]):
        if all(iou(d["box"], k["box"]) < thr for k in kept):
            kept.append(d)
    return kept


def board_candidates(dets: list[dict], existing: list, conf: float, use_distractors: bool = True,
                     min_side: float = MIN_SIDE) -> list[dict]:
    """YOLOE detections -> board candidates: board prompts only, at `conf`, not removed by a stronger
    overlapping distractor, merged across prompts, not on an existing box, not tiny."""
    boards = [d for d in dets if d["prompt"] in BOARD_PROMPTS and d["score"] >= conf]
    if use_distractors:
        others = [d for d in dets if d["prompt"] in DISTRACTOR_PROMPTS]
        boards = [b for b in boards if not any(o["score"] > b["score"] and iou(o["box"], b["box"]) >= DISTRACTOR_IOU
                                               for o in others)]
    out = []
    for d in nms(boards):
        b = d["box"]
        if min(b[2] - b[0], b[3] - b[1]) >= min_side and all(iou(b, e) < KEEP_IOU for e in existing):
            out.append({"box": [round(v, 1) for v in b], "score": round(d["score"], 4), "kind": "board",
                        "lane": d["prompt"] in LANE_PROMPTS})
    return out


def sign_candidates(dets: list[dict], existing: list, conf: float = 0.2, min_side: float = 6) -> list[dict]:
    """Our sign detector's boxes at `conf` that overlap no existing box (IoU < KEEP_IOU)."""
    out = []
    for d in nms([d for d in dets if d["score"] >= conf]):
        b = d["box"]
        if min(b[2] - b[0], b[3] - b[1]) >= min_side and all(iou(b, e) < KEEP_IOU for e in existing):
            out.append({"box": [round(v, 1) for v in b], "score": round(d["score"], 4), "kind": "sign"})
    return out


def drop_signs_inside_boards(signs: list[dict], boards: list[dict]) -> list[dict]:
    """A sign candidate that is mostly a board candidate is the board seen again: keep the board."""
    return [s for s in signs if all(iou(s["box"], b["box"]) < 0.5 for b in boards)]


def tracks(cands: list[dict], gap: int = GROUP_GAP) -> list[list[dict]]:
    """One group per object followed through a video: same video and kind; a candidate joins the track
    whose last candidate is in an earlier frame at most `gap` frame numbers back and near it (IoU >= 0.1,
    or centres within 15% of the frame width); one candidate per frame per track, matched greedily by
    IoU then centre distance, so two boards side by side stay two tracks. Frames without a number stay
    alone."""
    by_key: dict[tuple, list[dict]] = defaultdict(list)
    for c in cands:
        by_key[(c["video"], c["kind"])].append(c)
    out = []
    for _, items in sorted(by_key.items()):
        by_frame: dict[tuple, list[dict]] = defaultdict(list)
        for c in items:
            n = frame_number(c["image"])
            if n is None:
                out.append([c])
            else:
                by_frame[(n, c["image"])].append(c)
        active: list[list[dict]] = []
        for (n, image), cs in sorted(by_frame.items()):
            open_t = [t for t in active if t[-1]["image"] != image and 0 <= n - frame_number(t[-1]["image"]) <= gap
                      and not any(x["image"] == image for x in t)]
            pairs = sorted(((-iou(c["box"], t[-1]["box"]), _dist(c, t[-1]), ci, ti)
                            for ci, c in enumerate(cs) for ti, t in enumerate(open_t) if _near(c, t[-1])))
            used_c, used_t = set(), set()
            for _, _, ci, ti in pairs:
                if ci not in used_c and ti not in used_t:
                    open_t[ti].append(cs[ci])
                    used_c.add(ci)
                    used_t.add(ti)
            active += [[c] for ci, c in enumerate(cs) if ci not in used_c]
        out += active
    return out


group = tracks           # the review groups are the tracks


def _dist(a: dict, b: dict) -> float:
    ca = ((a["box"][0] + a["box"][2]) / 2, (a["box"][1] + a["box"][3]) / 2)
    cb = ((b["box"][0] + b["box"][2]) / 2, (b["box"][1] + b["box"][3]) / 2)
    return ((ca[0] - cb[0]) ** 2 + (ca[1] - cb[1]) ** 2) ** 0.5


def ordered_groups(cands: list[dict]) -> list[dict]:
    """Tracks with their split and kind, dev first, then by video and first frame."""
    gs = []
    for t in tracks(cands):
        t = sorted(t, key=lambda c: (frame_number(c["image"]) or 0, c["image"]))
        gs.append({"ids": [c["id"] for c in t], "split": t[0].get("split", ""), "kind": t[0]["kind"],
                   "video": t[0]["video"], "first": frame_number(t[0]["image"]) or 0})
    split_rank = {"dev": 0, "train": 1}
    gs.sort(key=lambda g: (split_rank.get(g["split"], 2), g["video"], g["first"], g["kind"]))
    return gs


def _near(a: dict, b: dict) -> bool:
    if iou(a["box"], b["box"]) >= 0.1:
        return True
    ca = ((a["box"][0] + a["box"][2]) / 2, (a["box"][1] + a["box"][3]) / 2)
    cb = ((b["box"][0] + b["box"][2]) / 2, (b["box"][1] + b["box"][3]) / 2)
    w = max(a.get("width", 1280), 1)
    return abs(ca[0] - cb[0]) <= 0.15 * w and abs(ca[1] - cb[1]) <= 0.15 * w


# ------------------------------------------------------------------ the 60 audit frames
def audit_frames(audit: Path | None = None, n_none: int = 30, seed: int = SEED) -> dict[str, list[str]]:
    """Every audit frame with an unboxed board, and as many 'none' frames drawn with the seed."""
    latest = {}
    for line in (audit or AUDIT).read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            latest[r["image"]] = r["choice"]
    yes = sorted(i for i, c in latest.items() if c == "unboxed_board")
    none = sorted(i for i, c in latest.items() if c == "none")
    return {"unboxed_board": yes, "none": sorted(random.Random(seed).sample(none, min(n_none, len(none))))}


def probe_metrics(dets: dict[str, list[dict]], existing: dict[str, list], sets: dict[str, list[str]],
                  confs=(0.05, 0.1, 0.15, 0.2, 0.3, 0.4), use_distractors: bool = True) -> list[dict]:
    """Per threshold: the share of 'unboxed board' frames with at least one board candidate (image-level
    recall: the candidate is not checked to be the board) and the candidates on 'none' frames (all extra,
    taking the audit as right), plus candidates per frame."""
    out = []
    for c in confs:
        n = {i: len(board_candidates(dets[i], existing[i], c, use_distractors)) for i in dets}
        yes, none = sets["unboxed_board"], sets["none"]
        out.append({"conf": c, "distractors": use_distractors,
                    "board_frames_with_candidate": sum(n[i] > 0 for i in yes), "board_frames": len(yes),
                    "candidates_on_board_frames": sum(n[i] for i in yes),
                    "none_frames_with_candidate": sum(n[i] > 0 for i in none), "none_frames": len(none),
                    "extra_on_none_frames": sum(n[i] for i in none)})
    return out


# ------------------------------------------------------------------ model runs (yolo venv only)
def run_yoloe(model_name: str, paths: dict[str, Path], imgsz: int, conf: float = 0.03) -> tuple[dict, float]:
    from ultralytics import YOLOE

    model = YOLOE(model_name)
    names = BOARD_PROMPTS + DISTRACTOR_PROMPTS
    model.set_classes(names, model.get_text_pe(names))
    out, t0 = {}, time.time()
    for i, p in paths.items():
        r = model.predict(str(p), conf=conf, imgsz=imgsz, verbose=False, max_det=300)[0]
        out[i] = [{"box": [float(v) for v in b.xyxy[0].tolist()], "score": float(b.conf.item()),
                   "prompt": names[int(b.cls.item())]} for b in r.boxes]
    return out, (time.time() - t0) / max(1, len(paths))


def run_signs(paths: dict[str, Path], imgsz: int = 640, conf: float = 0.1) -> tuple[dict, float]:
    from ultralytics import YOLO

    model = YOLO(str(SIGN_WEIGHTS))
    out, t0 = {}, time.time()
    for i, p in paths.items():
        r = model.predict(str(p), conf=conf, imgsz=imgsz, verbose=False)[0]
        out[i] = [{"box": [float(v) for v in b.xyxy[0].tolist()], "score": float(b.conf.item())} for b in r.boxes]
    return out, (time.time() - t0) / max(1, len(paths))


DETS = {"yoloe": "detections_yoloe.jsonl", "signs": "detections_signs.jsonl"}


def read_dets(path: Path) -> dict[str, list[dict]]:
    out = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:          # a line cut by an interruption: done again
                    continue
                out[r["image"]] = r["dets"]
    return out


def cmd_detect(args) -> None:
    """Every frame through one model; one line per frame, appended, so an interrupted run goes on."""
    fr = frames()
    path = OUT / DETS[args.which]
    done = read_dets(path)
    todo = [f for f in fr if f["id"] not in done]
    print(f"{args.which}: {len(done)} frames done, {len(todo)} to go")
    if args.which == "yoloe":
        from ultralytics import YOLOE
        model = YOLOE(args.model)
        names = BOARD_PROMPTS + DISTRACTOR_PROMPTS
        model.set_classes(names, model.get_text_pe(names))
        conf, imgsz = 0.03, args.imgsz
    else:
        from ultralytics import YOLO
        model, names, conf, imgsz = YOLO(str(SIGN_WEIGHTS)), None, 0.1, 640
    path.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with path.open("a", encoding="utf-8") as fh:
        for k, f in enumerate(todo, 1):
            r = model.predict(str(YOLO_DATA / f["image"]), conf=conf, imgsz=imgsz, verbose=False, max_det=300)[0]
            dets = [{"box": [round(float(v), 1) for v in b.xyxy[0].tolist()], "score": round(float(b.conf.item()), 4),
                     **({"prompt": names[int(b.cls.item())]} if names else {})} for b in r.boxes]
            fh.write(json.dumps({"image": f["id"], "dets": dets}) + "\n")
            if k % 100 == 0 or k == len(todo):
                fh.flush()
                el = time.time() - t0
                print(f"  {k}/{len(todo)}  {el / k:.2f} s/frame  ~{el / k * (len(todo) - k) / 60:.0f} min left", flush=True)
    meta = OUT / f"{path.stem}_meta.json"
    meta.write_text(json.dumps({"model": args.model if args.which == "yoloe" else str(SIGN_WEIGHTS.name),
                                "imgsz": imgsz, "stored_conf": conf, "frames": len(fr),
                                "sec_per_frame_last_session": round((time.time() - t0) / max(1, len(todo)), 3),
                                "peak_rss_gb": _peak_rss_gb()}, indent=1) + "\n", encoding="utf-8")


def _peak_rss_gb() -> float | None:
    try:
        import resource
        return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024 ** 2, 2)
    except Exception:  # noqa: BLE001  (Windows has no resource module)
        return None


# ------------------------------------------------------------------ review page
def sha256_file(path: Path) -> str:
    import hashlib
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def latest_results(path: Path | None = None) -> dict[str, dict]:
    path, out = path or RESULTS, {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                out[r["candidate"]] = r
    return out


def clean_result(body: dict, cands: dict[str, dict]) -> dict:
    """One decision: ids, the box (as the person left it), the kind and the verdict only."""
    cid = body.get("candidate")
    if cid not in cands:
        raise ValueError("unknown candidate")
    c = cands[cid]
    kind, verdict, by = body.get("kind", c["kind"]), body.get("verdict"), body.get("by", "group")
    if kind not in ("board", "sign") or verdict not in ("yes", "no"):
        raise ValueError("kind must be board or sign, verdict yes or no")
    if by not in ("group", "tile", "edit"):
        raise ValueError("by must be group, tile or edit")
    w, h = c["size"]
    x0, y0, x1, y1 = (float(v) for v in body.get("box", c["box"]))
    x0, x1 = sorted((max(0.0, min(w, x0)), max(0.0, min(w, x1))))
    y0, y1 = sorted((max(0.0, min(h, y0)), max(0.0, min(h, y1))))
    if x1 - x0 < 2 or y1 - y0 < 2:
        raise ValueError("box too small")
    return {"candidate": cid, "image": c["image"], "box": [round(x0, 1), round(y0, 1), round(x1, 1), round(y1, 1)],
            "kind": kind, "verdict": verdict, "by": by}


def append(record: dict, path: Path | None = None) -> None:
    path = path or RESULTS
    with _lock:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


class Handler(BaseHTTPRequestHandler):
    cands: dict[str, dict] = {}
    groups: list[dict] = []
    files: dict[str, Path] = {}
    existing: dict[str, list] = {}
    results: Path = RESULTS

    def log_message(self, fmt, *args):
        pass

    def _send(self, code: int, body: bytes, ctype: str) -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, obj, code: int = 200) -> None:
        self._send(code, json.dumps(obj, ensure_ascii=False).encode("utf-8"), "application/json; charset=utf-8")

    def do_GET(self):
        path = urlparse(self.path).path
        if path in ("/", "/index.html"):
            return self._send(200, (Path(__file__).with_name("extra_boxes_page.html")).read_bytes(),
                              "text/html; charset=utf-8")
        if path == "/api/data":
            return self._json({"groups": self.groups, "candidates": self.cands, "existing": self.existing})
        if path == "/api/state":
            return self._json({k: v for k, v in latest_results(self.results).items() if k in self.cands})
        if path.startswith("/img/") and path.endswith(".jpg"):
            image = unquote(path[len("/img/"):-len(".jpg")])
            if image not in self.files:
                return self._send(403, b"not a candidate frame", "text/plain")
            return self._send(200, self.files[image].read_bytes(), "image/jpeg")
        self._send(404, b"not found", "text/plain")

    def do_POST(self):
        if urlparse(self.path).path != "/api/save":
            return self._send(404, b"not found", "text/plain")
        try:
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
            records = [clean_result(b, self.cands) for b in (body if isinstance(body, list) else [body])]
        except (ValueError, TypeError, KeyError) as e:
            return self._json({"ok": False, "error": str(e)}, 400)
        for r in records:
            append(r, self.results)
        self._json({"ok": True, "saved": len(records)})


# ------------------------------------------------------------------ commands
def _paths(ids, by_id) -> dict[str, Path]:
    return {i: YOLO_DATA / by_id[i]["image"] for i in ids}


def cmd_probe(args) -> None:
    by_id = {f["id"]: f for f in frames()}
    sets = audit_frames()
    ids = sets["unboxed_board"] + sets["none"]
    out = OUT / "probe"
    out.mkdir(parents=True, exist_ok=True)
    tag = f"{Path(args.model).stem}_{args.imgsz}"
    if args.model == "signs":
        dets, sec = run_signs(_paths(ids, by_id), args.imgsz)
    else:
        dets, sec = run_yoloe(args.model, _paths(ids, by_id), args.imgsz)
    (out / f"{tag}.json").write_text(json.dumps({"model": args.model, "imgsz": args.imgsz, "sec_per_frame": round(sec, 3),
                                                 "peak_rss_gb": _peak_rss_gb(), "sets": sets, "detections": dets}) + "\n",
                                     encoding="utf-8")
    print(f"{tag}: {sec:.2f} s/frame, peak RSS {_peak_rss_gb()} GB -> {out / (tag + '.json')}")


def cmd_report_probe(args) -> None:
    by_id = {f["id"]: f for f in frames()}
    rows = []
    for p in sorted((OUT / "probe").glob("*.json")):
        d = json.loads(p.read_text(encoding="utf-8"))
        existing = {i: by_id[i]["boxes"] for i in d["detections"]}
        if d["model"] == "signs":
            for c in (0.1, 0.2, 0.3):
                n = {i: len(sign_candidates(v, existing[i], c)) for i, v in d["detections"].items()}
                rows.append({"run": p.stem, "conf": c, "sign_candidates_per_frame": round(sum(n.values()) / len(n), 2),
                             "sec_per_frame": d["sec_per_frame"]})
            continue
        for dis in (False, True):
            for m in probe_metrics(d["detections"], existing, d["sets"], use_distractors=dis):
                rows.append({"run": p.stem, "sec_per_frame": d["sec_per_frame"], "peak_rss_gb": d["peak_rss_gb"], **m})
    pc = OUT / "candidates_probe.json"
    if pc.exists() and RESULTS.exists():
        d = json.loads(pc.read_text(encoding="utf-8"))
        sets = audit_frames()
        for m in probe_truth(d["candidates"], latest_results(), sets):
            rows.append({"run": f"reviewed:{d['board_run']}", **m})
    (OUT / "probe_report.json").write_text(json.dumps(rows, indent=1) + "\n", encoding="utf-8")
    for r in rows:
        print(json.dumps(r, ensure_ascii=False))


def candidate_id(image: str, kind: str, box) -> str:
    """Stable across runs of the same model: the same box gets the same id, so a decision carries over."""
    return f"{image}#{kind}:" + ",".join(str(round(v)) for v in box)


def box_of_id(cid: str) -> tuple[str, str, list[float]]:
    image, rest = cid.rsplit("#", 1)
    kind, box = rest.split(":")
    return image, kind, [float(v) for v in box.split(",")]


def carry_over(cands: list[dict], decisions: dict[str, dict], thr: float = 0.9) -> int:
    """A new candidate on the box of an already decided one (same frame and kind, IoU >= thr with the
    box the decided candidate was proposed with) takes its id, so the decision holds."""
    by_frame = defaultdict(list)
    for cid in decisions:
        image, kind, box = box_of_id(cid)
        by_frame[(image, kind)].append((cid, box))
    n = 0
    for c in cands:
        if c["id"] in decisions:
            continue
        best = max(((iou(c["box"], b), cid) for cid, b in by_frame.get((c["image"], c["kind"]), [])), default=(0, None))
        if best[0] >= thr:
            c["id"] = best[1]
            n += 1
    return n


def build_candidates(fr: list[dict], board_dets: dict, sign_dets: dict, board_conf: float, sign_conf: float,
                     distractors: bool = True, decisions: dict | None = None) -> tuple[list[dict], list[list[str]]]:
    cands = []
    for f in fr:
        if f["id"] not in board_dets and f["id"] not in sign_dets:
            continue
        b = board_candidates(board_dets.get(f["id"], []), f["boxes"], board_conf, distractors)
        s = drop_signs_inside_boards(sign_candidates(sign_dets.get(f["id"], []), f["boxes"], sign_conf), b)
        for c in b + s:
            cands.append({**c, "id": candidate_id(f["id"], c["kind"], c["box"]), "image": f["id"], "video": f["video"],
                          "split": f["split"], "size": f["size"], "width": f["size"][0]})
    if decisions:
        carry_over(cands, decisions)
    seen, unique = set(), []
    for c in cands:
        if c["id"] not in seen:
            seen.add(c["id"])
            unique.append(c)
    return unique, [g["ids"] for g in ordered_groups(unique)]


def _write_candidates(path: Path, meta: dict, cands: list[dict], groups: list[list[str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({**meta, "candidates": cands, "groups": groups}) + "\n", encoding="utf-8")
    print(f"{len(cands)} candidates ({sum(c['kind'] == 'board' for c in cands)} boards) in {len(groups)} groups "
          f"-> {path}")


def cmd_propose(args) -> None:
    """Every frame's candidates from the stored detections (run `detect yoloe` and `detect signs` first);
    no model. Writes reports/roboflow_extra_boxes/candidates.json and prints the figures per split."""
    fr = frames()
    yoloe, signs = read_dets(OUT / DETS["yoloe"]), read_dets(OUT / DETS["signs"])
    missing = [f["id"] for f in fr if f["id"] not in yoloe or f["id"] not in signs]
    if missing:
        raise SystemExit(f"{len(missing)} frames lack detections: run `detect` to the end first")
    decisions = latest_results()
    cands, groups = build_candidates(fr, yoloe, signs, args.board_conf, args.sign_conf, not args.no_distractors,
                                     decisions)
    meta = {k: json.loads((OUT / f"{Path(v).stem}_meta.json").read_text(encoding="utf-8"))
            for k, v in DETS.items() if (OUT / f"{Path(v).stem}_meta.json").exists()}
    _write_candidates(OUT / "candidates.json", {"board_conf": args.board_conf, "sign_conf": args.sign_conf,
                                                "distractors": not args.no_distractors, "detections": meta,
                                                "frames": len(fr)}, cands, groups)
    print(json.dumps(candidate_figures(cands, groups, decisions, fr), indent=1, ensure_ascii=False))


def candidate_figures(cands: list[dict], groups: list[list[str]], decisions: dict, fr: list[dict],
                      sec_per_candidate: float = 5.8, sec_per_group: float = 9.6) -> dict:
    """Per split and kind: candidates, groups (tracks), already decided, frames touched, review time."""
    by_id = {c["id"]: c for c in cands}
    out = {}
    for split in ("dev", "train"):
        for kind in ("board", "sign"):
            cs = [c for c in cands if c["split"] == split and c["kind"] == kind]
            gs = [g for g in groups if by_id[g[0]]["split"] == split and by_id[g[0]]["kind"] == kind]
            todo = [c for c in cs if c["id"] not in decisions]
            todo_groups = [g for g in gs if any(i not in decisions for i in g)]
            out[f"{split}_{kind}"] = {
                "candidates": len(cs), "groups": len(gs), "already_decided": len(cs) - len(todo),
                "frames_with_candidate": len({c["image"] for c in cs}),
                "frames": sum(f["split"] == split for f in fr),
                "review_hours_by_candidate": round(len(todo) * sec_per_candidate / 3600, 1),
                "review_hours_by_group": round(len(todo_groups) * sec_per_group / 3600, 1)}
    return out


def cmd_probe_candidates(args) -> None:
    """The 60 audit frames' candidates from stored probe runs, at a low board threshold, for the owner to
    review first: the review then gives true precision and recall for every higher threshold."""
    fr = frames()
    b = json.loads((OUT / "probe" / f"{args.board_run}.json").read_text(encoding="utf-8"))
    s = json.loads((OUT / "probe" / f"{args.sign_run}.json").read_text(encoding="utf-8"))
    cands, groups = build_candidates(fr, b["detections"], s["detections"], args.board_conf, args.sign_conf)
    _write_candidates(OUT / "candidates_probe.json", {
        "board_run": args.board_run, "sign_run": args.sign_run, "board_conf": args.board_conf,
        "sign_conf": args.sign_conf, "frames": len(b["detections"])}, cands, groups)


def probe_truth(cands: list[dict], decisions: dict[str, dict], sets: dict[str, list[str]],
                confs=(0.05, 0.1, 0.15, 0.2, 0.3, 0.4)) -> list[dict]:
    """After the owner's review of the probe candidates: per threshold, board candidates kept, how many the
    owner accepted, and how many 'unboxed board' frames get at least one accepted board."""
    boards = [c for c in cands if c["kind"] == "board"]
    out = []
    for t in confs:
        kept = [c for c in boards if c["score"] >= t]
        seen = [c for c in kept if c["id"] in decisions]
        ok = [c for c in seen if decisions[c["id"]]["verdict"] == "yes"]
        frames_ok = {c["image"] for c in ok}
        out.append({"conf": t, "board_candidates": len(kept), "reviewed": len(seen), "accepted": len(ok),
                    "precision": round(len(ok) / len(seen), 3) if seen else None,
                    "board_frames_with_accepted_board": len(frames_ok & set(sets["unboxed_board"])),
                    "board_frames": len(sets["unboxed_board"]),
                    "none_frames_with_accepted_board": len(frames_ok & set(sets["none"]))})
    return out


def cmd_serve(args) -> None:
    d = json.loads((OUT / args.candidates).read_text(encoding="utf-8"))
    by_id = {f["id"]: f for f in frames()}
    for c in d["candidates"]:
        c.setdefault("split", by_id[c["image"]]["split"])
    Handler.cands = {c["id"]: c for c in d["candidates"]}
    Handler.groups = ordered_groups(d["candidates"])          # tracks, dev first (also for older files)
    imgs = {c["image"] for c in d["candidates"]}
    Handler.files = {i: YOLO_DATA / by_id[i]["image"] for i in imgs}
    Handler.existing = {i: by_id[i]["boxes"] for i in imgs}
    print(f"Trang duyệt: http://{HOST}:{args.port}   ({len(Handler.cands)} ứng viên, {len(Handler.groups)} nhóm)")
    print(f"Kết quả ghi thêm vào: {RESULTS.relative_to(ROOT)}")
    ThreadingHTTPServer((HOST, args.port), Handler).serve_forever()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("probe")
    p.add_argument("--model", required=True, help="a YOLOE weights name (e.g. yoloe-26m-seg.pt) or 'signs'")
    p.add_argument("--imgsz", type=int, default=1280)
    sub.add_parser("report-probe")
    p = sub.add_parser("detect")
    p.add_argument("which", choices=sorted(DETS))
    p.add_argument("--model", default="yoloe-26m-seg.pt")
    p.add_argument("--imgsz", type=int, default=1280)
    p = sub.add_parser("probe-candidates")
    p.add_argument("--board-run", default="yoloe-26m-seg_1280")
    p.add_argument("--sign-run", default="signs_640")
    p.add_argument("--board-conf", type=float, default=0.1)
    p.add_argument("--sign-conf", type=float, default=0.2)
    p = sub.add_parser("propose")
    p.add_argument("--board-conf", type=float, default=0.2)
    p.add_argument("--sign-conf", type=float, default=0.2)
    p.add_argument("--no-distractors", action="store_true")
    p = sub.add_parser("serve")
    p.add_argument("--port", type=int, default=8768)
    p.add_argument("--candidates", default="candidates.json", help="in reports/roboflow_extra_boxes/ "
                   "(candidates_probe.json for the 60 audit frames)")
    args = ap.parse_args()
    {"probe": cmd_probe, "report-probe": cmd_report_probe, "detect": cmd_detect, "probe-candidates": cmd_probe_candidates,
     "propose": cmd_propose, "serve": cmd_serve}[args.cmd](args)


if __name__ == "__main__":
    main()
