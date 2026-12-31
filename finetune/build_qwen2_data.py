"""Data for the second Qwen sign-code round: 55 + 27 codes and OTHER (owner, 2026-12-26).

Plan: docs/finetune/qwen_stage1_v2_plan.md. Owner's decisions of 2026-12-26:
- The 27 new codes of `synth_signs.SPEC`. P.110b is dropped and its boxes are used nowhere.
- The 36 real boxes of the new codes in vlsp_train_clean are a dev set, reported apart and never
  used to choose. The VLSP images holding them (and their near-duplicates) give no train crop.
  The other images give train crops of the 55 codes and of OTHER.
- 60 synthetic crops per new code, with numbers that are posted on real roads.
- A rejected extra-box candidate is OTHER only if its crop touches no sign box (labelled, or
  accepted in the review) and the owner confirmed it on the `review-rejected` page.
- Checkpoint: the mean of R55-dev exact, synth-dev exact and OTHER recall, among checkpoints
  that keep R55-dev within 1 point of round 1 and call at most 2% of R55-dev crops OTHER.
- OTHER is not topped up when it is short: `pack` reports what is missing.

Owner's decisions of 2026-12-27:
- 1.5 epochs, 3 checkpoints, a fixed short dev list (seed DEV_SEED): every R55 dev crop (so the
  round-1 comparison is on the same images), 10 synthetic crops per new code, 200 OTHER crops.
  Round 1's exact score on the R55 part is computed from its stored wrong answers. If the R55 part
  is ever trimmed, the chosen checkpoint is scored once more on all 504 R55 dev crops.
- OTHER aims at 15% of the training crops. Real OTHER: accepted boards and confirmed rejected
  candidates on TRAIN frames, at most PER_TRACK crops per review track, plus the VLSP OTHER crops.
  Synthetic OTHER fills the gap: law_db figures of codes outside the 82 (P.110b excluded), at most
  SYNTH_OTHER_PER_CODE per code, never more than the real OTHER, and only codes the owner approved
  on the `review-synth-other` page.
- Uploading both zips to a private Kaggle dataset is allowed (owner, 2026-12-26), to be deleted
  after training; docs/status.md records the dataset names and dates.

Commands (none trains or uploads anything):
  vlsp                VLSP crops: train side and the real-new dev side
  synth               synthetic crops of the new codes (train on Roboflow TRAIN frames, dev on DEV frames)
  synth-other         synthetic crops of codes outside the list (TRAIN frames), for OTHER
  review-synth-other  a local page to approve each outside code's cut-out and crops before use
  other               OTHER crops from the Roboflow extra-box review (capped per track)
  review-rejected     a local page to look again at every usable rejected candidate
  progress            the Roboflow review's progress (dev and train, boards and signs)
  pack                jsonl, meta.json and the two zips; prints counts, OTHER shortfall and the time estimate
  estimate            the time estimate only

Two zips, kept apart on purpose:
- data/external/kaggle_qwen2_signs.zip: Roboflow crops, synthetic crops, Roboflow OTHER. Checked to
  hold no VLSP file (by name and by bytes), as in round 1.
- data/external/kaggle_qwen2_vlsp.zip: VLSP train crops only.
"""
from __future__ import annotations

import argparse
import hashlib
import html
import io
import json
import math
import os
import sys
import threading
import zipfile
from collections import Counter, defaultdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "finetune"))
sys.path.insert(0, str(ROOT / "tools" / "annotate_boxes"))

import synth_signs as SY  # noqa: E402

ROUND1 = ROOT / "data/external/roboflow59_crops"
YOLO_DIR = ROOT / "data/external/roboflow59_yolo"
DATA = ROOT / "data/external/qwen2_data"            # main package (no VLSP)
VLSP_DATA = ROOT / "data/external/qwen2_vlsp"       # VLSP crops, kept apart
SYNTH = SY.OUT_DIR                                  # data/external/synth_signs
ZIP_MAIN = ROOT / "data/external/kaggle_qwen2_signs.zip"
ZIP_VLSP = ROOT / "data/external/kaggle_qwen2_vlsp.zip"
REVIEW = ROOT / "data/annotations/roboflow_extra_boxes_v1.jsonl"
REJECTED_REVIEW = ROOT / "data/annotations/qwen2_rejected_review_v1.jsonl"
SYNTH_OTHER_REVIEW = ROOT / "data/annotations/qwen2_synth_other_review_v1.jsonl"
CANDIDATES = ROOT / "reports/roboflow_extra_boxes/candidates.json"     # the review's candidates and tracks
ROUND1_WRONG = ROOT / "docs/finetune/stage1_signcode/after_wrong.jsonl"  # round 1, checkpoint-528, dev
VLSP_DIR = Path(os.environ.get("VQA_DATASET_DIR", ROOT / "VLSP2025-MLQA-Natural"))
ZIP_TIME = (2026, 1, 1, 0, 0, 0)
HOST = "127.0.0.1"

OTHER = "OTHER"
DROPPED = {"P.110b"}                 # owner, 2026-12-26: used nowhere
NEW_CODES = list(SY.SPEC)            # 27
MIN_SIDE = 32
MARGIN = 0.10                        # prepare_crops.MARGIN
SYNTH_TRAIN_PER_CODE = 60
SYNTH_DEV_PER_CODE = 20
SYNTH_DEV_SEED = 20261226
OTHER_SHARE = (0.15, 0.20)           # of the training crops
OTHER_TARGET = 0.15                  # owner, 2026-12-27
PER_TRACK = 3                        # real OTHER crops per review track (owner, 2026-12-27)
SYNTH_OTHER_PER_CODE = 5             # owner, 2026-12-27
SYNTH_OTHER_SEED = 20261227
OUTSIDE_CATEGORIES = {"prohibitory", "end_of_restriction", "mandatory", "warning", "information"}

# time and the short dev list (owner, 2026-12-27), fixed before any training
EPOCHS = 1.5
N_CHECKPOINTS = 3
DEV_SEED = 20261227
DEV_R55_PER_CODE = None              # None: every R55 dev crop
DEV_SYNTH_PER_CODE = 10
DEV_OTHER_N = 200

# selection rule (owner, 2026-12-26), fixed before any training
ROUND1_R55_EXACT = 0.9702            # models/qwen35_4b_signcode_lora.yaml, checkpoint-528, all 504
MAX_R55_DROP = 0.01
MAX_R55_OTHER_RATE = 0.02

# round-1 speed on a Kaggle T4 (docs/finetune/stage1_signcode/train_run.json, baseline.json)
R1 = {"seconds_per_step": 20.98, "effective_batch": 8, "epochs": 2, "prompt_tokens": 967,
      "question_chars": 2082, "image_tokens": 64, "eval_seconds_per_image": 1.218,
      "step0_seconds_per_image": (219.0 + 75.9) / 2612}
SETUP_HOURS = 0.5                    # install, model download (round 1: 20-40 min for the smoke run)


def codes_55() -> list[str]:
    return json.loads((ROUND1 / "meta.json").read_text(encoding="utf-8"))["codes"]


def code_key(code: str):
    from finetune.build_crop_sft import code_key as k
    return k(code)


# ------------------------------------------------------------------ geometry
def xyxy_crop(box, w: int, h: int, margin: float = MARGIN) -> tuple[int, int, int, int]:
    """prepare_crops.crop_box for an (x0, y0, x1, y1) box."""
    x0, y0, x1, y1 = box
    mx, my = (x1 - x0) * margin, (y1 - y0) * margin
    return (max(0, int(math.floor(x0 - mx))), max(0, int(math.floor(y0 - my))),
            min(w, int(math.ceil(x1 + mx))), min(h, int(math.ceil(y1 + my))))


def touches(a, b) -> bool:
    """Boxes (x0, y0, x1, y1) share some area."""
    return not (a[2] <= b[0] or b[2] <= a[0] or a[3] <= b[1] or b[3] <= a[1])


def min_side(box) -> float:
    return min(box[2] - box[0], box[3] - box[1])


# ------------------------------------------------------------------ VLSP
def vlsp_kind(box: dict, c55: set[str]) -> str | None:
    """r55 | new | other | dropped, or None for a box that gives no crop (unreadable, no code)."""
    code = box.get("code") or ""
    if box.get("unreadable") or not code:
        return None
    if code in DROPPED:
        return "dropped"
    if code in c55:
        return "r55"
    if code in NEW_CODES:
        return "new"
    return "other"          # guide and lane boards, NOT_IN_CATALOG, any other code


def duplicate_groups() -> list[set[str]]:
    import server as S
    if not S.DUPLICATES.exists():
        return []
    return [{i["image_id"] for i in g["images"]}
            for g in json.loads(S.DUPLICATES.read_text(encoding="utf-8"))["groups"]]


def vlsp_split(records: dict[str, dict], c55: set[str], groups: list[set[str]]) -> tuple[set[str], set[str]]:
    """(dev images, train images). Dev: every image with a new-code box of MIN_SIDE or more, then
    every near-duplicate of a dev image, so no scene is on both sides."""
    images = set(records)
    dev = {i for i, r in records.items()
           if any(vlsp_kind(b, c55) == "new" and min_side(b["box"]) >= MIN_SIDE for b in r["boxes"])}
    changed = True
    while changed:
        changed = False
        for g in groups:
            g = g & images
            if g & dev and not g <= dev:
                dev |= g
                changed = True
    return dev, images - dev


def vlsp_rows(records: dict[str, dict], c55: set[str], groups: list[set[str]]) -> tuple[list[dict], dict]:
    """One row per usable box. A train crop never touches a new-code or P.110b box."""
    dev, train = vlsp_split(records, c55, groups)
    group_of = {}
    for g in groups:
        for i in g:
            group_of.setdefault(i, min(g))
    rows, skipped = [], Counter()
    for image in sorted(records):
        r = records[image]
        w, h = r["image_size"]
        keep_out = [b["box"] for b in r["boxes"] if vlsp_kind(b, c55) in ("new", "dropped")]
        for k, b in enumerate(r["boxes"]):
            kind = vlsp_kind(b, c55)
            if kind is None:
                skipped["unreadable or no code"] += 1
                continue
            if kind == "dropped":
                skipped["P.110b (dropped)"] += 1
                continue
            if min_side(b["box"]) < MIN_SIDE:
                skipped[f"side under {MIN_SIDE} px"] += 1
                continue
            cb = xyxy_crop(b["box"], w, h)
            side = "dev" if image in dev else "train"
            if side == "dev" and kind != "new":
                skipped["other box on a dev image"] += 1
                continue
            if side == "train" and kind == "new":            # cannot happen: such images are dev
                raise AssertionError(f"{image}#{k}: new-code box on a train image")
            if side == "train" and any(touches(cb, o) for o in keep_out):
                skipped["crop touches a new-code or P.110b box"] += 1
                continue
            label = OTHER if kind == "other" else b["code"]
            rid = f"{image}_{k}"
            rows.append({"id": rid, "vlsp_image": image, "box_index": k, "code": label,
                         "orig_code": b["code"], "set": {"r55": "vlsp_r55", "other": "vlsp_other",
                                                         "new": "real_new"}[kind],
                         "split": side, "video": f"vlsp:{image}", "group": f"vlsp:{group_of.get(image, image)}",
                         "box": b["box"], "crop_box": list(cb),
                         "image": f"vlsp/{side}/{rid}.jpg"})
    return rows, {"dev_images": sorted(dev), "train_images": sorted(train), "skipped": dict(skipped)}


def cmd_vlsp(args) -> dict:
    import server as S
    from PIL import Image
    allowed = set(S.set_images("vlsp_train_clean"))
    recs = {i: r for (i, a), r in S.latest(S.SETS["vlsp_train_clean"][1] / "boxes.jsonl").items()
            if a == "An" and r.get("done")}
    outside = set(recs) - allowed
    if outside:
        raise SystemExit(f"labels for images outside vlsp_train_clean: {sorted(outside)[:3]}")
    rows, info = vlsp_rows(recs, set(codes_55()), duplicate_groups())
    for r in rows:
        out = VLSP_DATA / r["image"]
        out.parent.mkdir(parents=True, exist_ok=True)
        with Image.open(S.image_file(r["vlsp_image"], allowed)) as im:
            im.convert("RGB").crop(tuple(r["crop_box"])).save(out, quality=95)
    (VLSP_DATA / "rows.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
                                          encoding="utf-8")
    (VLSP_DATA / "split.json").write_text(json.dumps(info, ensure_ascii=False, indent=1), encoding="utf-8")
    c = Counter((r["split"], r["set"]) for r in rows)
    print(f"VLSP: {len(recs)} images; dev side {len(info['dev_images'])} images, train side {len(info['train_images'])}")
    for k, v in sorted(c.items()):
        print(f"  {k[0]:5s} {k[1]:10s} {v}")
    print("  skipped:", info["skipped"])
    return {"counts": {f"{a}/{b}": v for (a, b), v in c.items()}, **info}


# ------------------------------------------------------------------ Roboflow review
def frames_by_id() -> dict[str, dict]:
    out = {}
    with open(YOLO_DIR / "index.jsonl", encoding="utf-8") as fh:
        for line in fh:
            r = json.loads(line)
            if r["kind"] == "frame":
                out[Path(r["image"]).stem] = r
    return out


def latest_jsonl(path: Path, key: str) -> dict[str, dict]:
    out = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                out[r[key]] = r
    return out


def review_split(decisions: dict[str, dict], frames: dict[str, dict]) -> dict[str, list[dict]]:
    """The review's decisions sorted for OTHER:
    board_yes: accepted boards (OTHER), with min side >= MIN_SIDE;
    rejected_ok: rejected candidates of MIN_SIDE or more whose crop touches no sign box (the
      frame's labels or any accepted candidate) - usable after the owner's second look;
    rejected_touch, small: left out;
    sign_yes: accepted unlabelled signs - code unknown, left out."""
    yes = defaultdict(list)
    for d in decisions.values():
        if d["verdict"] == "yes":
            yes[d["image"]].append(d["box"])
    out = defaultdict(list)
    for d in decisions.values():
        fr = frames[d["image"]]
        row = {**d, "split": fr["split"], "frame": fr["image"], "size": fr["size"], "video": fr.get("video"),
               "group": fr.get("group")}
        if d["verdict"] == "yes" and d["kind"] == "sign":
            out["sign_yes"].append(row)
        elif min_side(d["box"]) < MIN_SIDE:
            out["small"].append(row)
        elif d["verdict"] == "yes":
            out["board_yes"].append(row)
        else:
            cb = xyxy_crop(d["box"], *fr["size"])
            others = list(fr["boxes"]) + [b for b in yes[d["image"]] if b != d["box"]]
            out["rejected_touch" if any(touches(cb, o) for o in others) else "rejected_ok"].append(row)
    return out


def load_candidates(path: Path | None = None) -> tuple[dict[str, dict], list[list[str]]]:
    """The review's candidates (id -> candidate) and its groups, which are the tracks."""
    path = path or CANDIDATES
    if not path.exists():
        return {}, []
    d = json.loads(path.read_text(encoding="utf-8"))
    return {c["id"]: c for c in d["candidates"]}, d["groups"]


def review_tracks(decisions: dict[str, dict], frames: dict[str, dict], cands: dict[str, dict],
                  cand_groups: list[list[str]], match_iou: float = 0.5) -> dict[str, str]:
    """candidate -> track id. A track is one object followed through a video: the review page's
    group (extra_boxes.tracks). A decision whose candidate is in no group (the probe's) joins the
    group of a grouped candidate on the same frame and kind with IoU >= match_iou; the rest are
    tracked among themselves with the same rule as the review page."""
    import extra_boxes as E
    out = {cid: f"g{i}" for i, g in enumerate(cand_groups) for cid in g}
    by_frame = defaultdict(list)
    for cid, t in out.items():
        c = cands.get(cid)
        if c:
            by_frame[(c["image"], c["kind"])].append((c["box"], t))
    left = []
    for cid, d in decisions.items():
        if cid in out:
            continue
        best = max(((E.iou(d["box"], b), t) for b, t in by_frame.get((d["image"], d["kind"]), [])), default=(0, None))
        if best[0] >= match_iou:
            out[cid] = best[1]
        else:
            fr = frames[d["image"]]
            left.append({"id": cid, "image": d["image"], "kind": d["kind"], "box": d["box"],
                         "video": fr.get("video"), "width": fr["size"][0]})
    for j, t in enumerate(E.tracks(left)):
        for c in t:
            out[c["id"]] = f"p{j}"
    return out


def spread(items: list, n: int) -> list:
    """n items spread evenly over a list in frame order (first and last included), or all of them."""
    if len(items) <= n:
        return list(items)
    if n == 1:
        return [items[len(items) // 2]]
    return [items[round(i * (len(items) - 1) / (n - 1))] for i in range(n)]


def cap_per_track(rows: list[dict], n: int = PER_TRACK) -> list[dict]:
    """At most n rows per (split, track), spread over the track's frames."""
    import extra_boxes as E
    by = defaultdict(list)
    for r in rows:
        by[(r["split"], r["track"])].append(r)
    out = []
    for key in sorted(by):
        items = sorted(by[key], key=lambda r: (E.frame_number(Path(r["frame"]).stem) or 0, r["frame"], r["box"]))
        out += spread(items, n)
    return sorted(out, key=lambda r: r["id"])


def other_rows(groups: dict[str, list[dict]], confirmed: dict[str, dict], tracks: dict[str, str] | None = None,
               per_track: int | None = PER_TRACK) -> list[dict]:
    """OTHER rows from the review: accepted boards, and rejected candidates the owner confirmed,
    at most per_track crops per track (None: no cap)."""
    rows = []
    for d in groups["board_yes"] + [d for d in groups["rejected_ok"]
                                    if confirmed.get(d["candidate"], {}).get("use") is True]:
        rid = "rf_" + hashlib.sha1(d["candidate"].encode()).hexdigest()[:12]
        rows.append({"id": rid, "code": OTHER, "set": "rf_board" if d["verdict"] == "yes" else "rf_rejected",
                     "split": d["split"], "video": d["video"], "group": d["group"], "candidate": d["candidate"],
                     "track": (tracks or {}).get(d["candidate"], "c:" + d["candidate"]),
                     "frame": d["frame"], "box": d["box"],
                     "crop_box": list(xyxy_crop(d["box"], *d["size"])),
                     "image": f"other/{d['split']}/{rid}.jpg"})
    return rows if per_track is None else cap_per_track(rows, per_track)


def review_state():
    """(frames, decisions, groups by use, tracks, confirmed second-look decisions)."""
    frames = frames_by_id()
    decisions = latest_jsonl(REVIEW, "candidate")
    cands, cand_groups = load_candidates()
    return (frames, decisions, review_split(decisions, frames), review_tracks(decisions, frames, cands, cand_groups),
            latest_jsonl(REJECTED_REVIEW, "candidate"))


def cmd_other(args) -> dict:
    from PIL import Image
    frames, decisions, groups, tracks, confirmed = review_state()
    uncapped = other_rows(groups, confirmed, tracks, per_track=None)
    rows = other_rows(groups, confirmed, tracks)
    for r in rows:
        out = DATA / r["image"]
        out.parent.mkdir(parents=True, exist_ok=True)
        with Image.open(YOLO_DIR / r["frame"]) as im:
            im.convert("RGB").crop(tuple(r["crop_box"])).save(out, quality=95)
    (DATA / "other_rows.jsonl").parent.mkdir(parents=True, exist_ok=True)
    (DATA / "other_rows.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
                                           encoding="utf-8")
    ok = groups["rejected_ok"]
    seen = sum(d["candidate"] in confirmed for d in ok)
    info = {k: Counter(d["split"] for d in v) for k, v in groups.items()}
    print("review decisions by group and split:", {k: dict(v) for k, v in info.items()})
    print(f"rejected usable after the second look: {len(ok)}; looked at {seen}; confirmed "
          f"{sum(confirmed.get(d['candidate'], {}).get('use') is True for d in ok)}")
    print(f"OTHER rows before the {PER_TRACK}-per-track cap:", dict(Counter((r["split"], r["set"]) for r in uncapped)),
          "tracks:", dict(Counter(s for s, _ in {(r["split"], r["track"]) for r in uncapped})))
    print("OTHER rows:", dict(Counter((r["split"], r["set"]) for r in rows)))
    return {"groups": {k: dict(v) for k, v in info.items()}, "rejected_seen": seen, "rejected_total": len(ok)}


def progress(cands: dict[str, dict], cand_groups: list[list[str]], decisions: dict[str, dict]) -> dict:
    """The Roboflow review per split and kind: candidates and groups (tracks), decided, accepted."""
    out = {}
    for split in ("dev", "train"):
        for kind in ("board", "sign"):
            gs = [g for g in cand_groups if cands[g[0]]["split"] == split and cands[g[0]]["kind"] == kind]
            ids = [i for g in gs for i in g]
            done = [i for i in ids if i in decisions]
            out[f"{split}_{kind}"] = {
                "candidates": len(ids), "decided": len(done), "accepted": sum(decisions[i]["verdict"] == "yes" for i in done),
                "groups": len(gs), "groups_done": sum(all(i in decisions for i in g) for g in gs),
                "groups_started": sum(any(i in decisions for i in g) and not all(i in decisions for i in g) for g in gs),
                "groups_untouched": sum(not any(i in decisions for i in g) for g in gs)}
    return out


def board_yield(cands: dict[str, dict], cand_groups: list[list[str]], decisions: dict[str, dict],
                split: str = "train", per_track: int = PER_TRACK) -> float | None:
    """Usable OTHER crops per fully reviewed board group: accepted boards of MIN_SIDE or more, at most
    per_track per group."""
    ys = []
    for g in cand_groups:
        c = cands[g[0]]
        if c["split"] != split or c["kind"] != "board" or not all(i in decisions for i in g):
            continue
        ys.append(min(per_track, sum(decisions[i]["verdict"] == "yes" and decisions[i]["kind"] == "board"
                                     and min_side(decisions[i]["box"]) >= MIN_SIDE for i in g)))
    return sum(ys) / len(ys) if ys else None


def cmd_progress(args) -> dict:
    cands, cand_groups = load_candidates()
    decisions = latest_jsonl(REVIEW, "candidate")
    p = progress(cands, cand_groups, decisions)
    p["train_board_yield_per_group"] = round(board_yield(cands, cand_groups, decisions) or 0, 3)
    print(json.dumps(p, indent=1))
    return p


# ------------------------------------------------------------------ the second look at rejected candidates
_lock = threading.Lock()

PAGE = """<!DOCTYPE html><html lang="vi"><meta charset="utf-8"><title>Ứng viên bị loại: xem lại trước khi dùng làm OTHER</title>
<style>body{font:14px system-ui;margin:12px;background:#f3f3f3}.grid{display:flex;flex-wrap:wrap;gap:8px}
.t{background:#fff;border:2px solid #ccc;padding:4px;width:300px}.t.use{border-color:#2a7}.t.skip{border-color:#c33}
.t img{display:block;max-width:290px;max-height:200px}.t .ctx{max-height:120px}button{margin:2px}small{color:#555}
header{position:sticky;top:0;background:#f3f3f3;padding:6px 0}</style>
<header><b>Ứng viên bị loại</b> (cạnh ≥ 32 px, vùng cắt không chạm khung biển nào). <span id="prog"></span><br>
<small>Mỗi ô: ảnh cắt sẽ dùng làm OTHER (trên) và khung cảnh quanh nó (dưới, khung đỏ). Bấm <b>Dùng</b> nếu đúng là không phải
biển trong 82 mã; <b>Không dùng</b> nếu có biển, bị cắt dở, hoặc không chắc. Chưa xem thì không dùng. Lưu ngay mỗi lần bấm.</small>
<br><label>Phần: <select id="split"><option value="">tất cả</option><option>train</option><option>dev</option></select></label>
<label><input type="checkbox" id="todo"> chỉ ô chưa xem</label></header>
<div class="grid" id="g"></div>
<script>
let D=[],S={};
async function load(){D=(await (await fetch('/api/data')).json());S=(await (await fetch('/api/state')).json());draw();}
function draw(){const sp=document.getElementById('split').value,todo=document.getElementById('todo').checked;
 const g=document.getElementById('g');g.innerHTML='';let n=0;
 for(const c of D){if(sp&&c.split!==sp)continue;const st=S[c.candidate];if(todo&&st)continue;n++;
  const d=document.createElement('div');d.className='t'+(st?(st.use?' use':' skip'):'');
  d.innerHTML=`<img src="/crop/${encodeURIComponent(c.candidate)}"><img class="ctx" src="/ctx/${encodeURIComponent(c.candidate)}">
  <small>${c.split} · ${c.kind} · ${Math.round(c.box[2]-c.box[0])}×${Math.round(c.box[3]-c.box[1])}</small><br>
  <button data-u="1">Dùng</button><button data-u="0">Không dùng</button>`;
  d.querySelectorAll('button').forEach(b=>b.onclick=async()=>{const use=b.dataset.u==='1';
   const r=await fetch('/api/save',{method:'POST',body:JSON.stringify({candidate:c.candidate,use})});
   if((await r.json()).ok){S[c.candidate]={use};d.className='t '+(use?'use':'skip');prog();}else alert('Không lưu được');});
  g.appendChild(d);}
 prog();}
function prog(){const seen=D.filter(c=>S[c.candidate]).length,use=D.filter(c=>S[c.candidate]&&S[c.candidate].use).length;
 document.getElementById('prog').textContent=`Đã xem ${seen}/${D.length}, dùng ${use}.`;}
document.getElementById('split').onchange=draw;document.getElementById('todo').onchange=draw;load();
</script></html>"""


class LocalPage(BaseHTTPRequestHandler):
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

    def _body(self) -> dict:
        return json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")

    def _append(self, rec: dict) -> None:
        with _lock:
            self.out.parent.mkdir(parents=True, exist_ok=True)
            with self.out.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")


class RejectedHandler(LocalPage):
    cands: dict[str, dict] = {}
    out: Path = REJECTED_REVIEW

    def _image(self, cid: str, context: bool) -> bytes:
        from PIL import Image, ImageDraw
        c = self.cands[cid]
        with Image.open(YOLO_DIR / c["frame"]) as im:
            im = im.convert("RGB")
            if context:
                x0, y0, x1, y1 = c["box"]
                pad = 2.5 * max(x1 - x0, y1 - y0)
                area = (max(0, int(x0 - pad)), max(0, int(y0 - pad)), min(im.width, int(x1 + pad)), min(im.height, int(y1 + pad)))
                im = im.crop(area)
                ImageDraw.Draw(im).rectangle((x0 - area[0], y0 - area[1], x1 - area[0], y1 - area[1]), outline=(255, 0, 0), width=2)
            else:
                im = im.crop(tuple(xyxy_crop(c["box"], im.width, im.height)))
            buf = io.BytesIO()
            im.save(buf, "JPEG", quality=90)
            return buf.getvalue()

    def do_GET(self):
        from urllib.parse import unquote
        path = urlparse(self.path).path
        if path in ("/", "/index.html"):
            return self._send(200, PAGE.encode("utf-8"), "text/html; charset=utf-8")
        if path == "/api/data":
            return self._json([{k: c[k] for k in ("candidate", "split", "kind", "box")} for c in self.cands.values()])
        if path == "/api/state":
            return self._json({k: {"use": v["use"]} for k, v in latest_jsonl(self.out, "candidate").items()
                               if k in self.cands})
        for prefix, ctx in (("/crop/", False), ("/ctx/", True)):
            if path.startswith(prefix):
                cid = unquote(path[len(prefix):])
                if cid not in self.cands:
                    return self._send(403, b"not a candidate", "text/plain")
                return self._send(200, self._image(cid, ctx), "image/jpeg")
        self._send(404, b"not found", "text/plain")

    def do_POST(self):
        if urlparse(self.path).path != "/api/save":
            return self._send(404, b"not found", "text/plain")
        try:
            rec = clean_rejected(self._body(), self.cands)
        except (ValueError, TypeError, KeyError) as e:
            return self._json({"ok": False, "error": str(e)}, 400)
        self._append(rec)
        self._json({"ok": True})


def clean_rejected(body: dict, cands: dict[str, dict]) -> dict:
    cid = body.get("candidate")
    if cid not in cands:
        raise ValueError("not a usable rejected candidate")
    if not isinstance(body.get("use"), bool):
        raise ValueError("use must be true or false")
    c = cands[cid]
    return {"candidate": cid, "image": c["image"], "box": c["box"], "use": body["use"]}


def cmd_review_rejected(args) -> None:
    groups = review_split(latest_jsonl(REVIEW, "candidate"), frames_by_id())
    ok = sorted(groups["rejected_ok"], key=lambda d: (d["split"] != "train", d["frame"], d["box"]))
    RejectedHandler.cands = {d["candidate"]: d for d in ok}
    print(f"Trang xem lại: http://{HOST}:{args.port}   ({len(ok)} ứng viên bị loại dùng được; "
          f"{len(groups['rejected_touch'])} chạm khung biển và {sum(d['verdict'] == 'no' for d in groups['small'])} "
          f"cạnh < {MIN_SIDE} px không hiện)")
    print(f"Kết quả ghi thêm vào: {REJECTED_REVIEW.relative_to(ROOT)}")
    ThreadingHTTPServer((HOST, args.port), RejectedHandler).serve_forever()


# ------------------------------------------------------------------ synthetic
def frames_with_review(split: str) -> list[dict]:
    """Roboflow frames of a split, their boxes extended with every accepted review box, so a
    pasted sign never covers an unlabelled sign or board."""
    yes = defaultdict(list)
    for d in latest_jsonl(REVIEW, "candidate").values():
        if d["verdict"] == "yes":
            yes[d["image"]].append(d["box"])
    return [{**f, "boxes": list(f["boxes"]) + yes[Path(f["image"]).stem]} for f in SY.split_frames(split)]


def synth_plan(per_code_train: int = SYNTH_TRAIN_PER_CODE, per_code_dev: int = SYNTH_DEV_PER_CODE) -> list[tuple]:
    """(split, code, k, seed) of every synthetic crop."""
    return ([("train", c, k, SY.SEED) for c in NEW_CODES for k in range(per_code_train)]
            + [("dev", c, k, SYNTH_DEV_SEED) for c in NEW_CODES for k in range(per_code_dev)])


def cmd_synth(args) -> dict:
    frames = {s: frames_with_review(s) for s in ("train", "dev")}
    templates = {c: SY.template_image(c) for c in NEW_CODES}
    rows = []
    for split, code, k, seed in synth_plan(args.train_per_code, args.dev_per_code):
        s = SY.make_sample(code, k, templates[code], frames[split], seed)
        rel = f"synth/{split}/{code}/{code}_{k:03d}.jpg"
        out = SYNTH / rel
        out.parent.mkdir(parents=True, exist_ok=True)
        s.image.save(out, quality=95)
        fr = next(f for f in frames[split] if f["image"] == s.background)
        rows.append({"id": f"synth_{split}_{code}_{k:03d}", "code": code, "set": "synth", "split": split,
                     "video": fr.get("video"), "group": fr.get("group"), "background": s.background,
                     "seed": seed, "values": s.values, "image": rel})
    (SYNTH / "rows.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    c = Counter(r["split"] for r in rows)
    print(f"synthetic: train {c['train']} ({args.train_per_code}/code), dev {c['dev']} ({args.dev_per_code}/code)")
    return dict(c)


# ------------------------------------------------------------------ synthetic OTHER: codes outside the list
def family(code: str) -> str:
    import re
    return re.sub(r"(?<=\d)[a-z]$", "", code)


def outside_codes(figures: dict[str, tuple[str, str]], categories: dict[str, str], listed: set[str],
                  n_signs) -> tuple[list[dict], Counter]:
    """Codes outside the list whose law_db figure pictures that code alone, so the cut-out is the
    code's sign with no guess: the caption names the code exactly (not its family), no other catalog
    code uses the figure, and the figure cuts into one sign. Auxiliary plates and markings are left
    out. n_signs(figure) -> how many signs `synth_signs.cut_signs` finds. Returns (codes, reasons)."""
    users = defaultdict(set)
    for c, (f, _) in figures.items():
        users[f].add(c)
    out, why = [], Counter()
    for c, (f, how) in sorted(figures.items(), key=lambda kv: code_key(kv[0])):
        if c in listed or c in DROPPED:
            continue
        if c.startswith(("S.", "V.")) or categories.get(c) not in OUTSIDE_CATEGORIES:
            why["plate, marking or other category"] += 1
        elif how != "exact":
            why["family figure"] += 1
        elif users[f] & (listed | DROPPED):
            why["figure shared with a listed code or P.110b"] += 1
        elif len(users[f]) > 1:
            why["figure shared with another code"] += 1
        elif n_signs(f) != 1:
            why["figure cuts into several signs"] += 1
        else:
            out.append({"code": c, "figure": f, "category": categories[c],
                        "family_listed": sorted(x for x in listed if family(x) == family(c))})
    return out, why


def outside_list() -> tuple[list[dict], Counter]:
    import server as S
    from PIL import Image
    figures = S.sign_figures()
    categories = {c: r.get("category") for r in S.catalog_rows() for c in S.row_codes(r)}

    def n_signs(f):
        with Image.open(S.LAW_FIGURES / f) as im:
            return len(SY.cut_signs(im))
    return outside_codes(figures, categories, set(codes_55()) | set(NEW_CODES), n_signs)


def outside_template(figure: str) -> "Image.Image":
    import server as S
    from PIL import Image
    with Image.open(S.LAW_FIGURES / figure) as im:
        (sign,) = SY.cut_signs(im)
    return sign


def png_sha256(im) -> str:
    buf = io.BytesIO()
    im.save(buf, "PNG")
    return sha256_bytes(buf.getvalue())


def cmd_synth_other(args) -> dict:
    """SYNTH_OTHER_PER_CODE crops of every eligible outside code, on Roboflow TRAIN frames. Written for
    all of them; `pack` uses only the codes the owner approved on `review-synth-other`."""
    from finetune.check_external import catalog_names
    codes, why = outside_list()
    names = catalog_names()
    frames = frames_with_review("train")
    rows, tpls = [], []
    for c in codes:
        tpl = outside_template(c["figure"])
        tdir = SYNTH / "synth_other_templates"
        tdir.mkdir(parents=True, exist_ok=True)
        preview = on_grey(tpl)
        preview.save(tdir / f"{c['code']}.png")
        tpls.append({**c, "name": names.get(c["code"], ("", ""))[1], "template_sha256": png_sha256(tpl),
                     "template": f"synth_other_templates/{c['code']}.png"})
        for k in range(args.per_code):
            s = SY.make_sample(c["code"], k, tpl, frames, SYNTH_OTHER_SEED)
            rel = f"synth_other/{c['code']}/{c['code']}_{k:02d}.jpg"
            (SYNTH / rel).parent.mkdir(parents=True, exist_ok=True)
            s.image.save(SYNTH / rel, quality=95)
            fr = next(f for f in frames if f["image"] == s.background)
            rows.append({"id": f"synth_other_{c['code']}_{k:02d}", "code": OTHER, "orig_code": c["code"],
                         "k": k, "set": "synth_other", "split": "train", "video": fr.get("video"),
                         "group": fr.get("group"), "background": s.background, "seed": SYNTH_OTHER_SEED,
                         "figure": c["figure"], "image": rel})
    (SYNTH / "other_rows.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
                                            encoding="utf-8")
    (SYNTH / "other_codes.json").write_text(json.dumps({"codes": tpls, "left_out": dict(why)}, ensure_ascii=False,
                                                       indent=1), encoding="utf-8")
    print(f"synthetic OTHER: {len(codes)} outside codes x {args.per_code} = {len(rows)} crops (TRAIN frames); "
          f"left out: {dict(why)}")
    return {"codes": len(codes), "rows": len(rows), "left_out": dict(why)}


def on_grey(tpl):
    from PIL import Image
    im = Image.new("RGB", tpl.size, (200, 200, 200))
    im.paste(tpl, (0, 0), tpl)
    return im


def approved_outside(codes: list[dict], review: dict[str, dict]) -> set[str]:
    """Outside codes the owner approved, for the template they saw (same sha256)."""
    return {c["code"] for c in codes
            if review.get(c["code"], {}).get("use") is True
            and review[c["code"]].get("template_sha256") == c["template_sha256"]}


def synth_other_take(rows: list[dict], approved: set[str], n: int) -> list[dict]:
    """n synthetic OTHER rows of approved codes, spread over the codes: every code's k=0 first, then
    k=1, and so on (so at most SYNTH_OTHER_PER_CODE each, as generated)."""
    pool = sorted((r for r in rows if r["orig_code"] in approved), key=lambda r: (r["k"], code_key(r["orig_code"])))
    return pool[:max(0, n)]


SYNTH_OTHER_PAGE = """<!DOCTYPE html><html lang="vi"><meta charset="utf-8"><title>OTHER tổng hợp: duyệt từng mã ngoài danh sách</title>
<style>body{font:14px system-ui;margin:12px;background:#f3f3f3}.t{background:#fff;border:2px solid #ccc;padding:6px;margin:6px 0;display:flex;gap:6px;align-items:flex-end;flex-wrap:wrap}
.t.use{border-color:#2a7}.t.skip{border-color:#c33}.t img{display:block;max-height:110px}.t .tpl{max-height:110px;background:#ccd}
.info{width:230px}small{color:#555}header{position:sticky;top:0;background:#f3f3f3;padding:6px 0;z-index:1}.warn{color:#b60}</style>
<header><b>OTHER tổng hợp</b>: hình law_db của mã <b>ngoài</b> 82 mã, mỗi mã tối đa 5 ảnh, chỉ dán trên frame TRAIN. <span id="prog"></span><br>
<small>Mỗi hàng: hình cắt từ law_db (nền xám) và 5 ảnh sẽ dùng làm OTHER. Bấm <b>Dùng</b> nếu hình cắt là trọn một biển đúng mã ghi bên trái
và không giống hệt biển nào trong 82 mã; <b>Không dùng</b> nếu bị cắt dở, dính chữ, sai hình hay không chắc. Chưa duyệt thì không dùng.</small>
<br><label><input type="checkbox" id="todo"> chỉ mã chưa duyệt</label></header>
<div id="g"></div>
<script>
let D=[],S={};
async function load(){D=(await (await fetch('/api/data')).json());S=(await (await fetch('/api/state')).json());draw();}
function draw(){const todo=document.getElementById('todo').checked,g=document.getElementById('g');g.innerHTML='';
 for(const c of D){const st=S[c.code];if(todo&&st)continue;
  const d=document.createElement('div');d.className='t'+(st?(st.use?' use':' skip'):'');
  let imgs='';for(let k=0;k<c.n;k++)imgs+=`<img src="/img/${encodeURIComponent(c.code)}/${k}">`;
  d.innerHTML=`<div class="info"><b>${c.code}</b> ${c.name}<br><small>${c.category} · ${c.figure}</small>
   ${c.family_listed.length?`<br><small class="warn">cùng họ với mã trong danh sách: ${c.family_listed.join(', ')}</small>`:''}
   <br><button data-u="1">Dùng</button><button data-u="0">Không dùng</button></div>
   <img class="tpl" src="/tpl/${encodeURIComponent(c.code)}">${imgs}`;
  d.querySelectorAll('button').forEach(b=>b.onclick=async()=>{const use=b.dataset.u==='1';
   const r=await fetch('/api/save',{method:'POST',body:JSON.stringify({code:c.code,use})});
   if((await r.json()).ok){S[c.code]={use};d.className='t '+(use?'use':'skip');prog();}else alert('Không lưu được');});
  g.appendChild(d);}
 prog();}
function prog(){const seen=D.filter(c=>S[c.code]).length,use=D.filter(c=>S[c.code]&&S[c.code].use).length;
 document.getElementById('prog').textContent=`Đã duyệt ${seen}/${D.length} mã, dùng ${use}.`;}
document.getElementById('todo').onchange=draw;load();
</script></html>"""


class SynthOtherHandler(LocalPage):
    codes: dict[str, dict] = {}
    rows: dict[tuple[str, int], dict] = {}
    out: Path = SYNTH_OTHER_REVIEW

    def do_GET(self):
        from urllib.parse import unquote
        path = urlparse(self.path).path
        if path in ("/", "/index.html"):
            return self._send(200, SYNTH_OTHER_PAGE.encode("utf-8"), "text/html; charset=utf-8")
        if path == "/api/data":
            return self._json([{**{k: c[k] for k in ("code", "name", "category", "figure", "family_listed")},
                                "n": sum(1 for (code, _) in self.rows if code == c["code"])} for c in self.codes.values()])
        if path == "/api/state":
            return self._json({k: {"use": v["use"]} for k, v in latest_jsonl(self.out, "code").items()
                               if k in self.codes and v.get("template_sha256") == self.codes[k]["template_sha256"]})
        if path.startswith("/tpl/"):
            c = self.codes.get(unquote(path[5:]))
            return self._send(200, (SYNTH / c["template"]).read_bytes(), "image/png") if c else \
                self._send(403, b"not a code", "text/plain")
        if path.startswith("/img/"):
            code, _, k = unquote(path[5:]).rpartition("/")
            r = self.rows.get((code, int(k))) if k.isdigit() else None
            return self._send(200, (SYNTH / r["image"]).read_bytes(), "image/jpeg") if r else \
                self._send(403, b"not a crop", "text/plain")
        self._send(404, b"not found", "text/plain")

    def do_POST(self):
        if urlparse(self.path).path != "/api/save":
            return self._send(404, b"not found", "text/plain")
        try:
            rec = clean_synth_other(self._body(), self.codes)
        except (ValueError, TypeError, KeyError) as e:
            return self._json({"ok": False, "error": str(e)}, 400)
        self._append(rec)
        self._json({"ok": True})


def clean_synth_other(body: dict, codes: dict[str, dict]) -> dict:
    code = body.get("code")
    if code not in codes:
        raise ValueError("not an outside code on this page")
    if not isinstance(body.get("use"), bool):
        raise ValueError("use must be true or false")
    c = codes[code]
    return {"code": code, "figure": c["figure"], "template_sha256": c["template_sha256"], "use": body["use"]}


def synth_other_files() -> tuple[list[dict], list[dict]]:
    meta = SYNTH / "other_codes.json"
    if not meta.exists():
        return [], []
    return json.loads(meta.read_text(encoding="utf-8"))["codes"], read_jsonl(SYNTH / "other_rows.jsonl")


def cmd_review_synth_other(args) -> None:
    codes, rows = synth_other_files()
    if not codes:
        raise SystemExit("run `synth-other` first")
    SynthOtherHandler.codes = {c["code"]: c for c in codes}
    SynthOtherHandler.rows = {(r["orig_code"], r["k"]): r for r in rows}
    print(f"Trang duyệt OTHER tổng hợp: http://{HOST}:{args.port}   ({len(codes)} mã, {len(rows)} ảnh)")
    print(f"Kết quả ghi thêm vào: {SYNTH_OTHER_REVIEW.relative_to(ROOT)}")
    ThreadingHTTPServer((HOST, args.port), SynthOtherHandler).serve_forever()


# ------------------------------------------------------------------ question, checks, estimate
QUESTION_HEAD = ("Ảnh là một biển báo giao thông Việt Nam đã được cắt sát. "
                 "Biển này có mã nào trong danh sách sau?")
QUESTION_OTHER = (f"- {OTHER}: không phải biển nào trong danh sách trên (bảng chỉ dẫn, bảng làn đường, "
                  "biển khác, hoặc không phải biển báo)")
QUESTION_TAIL = ("Chỉ trả lời đúng một mã trong danh sách trên, viết y như trong danh sách "
                 f"(ví dụ: P.102 hoặc {OTHER}). Không giải thích, không viết thêm gì khác.")


def question(codes: list[str], names: dict[str, str]) -> str:
    return "\n".join([QUESTION_HEAD, *[f"- {c}: {names[c]}" for c in codes], QUESTION_OTHER, QUESTION_TAIL])


def conversation(row: dict, text: str) -> dict:
    keep = {k: row[k] for k in ("id", "image", "code", "set", "split", "video", "group") if k in row}
    return {**keep, "messages": [
        {"role": "user", "content": [{"type": "image", "image": row["image"]}, {"type": "text", "text": text}]},
        {"role": "assistant", "content": [{"type": "text", "text": row["code"]}]}]}


def select_checkpoint(results: dict[str, dict], round1_r55: float = ROUND1_R55_EXACT,
                      max_drop: float = MAX_R55_DROP, max_other_rate: float = MAX_R55_OTHER_RATE) -> dict:
    """results: checkpoint -> {"step", "r55_exact", "r55_other_rate", "synth_exact", "other_recall"}.
    The score is the mean of r55_exact, synth_exact and other_recall. A checkpoint is eligible when
    r55_exact >= round1_r55 - max_drop and r55_other_rate <= max_other_rate. The best eligible one
    wins; a tie goes to fewer steps. Real-new scores are never read here."""
    table = {}
    for name, r in results.items():
        score = (r["r55_exact"] + r["synth_exact"] + r["other_recall"]) / 3
        why = []
        if r["r55_exact"] < round1_r55 - max_drop - 1e-12:
            why.append(f"R55-dev {r['r55_exact']:.4f} < {round1_r55 - max_drop:.4f}")
        if r["r55_other_rate"] > max_other_rate + 1e-12:
            why.append(f"R55-dev called OTHER {r['r55_other_rate']:.4f} > {max_other_rate}")
        table[name] = {"step": r["step"], "score": round(score, 4), "eligible": not why, "excluded_because": why}
    eligible = [n for n, t in table.items() if t["eligible"]]
    best = max(eligible, key=lambda n: (table[n]["score"], -table[n]["step"])) if eligible else None
    return {"best": best, "table": table}


def schedule(n_train: int, epochs: float, checkpoints: int, batch: int = 8) -> tuple[int, int]:
    """(max_steps, save_steps), as the notebook computes them: `checkpoints` evenly spaced saves, the
    last one at the end (the run is rounded up to a whole number of save intervals)."""
    per_epoch = math.ceil(n_train / batch)
    save = math.ceil(math.ceil(per_epoch * epochs) / checkpoints)
    return save * checkpoints, save


def estimate(n_train: int, n_dev: int, question_chars: int, checkpoints: int = N_CHECKPOINTS,
             epochs: float = EPOCHS, extra_eval: int = 0, r1: dict = R1) -> dict:
    """Hours on one T4 at round 1's speed, scaled by the longer prompt. Step and per-image eval
    time are taken as proportional to the tokens per example (text + image), which overstates a
    little: the image encoder's share does not grow. extra_eval: images scored once more for the
    chosen checkpoint (all R55 dev when the dev list trims it)."""
    text_r1 = r1["prompt_tokens"] - r1["image_tokens"]
    tokens = r1["image_tokens"] + text_r1 * question_chars / r1["question_chars"]
    scale = tokens / r1["prompt_tokens"]
    steps, save = schedule(n_train, epochs, checkpoints, r1["effective_batch"])
    step_s = r1["seconds_per_step"] * scale
    eval_s = r1["eval_seconds_per_image"] * scale
    train_h = steps * step_s / 3600
    eval_h = (checkpoints * n_dev + extra_eval) * eval_s / 3600
    checks_h = (n_train + n_dev) * r1["step0_seconds_per_image"] * 2 / 3600     # bước 0 and the second size check
    total = SETUP_HOURS + checks_h + train_h + eval_h
    return {"prompt_tokens_estimate": round(tokens), "scale_vs_round1": round(scale, 3), "epochs": epochs,
            "steps": steps, "save_steps": save, "seconds_per_step": round(step_s, 1), "train_hours": round(train_h, 2),
            "eval_seconds_per_image": round(eval_s, 2), "checkpoints": checkpoints, "dev_images": n_dev,
            "extra_eval_images": extra_eval,
            "eval_hours": round(eval_h, 2), "size_check_hours": round(checks_h, 2), "setup_hours": SETUP_HOURS,
            "total_hours": round(total, 2), "over_10_hours": total > 10}


def dev_list(rows: list[dict], measurable: list[str], seed: int = DEV_SEED, r55_per_code: int | None = DEV_R55_PER_CODE,
             synth_per_code: int = DEV_SYNTH_PER_CODE, other_n: int = DEV_OTHER_N) -> tuple[list[dict], dict]:
    """The short dev list, fixed before training. R55: every crop, or r55_per_code per code (every
    measurable code kept); synthetic: synth_per_code per new code; OTHER: other_n crops. Each part
    draws from its own random.Random(f"{seed}:{part}:{code}"), from rows sorted by id."""
    import random

    def draw(part, key, items, n):
        items = sorted(items, key=lambda r: r["id"])
        return items if n is None or n >= len(items) else random.Random(f"{seed}:{part}:{key}").sample(items, n)
    r55 = [r for r in rows if r["set"] == "r55"]
    synth = [r for r in rows if r["set"] == "synth"]
    other = [r for r in rows if r["code"] == OTHER]
    out = []
    for c in sorted({r["code"] for r in r55}, key=code_key):
        out += draw("r55", c, [r for r in r55 if r["code"] == c], r55_per_code)
    for c in NEW_CODES:
        out += draw("synth", c, [r for r in synth if r["code"] == c], synth_per_code)
    out += draw("other", "all", other, other_n)
    out.sort(key=lambda r: r["id"])
    have = {r["code"] for r in out}
    missing = [c for c in measurable + NEW_CODES if c not in have]
    ids = [r["id"] for r in out]
    info = {"seed": seed, "r55_per_code": r55_per_code, "synth_per_code": synth_per_code, "other_n": other_n,
            "counts": dict(Counter(r["set"] for r in out)), "n": len(out),
            "r55_is_full": sum(r["set"] == "r55" for r in out) == len(r55),
            "missing_codes": missing, "ids_sha256": sha256_bytes("\n".join(ids).encode())}
    return out, info


def round1_exact(ids: list[str], wrong_path: Path | None = None) -> float:
    """Round 1's exact score (checkpoint-528) on these R55 dev crops, from its stored wrong answers."""
    wrong = {r["id"] for r in read_jsonl(wrong_path or ROUND1_WRONG)}
    return round(1 - sum(i in wrong for i in ids) / len(ids), 4)


def other_plan(n_rest: int, n_real: int, n_synth_available: int, target: float = OTHER_TARGET) -> dict:
    """How many synthetic OTHER crops to add: enough for OTHER to reach `target` of the training
    crops, never more than the real OTHER (at most half of OTHER) or than are approved."""
    need = math.ceil(target * n_rest / (1 - target))
    take = max(0, min(need - n_real, n_real, n_synth_available))
    real_needed = max(math.ceil(need / 2), need - n_synth_available)    # with the approved synthetic in use
    return {"need": need, "real": n_real, "synth": take, "synth_available": n_synth_available,
            "missing": max(0, need - n_real - take), "real_needed": real_needed,
            "missing_real": max(0, real_needed - n_real),
            "share": round((n_real + take) / (n_rest + n_real + take), 4)}


def other_shortfall(n_other: int, n_rest: int, shares=OTHER_SHARE) -> dict:
    """How many OTHER crops are missing for OTHER to be each share of the training crops."""
    out = {"have": n_other, "rest": n_rest,
           "share_now": round(n_other / max(1, n_other + n_rest), 4)}
    for s in shares:
        need = math.ceil(s * n_rest / (1 - s))
        out[f"need_for_{int(s * 100)}pct"] = need
        out[f"missing_for_{int(s * 100)}pct"] = max(0, need - n_other)
    return out


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def write_zip(path: Path, members: dict[str, Path], extra: dict[str, bytes]) -> None:
    tmp = path.with_suffix(".zip.tmp")
    with zipfile.ZipFile(tmp, "w") as z:
        for name, data in sorted(extra.items()):
            info = zipfile.ZipInfo(name, ZIP_TIME)
            info.compress_type = zipfile.ZIP_DEFLATED
            z.writestr(info, data)
        for name, src in sorted(members.items()):
            info = zipfile.ZipInfo(name, ZIP_TIME)
            info.compress_type = zipfile.ZIP_STORED
            z.writestr(info, src.read_bytes())
    tmp.replace(path)


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()] if path.exists() else []


def cmd_pack(args) -> dict:
    from finetune.build_crop_sft import check_zip, vlsp_hashes
    from finetune.check_external import catalog_names
    c55 = codes_55()
    catalog = catalog_names()
    codes = sorted(set(c55) | set(NEW_CODES), key=code_key)
    missing = [c for c in codes if c not in catalog]
    if missing:
        raise SystemExit(f"codes not in the catalog: {missing}")
    names = {c: catalog[c][1] for c in codes}
    text = question(codes, names)
    r1_meta = json.loads((ROUND1 / "meta.json").read_text(encoding="utf-8"))

    r1 = [{**r, "id": Path(r["crop"]).stem, "image": r["crop"], "set": "r55"} for r in read_jsonl(ROUND1 / "crops.jsonl")]
    synth = read_jsonl(SYNTH / "rows.jsonl")
    other = read_jsonl(DATA / "other_rows.jsonl")
    vlsp = read_jsonl(VLSP_DATA / "rows.jsonl")
    so_codes, so_rows = synth_other_files()
    approved = approved_outside(so_codes, latest_jsonl(SYNTH_OTHER_REVIEW, "code"))
    if not synth:
        raise SystemExit("run `synth` first")
    if any(r["code"] in DROPPED or r.get("orig_code") in DROPPED for r in r1 + synth + other + vlsp + so_rows):
        raise SystemExit("a P.110b row reached the data")
    if any(r["split"] != "train" for r in so_rows):
        raise SystemExit("a synthetic OTHER row is not on a TRAIN frame")

    # OTHER for training: real first, then approved synthetic up to the target (never more than the real)
    is_train = lambda r: r["split"] == "train"
    rest = sum(1 for r in r1 + synth if is_train(r)) + sum(1 for r in vlsp if is_train(r) and r["code"] != OTHER)
    real = sum(1 for r in other if is_train(r)) + sum(1 for r in vlsp if is_train(r) and r["code"] == OTHER)
    pool = [r for r in so_rows if r["orig_code"] in approved]
    plan = other_plan(rest, real, len(pool))
    synth_other = synth_other_take(so_rows, approved, plan["synth"])

    roots = {"r55": ROUND1, "synth": SYNTH, "synth_other": SYNTH, "rf_board": DATA, "rf_rejected": DATA}
    main_rows = r1 + synth + other + synth_other
    files = {}
    for r in main_rows:
        src = roots[r["set"]] / r["image"]
        if not src.is_file():
            raise SystemExit(f"missing {src}")
        files[r["image"]] = src
    conv = lambda rows: [conversation(r, text) for r in rows]
    train = conv([r for r in main_rows if is_train(r)])
    dev_all = [r for r in main_rows if r["split"] == "dev"]
    dev_rows, dev_info = dev_list(dev_all, r1_meta["measurable_codes"])
    if dev_info["missing_codes"]:
        raise SystemExit(f"the short dev list misses codes: {dev_info['missing_codes']}")
    dev = conv(dev_rows)
    r55_full = conv([r for r in dev_all if r["set"] == "r55"])
    vtrain, vdev = conv([r for r in vlsp if is_train(r)]), conv([r for r in vlsp if r["split"] == "dev"])
    if {r["video"] for r in train + vtrain} & {r["video"] for r in dev + r55_full + vdev}:
        raise SystemExit("a video or VLSP image is on both sides")
    used = {r["image"] for r in dev} | ({r["image"] for r in r55_full} if not dev_info["r55_is_full"] else set())
    files = {k: v for k, v in files.items() if k in used or k in {r["image"] for r in train}}

    r55_ids = [r["id"] for r in dev if r["set"] == "r55"]
    selection = {"score": "mean(r55_exact, synth_exact, other_recall)",
                 "round1_r55_exact": round1_exact(r55_ids), "round1_r55_exact_on": f"the {len(r55_ids)} R55 crops of dev.jsonl",
                 "round1_r55_exact_all_504": ROUND1_R55_EXACT, "r55_dev_is_full": dev_info["r55_is_full"],
                 "max_r55_drop": MAX_R55_DROP, "max_r55_other_rate": MAX_R55_OTHER_RATE,
                 "real_new": "reported only, never used to choose"}
    count = lambda rows: dict(Counter(r["set"] for r in rows))
    n_other_train = sum(r["code"] == OTHER for r in train + vtrain)
    short = {"with_vlsp": other_shortfall(n_other_train, len(train) + len(vtrain) - n_other_train),
             "without_vlsp": other_shortfall(sum(r["code"] == OTHER for r in train),
                                             sum(r["code"] != OTHER for r in train))}
    extra = 0 if dev_info["r55_is_full"] else len(r55_full)
    est = {"with_vlsp": estimate(len(train) + len(vtrain), len(dev) + len(vdev), len(text), extra_eval=extra),
           "without_vlsp": estimate(len(train), len(dev), len(text), extra_eval=extra)}
    other_dev = sum(r["code"] == OTHER for r in dev)
    ready = plan["missing"] == 0 and other_dev >= DEV_OTHER_N
    other_sources = dict(Counter(r["set"] for r in train + vtrain if r["code"] == OTHER))
    meta = {
        "round": 2,
        "question": text, "codes": codes, "other_label": OTHER, "names_vi": names,
        "codes_55": c55, "new_codes": NEW_CODES, "dropped": sorted(DROPPED),
        "measurable_codes": r1_meta["measurable_codes"],
        "counts": {"train": count(train), "dev": count(dev), "r55_full": len(r55_full),
                   "vlsp_train": count(vtrain), "vlsp_dev": count(vdev)},
        "per_code": {c: {"train": sum(r["code"] == c for r in train), "dev": sum(r["code"] == c for r in dev),
                         "vlsp_train": sum(r["code"] == c for r in vtrain), "vlsp_dev": sum(r["code"] == c for r in vdev)}
                     for c in codes + [OTHER]},
        "dev_list": dev_info, "selection": selection,
        "training": {"epochs": EPOCHS, "checkpoints": N_CHECKPOINTS},
        "other_plan": {**plan, "target": OTHER_TARGET, "per_track": PER_TRACK,
                       "synth_per_code": SYNTH_OTHER_PER_CODE, "outside_codes": len(so_codes),
                       "approved_codes": len(approved),
                       "synth_codes_used": len({r["orig_code"] for r in synth_other})},
        "other_sources_train": other_sources,
        "other_shortfall": short, "other_dev": other_dev,
        "ready_for_full_run": ready,
        "estimate": est,
    }
    DATA.mkdir(parents=True, exist_ok=True)
    blob = lambda rows: "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows).encode("utf-8")
    meta_b = json.dumps(meta, ensure_ascii=False, indent=1).encode("utf-8")
    extra_files = {"train.jsonl": blob(train), "dev.jsonl": blob(dev), "meta.json": meta_b}
    if not dev_info["r55_is_full"]:
        extra_files["dev_r55_full.jsonl"] = blob(r55_full)
    write_zip(ZIP_MAIN, files, extra_files)
    report = check_zip(ZIP_MAIN, set(files) | set(extra_files), vlsp_hashes())
    out = {"main_zip_mb": round(ZIP_MAIN.stat().st_size / 2**20, 1), "main_zip_files": len(files) + len(extra_files),
           "main_zip_check": report}
    if vlsp:
        vfiles = {r["image"]: VLSP_DATA / r["image"] for r in vlsp}
        vmeta = {"round": 2, "part": "vlsp", "question": text,
                 "counts": {"train": meta["counts"]["vlsp_train"], "dev": meta["counts"]["vlsp_dev"]},
                 "note": "VLSP train crops (vlsp_train_clean). Private Kaggle dataset (owner, 2026-12-26); "
                         "delete it after training."}
        write_zip(ZIP_VLSP, vfiles, {"vlsp_train.jsonl": blob(vtrain), "vlsp_dev.jsonl": blob(vdev),
                                     "vlsp_meta.json": json.dumps(vmeta, ensure_ascii=False, indent=1).encode("utf-8")})
        out["vlsp_zip_mb"] = round(ZIP_VLSP.stat().st_size / 2**20, 1)
    (DATA / "meta.json").write_bytes(meta_b)
    (DATA / "dev_list.json").write_text(json.dumps({**dev_info, "ids": [r["id"] for r in dev]}, indent=1),
                                        encoding="utf-8")
    print(json.dumps({"counts": meta["counts"], "dev_list": dev_info, "selection": selection,
                      "other_plan": meta["other_plan"], "other_sources_train": other_sources,
                      "other_shortfall": short, "other_dev": other_dev,
                      "ready_for_full_run": ready, "estimate": est, **out}, ensure_ascii=False, indent=1))
    return meta


def cmd_estimate(args) -> None:
    meta = json.loads((DATA / "meta.json").read_text(encoding="utf-8"))
    print(json.dumps(meta["estimate"], indent=1))


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("vlsp")
    p = sub.add_parser("synth")
    p.add_argument("--train-per-code", type=int, default=SYNTH_TRAIN_PER_CODE)
    p.add_argument("--dev-per-code", type=int, default=SYNTH_DEV_PER_CODE)
    p = sub.add_parser("synth-other")
    p.add_argument("--per-code", type=int, default=SYNTH_OTHER_PER_CODE)
    p = sub.add_parser("review-synth-other")
    p.add_argument("--port", type=int, default=8772)
    sub.add_parser("other")
    p = sub.add_parser("review-rejected")
    p.add_argument("--port", type=int, default=8771)
    sub.add_parser("progress")
    sub.add_parser("pack")
    sub.add_parser("estimate")
    a = ap.parse_args(argv)
    {"vlsp": cmd_vlsp, "synth": cmd_synth, "synth-other": cmd_synth_other, "review-synth-other": cmd_review_synth_other,
     "other": cmd_other, "review-rejected": cmd_review_rejected, "progress": cmd_progress,
     "pack": cmd_pack, "estimate": cmd_estimate}[a.cmd](a)


if __name__ == "__main__":
    main()
