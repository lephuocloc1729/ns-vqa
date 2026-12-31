"""YOLO v2 (one class "sign"): two more TRAIN sources on top of the reviewed Roboflow set
(finetune/rebuild_yolo_extra.py), each switched on or off on its own (owner, 2026-12-29). Trains nothing,
uploads nothing.

a. VLSP (`vlsp`): the 70 vlsp_train_clean images, whole, every top-level box as "sign", unreadable boxes
   and NOT_IN_CATALOG boxes without text included. Standalone local notices (a NOT_IN_CATALOG box with its
   text typed, content.is_notice) and auxiliary plates (a box's `plates`) are not boxes. Images over
   MAX_SIDE px are shrunk as the Roboflow frames are; no close-up is cut (the photos are close-ups
   already). Written apart, in its own zip, like the Qwen VLSP zip: uploading it needs the owner's word.
b. Synthetic (`synth`): signs cut from law_db figures pasted on Roboflow TRAIN frames of the v2 set (never
   a frame dropped for an undecided board), the frame's boxes kept, a box added per pasted sign. Guide
   boards, lane boards and the 27 new codes first (GROUP_WEIGHTS). Half are kept as the frame, half as a
   close-up around a pasted sign (prepare_yolo.zoom_crop, like the Roboflow close-ups). At most
   SYNTH_SHARE of the train images. `synth --preview N` draws the boxes on N samples into reports/ for the
   owner's review; `synth --build` writes them only after that.

    python finetune/yolo_v2_data.py plan                    # counts and the time estimate, nothing written
    python finetune/yolo_v2_data.py vlsp [--build]          # data/external/yolo_v2_vlsp/, kaggle_yolo_v2_vlsp.zip
    python finetune/yolo_v2_data.py synth --preview 30      # reports/yolo_v2_synth_preview/index.html
    python finetune/yolo_v2_data.py synth --build           # data/external/yolo_v2_synth/ (after the owner's review)
    python finetune/yolo_v2_data.py pack [--no-synth]       # kaggle_yolo_signs_v2.zip: Roboflow v2 (+ synthetic)

The model is never shown a VLSP image from train_dev, validation, public or private: vlsp_train_clean
refuses them and their near-duplicates (tools/annotate_boxes/server.py). Dev stays the Roboflow v2 dev
split, fixed (rebuild_yolo_extra.py --dev-only).
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import html
import io
import json
import math
import random
import re
import shutil
import sys
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "finetune"))
sys.path.insert(0, str(ROOT / "tools" / "annotate_boxes"))

VLSP_OUT = ROOT / "data/external/yolo_v2_vlsp"
VLSP_ZIP = ROOT / "data/external/kaggle_yolo_v2_vlsp.zip"
SYNTH_OUT = ROOT / "data/external/yolo_v2_synth"
V2_SET = ROOT / "data/external/roboflow59_yolo_v2"           # rebuild_yolo_extra.py --build
MAIN_ZIP = ROOT / "data/external/kaggle_yolo_signs_v2.zip"
PREVIEW = ROOT / "reports/yolo_v2_synth_preview"
ANNOTATOR = "An"
MAX_SIDE = 1280                       # prepare_yolo.MAX_SIDE
SEED = 20261229
SYNTH_SHARE = 0.15                    # at most this share of the train images (owner, 2026-12-29)
GROUP_WEIGHTS = {"guide": 0.5, "new": 0.35, "lane": 0.15}   # guide boards, the 27 new codes, lane boards
SIGNS_PER_IMAGE = ((1, 0.6), (2, 0.3), (3, 0.1))
SIGN_SIDE = (20, 320)                 # pasted sign's long side in the 1280 px frame (log-uniform)
CLOSE_UP_SHARE = 0.5
JPEG_Q = (70, 92)
VLSP_IMAGES = 70                  # vlsp_train_clean (checked when the VLSP part is built)
# round 1 (docs/finetune/yolo_stage1/train_run.json): 147.7 min for 60 epochs, 4287 train and 1279 dev images
R1 = {"minutes": 147.7, "epochs": 60, "train_images": 4287, "dev_images": 1279}


def code_kind(code: str) -> str | None:
    if re.match(r"IE?\.", code):
        return "guide"
    if re.match(r"R\.41[15]", code):
        return "lane"
    return None


def yolo_line(box, w: float, h: float) -> str:
    x0, y0, x1, y1 = box
    return f"0 {(x0 + x1) / 2 / w:.6f} {(y0 + y1) / 2 / h:.6f} {(x1 - x0) / w:.6f} {(y1 - y0) / h:.6f}"


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


# ------------------------------------------------------------------ a. VLSP
def vlsp_boxes(record: dict) -> tuple[list[list[int]], Counter]:
    """The record's sign boxes for the detector, and what was left out. Pure."""
    import content
    out, left = [], Counter()
    for b in record.get("boxes", []):
        left["plates (not boxes)"] += len(b.get("plates") or [])
        if content.is_notice(b):
            left["local_notice"] += 1
            continue
        out.append([int(v) for v in b["box"]])
    return out, left


def vlsp_records() -> tuple[dict[str, dict], set[str]]:
    import server as S
    allowed = set(S.set_images("vlsp_train_clean"))
    recs = {i: r for (i, a), r in S.latest(S.SETS["vlsp_train_clean"][1] / "boxes.jsonl").items() if a == ANNOTATOR}
    if set(recs) - allowed:
        raise SystemExit(f"labels for images outside vlsp_train_clean: {sorted(set(recs) - allowed)[:3]}")
    not_done = sorted(i for i in allowed if not recs.get(i, {}).get("done"))
    if not_done:
        raise SystemExit(f"{len(not_done)} vlsp_train_clean images not labelled (done) yet, e.g. {not_done[:3]}")
    return recs, allowed


def vlsp_plan(recs: dict[str, dict]) -> dict:
    left, n, empty = Counter(), 0, 0
    for r in recs.values():
        bs, lf = vlsp_boxes(r)
        n += len(bs)
        empty += not bs
        left.update(lf)
    return {"images": len(recs), "boxes": n, "images_without_box": empty, "left_out": dict(left)}


def cmd_vlsp(args) -> dict:
    import server as S
    from PIL import Image
    recs, allowed = vlsp_records()
    plan = vlsp_plan(recs)
    if plan["images"] != VLSP_IMAGES:
        raise SystemExit(f"vlsp_train_clean has {plan['images']} labelled images, not {VLSP_IMAGES}: update VLSP_IMAGES")
    print(json.dumps({"vlsp": plan}, ensure_ascii=False))
    if not args.build:
        print("plan only (--build to write data/external/yolo_v2_vlsp and its zip)")
        return plan
    if VLSP_OUT.exists():
        shutil.rmtree(VLSP_OUT)
    rows = []
    for image_id in sorted(recs):
        bs, _ = vlsp_boxes(recs[image_id])
        with Image.open(S.image_file(image_id, allowed)) as im:
            im = im.convert("RGB")
            w, h = im.size
            k = min(1.0, MAX_SIDE / max(w, h))
            if k < 1:
                im = im.resize((round(w * k), round(h * k)), Image.LANCZOS)
            iw, ih = im.size
            name = f"vlsp_{image_id}"
            ip = VLSP_OUT / "images" / "train_vlsp" / f"{name}.jpg"
            ip.parent.mkdir(parents=True, exist_ok=True)
            im.save(ip, quality=92)
        boxes = [[v * k for v in b] for b in bs]
        lp = VLSP_OUT / "labels" / "train_vlsp" / f"{name}.txt"
        lp.parent.mkdir(parents=True, exist_ok=True)
        lp.write_text("".join(yolo_line(b, iw, ih) + "\n" for b in boxes), encoding="utf-8")
        rows.append({"image": f"images/train_vlsp/{name}.jpg", "vlsp_image": image_id, "size": [iw, ih],
                     "boxes": [[round(v, 2) for v in b] for b in boxes]})
    (VLSP_OUT / "index.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    (VLSP_OUT / "stats.json").write_text(json.dumps({**plan, "rule": __doc__.split("b. Synthetic")[0].strip()},
                                                    ensure_ascii=False, indent=1), encoding="utf-8")
    names = sorted(p.relative_to(VLSP_OUT).as_posix() for p in VLSP_OUT.rglob("*") if p.is_file())
    bad = [n for n in names if not re.fullmatch(r"(images/train_vlsp/vlsp_train_\d+_\d+\.jpg|labels/train_vlsp/vlsp_train_\d+_\d+\.txt|index\.jsonl|stats\.json)", n)]
    if bad:
        raise SystemExit(f"unexpected files in the VLSP part: {bad[:3]}")
    with zipfile.ZipFile(VLSP_ZIP, "w", zipfile.ZIP_STORED) as z:
        for n in names:
            z.write(VLSP_OUT / n, n)
    print(f"{len(names)} files -> {VLSP_ZIP.relative_to(ROOT)} ({VLSP_ZIP.stat().st_size / 1e6:.1f} MB), "
          f"sha256 {sha256_bytes(VLSP_ZIP.read_bytes())}")
    return plan


# ------------------------------------------------------------------ b. synthetic
def figure_templates() -> tuple[list[dict], Counter]:
    """Cut-outs of guide-board and lane-board figures. A figure is used when the number of signs it cuts
    into equals the number of catalog codes it pictures (one sign per code, so no caption text or
    broken board slipped in). The class is "sign" for all, so which code a cut-out is does not matter."""
    import server as S
    from PIL import Image
    from finetune import synth_signs as SY
    figures = S.sign_figures()
    users = defaultdict(set)
    for c, (f, _) in figures.items():
        users[f].add(c)
    out, why = [], Counter()
    for f in sorted(users):
        kinds = {code_kind(c) for c in users[f]} - {None}
        if not kinds:
            continue
        if len(kinds) > 1:
            why["figure of guide and lane codes"] += 1
            continue
        with Image.open(S.LAW_FIGURES / f) as im:
            signs = SY.cut_signs(im)
        if len(signs) != len(users[f]):
            why["cuts into a different number of signs than codes"] += 1
            continue
        group = next(iter(kinds))
        for k, s in enumerate(signs):
            out.append({"id": f"{Path(f).stem}#{k}", "group": group, "figure": f,
                        "codes": sorted(users[f]), "image": s})
    return out, why


def new_code_templates() -> list[dict]:
    from finetune import build_qwen2_data as BQ
    from finetune import synth_signs as SY
    return [{"id": c, "group": "new", "figure": SY.SPEC[c].figure, "codes": [c], "image": SY.template_image(c)}
            for c in BQ.NEW_CODES]


def all_templates() -> dict[str, list[dict]]:
    figs, _ = figure_templates()
    by = defaultdict(list)
    for t in figs + new_code_templates():
        by[t["group"]].append(t)
    return dict(by)


def v2_train_frames(v2_set: Path | None = None) -> list[dict]:
    """The backgrounds: the TRAIN frames of the built v2 set (rebuild_yolo_extra.py --build) with their v2
    labels (Roboflow boxes plus the accepted review boxes, duplicates merged). A frame dropped for an
    undecided board candidate is not in the v2 set, so it is never a background; checked again against
    the stats' list of dropped frames. Never dev, never a close-up."""
    v2_set = v2_set or V2_SET
    st = v2_set / "stats.json"
    if not st.is_file():
        raise SystemExit("build the Roboflow v2 set first: python finetune/rebuild_yolo_extra.py --build")
    dropped = set(json.loads(st.read_text(encoding="utf-8"))["extra_boxes"]["dropped_frames"])
    frames = []
    with open(v2_set / "index.jsonl", encoding="utf-8") as fh:
        for line in fh:
            r = json.loads(line)
            if r["split"] == "train" and r["kind"] == "frame":
                frames.append(r)
    if any(Path(f["image"]).stem in dropped for f in frames):
        raise AssertionError("a dropped frame reached the backgrounds")
    if any(f["split"] != "train" or not f["image"].startswith("images/train/") for f in frames):
        raise AssertionError("a non-train frame reached the backgrounds")
    return frames


def pick(rng: random.Random, weighted) -> object:
    r, acc = rng.random() * sum(w for _, w in weighted), 0.0
    for v, w in weighted:
        acc += w
        if r < acc:
            return v
    return weighted[-1][0]


def alpha_box(sign) -> tuple[int, int, int, int] | None:
    a = sign.getchannel("A").point(lambda v: 255 if v >= 128 else 0)
    return a.getbbox()


def make_synth(k: int, templates: dict[str, list[dict]], frames: list[dict], frames_dir: Path, seed: int = SEED,
               weights: dict[str, float] = GROUP_WEIGHTS) -> dict:
    """Synthetic image k: {image (PIL), boxes (xyxy, in its pixels), kind, frame, pasted [...]}. Deterministic in k."""
    from PIL import Image, ImageFilter
    from finetune import prepare_yolo as PY
    from finetune import synth_signs as SY
    rng = random.Random(f"{seed}:{k}")
    groups = [(g, w) for g, w in weights.items() if templates.get(g)]
    for _ in range(30):
        fr = rng.choice(frames)
        with Image.open(frames_dir / fr["image"]) as im:
            frame = im.convert("RGB")
        boxes = [tuple(b) for b in fr["boxes"]]
        pasted = []
        for _ in range(pick(rng, SIGNS_PER_IMAGE)):
            g = pick(rng, groups)
            t = rng.choice(templates[g])
            sign = t["image"]
            values = []
            if g == "new":
                sign, values = SY.numbered(t["id"], sign, rng)
            long_side = int(round(math.exp(rng.uniform(math.log(SIGN_SIDE[0]), math.log(SIGN_SIDE[1])))))
            sign, p = SY.transform(sign, rng, long_side)
            blur = rng.choice([0, 0, 0.5, 0.8, 1.2])
            if blur:
                sign = sign.filter(ImageFilter.GaussianBlur(blur * max(1.0, long_side / 128) ** 0.5))
            spot = SY.free_spot(rng, sign.size, frame.size, list(boxes) + [q["box"] for q in pasted])
            bb = alpha_box(sign)
            if spot is None or bb is None:
                continue
            x, y = spot
            frame.paste(sign, (x, y), sign)
            box = (x + bb[0], y + bb[1], x + bb[2], y + bb[3])
            pasted.append({"template": t["id"], "group": g, "values": values, "long_side": long_side,
                           "box": box, "blur": blur, **{kk: p[kk] for kk in ("angle", "brightness", "saturation")}})
        if pasted:
            break
    else:
        raise RuntimeError(f"synthetic #{k}: no sign could be pasted in 30 frames")
    tagged = [(tuple(b), False) for b in boxes] + [(q["box"], True) for q in pasted]
    kind, out = "frame", frame
    out_tagged = list(tagged)
    for q in pasted:
        q["box_out"] = q["box"]
    if rng.random() < CLOSE_UP_SHARE:
        got = PY.zoom_crop([b for b, _ in tagged], *frame.size, rng, target=rng.choice(pasted)["box"])
        if got:
            win, _, side = got
            px = tuple(round(v) for v in win)
            crop = frame.crop(px)
            cw, ch = crop.size
            r = side / max(cw, ch)
            out = crop.resize((max(1, round(cw * r)), max(1, round(ch * r))), Image.LANCZOS)
            kind = "zoom"
            moved = [(window_box(b, px, (cw, ch), (out.width / cw, out.height / ch)), mine) for b, mine in tagged]
            out_tagged = [(b, mine) for b, mine in moved if b is not None]
            for q, (b, _) in zip(pasted, moved[len(boxes):]):
                q["box_out"] = b            # None: the close-up cut this pasted sign away
    return {"k": k, "image": out, "boxes": [b for b, _ in out_tagged], "mine": [m for _, m in out_tagged],
            "kind": kind, "frame": fr["image"], "video": fr.get("video"), "pasted": pasted,
            "jpeg": rng.randint(*JPEG_Q)}


def window_box(b, px, size, scale):
    """A frame box in the close-up's pixels, or None if it falls outside or is clipped to a sliver.
    zoom_crop has already refused windows that cut a sign below ZOOM_MIN_VISIBLE."""
    from finetune import prepare_yolo as PY
    cw, ch = size
    x0, y0 = max(0.0, b[0] - px[0]), max(0.0, b[1] - px[1])
    x1, y1 = min(cw, b[2] - px[0]), min(ch, b[3] - px[1])
    if x1 - x0 < PY.MIN_PX or y1 - y0 < PY.MIN_PX:
        return None
    sx, sy = scale
    return (x0 * sx, y0 * sy, x1 * sx, y1 * sy)


def synth_budget(n_train_real: int, share: float = SYNTH_SHARE) -> int:
    """The most synthetic images so that they are at most `share` of all train images."""
    return int(math.floor(share / (1 - share) * n_train_real + 1e-9))


def draw_preview(s: dict):
    from PIL import ImageDraw
    im = s["image"].copy()
    d = ImageDraw.Draw(im)
    lw = max(2, round(max(im.size) / 400))
    for b, mine in zip(s["boxes"], s["mine"]):
        d.rectangle(b, outline=(255, 64, 0) if mine else (0, 200, 255), width=lw)
    return im


def b64jpg(im, side: int = 900) -> str:
    im = im.copy()
    im.thumbnail((side, side))
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=85)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def preview_page(samples: list[dict], templates: dict[str, list[dict]], left_out: Counter) -> str:
    from PIL import Image
    css = ("body{font:14px system-ui;margin:16px;background:#f4f4f4;max-width:1600px}h2{font-size:17px}"
           ".grid{display:flex;flex-wrap:wrap;gap:10px}figure{margin:0;background:#fff;border:1px solid #ccc;padding:6px}"
           "figcaption{font-size:12px;max-width:900px;color:#333}.t figure{padding:3px}.t img{background:#888}"
           ".note{max-width:1100px;color:#444}")
    out = [f"<!DOCTYPE html><html lang=vi><meta charset=utf-8><title>YOLO v2: ảnh tổng hợp ({len(samples)} mẫu)</title><style>{css}</style>",
           f"<h1>YOLO v2: {len(samples)} ảnh tổng hợp mẫu, chờ chủ dự án duyệt</h1>",
           "<p class=note>Biển cắt từ hình law_db dán lên khung TRAIN Roboflow của bộ v2 (không dùng khung bị loại vì còn bảng chưa duyệt). "
           "<b style='color:#ff4000'>Khung cam</b>: biển vừa dán. <b style='color:#00a0d0'>Khung xanh</b>: khung cũ của ảnh "
           "(nhãn Roboflow và khung đã duyệt). Mọi khung là lớp \"sign\". Một nửa giữ cả khung hình, một nửa cắt cận cảnh quanh một "
           "biển vừa dán, như ảnh cận cảnh Roboflow. Chưa sinh bộ đầy đủ: chỉ sau khi chủ dự án duyệt.</p>",
           "<p class=note>Cần xem: khung cam có ôm sát biển không; biển dán có che biển hay bảng thật nào chưa có khung không; "
           "biển nào cắt hỏng (thiếu mảnh, dính chữ chú thích); cỡ và độ mờ có giống biển thật trên khung không.</p>",
           "<div class=grid>"]
    for s in samples:
        cap = "; ".join(f"{q['group']} {html.escape(q['template'])}{' ' + '/'.join(map(str, q['values'])) if q['values'] else ''}"
                        f" ({q['long_side']} px, xoay {q['angle']}°, mờ {q['blur']}{', bị cắt khỏi ảnh' if not q.get('box_out') else ''})"
                        for q in s["pasted"])
        out.append(f"<figure><img src='{b64jpg(draw_preview(s))}'><figcaption><b>#{s['k']}</b> {s['kind']} "
                   f"{s['image'].width}×{s['image'].height}, {len(s['boxes'])} khung (dán {len(s['pasted'])}) · "
                   f"nền {html.escape(Path(s['frame']).stem[:40])}…<br>{cap}</figcaption></figure>")
    out.append("</div>")
    for g, ts in templates.items():
        out.append(f"<h2>Mẫu nhóm {g}: {len(ts)} biển cắt</h2><div class='grid t'>")
        for t in ts:
            th = t["image"].copy()
            th.thumbnail((110, 110))
            bg = Image.new("RGB", th.size, (136, 136, 136))
            bg.paste(th, (0, 0), th)
            out.append(f"<figure><img src='{b64jpg(bg, 110)}'><figcaption>{html.escape(t['id'])}<br>"
                       f"{html.escape(', '.join(t['codes'][:4]))}</figcaption></figure>")
        out.append("</div>")
    if left_out:
        out.append(f"<p class=note>Hình law_db không dùng: {html.escape(json.dumps(dict(left_out), ensure_ascii=False))}</p>")
    return "\n".join(out) + "\n</html>\n"


def cmd_synth(args) -> dict:
    from finetune import build_qwen2_data as BQ
    templates = all_templates()
    _, left_out = figure_templates()
    frames = v2_train_frames()
    frames_dir = V2_SET
    counts = {g: len(v) for g, v in templates.items()}
    print(f"templates {counts}; background frames {len(frames)} (v2 train)")
    if args.preview:
        samples = [make_synth(k, templates, frames, frames_dir) for k in range(args.preview)]
        PREVIEW.mkdir(parents=True, exist_ok=True)
        (PREVIEW / "index.html").write_text(preview_page(samples, templates, left_out), encoding="utf-8")
        print(f"{(PREVIEW / 'index.html').relative_to(ROOT)}: {len(samples)} samples, "
              f"{Counter(s['kind'] for s in samples)}, pasted {Counter(q['group'] for s in samples for q in s['pasted'])}")
        return {"preview": len(samples)}
    if not args.build:
        raise SystemExit("--preview N or --build")
    # the budget is taken on the Roboflow images alone, so the synthetic images stay at most 15% of train
    # with or without the VLSP part (the notebook may run either way)
    n = args.n if args.n is not None else synth_budget(real_train_images(vlsp=False))
    if SYNTH_OUT.exists():
        shutil.rmtree(SYNTH_OUT)
    rows = []
    for k in range(n):
        s = make_synth(k, templates, frames, frames_dir)
        name = f"synth_{k:05d}__{s['kind']}"
        ip = SYNTH_OUT / "images" / "train_synth" / f"{name}.jpg"
        ip.parent.mkdir(parents=True, exist_ok=True)
        s["image"].save(ip, quality=s["jpeg"])
        lp = SYNTH_OUT / "labels" / "train_synth" / f"{name}.txt"
        lp.parent.mkdir(parents=True, exist_ok=True)
        lp.write_text("".join(yolo_line(b, *s["image"].size) + "\n" for b in s["boxes"]), encoding="utf-8")
        rows.append({"image": f"images/train_synth/{name}.jpg", "kind": s["kind"], "frame": s["frame"],
                     "video": s["video"], "size": list(s["image"].size), "boxes": len(s["boxes"]),
                     "pasted": [{kk: q[kk] for kk in ("template", "group", "values", "long_side")} for q in s["pasted"]]})
    (SYNTH_OUT / "index.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    pasted = [q for r in rows for q in r["pasted"]]
    st = {"what": "synthetic YOLO train images: law_db cut-outs pasted on v2 TRAIN frames (finetune/yolo_v2_data.py)",
          "seed": SEED, "images": n, "boxes": sum(r["boxes"] for r in rows),
          "pasted_signs": len(pasted), "pasted_by_group": dict(Counter(q["group"] for q in pasted)),
          "kinds": dict(Counter(r["kind"] for r in rows)),
          "background_frames_used": len({r["frame"] for r in rows}), "background_frames": len(frames),
          "background_videos_used": len({r["video"] for r in rows}),
          "templates": counts, "group_weights": GROUP_WEIGHTS, "sign_side_px": SIGN_SIDE,
          "share_rule": f"at most {SYNTH_SHARE:.0%} of train images, on the Roboflow images alone",
          "roboflow_v2_train_images": real_train_images(vlsp=False),
          "v2_stats_sha256": sha256_bytes((V2_SET / "stats.json").read_bytes())}
    (SYNTH_OUT / "stats.json").write_text(json.dumps(st, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(st, ensure_ascii=False))
    print(f"{n} synthetic images -> {SYNTH_OUT.relative_to(ROOT)}")
    return {"built": n}


# ------------------------------------------------------------------ plan and pack
def real_train_images(vlsp: bool = True) -> int:
    """Roboflow v2 train images (frames and close-ups), plus the VLSP part if `vlsp`: from the built v2 set if there
    is one, else estimated from rebuild_yolo_extra's plan (every kept frame has a close-up, as in round 1:
    2077 of 2210)."""
    st = V2_SET / "stats.json"
    if st.is_file():
        s = json.loads(st.read_text(encoding="utf-8"))["splits"]
        rf = s["train_frame"]["images"] + s["train_zoom"]["images"]
    else:
        rf = round(rebuild_train_frames() * (1 + 2077 / 2210))
    return rf + (VLSP_IMAGES if vlsp else 0)


def rebuild_train_frames() -> int:
    import extra_boxes as X
    from finetune import rebuild_yolo_extra as RB
    cands = json.loads((X.OUT / "candidates.json").read_text(encoding="utf-8"))["candidates"]
    split_of = {f["id"]: f["split"] for f in X.frames()}
    fd = RB.decide_frames(cands, X.latest_results(), split_of)
    train = sum(v == "train" for k, v in split_of.items() if k.endswith("__frame"))
    return train - len(fd["drop_train"])


def time_estimate(train_images: int, dev_images: int, epochs: int = 60) -> dict:
    """Round 1's minutes per image-epoch (training plus the per-epoch validation), scaled."""
    per = R1["minutes"] / R1["epochs"] / (R1["train_images"] + R1["dev_images"])
    minutes = per * (train_images + dev_images) * epochs
    return {"epochs": epochs, "train_images": train_images, "dev_images": dev_images,
            "minutes": round(minutes, 1), "hours": round(minutes / 60, 2),
            "basis": f"round 1: {R1['minutes']} min for {R1['epochs']} epochs on {R1['train_images']} train + "
                     f"{R1['dev_images']} dev images (one T4, batch 12, imgsz 640)"}


def cmd_plan(args) -> dict:
    recs, _ = vlsp_records()
    v = vlsp_plan(recs)
    rf_frames = rebuild_train_frames()
    real = real_train_images(vlsp=args.vlsp)
    synth = synth_budget(real_train_images(vlsp=False)) if args.synth else 0
    dev = 644 + 640
    out = {"roboflow_v2_train_frames": rf_frames, "real_train_images": real, "vlsp": v if args.vlsp else "off",
           "synth_images": synth, "synth_share": round(synth / (real + synth), 4) if synth else 0,
           "train_images": real + synth, "dev_images (v2, fixed)": dev,
           "estimate": time_estimate(real + synth, dev)}
    print(json.dumps(out, ensure_ascii=False, indent=1))
    return out


def cmd_pack(args) -> None:
    """kaggle_yolo_signs_v2.zip: the built Roboflow v2 set (rebuild_yolo_extra.py --build) and, unless
    --no-synth, the synthetic images; data.yaml lists the train folders. The VLSP part stays in its own zip."""
    if not (V2_SET / "stats.json").is_file():
        raise SystemExit("build the Roboflow v2 set first: python finetune/rebuild_yolo_extra.py --build")
    parts = [(V2_SET, None)]
    if args.synth:
        if not (SYNTH_OUT / "index.jsonl").is_file():
            raise SystemExit("no synthetic images: synth --build first (after the owner's review), or --no-synth")
        parts.append((SYNTH_OUT, "synth"))
    names = {}
    for base, tag in parts:
        for p in sorted(base.rglob("*")):
            if p.is_file():
                rel = p.relative_to(base).as_posix()
                if tag and rel in ("index.jsonl", "stats.json"):
                    rel = f"{tag}_{rel}"
                if rel in names:
                    raise SystemExit(f"{rel} in two parts")
                names[rel] = p
    bad = [n for n in names if "VLSP2025-MLQA-Natural" in n or "train_vlsp" in n or "vlsp_train_" in n]
    if bad:
        raise SystemExit(f"VLSP files in the main zip: {bad[:3]}")
    train = ["images/train"] + (["images/train_synth"] if args.synth else [])
    yaml = ("# YOLO v2, one class: Roboflow v2" + (" + synthetic" if args.synth else "") +
            " (finetune/yolo_v2_data.py). The VLSP part (kaggle_yolo_v2_vlsp.zip) is added by the notebook.\n"
            f"path: .\ntrain: [{', '.join(train)}]\nval: images/dev\nnames:\n  0: sign\n")
    with zipfile.ZipFile(MAIN_ZIP, "w", zipfile.ZIP_STORED) as z:
        for rel, p in sorted(names.items()):
            if rel != "data.yaml":
                z.write(p, rel)
        z.writestr("data.yaml", yaml)
    print(f"{len(names)} files -> {MAIN_ZIP.relative_to(ROOT)}, sha256 {sha256_bytes(MAIN_ZIP.read_bytes())}")


def split_images(name: str):
    """Image ids of a split file (ids only; no question is read)."""
    d = json.loads((ROOT / "data/splits" / name).read_text(encoding="utf-8"))
    if name == "vlsp_finetune.json":
        return set(d["train"]["images"]), set(d.get("dev", {}).get("images", []))
    return set(d["images"])


def cmd_check_vlsp(args) -> dict:
    """The VLSP zip holds exactly the vlsp_train_clean images, each with the labels the current
    boxes.jsonl gives (labels only are read), plus index.jsonl and stats.json; nothing else."""
    import server as S
    from PIL import Image
    recs, allowed = vlsp_records()
    errors = []
    ft_train, ft_dev = split_images("vlsp_finetune.json")
    for what, ids in (("train_dev", split_images("train_dev.json")),
                      ("validation", split_images("train_validation.json")), ("finetune dev", ft_dev)):
        if allowed & ids:
            errors.append(f"{len(allowed & ids)} images also in {what}")
    if allowed - ft_train:
        errors.append(f"{len(allowed - ft_train)} images outside the clean finetune train")
    if any(not re.fullmatch(r"train_\d+_\d+", i) for i in allowed):
        errors.append("an image id that is not a train image")
    with zipfile.ZipFile(VLSP_ZIP) as z:
        names = set(z.namelist())
        want = ({f"images/train_vlsp/vlsp_{i}.jpg" for i in allowed}
                | {f"labels/train_vlsp/vlsp_{i}.txt" for i in allowed} | {"index.jsonl", "stats.json"})
        if names - want:
            errors.append(f"unexpected files: {sorted(names - want)[:3]}")
        if want - names:
            errors.append(f"missing files: {sorted(want - names)[:3]}")
        n_boxes, changed = 0, []
        index = {json.loads(l)["vlsp_image"]: json.loads(l) for l in z.read("index.jsonl").decode().splitlines()}
        if set(index) != allowed:
            errors.append("index.jsonl does not list exactly these images")
        for i in sorted(allowed & {n[len("images/train_vlsp/vlsp_"):-4] for n in names if n.startswith("images/")}):
            with Image.open(S.image_file(i, allowed)) as im:
                w, h = im.size
            k = min(1.0, MAX_SIDE / max(w, h))
            with Image.open(io.BytesIO(z.read(f"images/train_vlsp/vlsp_{i}.jpg"))) as im:
                iw, ih = im.size
            if (iw, ih) != (round(w * k), round(h * k)):
                errors.append(f"{i}: image size {iw}x{ih}, not the source's")
            bs, _ = vlsp_boxes(recs[i])
            lines = "".join(yolo_line([v * k for v in b], iw, ih) + "\n" for b in bs)
            # write_text on Windows wrote \r\n; YOLO strips each line, so only the text is compared
            if z.read(f"labels/train_vlsp/vlsp_{i}.txt").decode().replace("\r\n", "\n") != lines:
                changed.append(i)
            n_boxes += len(bs)
    plan = vlsp_plan(recs)
    stats = json.loads(zipfile.ZipFile(VLSP_ZIP).read("stats.json"))
    out = {"images": len(allowed), "zip_files": len(names), "boxes_now": plan["boxes"], "boxes_in_zip": stats["boxes"],
           "labels_changed_since_build": changed, "errors": errors,
           "sha256": sha256_bytes(VLSP_ZIP.read_bytes())}
    print(json.dumps(out, ensure_ascii=False, indent=1))
    if errors:
        raise SystemExit("VLSP zip check failed")
    if changed:
        print("labels changed since the build: run `vlsp --build` again")
    return out


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("plan")
    p.add_argument("--no-vlsp", dest="vlsp", action="store_false")
    p.add_argument("--no-synth", dest="synth", action="store_false")
    v = sub.add_parser("vlsp")
    v.add_argument("--build", action="store_true")
    s = sub.add_parser("synth")
    s.add_argument("--preview", type=int, default=0)
    s.add_argument("--build", action="store_true")
    s.add_argument("--n", type=int, default=None, help="how many (default: the 15%% budget)")
    sub.add_parser("check-vlsp")
    k = sub.add_parser("pack")
    k.add_argument("--no-synth", dest="synth", action="store_false")
    args = ap.parse_args(argv)
    sys.stdout.reconfigure(encoding="utf-8")
    {"plan": cmd_plan, "vlsp": cmd_vlsp, "check-vlsp": cmd_check_vlsp, "synth": cmd_synth, "pack": cmd_pack}[args.cmd](args)


if __name__ == "__main__":
    main()
