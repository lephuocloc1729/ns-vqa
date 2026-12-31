"""Test 1 (direction B, the code step): Qwen3.5-4B base and the sign-code LoRA on VLSP train_dev
sign boxes. The model runs on Kaggle (finetune/kaggle_vlsp_test1.ipynb, one T4), from a PRIVATE
dataset holding only the crops and an index (owner's permission, 2026-12-23; the dataset is
deleted after the run, see docs/status.md and finetune/KAGGLE_VLSP_TEST1.md).

Labels: data/annotations/vlsp_boxes_v1/boxes.jsonl, the current record (last line wins) of
annotator "An". Kept: every main sign box with a catalog code. Left out: unreadable boxes, empty
codes and NOT_IN_CATALOG. Plate boxes (a main box's `plates`) are never sign boxes; a main box
whose `aux_plate` flag says "has a plate below" is kept.

Crops are cut exactly as finetune/prepare_crops.py cut the training crops (the box plus 10% of its
width/height on each side, clipped; saved as JPEG quality 95). On Kaggle the model input is made by
the training notebook's load_image (long side 256, then the processor's smart_resize, one resize
only); `target_size` here is the same rule, checked against Kaggle's recorded sizes in the tests.
Unlike training, boxes under 32 px are kept (flagged `small`) and reported apart.

    python eval/vlsp_signcode_test1.py crops     # cut the crops (no model)
    python eval/vlsp_signcode_test1.py pack      # data/external/kaggle_vlsp_test1.zip: crops + index.json
    python eval/vlsp_signcode_test1.py report --predictions <predictions.jsonl from Kaggle>

The zip holds the crops and index.json only (box id, image id, true code, inside/outside the 55,
small flag, the label file's sha256, the question's sha256): no source image, question, law_db or
other VLSP file; `pack` checks that. The report writes eval/runs/vlsp_signcode_test1/ (gitignored:
crops, index, per-box page, report.md) and docs/finetune/stage1_signcode/vlsp_test1.json (ids and
codes only). No VLSP question is read.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import html
import json
import math
import os
import re
import sys
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from finetune.prepare_crops import MARGIN, crop_box  # noqa: E402  the training crop, unchanged

BOXES = ROOT / "data/annotations/vlsp_boxes_v1/boxes.jsonl"
ANNOTATOR = "An"
DATASET = Path(os.environ.get("VQA_DATASET_DIR", ROOT / "VLSP2025-MLQA-Natural")) / "dataset"
IMAGES = DATASET / "train data" / "train_images"
META = ROOT / "data/external/roboflow59_crops/meta.json"
ADAPTER = ROOT / "models/qwen35_4b_signcode_lora"
RUN = ROOT / "eval/runs/vlsp_signcode_test1"
ZIP = ROOT / "data/external/kaggle_vlsp_test1.zip"
SUMMARY = ROOT / "docs/finetune/stage1_signcode/vlsp_test1.json"
MODEL_ID = "unsloth/Qwen3.5-4B"
MODEL_REVISION = "3764fa359b9082ea5a1e4a5e3ac3aaf6e9671636"
ROBOFLOW_DEV = {"n": 504, "exact": {"base": 0.5317, "finetune": 0.9702},
                "family": {"base": 0.5734, "finetune": 0.9821},
                "source": "docs/finetune/stage1_signcode/baseline.json, after.json"}

IMG_SIDE = 256            # the training notebook's IMG_SIDE
MAX_NEW_TOKENS = 12
JPEG_QUALITY = 95         # prepare_crops saves crops this way
MIN_SIDE = 32             # prepare_crops drops boxes under this; here they are only flagged
NOT_IN_CATALOG = "NOT_IN_CATALOG"
VARIANTS = ("base", "finetune")
ZIP_TIME = (2026, 1, 1, 0, 0, 0)
INDEX_BOX_FIELDS = ("id", "key", "image_id", "code", "in55", "small", "crop")


# ------------------------------------------------------------------ labels
def latest(path: Path = BOXES, annotator: str = ANNOTATOR) -> dict[str, dict]:
    """image_id -> the annotator's current record (the last line wins, as in the labelling tool)."""
    out = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            if r["annotator"] == annotator:
                out[r["image_id"]] = r
    return out


def labels_fingerprint(path: Path = BOXES) -> dict:
    """The label file as read: sha256 and line count (the annotator may still be editing)."""
    data = path.read_bytes()
    return {"sha256": hashlib.sha256(data).hexdigest(), "lines": data.count(b"\n")}


def select_boxes(records: dict[str, dict], codes: set[str]) -> tuple[list[dict], Counter]:
    """The boxes to test, in image then box order, and a count of those left out by reason."""
    kept, skipped = [], Counter()
    for image_id in sorted(records):
        r = records[image_id]
        for k, b in enumerate(r["boxes"], 1):
            if b.get("unreadable"):
                skipped["unreadable"] += 1
            elif not b.get("code"):
                skipped["no code"] += 1
            elif b["code"] == NOT_IN_CATALOG:
                skipped[NOT_IN_CATALOG] += 1
            else:
                x0, y0, x1, y1 = b["box"]
                kept.append({"id": f"{image_id}#{k}", "key": f"{image_id}#{k}@{x0},{y0},{x1},{y1}",
                             "image_id": image_id, "box_no": k, "code": b["code"],
                             "in55": b["code"] in codes, "box": [x0, y0, x1, y1],
                             "small": min(x1 - x0, y1 - y0) < MIN_SIDE,
                             "has_plate_below": bool(b.get("aux_plate"))})
    return kept, skipped


# ------------------------------------------------------------------ crops
def crop_area(box_xyxy, w: int, h: int) -> tuple[int, int, int, int]:
    """The labelling tool's [x0, y0, x1, y1] through prepare_crops.crop_box, which takes COCO
    [x, y, width, height]."""
    x0, y0, x1, y1 = box_xyxy
    return crop_box((x0, y0, x1 - x0, y1 - y0), w, h)


def crop_name(row: dict) -> str:
    """Named by the box's pixels too: a box the annotator moves gets a new crop."""
    x0, y0, x1, y1 = row["box"]
    return f"{row['image_id']}_{row['box_no']}_{x0}_{y0}_{x1}_{y1}.jpg"


def crop_path(row: dict) -> Path:
    return RUN / "crops" / crop_name(row)


def cut_crops(rows: list[dict], images: Path = IMAGES) -> None:
    """Cut every crop once (JPEG q95, like the training crops); an existing crop is kept."""
    by_image = defaultdict(list)
    for r in rows:
        by_image[r["image_id"]].append(r)
    for image_id, rs in by_image.items():
        todo = [r for r in rs if not crop_path(r).exists()]
        if not todo:
            continue
        with Image.open(images / f"{image_id}.jpg") as im:
            im = im.convert("RGB")
            for r in todo:
                p = crop_path(r)
                p.parent.mkdir(parents=True, exist_ok=True)
                im.crop(crop_area(r["box"], *im.size)).save(p, quality=JPEG_QUALITY)
    for r in rows:
        with Image.open(crop_path(r)) as c:
            r["crop_size"] = list(c.size)


# ------------------------------------------------------------------ the training notebook's resize and parse
def processor_params(adapter: Path = ADAPTER) -> dict:
    """factor, min_pixels, max_pixels from processor_config.json (byte-identical to the base's)."""
    ip = json.loads((adapter / "processor_config.json").read_text(encoding="utf-8"))["image_processor"]
    return {"factor": ip["patch_size"] * ip["merge_size"], "min_pixels": ip["size"]["shortest_edge"],
            "max_pixels": ip["size"]["longest_edge"]}


def smart_resize(height: int, width: int, factor: int, min_pixels: int, max_pixels: int) -> tuple[int, int]:
    """transformers' qwen2_vl smart_resize (5.2.0), copied so sizes can be checked without torch.
    The Kaggle notebook uses the library's own."""
    if max(height, width) / min(height, width) > 200:
        raise ValueError("aspect ratio over 200")
    h_bar = round(height / factor) * factor
    w_bar = round(width / factor) * factor
    if h_bar * w_bar > max_pixels:
        beta = math.sqrt((height * width) / max_pixels)
        h_bar = max(factor, math.floor(height / beta / factor) * factor)
        w_bar = max(factor, math.floor(width / beta / factor) * factor)
    elif h_bar * w_bar < min_pixels:
        beta = math.sqrt(min_pixels / (height * width))
        h_bar = math.ceil(height * beta / factor) * factor
        w_bar = math.ceil(width * beta / factor) * factor
    return h_bar, w_bar


def target_size(w: int, h: int, params: dict) -> tuple[int, int]:
    """The notebook's target_size: long side IMG_SIDE, then smart_resize. Returns (width, height)."""
    s = IMG_SIDE / max(w, h)
    th, tw = smart_resize(max(1, round(h * s)), max(1, round(w * s)), **params)
    return tw, th


def make_parser(codes: list[str]):
    """The notebook's parse(): the first listed code in the reply (outside <think>), or None."""
    code_re = re.compile(r"(?i)(?<![A-Za-z])(DP|[PRWIS])\s*\.?\s*(\d{3})([a-z]?)(?![A-Za-z0-9])")
    by_lower = {c.lower(): c for c in codes}

    def parse(text: str):
        text = re.sub(r"(?s)<think>.*?</think>", "", text).split("</think>")[-1]
        for m in code_re.finditer(text):
            c = f"{m.group(1)}.{m.group(2)}{m.group(3)}".lower()
            if c in by_lower:
                return by_lower[c]
        return None
    return parse


ANY_CODE = re.compile(r"(?<![A-Za-z])(DP|IE|[PRWIS])\s*\.?\s*(\d{3})([a-z]?)(?![A-Za-z0-9])", re.I)


def any_code(text: str):
    """Any sign-code-shaped string in the reply, listed or not (for boxes outside the 55)."""
    m = ANY_CODE.search(re.sub(r"(?s)<think>.*?</think>", "", text))
    return f"{m.group(1).upper()}.{m.group(2)}{m.group(3).lower()}" if m else None


def family(c):
    return re.sub(r"[a-z]$", "", c) if c else c


def kind(code: str) -> str:
    """Outside-the-55 groups: guide boards (I., IE.), lane boards (R.411/R.412/R.415), others."""
    if re.match(r"IE?\.", code):
        return "guide"
    if re.match(r"R\.41[125]", code):
        return "lane"
    return "other"


def load_meta(path: Path = META) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


# ------------------------------------------------------------------ pack
def make_index(rows: list[dict], labels: dict, question: str) -> dict:
    return {
        "what": "VLSP train_dev sign crops for Test 1 (sign code); private Kaggle dataset, deleted after the run",
        "labels": {"file": "data/annotations/vlsp_boxes_v1/boxes.jsonl", "annotator": ANNOTATOR,
                   "record": "last line per image", **labels},
        "question_sha256": sha256(question.encode("utf-8")),
        "packed": dt.date.today().isoformat(),
        "counts": {"boxes": len(rows), "inside_55": sum(r["in55"] for r in rows),
                   "outside_55": sum(not r["in55"] for r in rows), "small": sum(r["small"] for r in rows)},
        "boxes": [{"id": r["id"], "key": r["key"], "image_id": r["image_id"], "code": r["code"],
                   "in55": r["in55"], "small": r["small"], "crop": f"crops/{crop_name(r)}"} for r in rows],
    }


def write_zip(path: Path, index: dict, crops_dir: Path) -> None:
    """index.json plus exactly the crops it names, nothing else."""
    tmp = path.with_suffix(".zip.tmp")
    with zipfile.ZipFile(tmp, "w") as z:
        info = zipfile.ZipInfo("index.json", ZIP_TIME)
        info.compress_type = zipfile.ZIP_DEFLATED
        z.writestr(info, json.dumps(index, ensure_ascii=False, indent=1))
        for b in index["boxes"]:
            info = zipfile.ZipInfo(b["crop"], ZIP_TIME)
            info.compress_type = zipfile.ZIP_STORED
            z.writestr(info, (crops_dir / b["crop"].split("/", 1)[1]).read_bytes())
    tmp.replace(path)


def check_pack(path: Path, crops_dir: Path, vlsp: set[str]) -> dict:
    """Members are index.json and the crops it names, byte-equal to the local crops; every member
    is a crop JPEG or the index; the index holds only its fields; no member equals a VLSP file."""
    from finetune.build_crop_sft import check_zip
    with zipfile.ZipFile(path) as z:
        index = json.loads(z.read("index.json"))
        crops = [b["crop"] for b in index["boxes"]]
        problems = []
        if len(set(crops)) != len(crops):
            problems.append("two boxes share a crop")
        if any(set(b) != set(INDEX_BOX_FIELDS) for b in index["boxes"]):
            problems.append("an index box has other fields")
        if set(index) != {"what", "labels", "question_sha256", "packed", "counts", "boxes"}:
            problems.append(f"index top-level fields: {sorted(index)}")
        for n in crops:
            if not re.fullmatch(r"crops/[A-Za-z0-9_]+\.jpg", n):
                problems.append(f"odd crop name {n!r}")
            elif z.read(n) != (crops_dir / n.split("/", 1)[1]).read_bytes():
                problems.append(f"{n} differs from the local crop")
            else:
                with Image.open(crops_dir / n.split("/", 1)[1]) as im:
                    if im.format != "JPEG":
                        problems.append(f"{n} is not a JPEG")
    if problems:
        raise SystemExit("pack check failed: " + "; ".join(problems[:5]))
    report = check_zip(path, {"index.json", *crops}, vlsp)
    return {**report, "crops": len(crops), "index_fields": list(INDEX_BOX_FIELDS)}


def pack(args) -> None:
    from finetune.build_crop_sft import vlsp_hashes
    meta = load_meta()
    labels = labels_fingerprint()
    rows, skipped = select_boxes(latest(), set(meta["codes"]))
    cut_crops(rows)
    index = make_index(rows, labels, meta["question"])
    write_zip(ZIP, index, RUN / "crops")
    report = check_pack(ZIP, RUN / "crops", vlsp_hashes())
    (RUN / "index.json").write_text(json.dumps(index, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"{ZIP.relative_to(ROOT)}: {ZIP.stat().st_size / 2**20:.2f} MB, {report['members']} files "
          f"(index.json + {report['crops']} crops); {index['counts']}; skipped {dict(skipped)}; "
          f"labels sha256 {labels['sha256'][:12]}… ({labels['lines']} lines); checked against "
          f"{report['vlsp_files_hashed']} VLSP files: 0 equal, 0 named")


# ------------------------------------------------------------------ report
def read_predictions(path: Path) -> dict[str, dict[str, dict]]:
    """variant -> key -> record; a key twice in one variant is an error."""
    out = {v: {} for v in VARIANTS}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            if r["variant"] not in out:
                raise SystemExit(f"unknown variant {r['variant']!r}")
            if r["key"] in out[r["variant"]]:
                raise SystemExit(f"{r['variant']} {r['id']}: two predictions")
            out[r["variant"]][r["key"]] = r
    return out


def acc(xs) -> dict:
    xs = list(xs)
    return {"n": len(xs), "correct": sum(xs), "accuracy": round(sum(xs) / len(xs), 4) if xs else None}


def label_changes(index: dict, codes: set[str]) -> dict:
    """Boxes whose current label differs from the packed one (the annotator may have edited since)."""
    now, _ = select_boxes(latest(), codes)
    now = {r["key"]: r["code"] for r in now}
    packed = {b["key"]: b["code"] for b in index["boxes"]}
    return {"code_changed": sorted(f"{k.split('@')[0]}: {packed[k]} -> {now[k]}" for k in packed
                                   if k in now and now[k] != packed[k]),
            "gone_or_moved": sorted(k.split("@")[0] for k in packed if k not in now),
            "new": sorted(k.split("@")[0] for k in now if k not in packed)}


def summarize(index: dict, preds: dict, codes: list[str]) -> dict:
    parse = make_parser(codes)
    boxes = index["boxes"]
    for v in VARIANTS:
        missing = [b["id"] for b in boxes if b["key"] not in preds[v]]
        extra = set(preds[v]) - {b["key"] for b in boxes}
        if missing or extra:
            raise SystemExit(f"{v}: {len(missing)} boxes without a prediction, {len(extra)} unknown keys")
        for b in boxes:                       # Kaggle's parse and this one must agree
            r = preds[v][b["key"]]
            if parse(r["raw"]) != r["pred"]:
                raise SystemExit(f"{v} {b['id']}: Kaggle parsed {r['pred']!r}, here {parse(r['raw'])!r}")
    p = lambda v, b: preds[v][b["key"]]["pred"]
    inside = [b for b in boxes if b["in55"]]
    outside = [b for b in boxes if not b["in55"]]
    order = lambda c: codes.index(c) if c in codes else len(codes)

    part_in = {"n": len(inside), "small": sum(b["small"] for b in inside), "roboflow_dev": ROBOFLOW_DEV}
    for v in VARIANTS:
        part_in[v] = {
            "exact": acc(p(v, b) == b["code"] for b in inside),
            "family": acc(family(p(v, b)) == family(b["code"]) for b in inside),
            "exact_without_small": acc(p(v, b) == b["code"] for b in inside if not b["small"]),
            "family_without_small": acc(family(p(v, b)) == family(b["code"]) for b in inside if not b["small"]),
            "unparsed": sum(p(v, b) is None for b in inside),
        }
    part_in["per_code"] = {
        c: {"n": sum(b["code"] == c for b in inside),
            **{v: sum(p(v, b) == c for b in inside if b["code"] == c) for v in VARIANTS}}
        for c in sorted({b["code"] for b in inside}, key=order)}
    part_in["confusions"] = {
        v: {c: dict(Counter(str(p(v, b)) for b in inside if b["code"] == c and p(v, b) != c).most_common())
            for c in part_in["per_code"]
            if any(b["code"] == c and p(v, b) != c for b in inside)} for v in VARIANTS}

    part_out = {"n": len(outside), "by_kind": dict(Counter(kind(b["code"]) for b in outside))}
    for v in VARIANTS:
        listed = [b for b in outside if p(v, b) is not None]
        part_out[v] = {
            "answered_a_listed_code": acc(p(v, b) is not None for b in outside),
            "unparsed": sum(p(v, b) is None for b in outside),
            "same_family_as_truth": sum(family(p(v, b)) == family(b["code"]) for b in listed),
            "by_kind": {k: {"n": sum(kind(b["code"]) == k for b in outside),
                            "answered_a_listed_code": sum(kind(b["code"]) == k for b in listed)}
                        for k in ("guide", "lane", "other")},
            "replies": dict(Counter(str(p(v, b)) for b in outside).most_common()),
            "per_true_code": {c: dict(Counter(str(p(v, b)) for b in outside if b["code"] == c).most_common())
                              for c in sorted({b["code"] for b in outside})},
            "unlisted_code_in_reply": dict(Counter(
                any_code(preds[v][b["key"]]["raw"]) for b in outside
                if p(v, b) is None and any_code(preds[v][b["key"]]["raw"])).most_common()),
        }
    return {"inside_55": part_in, "outside_55": part_out,
            "records": [{"id": b["id"], "code": b["code"], "in55": b["in55"], "small": b["small"],
                         **{v: p(v, b) for v in VARIANTS}} for b in boxes]}


def pct(a: dict) -> str:
    return f"{a['correct']}/{a['n']} ({a['accuracy']:.1%})" if a["n"] else "-"


def markdown(s: dict) -> str:
    i, o = s["inside_55"], s["outside_55"]
    rb = i["roboflow_dev"]
    out = ["# Test 1: mã biển trên khung VLSP train_dev", "",
           f"## Trong 55 mã ({i['n']} khung, {i['small']} khung nhỏ < 32 px)", "",
           "| | base | fine-tune |", "|---|---|---|"]
    for k, name in (("exact", "exact"), ("family", "family"), ("exact_without_small", "exact, bỏ khung nhỏ"),
                    ("family_without_small", "family, bỏ khung nhỏ")):
        out.append(f"| {name} | {pct(i['base'][k])} | {pct(i['finetune'][k])} |")
    out.append(f"| không parse được | {i['base']['unparsed']} | {i['finetune']['unparsed']} |")
    out.append(f"| Roboflow dev ({rb['n']} ảnh), exact | {rb['exact']['base']:.1%} | {rb['exact']['finetune']:.1%} |")
    out.append(f"| Roboflow dev, family | {rb['family']['base']:.1%} | {rb['family']['finetune']:.1%} |")
    out += ["", "### Theo mã", "", "| mã | khung | base đúng | fine-tune đúng |", "|---|---|---|---|"]
    out += [f"| {c} | {v['n']} | {v['base']} | {v['finetune']} |" for c, v in i["per_code"].items()]
    for v in VARIANTS:
        out += ["", f"### Nhầm lẫn ({v})", "", "| mã đúng | trả lời (số khung) |", "|---|---|"]
        out += [f"| {c} | {', '.join(f'{k} ×{n}' for k, n in m.items())} |" for c, m in i["confusions"][v].items()]
    out += ["", f"## Ngoài 55 mã ({o['n']} khung: {o['by_kind']})", "",
            "| | base | fine-tune |", "|---|---|---|",
            f"| trả một mã trong 55 (chắc chắn sai) | {pct(o['base']['answered_a_listed_code'])} | "
            f"{pct(o['finetune']['answered_a_listed_code'])} |",
            f"| không ra mã nào trong 55 | {o['base']['unparsed']} | {o['finetune']['unparsed']} |",
            f"| cùng họ với mã đúng | {o['base']['same_family_as_truth']} | {o['finetune']['same_family_as_truth']} |"]
    for k in ("guide", "lane", "other"):
        out.append(f"| {k}: trả mã trong 55 | {o['base']['by_kind'][k]['answered_a_listed_code']}/"
                   f"{o['base']['by_kind'][k]['n']} | {o['finetune']['by_kind'][k]['answered_a_listed_code']}/"
                   f"{o['finetune']['by_kind'][k]['n']} |")
    for v in VARIANTS:
        out += ["", f"### Ngoài 55, {v} trả gì", "", "| mã đúng | trả lời (số khung) |", "|---|---|"]
        out += [f"| {c} | {', '.join(f'{k} ×{n}' for k, n in m.items())} |"
                for c, m in o[v]["per_true_code"].items()]
        if o[v]["unlisted_code_in_reply"]:
            out.append(f"\nMã ngoài danh sách xuất hiện trong câu trả lời: {o[v]['unlisted_code_in_reply']}")
    return "\n".join(out) + "\n"


def write_page(index: dict, preds: dict) -> None:
    """eval/runs/.../boxes.html: every crop with its label and both replies (local only)."""
    cells = []
    for b in index["boxes"]:
        rb, rf = preds["base"][b["key"]], preds["finetune"][b["key"]]
        mark = lambda x: "ok" if x["pred"] == b["code"] else "bad"
        cells.append(
            f'<figure><img src="{html.escape(b["crop"])}"><figcaption>'
            f'<b>{html.escape(b["id"])}</b> {html.escape(b["code"])}{" (ngoài 55)" if not b["in55"] else ""}'
            f'{" · nhỏ" if b["small"] else ""}<br><span class="{mark(rb)}">base: {html.escape(str(rb["pred"]))}'
            f' <small>{html.escape(rb["raw"])}</small></span><br><span class="{mark(rf)}">FT: '
            f'{html.escape(str(rf["pred"]))} <small>{html.escape(rf["raw"])}</small></span></figcaption></figure>')
    css = ("body{font:14px system-ui;margin:20px}div{display:flex;flex-wrap:wrap;gap:10px}"
           "figure{margin:0;border:1px solid #ccc;padding:6px;width:220px}img{max-width:208px;max-height:160px}"
           ".ok{color:#1a7f37}.bad{color:#b42318}small{color:#666}")
    (RUN / "boxes.html").write_text(f"<!doctype html><meta charset=utf-8><style>{css}</style>"
                                    f"<h1>VLSP test 1: {len(cells)} khung</h1><div>{''.join(cells)}</div>",
                                    encoding="utf-8")


RUN_FIELDS = ("gpu", "weight_dtype", "prompt_tokens", "peak_vram_gb", "seconds_per_box", "versions",
              "adapter_sha256", "padding_side")


def kaggle_run(path: Path, index: dict) -> dict:
    """The notebook's run.json: setup and cost, checked against the packed index and this setup."""
    r = json.loads(path.read_text(encoding="utf-8"))
    checks = {"labels_sha256": index["labels"]["sha256"], "question_sha256": index["question_sha256"],
              "model": MODEL_ID, "revision": MODEL_REVISION, "img_side": IMG_SIDE,
              "max_new_tokens": MAX_NEW_TOKENS, "decoding": "greedy", "enable_thinking": False,
              "boxes": len(index["boxes"])}
    bad = {k: (r.get(k), v) for k, v in checks.items() if r.get(k) != v}
    if bad:
        raise SystemExit(f"run.json differs from the packed index / setup: {bad}")
    return {k: r[k] for k in RUN_FIELDS if k in r}


def report(args) -> None:
    meta = load_meta()
    index = json.loads((RUN / "index.json").read_text(encoding="utf-8"))
    preds = read_predictions(Path(args.predictions))
    run = kaggle_run(Path(args.run_json) if args.run_json else Path(args.predictions).with_name("run.json"), index)
    s = summarize(index, preds, meta["codes"])
    changes = label_changes(index, set(meta["codes"]))
    now = labels_fingerprint()
    summary = {
        "what": "Test 1 (direction B, code step): Qwen3.5-4B base vs the sign-code LoRA on VLSP train_dev "
                "sign crops, on Kaggle (one T4). Ids and codes only.",
        "setup": {"model": MODEL_ID, "revision": MODEL_REVISION, "adapter": "best_adapter (checkpoint-528)",
                  "margin": MARGIN, "img_side": IMG_SIDE, "max_new_tokens": MAX_NEW_TOKENS, "decoding": "greedy",
                  "enable_thinking": False, "question_sha256": index["question_sha256"],
                  "notebook": "finetune/kaggle_vlsp_test1.ipynb"},
        "kaggle_run": run,
        "labels": index["labels"],
        "labels_now": {**now, "same_as_packed": now["sha256"] == index["labels"]["sha256"], **changes},
        "counts": index["counts"],
        **s,
    }
    SUMMARY.write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    md = markdown(s)
    if not summary["labels_now"]["same_as_packed"]:
        md += (f"\nNhãn đã đổi sau khi đóng gói: {changes}. Bảng trên dùng nhãn lúc đóng gói.\n")
    (RUN / "report.md").write_text(md, encoding="utf-8")
    write_page(index, preds)
    print(md)


def crops_only(args) -> None:
    meta = load_meta()
    rows, skipped = select_boxes(latest(), set(meta["codes"]))
    cut_crops(rows)
    params = processor_params()
    sizes = Counter(target_size(*r["crop_size"], params) for r in rows)
    print(f"{len(rows)} boxes ({sum(r['in55'] for r in rows)} inside the 55, "
          f"{sum(not r['in55'] for r in rows)} outside); skipped {dict(skipped)}; "
          f"{sum(r['small'] for r in rows)} under {MIN_SIDE} px; model input sizes {sizes.most_common(5)}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("crops")
    sub.add_parser("pack")
    rp = sub.add_parser("report")
    rp.add_argument("--predictions", default=str(RUN / "predictions.jsonl"),
                    help="predictions.jsonl downloaded from the Kaggle notebook's output")
    rp.add_argument("--run-json", default=None, help="the notebook's run.json (default: next to predictions)")
    args = ap.parse_args()
    RUN.mkdir(parents=True, exist_ok=True)
    {"crops": crops_only, "pack": pack, "report": report}[args.cmd](args)


if __name__ == "__main__":
    main()
