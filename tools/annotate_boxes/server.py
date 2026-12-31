"""Local box-labelling page for VLSP train images, one labelling set at a time.

Run:  python tools/annotate_boxes/server.py [--set train_dev|vlsp_train_clean]   then open http://127.0.0.1:8765
- train_dev (default): the 60 train_dev images (data/splits/train_dev.json), labels in
  data/annotations/vlsp_boxes_v1/.
- vlsp_train_clean: the 70 clean train images of data/splits/vlsp_finetune.json (training data for the
  detector and stage 2), labels in data/annotations/vlsp_train_boxes_v1/. The set is refused if it
  holds a train_dev or validation image, or a train image in a duplicate group with public, private,
  train_dev or validation.
Only the chosen set's images are served (any other id is refused); public and private are never read.
No model runs. Labels: ids and labels only, same form and conventions in both sets.

boxes.jsonl is append-only: every save appends one line with the whole state of one image for one
annotator (all its boxes); the last line per (image_id, annotator) is the current one, so nothing
is ever overwritten and several annotators' files can be merged by concatenating them.
Guide: docs/annotation/vlsp_boxes_guide.md. Review page: tools/annotate_boxes/review_page.py.

Sign pictures in the code picker come from the law_db figures, read from the local dataset
folder when the server runs and resized in memory: nothing is copied into the repo.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import random
import re
import sys
import threading
import unicodedata
from functools import lru_cache
from io import BytesIO
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

import yaml

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import content  # noqa: E402  (stage 2: the sign-content form, generated from vqa/schemas.py)
DEV_SPLIT = ROOT / "data/splits/train_dev.json"
OUT_DIR = ROOT / "data/annotations/vlsp_boxes_v1"
BOXES = OUT_DIR / "boxes.jsonl"
ASSIGNMENT = OUT_DIR / "assignment.json"
FINETUNE_SPLIT = ROOT / "data/splits/vlsp_finetune.json"
VALIDATION_SPLIT = ROOT / "data/splits/train_validation.json"
DUPLICATES = ROOT / "data/splits/duplicates.json"
SETS = {   # name -> page title, label folder
    "train_dev": ("VLSP train_dev", OUT_DIR),
    "vlsp_train_clean": ("VLSP train (clean)", ROOT / "data/annotations/vlsp_train_boxes_v1"),
}
TRAIN_ID_RE = re.compile(r"train_\d+_\d+")
GOLD_SIGNS = ROOT / "data/annotations/gold_signs_v1/gold_signs_v1.jsonl"
DATASET = Path(os.environ.get("VQA_DATASET_DIR", ROOT / "VLSP2025-MLQA-Natural")) / "dataset"
TRAIN_IMAGES = DATASET / "train data" / "train_images"
LAW_JSON = DATASET / "law_db" / "vlsp2025_law.json"
LAW_FIGURES = DATASET / "law_db" / "images.fld"
THUMB_EDGE = 160          # px, long edge of a served sign picture (shown at 40 px, and larger in the table)

# The picker's groups, from the catalog row's category (end-of-restriction signs sit with the bans,
# as in QCVN 41 section B).
GROUPS = {"prohibitory": "cam", "end_of_restriction": "cam", "mandatory": "hieu_lenh",
          "warning": "nguy_hiem", "information": "chi_dan", "auxiliary": "phu"}

# Figures chosen by hand where caption matching finds none (tools/build_scene_pictograms.py):
# IE.452 is "Hình 9b" (image026) with no code in its caption; W.244's caption in law_db says
# "W.224", a typo (W.224 has image240 in C.24).
FIGURE_OVERRIDES = {"IE.452": "image026.jpg", "W.244": "image284.jpg"}
IMAGE_RE = re.compile(r"<<IMAGE:\s*(\S+)\s*/IMAGE>>\s*([^<\n]{0,120})")    # figure, caption (rest of the line)
CAPTION_CODE_RE = re.compile(r"([A-Z]{1,2})\s*\.?\s*(\d{3})\s*([a-z](?![a-z]))?\s*(\(\s*[a-z](?:\s*,\s*[a-z])*\s*\))?")

HOST = "127.0.0.1"        # loopback only, fixed: the page serves VLSP images
PARTS = 4
SHARED = 6
SEED = 20261222
NOT_IN_CATALOG = "NOT_IN_CATALOG"
NAME_RE = re.compile(r"^[^\x00-\x1f<>\"'&]{1,40}$")
_lock = threading.Lock()


def dev_images() -> list[str]:
    return list(json.loads(DEV_SPLIT.read_text(encoding="utf-8"))["images"])


def _ids(path: Path, *keys: str) -> set[str]:
    d = json.loads(path.read_text(encoding="utf-8"))
    for k in keys:
        d = d[k]
    return set(d)


def train_clean_images() -> list[str]:
    """The clean VLSP train images (ids only), checked again here: never a train_dev or validation
    image, never one in a duplicate group with public, private, train_dev or validation."""
    images = sorted(_ids(FINETUNE_SPLIT, "train", "images"))
    held = set(dev_images()) | _ids(VALIDATION_SPLIT, "images")
    bad = set(images) & held
    if DUPLICATES.exists():
        for g in json.loads(DUPLICATES.read_text(encoding="utf-8"))["groups"]:
            ids = {i["image_id"] for i in g["images"]}
            if ids & set(images) and (ids & held or {"public", "private"} & set(g["splits"])):
                bad |= ids & set(images)
    if bad:
        raise SystemExit(f"vlsp_train_clean holds {len(bad)} held-out image(s), e.g. {sorted(bad)[:3]}")
    return images


def set_images(name: str) -> list[str]:
    if name == "train_dev":
        images = dev_images()
    elif name == "vlsp_train_clean":
        images = train_clean_images()
    else:
        raise SystemExit(f"unknown set {name!r}; one of {sorted(SETS)}")
    odd = [i for i in images if not TRAIN_ID_RE.fullmatch(i)]
    if odd:
        raise SystemExit(f"{name}: not train image ids: {odd[:3]}")
    return images


def build_assignment(images: list[str], parts: int = PARTS, shared: int = SHARED, seed: int = SEED,
                     title: str = "VLSP train_dev") -> dict:
    """`shared` images for every annotator (agreement), the rest split into `parts` near-equal parts."""
    order = sorted(images)
    random.Random(seed).shuffle(order)
    common, rest = sorted(order[:shared]), order[shared:]
    split = {str(i + 1): sorted(rest[i::parts]) for i in range(parts)}
    return {"what": f"{title} box labelling: {len(common)} images for all {parts} annotators, the other "
                    f"{len(rest)} in {parts} parts; ids only",
            "seed": seed, "shared": common, "parts": split}


def assignment(name: str = "train_dev", images: list[str] | None = None, out_dir: Path | None = None) -> dict:
    """The saved assignment of a set, made once and then kept, so every annotator sees the same parts."""
    title, default_dir = SETS[name]
    images = set_images(name) if images is None else images
    path = (out_dir or default_dir) / "assignment.json"
    if path.exists():
        a = json.loads(path.read_text(encoding="utf-8"))
        got = set(a["shared"]).union(*map(set, a["parts"].values()))
        if got != set(images):
            raise SystemExit(f"{path} does not cover exactly the {name} images")
        return a
    a = build_assignment(images, title=title)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(a, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return a


def catalog_rows() -> list[dict]:
    rows = []
    for f in ("sign_catalog.yaml", "sign_catalog_meaning.yaml"):
        rows += yaml.safe_load((ROOT / "kb" / f).read_text(encoding="utf-8"))["signs"]
    return rows


def row_codes(row: dict) -> list[str]:
    """A row's codes: the family row W.207(a,b,...) gives W.207a, W.207b, ..."""
    if row.get("variants"):
        return [row["code"].split("(")[0] + v for v in row["variants"]]
    return [row["code"]]


def catalog(figures: dict[str, tuple[str, str]] | None = None) -> list[dict]:
    """Every code a box may take: single rows, and family rows expanded to their variants,
    with the Vietnamese name, the picker group and the kind of picture ("exact", "family", "")."""
    figures = figures or {}
    out: dict[str, dict] = {}
    for r in catalog_rows():
        for c in row_codes(r):
            out.setdefault(c, {"code": c, "name": r["name_vi"], "group": GROUPS.get(r.get("category"), ""),
                               "fig": figures.get(c, ("", ""))[1]})
    items = sorted(out.values(), key=lambda c: code_key(c["code"]))
    items.append({"code": NOT_IN_CATALOG, "name": "Biển không có trong danh mục", "group": "", "fig": ""})
    return items


def code_key(code: str) -> list:
    """Natural order: P.102 < P.103a < P.103b < P.127 < W.201a."""
    return [int(x) if x.isdigit() else x for x in re.split(r"(\d+)", code)]


def fold(s: str) -> str:
    """Lowercase without Vietnamese marks: 'Tốc độ tối đa' -> 'toc do toi da', 'Đường' -> 'duong'."""
    s = unicodedata.normalize("NFD", s.replace("đ", "d").replace("Đ", "D"))
    return "".join(ch for ch in s if not unicodedata.combining(ch)).lower()


def search(items: list[dict], query: str, limit: int = 40) -> list[dict]:
    """Codes matching `query` by code or by Vietnamese name, marks and case ignored.

    By code: 'p127', 'P.127', 'p 127' all find P.127, P.127a, ... (code prefix).
    By name: every word of the query must start a word of the name, in any order
    ('toc do' finds 'Tốc độ tối đa cho phép'; 'do' alone does not match 'đông').
    Order: exact code, code prefix, names that start with the query, names holding it as a
    phrase, other name matches; then catalog order (so 'toc do' puts P.127 before DP.134).
    """
    q = fold(query).strip()
    if not q:
        return items[:limit]
    compact = re.sub(r"[\s.]+", "", q)
    words = re.findall(r"[a-z0-9]+", q)
    phrase = " ".join(words)
    scored = []
    for n, c in enumerate(items):
        ck = re.sub(r"[\s.]+", "", fold(c["code"]))
        name_words = re.findall(r"[a-z0-9]+", fold(c["name"]))
        if ck == compact:
            rank = 0
        elif ck.startswith(compact):
            rank = 1
        elif words and all(any(w.startswith(x) for w in name_words) for x in words):
            joined = " ".join(name_words)
            rank = 2 if joined.startswith(phrase) else 3 if f" {phrase}" in f" {joined}" else 4
        else:
            continue
        scored.append((rank, n, c))
    scored.sort(key=lambda s: s[:2])
    return [c for _, _, c in scored[:limit]]


def caption_codes(caption: str) -> set[str]:
    """Codes a law_db caption names: 'Biển số W.207(a,b,c)' -> W.207a, W.207b, W.207c;
    'Biển số P.103' -> P.103; 'R301 (a,b)' -> R.301a, R.301b."""
    out = set()
    for prefix, num, letter, group in CAPTION_CODE_RE.findall(caption):
        stem = f"{prefix}.{num}"
        if group:
            out |= {stem + x.strip() for x in group.strip("()").split(",")}
        else:
            out.add(stem + letter)
    return out


def sign_figures(law_json: Path | None = None, figure_dir: Path | None = None) -> dict[str, tuple[str, str]]:
    """code -> (law_db figure file, "exact" | "family"), from the figures of each catalog row's
    source article: the figure whose caption names the code ("exact"); else the one naming the
    code's family, which pictures every variant ("family"); else the article's only figure if its
    caption names no code. A code with none of these has no picture."""
    law_json, figure_dir = law_json or LAW_JSON, figure_dir or LAW_FIGURES
    if not law_json.is_file():
        return {}
    articles = {(law["id"], a["id"]): a
                for law in json.loads(law_json.read_text(encoding="utf-8")) for a in law["articles"]}
    out: dict[str, tuple[str, str]] = {}
    for r in catalog_rows():
        src = r.get("source") or {}
        art = articles.get((src.get("law_id"), src.get("article_id")))
        figs = [(f, " ".join(c.split())) for f, c in IMAGE_RE.findall(art.get("text", ""))] if art else []
        for code in row_codes(r):
            if code in out:
                continue
            stem = re.sub(r"(?<=\d)[a-z]$", "", code)
            exact = [f for f, cap in figs if code in caption_codes(cap)]
            family = [f for f, cap in figs if stem != code and stem in caption_codes(cap)]
            if code in FIGURE_OVERRIDES:
                out[code] = (FIGURE_OVERRIDES[code], "exact")
            elif exact:
                out[code] = (exact[0], "exact")
            elif family:
                out[code] = (family[0], "family")
            elif len(figs) == 1 and not caption_codes(figs[0][1]):
                out[code] = (figs[0][0], "exact")
    return {c: v for c, v in out.items() if (figure_dir / v[0]).is_file()}


@lru_cache(maxsize=512)
def thumbnail(name: str, figure_dir: Path | None = None) -> bytes:
    """A law_db figure as a small PNG, made in memory (never written to disk)."""
    from PIL import Image
    with Image.open((figure_dir or LAW_FIGURES) / name) as im:
        im = im.convert("RGBA")
        im.thumbnail((THUMB_EDGE * 3, THUMB_EDGE))   # wide family figures keep their width
        buf = BytesIO()
        im.save(buf, "PNG")
        return buf.getvalue()


def suggestions(images: set[str]) -> dict[str, list[str]]:
    """Codes gold_signs_v1 already lists for an image, for train_dev images only (its public_dev
    rows are skipped, never sent to the page)."""
    out: dict[str, list[str]] = {}
    if not GOLD_SIGNS.exists():
        return out
    for line in GOLD_SIGNS.read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        if r.get("image_id") in images:
            codes = [s["code"] for s in r.get("signs", []) if s.get("code") and s["code"] != "UNKNOWN"]
            out[r["image_id"]] = sorted(set(codes))
    return out


def image_file(image_id: str, allowed: set[str]) -> Path:
    if image_id not in allowed:
        raise PermissionError(f"{image_id!r} is not an image of this labelling set")
    p = TRAIN_IMAGES / f"{image_id}.jpg"
    if not p.is_file():
        raise FileNotFoundError(p)
    return p


def latest(path: Path | None = None) -> dict[tuple[str, str], dict]:
    """The current record per (image_id, annotator): the last line wins."""
    path, out = path or BOXES, {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                out[(r["image_id"], r["annotator"])] = r
    return out


def _clamp_box(raw, w: int, h: int) -> list[int] | None:
    x0, y0, x1, y1 = (int(round(float(v))) for v in raw)
    x0, x1 = sorted((max(0, min(w, x0)), max(0, min(w, x1))))
    y0, y1 = sorted((max(0, min(h, y0)), max(0, min(h, y1))))
    return None if x1 - x0 < 2 or y1 - y0 < 2 else [x0, y0, x1, y1]


def clean_record(body: dict, allowed: set[str], codes: set[str],
                 sizes: dict[str, tuple[int, int]] | None = None,
                 plate_codes: set[str] | None = None) -> dict:
    """Validate a save from the page; keep only the label fields.

    `sizes` (the server's own reading of each image file) wins over the size the page sends.
    Stage 2 content (value, unit, rules, lanes, plates, guide boards, the whole-image form) is kept
    as typed, so a half-filled form is not lost. Two passes (owner, 2026-12-22): `done` (pass 1)
    needs boxes and codes only; `content_done` (pass 2) also needs content.check_record to pass,
    the full SceneGraph included. Records without stage 2 keys stay valid as they are.
    """
    image_id, who = body.get("image_id"), str(body.get("annotator", "")).strip()
    if image_id not in allowed:
        raise ValueError("image not in this labelling set")
    if not NAME_RE.match(who):
        raise ValueError("annotator name missing or invalid")
    w, h = sizes[image_id] if sizes else (int(v) for v in body.get("image_size", (0, 0)))
    if w <= 0 or h <= 0:
        raise ValueError("image size missing")
    spec = content.form_spec()
    boxes = []
    for b in body.get("boxes", [])[:200]:
        box = _clamp_box(b["box"], w, h)
        if box is None:
            continue
        code = str(b.get("code") or "")
        if code and code not in codes:
            raise ValueError(f"unknown code {code!r}")
        out = {"box": box, "code": code, "aux_plate": bool(b.get("aux_plate")), "unreadable": bool(b.get("unreadable"))}
        out.update(content.clean_content(b, spec))
        plates = []
        for p in (b.get("plates") or [])[:20]:
            pbox = _clamp_box(p.get("box") or (0, 0, 0, 0), w, h)
            if pbox is not None:
                plates.append({"box": pbox, **content.clean_plate(p, spec)})
        if plates:
            out["plates"] = plates
        boxes.append(out)
    no_signs = bool(body.get("no_signs"))
    if no_signs and boxes:
        raise ValueError("an image marked as having no signs cannot have boxes")
    done, content_done = bool(body.get("done")), bool(body.get("content_done"))
    if done and not no_signs and (not boxes or any(not b["code"] and not b["unreadable"] for b in boxes)):
        raise ValueError("done needs every box to have a code or the unreadable flag, or 'no signs'")
    scene = content.clean_scene(body.get("scene"), spec)
    if content_done and not done:
        raise ValueError("xong lượt 1 (khung và mã) trước khi bấm 'Xong nội dung'")
    if content_done and not content.check_record({"image_id": image_id, "boxes": boxes, "scene": scene}, plate_codes)["ok"]:
        raise ValueError("nội dung còn lỗi: sửa các ô báo đỏ trước khi bấm 'Xong nội dung'")
    out = {"image_id": image_id, "annotator": who, "part": str(body.get("part", "")),
           "saved_at": dt.datetime.now().astimezone().isoformat(timespec="seconds"),
           "image_size": [w, h], "no_signs": no_signs, "done": done, "boxes": boxes}
    if scene:
        out["scene"] = scene
    if content_done:
        out["content_done"] = True
    return out


def append(record: dict, path: Path | None = None) -> None:
    path = path or BOXES
    with _lock:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


class Handler(BaseHTTPRequestHandler):
    allowed: set[str] = set()
    codes: set[str] = set()
    config: dict = {}
    figures: dict[str, tuple[str, str]] = {}
    plate_codes: set[str] = set()
    items: list[dict] = []
    sizes: dict[str, tuple[int, int]] = {}
    boxes: Path = BOXES

    def log_message(self, fmt, *args):      # quiet: no per-request lines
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
        url = urlparse(self.path)
        if url.path in ("/", "/index.html"):
            return self._send(200, (HERE / "index.html").read_bytes(), "text/html; charset=utf-8")
        if url.path == "/api/config":
            return self._json(self.config)
        if url.path == "/api/state":
            who = parse_qs(url.query).get("annotator", [""])[0].strip()
            return self._json({img: r for (img, a), r in latest(self.boxes).items() if a == who})
        if url.path == "/api/search":
            qs = parse_qs(url.query)
            limit = max(1, min(400, int((qs.get("limit") or ["40"])[0] or 40)))
            return self._json(search(self.items, (qs.get("q") or [""])[0], limit))
        if url.path.startswith("/sign/") and url.path.endswith(".png"):
            fig = self.figures.get(unquote(url.path[len("/sign/"):-len(".png")]))
            if not fig:
                return self._send(404, b"no picture for this code", "text/plain")
            return self._send(200, thumbnail(fig[0]), "image/png")
        m = re.fullmatch(r"/img/([A-Za-z0-9_]+)\.jpg", url.path)
        if m:
            try:
                return self._send(200, image_file(m.group(1), self.allowed).read_bytes(), "image/jpeg")
            except PermissionError:
                return self._send(403, b"not an image of this labelling set", "text/plain")
            except FileNotFoundError:
                return self._send(404, b"image missing", "text/plain")
        self._send(404, b"not found", "text/plain")

    def do_POST(self):
        path = urlparse(self.path).path
        if path not in ("/api/save", "/api/check"):
            return self._send(404, b"not found", "text/plain")
        try:
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
            if path == "/api/check":                      # nothing is written
                body = {**body, "done": False, "content_done": False}
            record = clean_record(body, self.allowed, self.codes, self.sizes, self.plate_codes)
        except (ValueError, KeyError, TypeError) as e:
            return self._json({"ok": False, "error": str(e)}, 400)
        check = content.check_record(record, self.plate_codes)
        if path == "/api/check":
            return self._json({"ok": True, "check": check, "boxes": record["boxes"]})
        append(record, self.boxes)
        self._json({"ok": True, "saved_at": record["saved_at"], "done": record["done"],
                    "content_done": bool(record.get("content_done")), "check": check,
                    "boxes": record["boxes"]})


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--set", dest="set_name", choices=sorted(SETS), default="train_dev",
                    help="which images to label (default train_dev)")
    args = ap.parse_args()
    title, out_dir = SETS[args.set_name]
    images = set_images(args.set_name)
    Handler.boxes = out_dir / "boxes.jsonl"
    if not TRAIN_IMAGES.is_dir():
        raise SystemExit(f"VLSP train images not found at {TRAIN_IMAGES} (set VQA_DATASET_DIR)")
    missing = [i for i in images if not (TRAIN_IMAGES / f"{i}.jpg").is_file()]
    if missing:
        raise SystemExit(f"{len(missing)} {args.set_name} images missing, e.g. {missing[:3]}")
    Handler.figures = sign_figures()
    cat = Handler.items = catalog(Handler.figures)
    Handler.plate_codes = {c["code"] for c in cat if c["group"] == "phu"}
    Handler.allowed, Handler.codes = set(images), {c["code"] for c in cat}
    from PIL import Image
    for i in images:
        with Image.open(TRAIN_IMAGES / f"{i}.jpg") as im:
            Handler.sizes[i] = im.size
    Handler.config = {"set": args.set_name, "title": title, "images": images,
                      "assignment": assignment(args.set_name, images), "catalog": cat,
                      "suggestions": suggestions(set(images)), "not_in_catalog": NOT_IN_CATALOG,
                      "form": content.form_spec(), "plate_codes": sorted(Handler.plate_codes)}
    srv = ThreadingHTTPServer((HOST, args.port), Handler)
    print(f"Trang gán khung: http://{HOST}:{args.port}   ({len(images)} ảnh, tập {args.set_name}; Ctrl+C để dừng)")
    b = Handler.boxes
    print(f"Nhãn lưu vào: {b.relative_to(ROOT) if b.is_relative_to(ROOT) else b}")
    print(f"Hình biển (law_db): {len(Handler.figures)}/{len(cat)} mã có hình" if Handler.figures
          else f"Không thấy law_db ở {LAW_JSON}: ô chọn mã sẽ không có hình")
    srv.serve_forever()


if __name__ == "__main__":
    main()
