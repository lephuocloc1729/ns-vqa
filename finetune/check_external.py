"""Check the external Roboflow sign-detection set before any fine-tuning. Reads only, trains nothing.

train, valid and test are pooled, and the report covers:

1. boxes per class (classes under --min-boxes are flagged)
2. how many source images there really are: ".rf.<hash>" copies of one image, near-duplicates
   (same hashes and thresholds as eval/find_duplicates.py) and frames of one video, and whether
   such a group sits in both train and test
3. near-duplicates with the VLSP train, train_dev, public and private images. Private images are
   only hashed: no page shows them and no private image id is printed or saved, only counts (the
   Roboflow side of a private match is named, so its video can be left out). Page F shows the
   pairs and the closest non-matching pairs of train, train_dev and public
4. class names against kb/sign_catalog*.yaml. Names that don't match are listed, never guessed
5. broken boxes (outside the image, too small) and box sizes

It also writes two local pages with numbered images: A (random images with boxes) and
B (random images without boxes). They link to the original files; nothing is copied.

    python finetune/check_external.py        # writes reports/external_check/ (gitignored)
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import html
import json
import os
import random
import re
import sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from urllib.parse import quote

import numpy as np
import yaml
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from eval.find_duplicates import RULES, SPLITS as VLSP, dhash, phash  # noqa: E402

DATA = ROOT / "data/external/roboflow59/Vietnam-Traffic-Sign-Detection.v1i.coco"
OUT = ROOT / "reports/external_check"
SPLITS = ("train", "valid", "test")
PAIRS = (("train", "test"), ("train", "valid"), ("valid", "test"))
SUFFIXES = {".jpg", ".jpeg", ".png", ".webp"}
SEED = 20261220


# ------------------------------------------------------------------ loading
def load_coco(data: Path) -> tuple[list[dict], list[dict], list[str]]:
    images, boxes, names = [], [], None
    for split in SPLITS:
        d = json.loads((data / split / "_annotations.coco.json").read_text(encoding="utf-8"))
        cats = {c["id"]: c["name"] for c in d["categories"]}
        if names is None:
            names = list(cats.values())
        elif names != list(cats.values()):
            raise SystemExit(f"{split}: the class list differs from train's")
        index = {}
        for im in d["images"]:
            index[im["id"]] = len(images)
            fn = im["file_name"]
            video = re.match(r"(.+-MOV)_out\d+", fn)
            images.append({"split": split, "file": fn, "path": data / split / fn,
                           "w": im["width"], "h": im["height"], "boxes": [],
                           "stem": re.sub(r"\.rf\.[0-9a-f]+\.\w+$", "", fn),
                           "video": video.group(1) if video else None})
        for a in d["annotations"]:
            i = index[a["image_id"]]
            images[i]["boxes"].append(len(boxes))
            boxes.append({"image": i, "cls": cats[a["category_id"]], "bbox": a["bbox"]})
    return images, boxes, names


def hash_file(path: Path) -> tuple[int, int, int, int, str]:
    with Image.open(path) as im:
        return (phash(im), dhash(im), *im.size, hashlib.sha256(im.convert("RGB").tobytes()).hexdigest())


def hash_all(paths: list[Path], workers: int) -> list[tuple]:
    with ProcessPoolExecutor(workers) as ex:
        return list(ex.map(hash_file, paths, chunksize=16))


# ------------------------------------------------------------------ near-duplicates
_POP = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def _bits(values) -> np.ndarray:
    return np.array(list(values), dtype=np.uint64).view(np.uint8).reshape(-1, 8)


def near_pairs(a: list[tuple], b: list[tuple] | None = None) -> list[tuple[int, int]]:
    """Index pairs that are near-duplicates under find_duplicates.RULES. Without b: pairs in a."""
    same = b is None
    b = a if same else b
    bp, bd = _bits(h[0] for h in b), _bits(h[1] for h in b)
    out = []
    for i, h in enumerate(a):
        start = i + 1 if same else 0
        dp = _POP[bp[start:] ^ _bits([h[0]])].sum(1)
        dd = _POP[bd[start:] ^ _bits([h[1]])].sum(1)
        hit = np.zeros(len(dp), dtype=bool)
        for pm, dm in RULES:
            hit |= (dp <= pm) & (dd <= dm)
        out += [(i, start + int(j)) for j in np.flatnonzero(hit)]
    return out


def components(n: int, pairs: list[tuple[int, int]]) -> list[list[int]]:
    parent = list(range(n))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i, j in pairs:
        parent[find(i)] = find(j)
    groups = defaultdict(list)
    for i in range(n):
        groups[find(i)].append(i)
    return list(groups.values())


def crossing(groups: list[list[int]], images: list[dict]) -> dict:
    """For each pair of splits: groups in both, and how many images of each split they hold."""
    out = {}
    for a, b in PAIRS:
        both = [g for g in groups if {a, b} <= {images[i]["split"] for i in g}]
        out[f"{a}/{b}"] = {"groups": len(both),
                           **{s: sum(images[i]["split"] == s for g in both for i in g) for s in (a, b)}}
    return out


def check_sources(images: list[dict], hashes: list[tuple]) -> dict:
    def by(key) -> list[list[int]]:
        groups = defaultdict(list)
        for i, im in enumerate(images):
            groups[key(i, im)].append(i)
        return list(groups.values())

    stems = by(lambda i, im: im["stem"])
    pixels = by(lambda i, im: hashes[i][4])
    videos = by(lambda i, im: im["video"] or f"single:{i}")
    pairs = near_pairs(hashes)
    near = components(len(images), pairs)
    direct = defaultdict(set)      # images with a direct near-duplicate in another split
    for i, j in pairs:
        si, sj = images[i]["split"], images[j]["split"]
        if si != sj:
            direct[f"{si} has a copy in {sj}"].add(i)
            direct[f"{sj} has a copy in {si}"].add(j)
    largest = max(near, key=len)
    return {
        "images": len(images),
        "distinct_names_without_rf": len(stems),
        "rf_groups_over_1": sum(len(g) > 1 for g in stems),
        "distinct_pixels": len(pixels),
        "near_duplicate_pairs": len(pairs),
        "pairs_same_video": sum(images[i]["video"] is not None and images[i]["video"] == images[j]["video"]
                                for i, j in pairs),
        "near_duplicate_groups": len(near),
        "near_groups_over_1": sum(len(g) > 1 for g in near),
        "largest_near_group": {"images": len(largest),
                               "videos": len({images[i]["video"] for i in largest})},
        "videos": len({im["video"] for im in images} - {None}),
        "images_not_from_video": sum(im["video"] is None for im in images),
        "cross_rf": crossing(stems, images),
        "cross_near": crossing(near, images),
        "cross_near_direct": {k: len(v) for k, v in sorted(direct.items())},
        "cross_video": crossing([g for g in videos if images[g[0]]["video"]], images),
    }


def distances(a: list[tuple], b: list[tuple]) -> tuple[np.ndarray, np.ndarray]:
    """pHash and dHash Hamming distances, len(a) x len(b)."""
    bp, bd = _bits(h[0] for h in b), _bits(h[1] for h in b)
    dp = np.stack([_POP[bp ^ _bits([h[0]])].sum(1) for h in a]).astype(int)
    dd = np.stack([_POP[bd ^ _bits([h[1]])].sum(1) for h in a]).astype(int)
    return dp, dd


def check_vlsp(images: list[dict], hashes: list[tuple], workers: int, closest: int = 8) -> dict:
    dev_ids = set(json.loads((ROOT / "data/splits/train_dev.json").read_text(encoding="utf-8"))["images"])
    out = {"checked": dt.date.today().isoformat(), "roboflow_images": len(images)}
    for name, folder, ids in (("train", VLSP["train"], None), ("train_dev", VLSP["train"], dev_ids),
                              ("public", VLSP["public"], None), ("private", VLSP["private"], None)):
        if not folder.is_dir():
            out[name] = {"status": "not run: VLSP image folder missing"}
            continue
        paths = [p for p in sorted(folder.iterdir())
                 if p.suffix.lower() in SUFFIXES and (ids is None or p.stem in ids)]
        if not paths or (ids is not None and len(paths) != len(ids)):
            out[name] = {"status": f"not run: found {len(paths)} images, expected {len(ids or []) or 'some'}"}
            continue
        vh = hash_all(paths, workers)
        pairs = near_pairs(vh, hashes)
        rf = lambda j: f"{images[j]['split']}/{images[j]['file']}"  # noqa: E731
        out[name] = {"status": "ok", "vlsp_images": len(paths),
                     "vlsp_images_with_copy": len({i for i, _ in pairs}),
                     "roboflow_images_with_copy": len({j for _, j in pairs}),
                     "roboflow_matches": sorted({rf(j) for _, j in pairs})}
        dp, dd = distances(vh, hashes)
        out[name]["near_misses"] = int(((dp <= 18) & (dd <= 20)).sum()) - len(pairs)
        k = np.unravel_index((dp + dd).argmin(), dp.shape)
        out[name]["closest_distance"] = {"phash": int(dp[k]), "dhash": int(dd[k])}
        if name != "private":      # private: counts only, and no private image is named or shown
            out[name]["pairs"] = [[paths[i].stem, rf(j), int(dp[i, j]), int(dd[i, j])] for i, j in pairs]
            order = np.argsort((dp + dd).ravel())[:closest]
            out[name]["closest"] = [[paths[i].stem, rf(j), int(dp[i, j]), int(dd[i, j])]
                                    for i, j in zip(*np.unravel_index(order, dp.shape))]
    return out


# ------------------------------------------------------------------ catalog and boxes
def catalog_names() -> dict[str, tuple[str, str]]:
    """code -> (catalog row code, Vietnamese name). A family row such as W.207(a,b) also answers
    to each letter in its `variants`, as in vqa.kb.CatalogSign.answers_to. The effects file holds
    no rows of its own; its codes are checked to exist."""
    rows = []
    for f in ("sign_catalog.yaml", "sign_catalog_meaning.yaml"):
        rows += yaml.safe_load((ROOT / "kb" / f).read_text(encoding="utf-8"))["signs"]
    out = {}
    for r in rows:
        for v in r.get("variants") or []:
            out[r["code"].split("(")[0] + v] = (r["code"], r["name_vi"])
    out.update({r["code"]: (r["code"], r["name_vi"]) for r in rows})
    effects = yaml.safe_load((ROOT / "kb/sign_catalog_effects.yaml").read_text(encoding="utf-8"))["effects"]
    missing = [e["code"] for e in effects if e["code"] not in out]
    if missing:
        raise SystemExit(f"sign_catalog_effects.yaml names unknown codes: {missing}")
    return out


def check_boxes(images: list[dict], boxes: list[dict], hashes: list[tuple], min_side: float) -> dict:
    outside, small, empty, where = [], [], [], lambda b: f"{images[b['image']]['split']}/{images[b['image']]['file']}"
    w = np.array([b["bbox"][2] for b in boxes], dtype=float)
    h = np.array([b["bbox"][3] for b in boxes], dtype=float)
    for b in boxes:
        x, y, bw, bh = b["bbox"]
        iw, ih = hashes[b["image"]][2:4]
        rec = {"image": where(b), "class": b["cls"], "bbox": b["bbox"]}
        over = max(-x, -y, x + bw - iw, y + bh - ih)
        if over > 0:
            outside.append({**rec, "pixels_over": round(over, 2)})
        if bw <= 0 or bh <= 0:
            empty.append(rec)
        elif min(bw, bh) < min_side:
            small.append(rec)
    repeated = Counter((b["image"], b["cls"], tuple(b["bbox"])) for b in boxes)
    scale = np.array([640 / max(hashes[b["image"]][2:4]) for b in boxes])
    side = np.sqrt(np.clip(w * h, 0, None))
    q = (0, 5, 25, 50, 75, 95, 100)

    def pct(a) -> dict:
        return {f"p{k}": round(float(v), 1) for k, v in zip(q, np.percentile(a, q))}

    return {
        "boxes": len(boxes),
        "image_sizes": {f"{a}x{b}": n for (a, b), n in Counter(x[2:4] for x in hashes).most_common()},
        "images_size_differs_from_json": sum((im["w"], im["h"]) != x[2:4] for im, x in zip(images, hashes)),
        "outside_image": outside, "outside_over_1px": sum(r["pixels_over"] > 1 for r in outside),
        "zero_size": empty, "too_small": small, "min_side": min_side,
        "exact_repeats": sum(n - 1 for n in repeated.values()),
        "width_px": pct(w), "height_px": pct(h), "sqrt_area_px": pct(side),
        "coco_size": {"small <32px": int((side < 32).sum()),
                      "medium 32-96px": int(((side >= 32) & (side < 96)).sum()),
                      "large >=96px": int((side >= 96).sum())},
        "sqrt_area_px_at_640": pct(side * scale),
        "under_16px_at_640": int((side * scale < 16).sum()),
    }


# ------------------------------------------------------------------ pages
CSS = """body{font:15px/1.5 system-ui,sans-serif;margin:24px;background:#f4f4f2;color:#1c1c1a}
main{display:grid;grid-template-columns:repeat(auto-fill,minmax(min(560px,100%),1fr));gap:20px}
figure{margin:0;background:#fff;border:1px solid #d5d5d0;padding:10px}figure.big{grid-column:1/-1}
svg{width:100%;height:auto;display:block;cursor:zoom-in}.big svg{cursor:zoom-out}
figcaption{margin-top:8px;overflow-wrap:anywhere}.n{font-size:22px;font-weight:700;margin-right:8px}
small{color:#5c5c57}ul{margin:4px 0;padding-left:20px}"""


def page(path: Path, title: str, intro: str, picks: list[int], images, boxes, hashes, names) -> None:
    figs = []
    for n, i in enumerate(picks, 1):
        im = images[i]
        w, h = hashes[i][2:4]
        src = quote(os.path.relpath(im["path"], path.parent).replace(os.sep, "/"))
        fs = max(w, h) / 45
        shapes, items = [], []
        for k in im["boxes"]:
            x, y, bw, bh = boxes[k]["bbox"]
            code = boxes[k]["cls"]
            ty = y - fs * .3 if y > fs * 1.3 else y + bh + fs
            tx = min(x, w - fs * .62 * len(code))
            shapes.append(f'<rect x="{x}" y="{y}" width="{bw}" height="{bh}" fill="none" stroke="#ff1f5a" '
                          f'stroke-width="{fs / 9:.1f}"/><text x="{tx:.1f}" y="{ty:.1f}" font-size="{fs:.1f}" '
                          f'font-weight="700" fill="#fff" stroke="#000" stroke-width="{fs / 5:.1f}" '
                          f'paint-order="stroke">{html.escape(code)}</text>')
            vi = names[code][1] if code in names else "không có trong catalog"
            items.append(f"<li><b>{html.escape(code)}</b>: {html.escape(vi)} "
                         f"<small>({bw:.0f}×{bh:.0f} px)</small></li>")
        figs.append(f'<figure id="{n}"><svg viewBox="0 0 {w} {h}" role="img" aria-label="Ảnh {n}">'
                    f'<image href="{src}" width="{w}" height="{h}"/>{"".join(shapes)}</svg>'
                    f'<figcaption><span class="n">#{n}</span><small>{im["split"]}/{html.escape(im["file"])}'
                    f'</small>{"<ul>" + "".join(items) + "</ul>" if items else ""}</figcaption></figure>')
    path.write_text(
        f'<!doctype html><html lang="vi"><meta charset="utf-8"><meta name="viewport" '
        f'content="width=device-width"><title>{title}</title><style>{CSS}</style><h1>{title}</h1>'
        f'<p>{intro} Bấm vào ảnh để phóng to hoặc thu nhỏ.</p><main>{"".join(figs)}</main>'
        "<script>document.querySelectorAll('svg').forEach(s=>s.onclick=()=>"
        "s.parentNode.classList.toggle('big'))</script></html>", encoding="utf-8")


def pairs_page(path: Path, vlsp: dict) -> None:
    """F.html: VLSP and Roboflow images side by side, embedded; train, train_dev and public only."""
    import base64
    import io

    folders = {"train": VLSP["train"], "train_dev": VLSP["train"], "public": VLSP["public"]}

    def uri(p: Path) -> str:
        with Image.open(p) as im:
            im = im.convert("RGB")
            im.thumbnail((480, 480), Image.LANCZOS)
            buf = io.BytesIO()
            im.save(buf, "JPEG", quality=82)
        return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()

    def find(folder: Path, stem: str) -> Path:
        return next(p for p in folder.iterdir() if p.stem == stem and p.suffix.lower() in SUFFIXES)

    n, body = 0, []
    for name, folder in folders.items():
        v = vlsp.get(name, {})
        if v.get("status") != "ok":
            body.append(f"<h2>{name}</h2><p>Chưa so: {html.escape(v.get('status', 'không có'))}</p>")
            continue
        for title, key in (("Cặp trùng", "pairs"), ("Cặp gần nhất nhưng không trùng (để đối chiếu)", "closest")):
            rows = v[key] if key == "pairs" else [r for r in v[key] if r[:2] not in [p[:2] for p in v["pairs"]]]
            figs = []
            for vid, rfile, dp, dd in rows:
                n += 1
                figs.append(f'<figure id="{n}"><div class="pair"><img alt="VLSP {vid}" src="{uri(find(folder, vid))}">'
                            f'<img alt="Roboflow {html.escape(rfile)}" src="{uri(DATA / rfile)}"></div>'
                            f'<figcaption><b>#{n}</b> VLSP {name}: {vid} · Roboflow: {html.escape(rfile)} · '
                            f'pHash {dp}, dHash {dd}</figcaption></figure>')
            body.append(f"<h2>{name}: {title} ({len(rows)})</h2>" + ("".join(figs) or "<p>Không có.</p>"))
    p = vlsp.get("private", {})
    body.append(f"<h2>private</h2><p>Chỉ so hash, không mở xem ảnh và không ghi tên ảnh. Trạng thái: "
                f"{html.escape(p.get('status', 'không có'))}; ảnh private trùng: {p.get('vlsp_images_with_copy', '-')}"
                f"; ảnh Roboflow trùng: {p.get('roboflow_images_with_copy', '-')}.</p>")
    css = CSS + "figure{margin:0 0 20px}.pair{display:flex;gap:8px}.pair img{width:50%;height:auto}"
    path.write_text(
        f'<!doctype html><html lang="vi"><meta charset="utf-8"><meta name="viewport" content="width=device-width">'
        f'<title>F: Roboflow và VLSP</title><style>{css}</style><h1>F: ảnh Roboflow trùng với VLSP</h1>'
        f'<p>So ngày {vlsp.get("checked")}, cách so như eval/find_duplicates.py: trùng khi (pHash ≤ 10 và dHash ≤ 14) '
        'hoặc (pHash ≤ 16 và dHash ≤ 7). Trái: VLSP, phải: Roboflow.</p>' + "".join(body) + "</html>",
        encoding="utf-8")


# ------------------------------------------------------------------ main
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=DATA)
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--min-boxes", type=int, default=20)
    ap.add_argument("--min-side", type=float, default=10, help="a box side under this many px is too small")
    ap.add_argument("--sample", type=int, default=50)
    ap.add_argument("--workers", type=int, default=min(6, os.cpu_count() or 1))
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")

    images, boxes, classes = load_coco(args.data)
    hashes = hash_all([im["path"] for im in images], args.workers)
    names = catalog_names()

    count = Counter(b["cls"] for b in boxes)
    per_split = Counter((b["cls"], images[b["image"]]["split"]) for b in boxes)
    videos = defaultdict(set)
    for b in boxes:
        im = images[b["image"]]
        videos[b["cls"]].add(im["video"] or im["file"])
    table = [{"class": c, "boxes": count[c], **{s: per_split[c, s] for s in SPLITS},
              "videos": len(videos[c]), "few": count[c] < args.min_boxes,
              "catalog": names[c][0] if c in names else None}
             for c in sorted(classes, key=lambda c: (-count[c], c))]
    report = {"classes": table, "sources": check_sources(images, hashes),
              "vlsp": check_vlsp(images, hashes, args.workers),
              "not_in_catalog": [r["class"] for r in table if not r["catalog"]],
              "boxes": check_boxes(images, boxes, hashes, args.min_side)}

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n",
                                          encoding="utf-8")
    rng = random.Random(SEED)
    for letter, has_box, title, intro in (
            ("A", True, "A: ảnh có box", "Khung và mã biển lấy nguyên từ nhãn gốc."),
            ("B", False, "B: ảnh không có box", "Bộ dữ liệu không ghi biển nào ở các ảnh này; "
                                                "hãy tìm xem có biển bị bỏ sót không.")):
        pool = [i for i, im in enumerate(images) if bool(im["boxes"]) == has_box]
        picks = rng.sample(pool, min(args.sample, len(pool)))
        page(args.out / f"{letter}.html", title,
             f"{len(picks)} ảnh ngẫu nhiên trong {len(pool)} ảnh. {intro}",
             picks, images, boxes, hashes, names)

    print("1. boxes per class")
    print(f"   {'class':8} {'all':>5} {'train':>6} {'valid':>6} {'test':>5} {'videos':>6}  catalog row")
    for r in table:
        print(f"   {r['class']:8} {r['boxes']:5} {r['train']:6} {r['valid']:6} {r['test']:5} {r['videos']:6}"
              f"  {r['catalog'] or 'NOT IN CATALOG'}{'  <-- few' if r['few'] else ''}")
    print(f"   under {args.min_boxes}: {sum(r['few'] for r in table)} of {len(table)} classes")
    print("2. sources\n" + json.dumps(report["sources"], indent=2))
    pairs_page(args.out / "F.html", report["vlsp"])
    print("3. VLSP, checked", report["vlsp"]["checked"])
    for k, v in report["vlsp"].items():
        if isinstance(v, dict):
            print(f"   {k}: { {a: b for a, b in v.items() if a not in ('pairs', 'closest', 'roboflow_matches')} }")
            for a, b, dp, dd in v.get("pairs", []):
                print(f"      {a}  {b}  [{dp}/{dd}]")
    print("4. not in catalog:", ", ".join(report["not_in_catalog"]) or "none")
    b = report["boxes"]
    print("5. boxes\n" + json.dumps({k: len(v) if isinstance(v, list) else v for k, v in b.items()}, indent=2))
    for k in ("outside_image", "zero_size", "too_small"):
        for r in b[k][:10]:
            print(f"   {k}: {r}")
    print(f"-> {args.out / 'report.json'}, A.html, B.html, F.html")


if __name__ == "__main__":
    main()
