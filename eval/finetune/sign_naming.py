"""Crops and pages for fine-tuning the 9B to name traffic signs (docs/plans/finetune-perception-9b.md, step 1).

    .venv/bin/python -m eval.finetune.sign_naming hashes   # fingerprints of the original photos (about a minute)
    .venv/bin/python -m eval.finetune.sign_naming crops    # training and held-out crops, straight from the zip
    .venv/bin/python -m eval.finetune.sign_naming pages    # boxes.html (test signs) and check.html (100 crops)
    pbpaste | .venv/bin/python -m eval.finetune.sign_naming import-boxes

Everything is written outside the repo (OUT). VTSDB100 and VLSP pictures are never published. Eval code only:
nothing here is used at inference.
"""

from __future__ import annotations

import argparse
import collections
import html
import io
import json
import os
import random
import re
import sys
import zipfile
from pathlib import Path
from typing import Any, Iterable
from urllib.parse import quote

import numpy as np
from PIL import Image

from eval import find_duplicates as fd
from eval import gold_signs as gs
from vqa.kb import load_catalog
from vqa.perception.yolo_classes import CLASSES, normalize_label

ZIP = Path(os.environ.get("VTSDB100_ZIP", Path.home() / "Downloads" / "archive.zip"))
OUT = Path(os.environ.get("SIGN_NAMING_DIR", Path.home() / "UNIVERSITY" / "datasets" / "sign_naming"))
GOLD = gs.ROOT / "data" / "annotations" / "gold_signs_v1" / "gold_signs_v1.jsonl"
OTHER = "other"
SEED = 20261231
MIN_SIDE = 20        # pixels, the sign's short side in the photo
WIDEN = 0.15         # the crop's margin on each side, as a share of the box
CAP = 150            # training crops per code
FILL = 75            # a code with fewer originals is filled up to this with the dataset's altered copies
OTHER_CAP = 300      # crops of the classes without a catalog code, together
HELD = 6             # held-out crops per code
CHECK = 100          # training crops the owner looks over
ROOT_IN_ZIP = "VTSDB100"

# Checked by eye against the law_db figures (2026-12-28). The detector's class map (vqa/perception/yolo_classes.py)
# is frozen with System B and keeps its codes.
FIXED = {"railway_crossing_with_gates": "W.210",     # the fence picture; the detector's map says W.211 (no gates)
         "no_u_turn": "P.124b"}                      # nearly every crop also shows a car
DROPPED = {"pedestrian_overpass",                    # can't tell I.424a/b (bridge) from I.424c/d (tunnel)
           "other_prohibition_signs", "tunnel"}      # mixed classes: they hold signs that are in the list
HINTS = {"P.124c": "có hoặc không có hình ô tô", "W.203a": "hẹp cả hai bên", "W.203b": "hẹp bên trái", "W.203c": "hẹp bên phải",
         "W.205a": "ngã tư", "W.205b": "đường nhánh bên phải", "W.205c": "đường nhánh bên trái", "W.205d": "hình chữ T",
         "W.207a": "đường nhánh cả hai bên", "W.207b": "đường nhánh bên phải", "W.207c": "đường nhánh bên trái"}


def class_codes(names: dict[int, str]) -> dict[int, str]:
    """VTSDB100's class number to our sign code; `other` for a class whose sign our catalog doesn't have.
    Dropped classes are left out."""
    out = {}
    for i, name in names.items():
        k = normalize_label(name)
        m = re.fullmatch(r"(min_)?speed_limit_\d+", k)
        if k in DROPPED:
            continue
        if k in FIXED:
            out[i] = FIXED[k]
        elif m:
            out[i] = "R.306" if m[1] else "P.127"
        else:
            c = CLASSES[k]
            out[i] = c.qcvn_code if c.status == "catalog" else OTHER
    return out


def base_name(file: str) -> str:
    """The original photo's name of an altered copy: 12_aug_345.png -> 12."""
    return Path(file).stem.split("_aug_")[0]


def crop_box(box: Iterable[float], width: int, height: int, widen: float = WIDEN) -> tuple[int, int, int, int]:
    x, y, w, h = box
    return (max(0, round(x - w * widen)), max(0, round(y - h * widen)),
            min(width, round(x + w * (1 + widen))), min(height, round(y + h * (1 + widen))))


def prompt_text(codes: Iterable[str]) -> str:
    cat = load_catalog()
    rows = "\n".join(f"{c}: {cat.get(c).name_vi}" + (f" [{HINTS[c]}]" if c in HINTS else "") for c in sorted(codes))
    return ("The picture shows one Vietnamese traffic sign, cut out of a street photo. Name the main sign in the middle.\n"
            "Reply with its code from this list and nothing else. If the sign is not in the list, reply "
            f"{OTHER}.\n\n{rows}\n{OTHER}: any sign that is not in the list\n")


# ------------------------------------------------------------------ the dataset

def boxes(z: zipfile.ZipFile, split: str, codes: dict[int, str]) -> list[dict]:
    j = json.loads(z.read(f"{ROOT_IN_ZIP}/annotations/instances_{split}.json"))
    img = {i["id"]: i for i in j["images"]}
    out = []
    for a in j["annotations"]:
        i = img[a["image_id"]]
        if min(a["bbox"][2:]) >= MIN_SIDE and a["category_id"] - 1 in codes:
            out.append({"file": i["file_name"], "box": a["bbox"], "size": [i["width"], i["height"]],
                        "class": a["category_id"] - 1, "code": codes[a["category_id"] - 1]})
    return out


_zip: zipfile.ZipFile | None = None


def _open(name: str) -> Image.Image:
    global _zip
    if _zip is None:
        _zip = zipfile.ZipFile(ZIP)
    return Image.open(io.BytesIO(_zip.read(f"{ROOT_IN_ZIP}/{name}")))


def _is_blue(im: Image.Image) -> bool:
    r, _, b = np.asarray(im.convert("RGB").resize((32, 32)), dtype=float)[8:24, 8:24].mean((0, 1))
    return b > r + 20


def _hash(name: str) -> tuple[str, int, int]:
    im = _open(name)
    return name, fd.phash(im), fd.dhash(im)


def hashes() -> None:
    from multiprocessing import Pool

    names = [n.removeprefix(ROOT_IN_ZIP + "/") for n in zipfile.ZipFile(ZIP).namelist()
             if n.startswith(f"{ROOT_IN_ZIP}/images/") and n.endswith(".png") and "_aug_" not in n]
    with Pool(6) as p:
        rows = p.map(_hash, names, chunksize=100)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "hashes.json").write_text(json.dumps(rows), encoding="utf-8")
    print(f"{len(rows)} original photos -> {OUT / 'hashes.json'}")


def _bits(a: np.ndarray) -> np.ndarray:
    return np.unpackbits(a.view(np.uint8).reshape(-1, 8), axis=1).sum(1).astype(int)


def near_copies(queries: Iterable[tuple[int, int]], ph: np.ndarray, dh: np.ndarray) -> np.ndarray:
    """Which rows are a near copy of any query, by the rules of eval/find_duplicates.py."""
    hit = np.zeros(len(ph), dtype=bool)
    for p, d in queries:
        a, b = _bits(ph ^ np.uint64(p)), _bits(dh ^ np.uint64(d))
        for pmax, dmax in fd.RULES:
            hit |= (a <= pmax) & (b <= dmax)
    return hit


def _spread(rows: list[dict], n: int, rng: random.Random, per_photo: int = 1) -> list[dict]:
    """n rows at random, at most `per_photo` from one original photo."""
    rows, used, out = rng.sample(rows, len(rows)), collections.Counter(), []
    for r in rows:
        k = base_name(r["file"])
        if len(out) < n and used[k] < per_photo:
            used[k] += 1
            out.append(r)
    return out


def pick(train: list[dict], held: list[dict], hashed: list[list], seed: int = SEED) -> tuple[list[dict], list[dict]]:
    """Held-out crops come from the dataset's val and test originals. A training photo that is a near copy of a
    held-out photo is left out, with all its altered copies."""
    rng = random.Random(seed)
    groups: dict[str, list[dict]] = collections.defaultdict(list)
    for r in held:
        if "_aug_" not in r["file"]:
            groups[r["code"]].append(r)
    held_out = [r for c in sorted(groups) for r in _spread(groups[c], HELD * (3 if c == OTHER else 1), rng)]
    h = {f: (p, d) for f, p, d in hashed}
    tr = [f for f in h if f.startswith("images/train/")]
    ph, dh = (np.array([h[f][k] for f in tr], dtype=np.uint64) for k in (0, 1))
    bad = {base_name(f) for f, b in zip(tr, near_copies([h[f] for f in sorted({r["file"] for r in held_out})], ph, dh)) if b}
    bad |= {base_name(r["file"]) for r in held_out}
    by: dict[str, list[dict]] = collections.defaultdict(list)
    for r in train:
        if base_name(r["file"]) not in bad:
            by[r["code"]].append(r)
    out = []
    for c in sorted(by):
        cap = OTHER_CAP if c == OTHER else CAP
        got = _spread([r for r in by[c] if "_aug_" not in r["file"]], cap, rng)
        if len(got) < FILL:
            got += _spread([r for r in by[c] if "_aug_" in r["file"]], FILL - len(got), rng, per_photo=3)
        out += got
    rng.shuffle(out)
    return out, held_out


def crops() -> None:
    import yaml

    if (OUT / "train.jsonl").exists():
        raise SystemExit(f"{OUT / 'train.jsonl'} exists: the crops are cut once")
    z = zipfile.ZipFile(ZIP)
    codes = class_codes(yaml.safe_load(z.read(f"{ROOT_IN_ZIP}/data.yaml"))["names"])
    train, held = pick(boxes(z, "train", codes), [r for s in ("val", "test") for r in boxes(z, s, codes)],
                       json.loads((OUT / "hashes.json").read_text(encoding="utf-8")))
    for name, rows in (("train", train), ("heldout", held)):
        folder = OUT / name
        folder.mkdir(parents=True, exist_ok=True)
        for n, r in enumerate(rows, 1):
            im = _open(r["file"]).convert("RGB")
            im = im.crop(crop_box(r["box"], *im.size))
            if r["code"] == "R.301e" and not _is_blue(im):      # the class also holds "30t" weight limits
                continue
            r["crop"] = f"{name}/{n:05d}.jpg"
            im.save(OUT / r["crop"], quality=95)
        rows = [r for r in rows if "crop" in r]
        (OUT / f"{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
        per = collections.Counter(r["code"] for r in rows)
        print(f"{name}: {len(rows)} crops, {len(per)} codes, altered copies {sum('_aug_' in r['file'] for r in rows)}, "
              f"fewest {sorted(per.items(), key=lambda x: x[1])[:6]}")
    (OUT / "prompt.txt").write_text(prompt_text({c for c in codes.values() if c != OTHER}), encoding="utf-8")


# ------------------------------------------------------------------ the owner's pages

def test_signs(rows: list[dict]) -> list[dict]:
    """The round and triangular signs with a known code in the hand-checked photos (train set T and public_dev)."""
    return [{"key": f"{r['image_id']}:{s['id']}", "image_id": r["image_id"], "split": r["split"], "code": s["code"],
             "value": s.get("value"), "unit": s.get("unit"), "position": s.get("position") or {}}
            for r in rows for s in r["signs"] if s.get("shape") in ("circle", "triangle") and s["code"] != "UNKNOWN"]


STYLE = """body{font:16px/1.5 system-ui;max-width:1100px;margin:0 auto;padding:20px 20px 150px;background:#f5f5f3;color:#1c1c1a}
section{background:#fff;border:1px solid #ddd;border-radius:10px;padding:16px;margin:16px 0}section.done{border-color:#2d7d46}
button{font:inherit;padding:6px 12px;margin:6px 6px 0 0;border:1px solid #999;border-radius:8px;background:#fff;cursor:pointer}
button.has{border-color:#2d7d46;color:#2d7d46}button.on{background:#1f5fbf;border-color:#1f5fbf;color:#fff}
footer{position:fixed;bottom:0;left:0;right:0;background:#fff;border-top:1px solid #ccc;padding:10px 20px}
textarea{width:70%;height:36px;font:13px ui-monospace,monospace;vertical-align:middle}"""

BOXES = """<!doctype html><html lang="en"><meta charset="utf-8"><title>Draw boxes around signs</title><style>STYLE
.pic{position:relative;display:inline-block;margin-top:10px;cursor:crosshair;touch-action:none;user-select:none}
.pic img{display:block;max-width:100%;max-height:85vh}.box{position:absolute;border:3px solid #1f9d55;pointer-events:none}
.box.on{border-color:#1f5fbf}.box i{position:absolute;top:-22px;left:-3px;font:12px system-ui;background:#fff;padding:0 4px;white-space:nowrap}</style>
<h1>Draw a box around each sign</h1>
<p>Click a sign's name, then drag a box on the photo, close around that sign only (no extra plate). To redo a box, click its name and
drag again. The next sign is chosen for you. If you can't find a sign, choose its name and press "Not visible".
Your boxes are kept in this browser.</p>
ROWS<footer><b id="n"></b> signs done. <button id="next">Next unfinished photo</button> <button id="copy">Copy the boxes</button>
<textarea id="out" readonly></textarea></footer>
<script>const K="KEY",keys=[...document.querySelectorAll("[data-k]")].map(b=>b.dataset.k);let g={};
try{g=JSON.parse(localStorage.getItem(K)||"{}")}catch(e){}let cur=null;
const btn=k=>document.querySelector('[data-k="'+CSS.escape(k)+'"]');
function show(){document.querySelectorAll(".box").forEach(b=>b.remove());
document.querySelectorAll("section").forEach(s=>{const bs=[...s.querySelectorAll("[data-k]")];
s.classList.toggle("done",bs.every(b=>b.dataset.k in g));const p=s.querySelector(".pic");
bs.forEach(b=>{const k=b.dataset.k,v=g[k];b.classList.toggle("has",k in g);b.classList.toggle("on",k===cur);
if(Array.isArray(v)){const d=document.createElement("div");d.className="box"+(k===cur?" on":"");
d.style.left=v[0]*100+"%";d.style.top=v[1]*100+"%";d.style.width=v[2]*100+"%";d.style.height=v[3]*100+"%";
const t=document.createElement("i");t.textContent=b.dataset.n;d.append(t);p.append(d)}})});
document.getElementById("n").textContent=keys.filter(k=>k in g).length+" of "+keys.length;
document.getElementById("out").value=JSON.stringify(g)}
function save(){try{localStorage.setItem(K,JSON.stringify(g))}catch(e){}show()}
function advance(s){const b=[...s.querySelectorAll("[data-k]")].find(b=>!(b.dataset.k in g));cur=b?b.dataset.k:null}
document.querySelectorAll(".pic").forEach(p=>{let a=null;const s=p.closest("section");
const at=e=>{const r=p.getBoundingClientRect();return[Math.min(1,Math.max(0,(e.clientX-r.left)/r.width)),Math.min(1,Math.max(0,(e.clientY-r.top)/r.height))]};
const rect=(a,b)=>[Math.min(a[0],b[0]),Math.min(a[1],b[1]),Math.abs(a[0]-b[0]),Math.abs(a[1]-b[1])].map(x=>+x.toFixed(5));
let old;p.addEventListener("pointerdown",e=>{e.preventDefault();if(!cur||btn(cur).closest("section")!==s)advance(s);if(!cur)return;
a=at(e);old=g[cur];p.setPointerCapture(e.pointerId)});
p.addEventListener("pointermove",e=>{if(a){g[cur]=rect(a,at(e));show()}});
p.addEventListener("pointerup",e=>{if(!a)return;const r=rect(a,at(e));a=null;
if(r[2]<.003||r[3]<.003){if(old===undefined)delete g[cur];else g[cur]=old}else{g[cur]=r;advance(s)}save()});
p.addEventListener("pointercancel",()=>{if(a){a=null;if(old===undefined)delete g[cur];else g[cur]=old;save()}})});
document.addEventListener("click",e=>{const b=e.target.closest("button");if(!b)return;
if(b.dataset.k){cur=b.dataset.k;show()}
else if(b.className.includes("none")){const s=b.closest("section");if(cur&&btn(cur).closest("section")===s){g[cur]=null;advance(s);save()}}
else if(b.id==="next"){const s=[...document.querySelectorAll("section")].find(s=>!s.classList.contains("done"));
if(s){advance(s);s.scrollIntoView({behavior:"smooth"});show()}}
else if(b.id==="copy"){const t=document.getElementById("out");t.select();document.execCommand("copy");b.textContent="Copied"}});
show()</script></html>"""

CHECK_PAGE = """<!doctype html><html lang="en"><meta charset="utf-8"><title>Check the sign names</title><style>STYLE
main{display:grid;grid-template-columns:repeat(auto-fill,minmax(190px,1fr));gap:12px}
figure{margin:0;background:#fff;border:3px solid #ddd;border-radius:10px;padding:10px;cursor:pointer}
figure.bad{border-color:#c0392b;background:#fdecea}img{width:100%;height:150px;object-fit:contain}</style>
<h1>Is the name right?</h1><p>Click a picture only if the name under it is <b>wrong</b>. Click again to undo. If it is too blurry to tell, leave it.</p>
<main>ROWS</main><footer><b id="n"></b> marked wrong. When you have looked at all of them, copy this line:
<textarea id="out" readonly onclick="this.select()"></textarea></footer>
<script>const K="KEY";let g=[];try{g=JSON.parse(localStorage.getItem(K)||"[]")}catch(e){}
function show(){document.querySelectorAll("figure").forEach(f=>f.classList.toggle("bad",g.includes(+f.dataset.i)));
document.getElementById("n").textContent=g.length;document.getElementById("out").value="wrong: "+(g.join(" ")||"none")}
document.addEventListener("click",e=>{const f=e.target.closest("figure");if(!f)return;const i=+f.dataset.i;
g=g.includes(i)?g.filter(x=>x!==i):[...g,i].sort((a,b)=>a-b);try{localStorage.setItem(K,JSON.stringify(g))}catch(e){}show()});show()</script></html>"""

SIDES = {"left": "left", "center": "middle", "right": "right"}


def _name(code: str) -> str:
    try:
        return load_catalog().get(code).name_vi
    except KeyError:
        return ""


def _label(code: str) -> str:
    return f"{code} {_name(code)}" + (f" [{HINTS[code]}]" if code in HINTS else "")


def boxes_page(signs: list[dict], folder: Path, image_path=gs.image_path) -> str:
    photos: dict[tuple[str, str], list[dict]] = {}
    for s in signs:
        photos.setdefault((s["split"], s["image_id"]), []).append(s)
    parts = []
    for n, ((split, image), ss) in enumerate(photos.items(), 1):
        src = quote(os.path.relpath(image_path(image, split), folder))
        buttons = []
        for s in ss:
            v = f" {s['value']:g} {s['unit'] or ''}".rstrip() if s["value"] is not None else ""
            pos = s["position"]
            where = ", ".join(x for x in (SIDES.get(pos.get("side"), ""),
                                          f"number {pos['rank_top_down']} from the top" if pos.get("rank_top_down") else "") if x)
            label = html.escape(f"{s['code']}{v} {_name(s['code'])}" + (f" ({where})" if where else ""))
            buttons.append(f'<button data-k="{html.escape(s["key"])}" data-n="{html.escape(s["code"])}">{label}</button>')
        parts.append(f'<section><b>Photo {n} of {len(photos)}</b><br>{"".join(buttons)}<button class="none">Not visible</button><br>'
                     f'<div class="pic"><img draggable="false" src="{src}" alt="photo {n}"></div></section>')
    return BOXES.replace("STYLE", STYLE).replace("KEY", f"sign-boxes-{SEED}").replace("ROWS", "\n".join(parts))


def check_page(rows: list[dict]) -> str:
    figs = "\n".join(f'<figure data-i="{i}"><img src="{r["crop"]}" alt="{i}"><b>{i}.</b> '
                     f'{html.escape(_label(r["code"]))}</figure>' for i, r in enumerate(rows, 1))
    return CHECK_PAGE.replace("STYLE", STYLE).replace("KEY", f"sign-check-{SEED}").replace("ROWS", figs)


def pages() -> None:
    signs = test_signs([json.loads(x) for x in GOLD.read_text(encoding="utf-8").splitlines()])
    (OUT / "boxes.html").write_text(boxes_page(signs, OUT), encoding="utf-8")
    train = [r for r in map(json.loads, (OUT / "train.jsonl").read_text(encoding="utf-8").splitlines()) if r["code"] != OTHER]
    sample = random.Random(SEED).sample(train, min(CHECK, len(train)))
    (OUT / "check.html").write_text(check_page(sample), encoding="utf-8")
    (OUT / "check.json").write_text(json.dumps([r["crop"] for r in sample]), encoding="utf-8")
    print(f"{len(signs)} signs on {len({(s['split'], s['image_id']) for s in signs})} photos -> {OUT / 'boxes.html'}")
    print(f"{len(sample)} crops -> {OUT / 'check.html'}")


def import_boxes(text: str, signs: list[dict] | None = None, out: Path | None = None, image_path=gs.image_path) -> dict[str, Any]:
    """The owner's boxes (shares of the photo's width and height) to pixels. Every sign needs a box or "Not visible"."""
    signs = signs if signs is not None else test_signs([json.loads(x) for x in GOLD.read_text(encoding="utf-8").splitlines()])
    out = out or OUT / "test_boxes.json"
    got = json.loads(text)
    missing = [s["key"] for s in signs if s["key"] not in got]
    if missing or set(got) - {s["key"] for s in signs}:
        raise SystemExit(f"{len(missing)} signs have no box yet: {missing[:8]}")
    if out.exists():
        raise SystemExit(f"{out} exists: the boxes are imported once")
    rows = []
    for s in signs:
        b = got[s["key"]]
        if b is not None:
            with Image.open(image_path(s["image_id"], s["split"])) as im:
                w, h = im.size
            b = [b[0] * w, b[1] * h, b[2] * w, b[3] * h]
        rows.append({**s, "box": b})
    out.write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
    rep = {"signs": len(rows), "with_box": sum(r["box"] is not None for r in rows)}
    print(rep, "->", out)
    return rep


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("cmd", choices=["hashes", "crops", "pages", "import-boxes"])
    cmd = ap.parse_args(argv).cmd
    if cmd == "import-boxes":
        import_boxes(sys.stdin.read())
    else:
        {"hashes": hashes, "crops": crops, "pages": pages}[cmd]()


if __name__ == "__main__":
    main()
