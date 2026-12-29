"""Whole photos for fine-tuning the 9B to find and name signs (docs/plans/finetune-perception-9b.md, version 2).

    .venv/bin/python -m eval.finetune.sign_photos pick                        # photos from the VTSDB100 zip, once
    .venv/bin/python -m eval.finetune.sign_photos tests                       # set T and public_dev photos, no labels
    .venv/bin/python -m eval.finetune.sign_photos pilot BEFORE.jsonl AFTER.jsonl
    .venv/bin/python -m eval.finetune.sign_photos answer --model qwen3.5-27b-q4_k_m --photos public_dev
    .venv/bin/python -m eval.finetune.sign_photos scene --model qwen3.5-27b-q4_k_m     # today's scene prompt, public_dev
    .venv/bin/python -m eval.finetune.sign_photos final --untuned A --tuned B --large C --scene D --small-scene E

The join (docs/plans/finetune-perception-joined.md), the train_dev photos for the GPU machine:
    .venv/bin/python -m eval.finetune.sign_photos train-dev

Pictures go to OUT, outside the repo. The training and the 9B's answers run on the GPU machine
(eval/finetune/train_signs.py). Eval code only: nothing here is used at inference.
"""

from __future__ import annotations

import argparse
import collections
import json
import math
import random
import re
import zipfile
from pathlib import Path
from typing import Any, Iterable

import numpy as np
from PIL import Image

from eval import gold_signs as gs
from eval.finetune import common as c
from eval.finetune import sign_naming as sn
from vqa.kb import load_catalog
from vqa.perception.sign_names import expand

OUT = sn.OUT.parent / "sign_photos"
RUNS = c.OUT / "signs_9b"                      # gitignored with eval/runs/
SEED = 20270102
MIN_SIDE = 12                                  # pixels, every labelled sign of a chosen photo
CAP = 100                                      # photos per code, where the dataset has them
PILOT = 1000
HELD = 100
HELD_EACH = 2                                  # held-out photos per code, before others fill up
KEEP = 60                                      # training photos that holding out must leave each code
LONG_SIDE = 1280                               # every model sees photos of this size (train_signs.fit)
GAIN = 0.10                                    # the pilot's rule and target 1
BEAT = 0.05                                    # target 2
ROUND = ("circle", "triangle", "inverted_triangle")


def prompt_text(codes: Iterable[str]) -> str:
    cat = load_catalog()
    rows = "\n".join(f"{x}: {cat.get(x).name_vi}" + (f" [{sn.HINTS[x]}]" if x in sn.HINTS else "") for x in sorted(codes))
    return ("Find every traffic sign in this street photo from Vietnam.\n"
            'Reply with a JSON list and nothing else, one entry per sign, from left to right: {"code": "...", "box": [x1, y1, x2, y2]}.\n'
            "The box runs from the sign's top left to its bottom right corner, each number from 0 to 1000 across the photo's width or height. "
            f"Take the code from this list. If a sign is not in the list, use {sn.OTHER}. If there is no sign, reply [].\n\n"
            f"{rows}\n{sn.OTHER}: any sign that is not in the list\n")


def answer_text(signs: list[dict], width: int, height: int) -> str:
    """The reply the model learns: the photo's signs from left to right."""
    def rel(v: float, size: int) -> int:
        return min(1000, max(0, round(v / size * 1000)))

    out = []
    for s in sorted(signs, key=lambda s: (s["box"][0], s["box"][1])):
        x, y, w, h = s["box"]
        out.append({"code": s["code"], "box": [rel(x, width), rel(y, height), rel(x + w, width), rel(y + h, height)]})
    return json.dumps(out)


# ------------------------------------------------------------------ choosing the photos

def photos(z: zipfile.ZipFile, split: str, codes: dict[int, str]) -> dict[str, dict]:
    """Original photos whose signs all have a usable class and are at least MIN_SIDE pixels."""
    j = json.loads(z.read(f"{sn.ROOT_IN_ZIP}/annotations/instances_{split}.json"))
    img = {i["id"]: i for i in j["images"]}
    out: dict[str, dict] = {}
    bad = set()
    for a in j["annotations"]:
        i = img[a["image_id"]]
        name, k = i["file_name"], a["category_id"] - 1
        if "_aug_" in name:
            continue
        if k not in codes or min(a["bbox"][2:]) < MIN_SIDE:
            bad.add(name)
        out.setdefault(name, {"file": name, "size": [i["width"], i["height"]], "signs": []})["signs"].append(
            {"code": codes.get(k), "box": a["bbox"]})
    return {n: r for n, r in out.items() if n not in bad}


def balanced(rows: dict[str, dict], cap: int, rng: random.Random, limit: int | None = None) -> list[str]:
    """Photos until every code is on `cap` of them, or has no more. The rarest codes choose first."""
    by: dict[str, list[str]] = collections.defaultdict(list)
    for n in sorted(rows):
        for code in {s["code"] for s in rows[n]["signs"]}:
            by[code].append(n)
    got: dict[str, None] = {}
    count: collections.Counter = collections.Counter()
    for code in sorted(by, key=lambda x: (len(by[x]), x)):
        for n in rng.sample(by[code], len(by[code])):
            if count[code] >= cap or (limit and len(got) >= limit):
                break
            if n not in got:
                got[n] = None
                count.update({s["code"] for s in rows[n]["signs"]})
    return list(got)


def largest_cap(rows: dict[str, dict], limit: int, seed: int) -> list[str]:
    """The balanced choice with the largest cap that stays within `limit` photos."""
    best: list[str] = []
    for cap in range(1, CAP + 1):
        got = balanced(rows, cap, random.Random(seed))
        if len(got) > limit:
            break
        best = got
    return best


def hold_out(train: dict[str, dict], held: dict[str, dict], hashed: list[list], seed: int = SEED) -> tuple[list[str], set[str]]:
    """(held-out photos, training photos to leave out). A photo is held out only when leaving out its near copies
    keeps at least KEEP training photos of each sign, or 80% of them for a sign that has fewer."""
    h = {f: (p, d) for f, p, d in hashed}
    names = [n for n in sorted(train) if n in h]
    ph, dh = (np.array([h[n][k] for n in names], dtype=np.uint64) for k in (0, 1))
    codes = [{s["code"] for s in train[n]["signs"]} for n in names]
    total = collections.Counter(x for cs in codes for x in cs)
    floor = {x: min(KEEP, math.ceil(0.8 * n)) for x, n in total.items()}
    left, gone, got, count_ = collections.Counter(total), set(), [], collections.Counter()
    for n in balanced(held, 8, random.Random(seed)):
        here = {s["code"] for s in held[n]["signs"]}
        if len(got) >= HELD:
            break
        if all(count_[x] >= HELD_EACH for x in here):
            continue
        copies = [k for k in np.flatnonzero(sn.near_copies([h[n]], ph, dh)) if names[k] not in gone]
        lost = collections.Counter(x for k in copies for x in codes[k])
        if any(left[x] - v < floor[x] for x, v in lost.items()):
            continue
        left.subtract(lost)
        gone |= {names[k] for k in copies}
        got.append(n)
        count_.update(here)
    return got, gone


def choose(train: dict[str, dict], held: dict[str, dict], hashed: list[list], seed: int = SEED
           ) -> tuple[list[str], list[str], list[str]]:
    """(full set, pilot set, held-out set). The pilot is part of the full set. A training photo that is a near
    copy of a held-out photo is left out."""
    held_out, gone = hold_out(train, held, hashed, seed)
    known = {f for f, _, _ in hashed}
    free = {n: r for n, r in train.items() if n in known and n not in gone}
    full = balanced(free, CAP, random.Random(seed))
    return full, largest_cap({n: free[n] for n in full}, PILOT, seed), held_out


def pick() -> None:
    import yaml

    if (OUT / "full.jsonl").exists():
        raise SystemExit(f"{OUT / 'full.jsonl'} exists: the photos are picked once")
    z = zipfile.ZipFile(sn.ZIP)
    codes = sn.class_codes(yaml.safe_load(z.read(f"{sn.ROOT_IN_ZIP}/data.yaml"))["names"])
    rows = {s: photos(z, s, codes) for s in ("train", "val", "test")}
    for part in rows.values():                 # "turn left only" also holds "30t" weight limits: those photos go
        for n in [n for n, r in part.items() if any(s["code"] == "R.301e" for s in r["signs"])]:
            with sn._open(n) as im:
                if not all(sn._is_blue(im.crop(sn.crop_box(s["box"], *im.size))) for s in part[n]["signs"] if s["code"] == "R.301e"):
                    del part[n]
    every = {**rows["train"], **rows["val"], **rows["test"]}
    full, pilot, held = choose(rows["train"], {**rows["val"], **rows["test"]},
                               json.loads((sn.OUT / "hashes.json").read_text(encoding="utf-8")))
    (OUT / "photos").mkdir(parents=True, exist_ok=True)
    line = {}
    for k, n in enumerate([*full, *held], 1):
        r, name = every[n], f"photos/{k:05d}.jpg"
        with sn._open(n) as im:
            im.convert("RGB").save(OUT / name, quality=92)
        line[n] = json.dumps({"id": f"v{k:05d}", "file": n, "image": name, "answer": answer_text(r["signs"], *r["size"])}) + "\n"
    order = random.Random(SEED)
    for name, ns in (("full", full), ("pilot", pilot), ("heldout", held)):
        ns = order.sample(ns, len(ns))
        (OUT / f"{name}.jsonl").write_text("".join(line[n] for n in ns), encoding="utf-8")
        per = collections.Counter(x for n in ns for x in {s["code"] for s in every[n]["signs"]})
        print(f"{name}: {len(ns)} photos, {sum(len(every[n]['signs']) for n in ns)} signs, {len(per)} codes, "
              f"fewest {sorted(per.items(), key=lambda x: (x[1], x[0]))[:5]}")
    (OUT / "prompt.txt").write_text(prompt_text(set(codes.values()) - {sn.OTHER}), encoding="utf-8")


# ------------------------------------------------------------------ the test photos and their checked signs

def fit(im: Image.Image, long_side: int = LONG_SIDE) -> Image.Image:
    """The same size for every model: the longer side at `long_side`, larger or smaller."""
    f = long_side / max(im.size)
    return im.convert("RGB").resize((max(1, round(im.width * f)), max(1, round(im.height * f))), Image.Resampling.LANCZOS)


def gold_rows() -> list[dict]:
    return [json.loads(x) for x in sn.GOLD.read_text(encoding="utf-8").splitlines()]


def tests(rows: list[dict] | None = None, image_path=gs.image_path, out: Path = OUT) -> None:
    for name, split in (("set_t", "train"), ("public_dev", "public_dev")):
        ids = [r["image_id"] for r in (rows or gold_rows()) if r["split"] == split]
        (out / name).mkdir(parents=True, exist_ok=True)
        for i in ids:
            with Image.open(image_path(i, split)) as im:
                fit(im).save(out / name / f"{i}.jpg", quality=95)
        (out / f"{name}.jsonl").write_text("".join(json.dumps({"id": i, "image": f"{name}/{i}.jpg"}) + "\n" for i in ids), encoding="utf-8")
        print(f"{name}: {len(ids)} photos, without labels")


def listed(prompt: str) -> set[str]:
    return {m[1] for m in re.finditer(r"^([A-Z]+\.\d+[a-z]?): ", prompt, re.M)}


def scope(codes: set[str]) -> set[str]:
    """The listed round and triangular signs."""
    cat = load_catalog()
    return {x for x in codes if cat.get(x).visual.shape in ROUND}


def reply_codes(reply: str) -> list[set[str]]:
    """Every "code" in a reply, also when the JSON is cut short: the same rule for every model."""
    return [expand(x.strip()) for x in re.findall(r'"code"\s*:\s*"([^"]+)"', reply)]


def count(gold: list[set[str]], got: list[set[str]], inside: set[str]) -> tuple[int, int, int]:
    """(right, in the checked list, named by the model), only for signs of `inside`."""
    want, named, right = [g for g in gold if g & inside], [x for x in got if x & inside], 0
    left = sorted(want, key=len)               # an exact code is matched before a family
    for x in named:
        hit = next((g for g in left if g & x), None)
        if hit is not None:
            left.remove(hit)
            right += 1
    return right, len(want), len(named)


def f1(rows: Iterable[tuple[int, int, int]]) -> float:
    r, g, n = (sum(x) for x in zip(*rows))
    return 2 * r / (g + n) if g + n else 0.0


def compare(a: dict[str, tuple], b: dict[str, tuple], runs: int = 10_000) -> dict[str, Any]:
    """F1 of a minus F1 of b, with a 95% range over photos (both models on the same photos)."""
    if set(a) != set(b):
        raise SystemExit("the two runs don't hold the same photos")
    ids = sorted(a)
    x, y = (np.array([r[i] for i in ids], dtype=float) for r in (a, b))
    pick_ = np.random.default_rng(SEED).integers(0, len(ids), (runs, len(ids)))

    def score(m: np.ndarray) -> np.ndarray:
        t = m[pick_].sum(1)
        return 2 * t[:, 0] / np.maximum(1, t[:, 1] + t[:, 2])

    lo, hi = np.percentile(score(x) - score(y), [2.5, 97.5])
    return {"difference": f1(a.values()) - f1(b.values()), "ci95": [float(lo), float(hi)]}


def replies(path: Path) -> dict[str, list[set[str]]]:
    out: dict[str, list[set[str]]] = {}
    for r in c.jsonl(path):
        if "id" in r:
            if r["id"] in out:
                raise SystemExit(f"{path}: {r['id']} was answered twice")
            out[r["id"]] = reply_codes(r["reply"])
    return out


def scene_replies(path: Path) -> dict[str, list[set[str]]]:
    """A stored scene reading (checks.signs). A failed photo names no sign."""
    return {r["image_id"]: [expand(s["code"]) for s in ((r.get("scene") or {}).get("signs") or [])]
            for r in c.jsonl(path) if "image_id" in r}


def gold_codes(split: str, rows: list[dict] | None = None) -> dict[str, list[set[str]]]:
    return {r["image_id"]: [expand(s["code"]) for s in r["signs"]] for r in (rows or gold_rows()) if r["split"] == split}


def table(gold: dict[str, list[set[str]]], got: dict[str, list[set[str]]], inside: set[str]) -> dict[str, tuple[int, int, int]]:
    missing = set(gold) - set(got)
    if missing:
        raise SystemExit(f"{len(missing)} photos have no answer: {sorted(missing)[:5]}")
    return {i: count(gold[i], got[i], inside) for i in gold}


def show(name: str, t: dict[str, tuple[int, int, int]]) -> None:
    r, g, n = (sum(x) for x in zip(*t.values()))
    print(f"| {name} | {r} of {g} ({r / max(1, g):.1%}) | {n} | {f1(t.values()):.1%} |")


HEAD = "| Model | Found and named right | Signs named | F1 |\n|---|---|---|---|"


def pilot_verdict(held_before: float, held_after: float, t_before: float, t_after: float) -> str:
    """The plan's rule, fixed before any run."""
    if held_after - held_before < GAIN - 1e-9:
        return "STOP: less than 10 points higher on the held-out photos"
    if t_after < t_before - 1e-9:
        return "STOP: it learned VTSDB100 but is lower on set T"
    return "GO ON: ask the owner for the full run"


def pilot(before: Path, after: Path, folder: Path = OUT, gold: list[dict] | None = None) -> str:
    codes = listed((folder / "prompt.txt").read_text(encoding="utf-8"))
    held = {r["id"]: reply_codes(r["answer"]) for r in c.jsonl(folder / "heldout.jsonl")}
    t, a, b = gold_codes("train", gold), replies(before), replies(after)
    f = []
    for title, want, inside in (("held-out VTSDB100 photos", held, codes), ("set T, round and triangular signs", t, scope(codes))):
        x, y = table(want, a, inside), table(want, b, inside)
        print(f"\n{title}\n\n{HEAD}")
        show("before", x)
        show("after the pilot", y)
        d = compare(y, x)
        print(f"\nafter minus before: {d['difference']:+.1%} [{d['ci95'][0]:+.1%}, {d['ci95'][1]:+.1%}]")
        f += [f1(x.values()), f1(y.values())]
    v = pilot_verdict(*f)
    print("\n" + v)
    return v


SMALL_SCENE = "Untuned 9B, today's scene prompt"          # added after the pilot: the fair "before" row; no target uses it


def final(untuned: Path, tuned: Path, large: Path, scene: Path, small_scene: Path, folder: Path = OUT, gold: list[dict] | None = None,
          runs: Path = RUNS) -> dict[str, Any]:
    out = runs / "final_public_dev.json"
    if out.exists():
        raise SystemExit(f"{out} exists: the final test is scored once")
    inside = scope(listed((folder / "prompt.txt").read_text(encoding="utf-8")))
    want = gold_codes("public_dev", gold)
    t = {"Untuned 9B": table(want, replies(untuned), inside), "Fine-tuned 9B": table(want, replies(tuned), inside),
         "Untuned 27B, same prompt": table(want, replies(large), inside),
         "Untuned 27B, today's scene prompt": table(want, scene_replies(scene), inside),
         SMALL_SCENE: table(want, scene_replies(small_scene), inside)}
    print(HEAD)
    for k, v in t.items():
        show(k, v)
    better = max([k for k in t if "27B" in k], key=lambda k: f1(t[k].values()))
    one, two = compare(t["Fine-tuned 9B"], t["Untuned 9B"]), compare(t["Fine-tuned 9B"], t[better])
    rep = {"rows": {k: {"right": sum(x[0] for x in v.values()), "signs": sum(x[1] for x in v.values()),
                        "named": sum(x[2] for x in v.values()), "f1": f1(v.values())} for k, v in t.items()},
           "minus_untuned_9b": one, "minus_untuned_9b_scene_prompt": compare(t["Fine-tuned 9B"], t[SMALL_SCENE]), "better_27b_row": better, "minus_27b": two,
           "target_1_fine_tuning_helps": one["difference"] >= GAIN - 1e-9 and one["ci95"][0] > 0,
           "target_2_beats_the_27b": two["difference"] >= BEAT - 1e-9 and two["ci95"][0] > 0}
    runs.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rep, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in rep.items() if k != "rows"}, indent=1), "->", out)
    return rep


TITLES = {"untuned": "Untuned 9B", "tuned": "Fine-tuned 9B", "large": "Untuned 27B, same prompt",
          "scene": "Untuned 27B, today's scene prompt", "small_scene": SMALL_SCENE}


CHARTS = {"public_test_2_7", "public_test_6_7"}          # many signs drawn side by side, not a road photo


def checked_lists(path: Path) -> dict[str, list[tuple[set[str], bool]]]:
    """The owner's lists for the other 45 public photos ("id: codes"); "?" marks a sign that is hard to read."""
    out = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            i, _, codes = line.partition(":")
            out[i.strip()] = [(expand(x.rstrip("?")), x.endswith("?")) for x in codes.split()]
    return out


def more_photos(checked: Path, new: dict[str, Path], old: dict[str, Path], folder: Path = OUT, gold: list[dict] | None = None,
                runs: Path = RUNS, photos_: int = 45) -> dict[str, Any]:
    """An addition to the final test, decided after it (owner, 2026-12-29): the same five rows on the other 45 public
    photos, and on all 90. `new` and `old` hold each row's stored readings (keys of TITLES)."""
    out = runs / "more_public_photos.json"
    if out.exists():
        raise SystemExit(f"{out} exists: these photos are scored once")
    inside, lists = scope(listed((folder / "prompt.txt").read_text(encoding="utf-8"))), checked_lists(checked)
    first = gold_codes("public_dev", gold)
    if len(lists) != photos_ or set(lists) & set(first):
        raise SystemExit(f"expected {photos_} new photos, each with a list")
    want = {"the other public photos": {i: [g for g, _ in v] for i, v in lists.items()}}
    want["the other public photos, without the signs marked hard to read"] = {i: [g for g, q in v if not q] for i, v in lists.items()}
    want["the other public photos, without the sign charts"] = {i: [g for g, _ in v] for i, v in lists.items() if i not in CHARTS}

    def read(paths: dict[str, Path]) -> dict[str, dict[str, list[set[str]]]]:
        return {TITLES[k]: (scene_replies if "scene" in k else replies)(p) for k, p in paths.items()}

    a, b = read(new), read(old)
    tables = {k: {m: table(w, got, inside) for m, got in a.items()} for k, w in want.items()}
    tables["all public photos"] = {m: table(first, b[m], inside) | tables["the other public photos"][m] for m in a}
    rep = {}
    for k, t in tables.items():
        print(f"\n{k} ({len(next(iter(t.values())))} photos)\n\n{HEAD}")
        for m, v in t.items():
            show(m, v)
        rep[k] = {"photos": len(next(iter(t.values()))),
                  "rows": {m: {"right": sum(x[0] for x in v.values()), "signs": sum(x[1] for x in v.values()),
                               "named": sum(x[2] for x in v.values()), "f1": f1(v.values())} for m, v in t.items()},
                  "fine_tuned_minus": {m: compare(t[TITLES["tuned"]], v) for m, v in t.items() if m != TITLES["tuned"]}}
        print("\n" + "\n".join(f"fine-tuned minus {m}: {d['difference']:+.1%} [{d['ci95'][0]:+.1%}, {d['ci95'][1]:+.1%}]"
                               for m, d in rep[k]["fine_tuned_minus"].items()))
    out.write_text(json.dumps(rep, indent=1), encoding="utf-8")
    return rep


def yolo_codes(detections: Iterable[Any]) -> list[str]:
    """B-YOLO's rule: YOLO's class is the sign's code. A class with no code is left out."""
    from vqa.perception.yolo_classes import CLASSES, normalize_label

    classes = (CLASSES.get(normalize_label(d.label)) for d in detections)
    return [x.qcvn_code for x in classes if x is not None and x.qcvn_code]


def yolo_row(checked: Path, tuned_new: Path, tuned_old: Path, detector: Any = None, folder: Path = OUT, gold: list[dict] | None = None,
             runs: Path = RUNS, image_path=gs.image_path) -> dict[str, Any]:
    """The YOLO26 detector of B-YOLO, at its own settings, on the same 90 photos (owner, 2026-12-29). It reads them once."""
    from PIL import ImageOps

    out = runs / "yolo_public_photos.json"
    if out.exists():
        raise SystemExit(f"{out} exists: YOLO reads these photos once")
    if detector is None:
        from vqa.perception.yolo import YoloDetector

        detector = YoloDetector()
    inside = scope(listed((folder / "prompt.txt").read_text(encoding="utf-8")))
    first = gold_codes("public_dev", gold)
    other = {i: [g for g, _ in v] for i, v in checked_lists(checked).items()}
    got = {}
    for i in sorted({**first, **other}):
        with Image.open(image_path(i, "public_dev")) as im:
            got[i] = yolo_codes(detector.detect(ImageOps.exif_transpose(im).convert("RGB")))
    names_, tuned = {i: [expand(x) for x in v] for i, v in got.items()}, replies(tuned_old) | replies(tuned_new)
    rep: dict[str, Any] = {"detector": getattr(detector, "model_id", None), "codes": got}
    for title, want in (("first photos", first), ("the other public photos", other), ("all public photos", {**first, **other})):
        y, t = table(want, names_, inside), table(want, tuned, inside)
        print(f"\n{title} ({len(want)})\n\n{HEAD}")
        show("YOLO26", y)
        show(TITLES["tuned"], t)
        d = compare(t, y)
        print(f"\nfine-tuned 9B minus YOLO26: {d['difference']:+.1%} [{d['ci95'][0]:+.1%}, {d['ci95'][1]:+.1%}]")
        rep[title] = {"right": sum(x[0] for x in y.values()), "signs": sum(x[1] for x in y.values()), "named": sum(x[2] for x in y.values()),
                      "f1": f1(y.values()), "fine_tuned_9b_minus_yolo": d}
    out.write_text(json.dumps(rep, indent=1), encoding="utf-8")
    return rep


# ------------------------------------------------------------------ the join (docs/plans/finetune-perception-joined.md)

ADAPTER = RUNS / "full" / "adapter_epoch2" / "adapter_model.safetensors"


def export(name: str, images: dict[str, Path], folder: Path = OUT) -> Path:
    """Photos for the GPU machine at the size every model sees, and their list: ids only. Never printed or opened."""
    if folder.resolve().is_relative_to(c.ROOT):
        raise SystemExit("dataset photos are never copied into the repo")
    (folder / name).mkdir(parents=True, exist_ok=True)
    for i, path in images.items():
        with Image.open(path) as im:
            fit(im).save(folder / name / f"{i}.jpg", quality=95)
    out = folder / f"{name}.jsonl"
    out.write_text("".join(json.dumps({"id": i, "image": f"{name}/{i}.jpg"}) + "\n" for i in sorted(images)), encoding="utf-8")
    print(f"{name}: {len(images)} photos -> {out}")
    return out


def reader_id(folder: Path = OUT, adapter: Path = ADAPTER) -> dict[str, Any]:
    """What fixes the 9B's sign names: its adapter, its prompt and the signs it may name."""
    import hashlib

    prompt = (folder / "prompt.txt").read_bytes()
    return {"adapter_sha256": hashlib.sha256(adapter.read_bytes()).hexdigest(), "prompt_sha256": hashlib.sha256(prompt).hexdigest(),
            "listed": sorted(scope(listed(prompt.decode("utf-8"))))}


def names(path: Path, images: Iterable[str], reader: dict[str, Any]) -> dict[str, list[str]]:
    """The 9B's stored sign names for exactly these photos, from the kept adapter and prompt."""
    head, *rows = c.jsonl(path)
    if any(head.get(k) != reader[k] for k in ("adapter_sha256", "prompt_sha256")):
        raise SystemExit(f"{Path(path).name} was not read by the kept adapter with its prompt")
    got = {r["id"]: [x.strip() for x in re.findall(r'"code"\s*:\s*"([^"]+)"', r["reply"])] for r in rows}
    if len(got) != len(rows) or set(got) != set(images):
        raise SystemExit(f"{Path(path).name} doesn't hold each of the photos once")
    return got


# ------------------------------------------------------------------ the 27B, through its local server

def ask(client: Any, prompt: str, picture: bytes, max_tokens: int) -> str:
    """One free reply (no schema), as the 9B gives it on the training machine."""
    import base64

    url = "data:image/jpeg;base64," + base64.b64encode(picture).decode("ascii")
    body = {"model": client.model_id, "temperature": 0, "max_tokens": max_tokens, "stream": False,
            "chat_template_kwargs": {"enable_thinking": False},
            "messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": url}}, {"type": "text", "text": prompt}]}]}
    return client._request("POST", "/chat/completions", body)["choices"][0]["message"]["content"] or ""


def answer(model: str, base_url: str, photos_: str, client: Any = None, folder: Path = OUT, runs: Path = RUNS) -> Path:
    from vqa.llm.local_client import LocalLLMClient

    out = runs / f"{model}_{photos_}.jsonl"
    if out.exists():
        raise SystemExit(f"{out} exists: each model reads these photos once")
    if client is None:
        client = LocalLLMClient(model=f"local:{model}", base_url=base_url, timeout=600)
        client.ensure_model()
    prompt, rows = (folder / "prompt.txt").read_text(encoding="utf-8"), []
    for n, r in enumerate(c.jsonl(folder / f"{photos_}.jsonl"), 1):
        rows.append({"id": r["id"], "reply": ask(client, prompt, (folder / r["image"]).read_bytes(), 1024)})
        print(f"{n}: {r['id']}", flush=True)
    runs.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    return out


def main(argv: list[str] | None = None) -> None:
    from vqa.llm.local_client import DEFAULT_BASE_URL

    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("pick")
    sub.add_parser("tests")
    sub.add_parser("train-dev")
    x = sub.add_parser("pilot")
    x.add_argument("before", type=Path)
    x.add_argument("after", type=Path)
    for name in ("answer", "scene"):
        x = sub.add_parser(name)
        x.add_argument("--model", required=True)
        x.add_argument("--base-url", default=DEFAULT_BASE_URL)
        if name == "answer":
            x.add_argument("--photos", choices=["set_t", "public_dev"], required=True)
    x = sub.add_parser("final")
    for name in ("untuned", "tuned", "large", "scene", "small-scene"):
        x.add_argument(f"--{name}", type=Path, required=True)
    x = sub.add_parser("more-photos", help="new and old readings, in the order " + ", ".join(TITLES))
    x.add_argument("--checked", type=Path, required=True)
    x.add_argument("--new", type=Path, nargs=5, required=True)
    x.add_argument("--old", type=Path, nargs=5, required=True)
    x = sub.add_parser("yolo")
    for name in ("checked", "tuned-new", "tuned-old"):
        x.add_argument(f"--{name}", type=Path, required=True)
    a = ap.parse_args(argv)
    if a.cmd == "pick":
        pick()
    elif a.cmd == "tests":
        tests()
    elif a.cmd == "train-dev":
        from eval import e2e_dev as ed

        export("train_dev", {i: ed.ev.image_file(i) for i in sorted({q["image_id"] for q in ed.load_questions(with_answers=False)})})
    elif a.cmd == "pilot":
        pilot(a.before, a.after)
    elif a.cmd == "answer":
        print(answer(a.model, a.base_url, a.photos))
    elif a.cmd == "more-photos":
        more_photos(a.checked, dict(zip(TITLES, a.new, strict=True)), dict(zip(TITLES, a.old, strict=True)))
    elif a.cmd == "yolo":
        yolo_row(a.checked, a.tuned_new, a.tuned_old)
    elif a.cmd == "scene":
        from eval.finetune import checks

        print(checks.signs(a.model, a.base_url, out_dir=RUNS,
                           images=[(r["image_id"], "public_dev") for r in gold_rows() if r["split"] == "public_dev"]))
    else:
        final(a.untuned, a.tuned, a.large, a.scene, a.small_scene)


if __name__ == "__main__":
    main()
