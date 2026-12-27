"""parser_dev: about 60 real train questions for choosing the fine-tuned model
(docs/plans/finetune-parser.md, part 3). Never trained on, never a reported score.

    .venv/bin/python -m eval.finetune.parser_dev pick      # -> data/splits/parser_dev.json (ids only)
    .venv/bin/python -m eval.finetune.parser_dev sheet     # drafts.jsonl -> review.csv, for the owner
    .venv/bin/python -m eval.finetune.parser_dev import    # review.csv -> parser_dev_v1.jsonl (ids and programs)

The drafts are Claude's proposals; the owner decides each one. Question text stays in local files.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
from pathlib import Path
from typing import Any

from eval import gold_signs as gs
from eval.finetune import common as c
from eval.finetune import gen_data as g
from eval.gold_intents import spread_sample

SPLITS = c.ROOT / "data" / "splits"
SPLIT = SPLITS / "parser_dev.json"
OUT = c.OUT / "parser_dev"                          # gitignored: drafts and review hold dataset questions
PROGRAMS = c.ROOT / "data" / "annotations" / "parser_dev" / "parser_dev_v1.jsonl"
# locked on 2026-12-27, before any training
PROGRAMS_SHA256 = "b15546c92976397b6f1dc758fab86b9365a1a30394cdef6e1603576f8027c0ca"
SEED, SIZE = 20261228, 60
FIELDS = ["n", "id", "question", "in words", "type", "program", "also_accept", "note", "ok (y/n)", "what is wrong"]


def _split(name: str) -> dict[str, Any]:
    return json.loads((SPLITS / f"{name}.json").read_text(encoding="utf-8"))


def fewshots() -> set[str]:
    """Examples of any version of the parser prompt."""
    return {json.loads(x)["id"] for f in (c.ROOT / "prompts" / "parser").glob("v*/fewshot.jsonl")
            for x in f.read_text(encoding="utf-8").splitlines() if x.strip()}


def train_questions() -> list[dict]:
    """The train questions that may be read: the validation set's rows are dropped by id and photo at once."""
    val = _split("train_validation")
    ids, images = set(val["questions"]), set(val["images"])
    return [q for q in json.loads(gs.TRAIN_QA.read_text(encoding="utf-8")) if q["id"] not in ids and q["image_id"] not in images]


def pool(questions: list[dict], taken: set[str], tests: list[str]) -> list[dict]:
    """Questions of no other set, without near copies of a test question or of each other."""
    away, out = [g.words(t) for t in tests], []
    for q in questions:
        w = g.words(q["question"])
        if q["id"] in taken or g.near(w, away):
            continue
        away.append(w)
        out.append(q)
    return out


def pick() -> dict[str, Any]:
    from eval.finetune.checks import gold_questions

    qs = train_questions()
    shots = fewshots()
    taken = shots | {q["id"] for q in gold_questions()} | set(_split("train_dev")["questions"]) | set(_split("train_dev2")["questions"])
    tests = g.test_questions() + [q["question"] for q in qs if q["id"] in shots]
    p = sorted(pool(qs, taken, tests), key=lambda q: q["id"])
    random.Random(SEED).shuffle(p)
    got = spread_sample(p, SIZE, SEED)
    return {"what": "parser_dev: real train questions for choosing the fine-tuned parser (docs/plans/finetune-parser.md, part 3); "
                    "readable per question, never trained on, never a reported score",
            "seed": SEED, "method": "train questions outside the validation set (ids and photos), train_dev, train_dev2, the gold and every parser "
                                    "prompt's examples, without near copies; round-robin over rough question categories, new photos first",
            "pool": len(p), "questions": sorted((q["id"] for q in got), key=lambda i: int(i.split("_")[-1])),
            "images": sorted({q["image_id"] for q in got})}


def questions() -> list[dict]:
    """The picked questions, with their text."""
    want = set(_split("parser_dev")["questions"])
    return [q for q in train_questions() if q["id"] in want]


def programs() -> list[dict]:
    """The checked programs, as the gold's rows (id, split, program, also_accept)."""
    if hashlib.sha256(PROGRAMS.read_bytes()).hexdigest() != PROGRAMS_SHA256:
        raise SystemExit(f"{PROGRAMS.name} differs from the version locked before training")
    return c.jsonl(PROGRAMS)


def problems(program: dict, engine: Any) -> list[str]:
    from vqa.parsing import validator
    from vqa.parsing.wire import WParse, to_query

    return [str(e) for e in validator.check(to_query(WParse.model_validate(program), c.CONTEXT_YEAR), engine)]


def sheet(drafts: list[dict], qs: list[dict], engine: Any) -> list[dict]:
    """One row per question, the ones with a note first. drafts: id, program, also_accept, meaning, note."""
    by_id = {d["id"]: d for d in drafts}
    if set(by_id) != {q["id"] for q in qs}:
        raise SystemExit(f"drafts and questions differ: {sorted(set(by_id) ^ {q['id'] for q in qs})}")
    rows, bad = [], []
    for n, q in enumerate(sorted(qs, key=lambda q: not by_id[q["id"]].get("note")), 1):
        d = by_id[q["id"]]
        also = d.get("also_accept") or []
        bad += [f"{q['id']}: {e}" for p in (d["program"], *also) for e in problems(p, engine)]
        rows.append({"n": n, "id": q["id"], "question": q["question"], "in words": d.get("meaning", ""),
                     "type": (d["program"].get("program") or {"intent": "out_of_scope"})["intent"],
                     "program": json.dumps(d["program"], ensure_ascii=False),
                     "also_accept": json.dumps(also, ensure_ascii=False) if also else "", "note": d.get("note", ""),
                     "ok (y/n)": "", "what is wrong": ""})
    if bad:
        raise SystemExit("drafts with problems:\n" + "\n".join(bad))
    return rows


def imported(rows: list[dict], engine: Any) -> list[dict]:
    """The reviewed programs. A row marked n must have its program corrected first, then be marked y."""
    left = [r["id"] for r in rows if r["ok (y/n)"].strip().lower() != "y"]
    if left:
        raise SystemExit(f"{len(left)} rows are not marked y: {left}")
    out = [{"id": r["id"], "split": "train", "program": json.loads(r["program"]),
            "also_accept": json.loads(r["also_accept"] or "[]")} for r in rows]
    bad = [f"{r['id']}: {e}" for r in out for p in (r["program"], *r["also_accept"]) for e in problems(p, engine)]
    if bad:
        raise SystemExit("programs with problems:\n" + "\n".join(bad))
    return out


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=("pick", "sheet", "import"))
    step = ap.parse_args(argv).step
    if step == "pick":
        if SPLIT.exists():
            raise SystemExit(f"{SPLIT.name} exists: the set is picked once")
        d = pick()
        SPLIT.write_text(json.dumps(d, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        print(f"{len(d['questions'])} questions on {len(d['images'])} photos, from a pool of {d['pool']} -> {SPLIT}")
        return
    from vqa.reasoning.engine import Engine

    review = OUT / "review.csv"
    if step == "sheet":
        if review.exists() and any(r["ok (y/n)"] or r["what is wrong"] for r in csv.DictReader(review.open(encoding="utf-8-sig"))):
            raise SystemExit(f"{review} has the owner's answers: not overwritten")
        rows = sheet(c.jsonl(OUT / "drafts.jsonl"), questions(), Engine())
        with review.open("w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, FIELDS)
            w.writeheader()
            w.writerows(rows)
        print(f"{len(rows)} rows -> {review}")
    else:
        if PROGRAMS.exists():
            raise SystemExit(f"{PROGRAMS.name} exists: it is locked")
        out = imported(list(csv.DictReader(review.open(encoding="utf-8-sig"))), Engine())
        PROGRAMS.parent.mkdir(parents=True, exist_ok=True)
        PROGRAMS.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in out), encoding="utf-8")
        print(f"{len(out)} programs -> {PROGRAMS}")


if __name__ == "__main__":
    main()
