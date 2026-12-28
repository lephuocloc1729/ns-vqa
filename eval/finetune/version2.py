"""The question sets of the parser's second version (docs/plans/finetune-parser-v2.md, part 4).

    .venv/bin/python -m eval.finetune.version2 pick       # -> data/splits/parser_dev2.json, finetune_real2.json (ids only)
    .venv/bin/python -m eval.finetune.version2 ask        # -> rules.md and batch_N.txt, for ChatGPT
    .venv/bin/python -m eval.finetune.version2 read       # its replies, reply_N.txt -> drafts.jsonl
    .venv/bin/python -m eval.finetune.version2 sheet      # -> review.csv (both real sets), for the owner
    .venv/bin/python -m eval.finetune.version2 import     # -> parser_dev2_v1.jsonl (ids, programs) and real.jsonl (local, training)
    .venv/bin/python -m eval.finetune.version2 test-sheet    # public_holdout: System A's stored programs -> test/review.csv
    .venv/bin/python -m eval.finetune.version2 test-import   # -> parser_test2_v1.jsonl (ids, programs), locked before training

ChatGPT drafts the real sets' programs and the owner corrects them; the drafts of the test set are the programs
Claude's parser gave in the finished phase52 run, which the owner corrects too. No tested model drafts any of them.
Question text stays in local files (eval/runs/, gitignored).
"""

from __future__ import annotations

import argparse
import csv
import json
import random
from collections.abc import Callable
from typing import Any

from eval.finetune import common as c
from eval.finetune import gen_data as g
from eval.finetune import parser_dev as pd
from eval.finetune import real_train as rt

DEV2, REAL2 = pd.SPLITS / "parser_dev2.json", pd.SPLITS / "finetune_real2.json"
SIZE_DEV2, SEED = 30, 20261230
OUT = c.OUT / "version2"                             # gitignored
PROGRAMS = pd.PROGRAMS.parent / "parser_dev2_v1.jsonl"
TEST_PROGRAMS = pd.PROGRAMS.parent / "parser_test2_v1.jsonl"
HOLDOUT_RUN = c.ROOT / "eval" / "runs" / "public_holdout52" / "32cf475921a1" / "records.jsonl"
HOLDOUT_SIZE = 49
# left out before any result: version 1 trained on a near copy of its wording (0.86 of the words shared, limit 0.85)
LEFT_OUT = {"public_natural_0059"}


def holdout_ids() -> set[str]:
    ids = set(pd._split("public_split")["public_holdout"]["questions"])
    if len(ids) != HOLDOUT_SIZE or not LEFT_OUT <= ids:
        raise SystemExit("public_holdout has changed")
    return ids - LEFT_OUT


def holdout_records() -> list[dict]:
    """The 48 test questions with System A's stored programs (id, question, program)."""
    want = holdout_ids()
    got = [{"id": r["id"], "question": r["question"], "program": r["trace"]["parser"]["program"]} for r in c.jsonl(HOLDOUT_RUN) if r["id"] in want]
    if {r["id"] for r in got} != want or len(got) != len(want):
        raise SystemExit("the stored run doesn't hold exactly the public_holdout questions")
    return got


def avoid() -> list[dict]:
    """Questions no training question may nearly copy: parser_dev2 and the test set."""
    dev = set(pd._split("parser_dev2")["questions"]) if DEV2.exists() else set()
    return [q for q in pd.train_questions() if q["id"] in dev] + (holdout_records() if HOLDOUT_RUN.exists() else [])


def rows() -> list[dict]:
    """The reviewed extra training questions, or none before the review."""
    f = OUT / "real.jsonl"
    return c.jsonl(f) if f.exists() else []


# ---------------------------------------------------------------- picking

def pick(questions: list[dict] | None = None) -> tuple[dict, dict]:
    """parser_dev2 from the questions no set ever used; the rest of the unused ones (all in train_dev2) for training."""
    from eval.finetune.checks import gold_questions

    qs = pd.train_questions() if questions is None else questions
    used = {q["id"] for q in gold_questions()} | {i for n in ("train_dev", "parser_dev", "finetune_real") for i in pd._split(n)["questions"]} | pd.fewshots()
    tests = g.test_questions(version2=False) + [r["question"] for r in holdout_records()]
    pool = sorted(pd.pool(qs, used, tests), key=lambda q: q["id"])
    dev2_old = set(pd._split("train_dev2")["questions"])
    fresh = [q for q in pool if q["id"] not in dev2_old]
    dev = fresh if len(fresh) <= SIZE_DEV2 else random.Random(SEED).sample(fresh, SIZE_DEV2)
    ids = {q["id"] for q in dev}
    train = [q for q in pool if q["id"] not in ids]
    n = lambda i: int(i.split("_")[-1])
    base = {"seed": SEED, "pool": len(pool)}
    common = "outside the validation set (ids and photos), the gold, train_dev, parser_dev, finetune_real and every parser prompt's examples, without near copies of a test or development question"
    return ({"what": "parser_dev2: real train questions for choosing the parser's second version (docs/plans/finetune-parser-v2.md); "
                     "readable per question, never trained on, never a reported score", **base,
             "method": f"train questions {common}, and outside train_dev2", "questions": sorted(ids, key=n), "images": sorted({q["image_id"] for q in dev})},
            {"what": "more real train questions for training the parser's second version (docs/plans/finetune-parser-v2.md)", **base,
             "method": f"train questions {common}. 25 share a photo with a parser_dev or parser_dev2 question: the parser reads the text only, "
                       "and none shares more than 0.57 of its words with a question of those sets", "questions": sorted((q["id"] for q in train), key=n)})


# ---------------------------------------------------------------- the two real sets

def codes() -> dict[str, dict]:
    """q001... -> question, both sets mixed: no dataset id and no set name leaves this machine."""
    want = set(pd._split("parser_dev2")["questions"]) | set(pd._split("finetune_real2")["questions"])
    qs = sorted((q for q in pd.train_questions() if q["id"] in want), key=lambda q: q["id"])
    random.Random(SEED).shuffle(qs)
    return {f"q{n:03d}": q for n, q in enumerate(qs, 1)}


def batches(qs: dict[str, dict]) -> list[str]:
    items, half = [f"{k}: {q['question']}" for k, q in qs.items()], -(-len(qs) // 2)
    return [rt.ASK + "\n".join(items[n:n + half]) + "\n" for n in range(0, len(items), half)]


# ---------------------------------------------------------------- a stored program as a reply

def _wire(x: Any, defaults: list[str]) -> Any:
    if isinstance(x, list):
        return [_wire(v, defaults) for v in x]
    if not isinstance(x, dict):
        return x
    out: dict[str, Any] = {}
    for k, v in x.items():
        if v is None or v == {} or (k, v) in (("priority", False), ("only", False), ("light", False)):
            continue
        if k == "vehicle" and "vehicle" in defaults and v.get("class") == "motor_vehicle" and not {a for a, b in v.items() if b not in (None, False)} - {"class"}:
            continue                                     # filled in by the parser's code, not said by the model
        if k == "date":
            y, m, d = v.split("-")
            out |= {"month": int(m), "day": int(d), **({} if "year" in defaults else {"year": int(y)})}
        else:
            out["vehicle_class" if k == "class" else k] = _wire(v, defaults)
    return out


def as_reply(stored: dict) -> dict:
    """A stored QueryProgram as the reply that gives it. Raises if the reply gives any other program."""
    from vqa.parsing.wire import compact, from_wire, to_query
    from vqa.schemas import QueryProgram

    q = QueryProgram.model_validate(stored)
    if q.out_of_scope:
        reply = {"out_of_scope": True, "out_of_scope_reason": q.out_of_scope_reason}
    else:
        d = q.model_dump(mode="json", by_alias=True, exclude_defaults=True)
        reply = {"program": {"intent": q.program.intent, **_wire(q.program.model_dump(mode="json", by_alias=True), q.defaults_applied)},
                 **({"missing_slots": d["missing_slots"]} if d.get("missing_slots") else {})}
    w = from_wire(reply)
    if to_query(w, c.CONTEXT_YEAR) != q:
        raise ValueError("the reply doesn't give the stored program back")
    return compact(w)


# ---------------------------------------------------------------- sheets

def write_sheet(path: Any, rows: list[dict]) -> None:
    if path.exists():
        old = list(csv.DictReader(path.open(encoding="utf-8-sig")))
        if any(r["ok (y/n)"] or r["what is wrong"] for r in old):
            raise SystemExit(f"{path} has the owner's answers: not overwritten")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, pd.FIELDS)
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} rows, {sum(bool(r['note']) for r in rows)} with a note -> {path}")


def test_drafts(records: list[dict]) -> list[dict]:
    """The stored programs as drafts. The out-of-scope ones are noted, so they come first."""
    out = []
    for r in records:
        p = as_reply(r["program"])
        out.append({"id": r["id"], "program": p, "note": "out of scope: check that no query type fits" if p.get("out_of_scope") else ""})
    return out


def lock(path: Any, rows: list[dict], split: Callable[[str], str]) -> None:
    if path.exists():
        raise SystemExit(f"{path.name} exists: it is locked")
    path.write_text("".join(json.dumps({**r, "split": split(r["id"])}, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    print(f"{len(rows)} programs -> {path}")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=("pick", "ask", "read", "sheet", "import", "test-sheet", "test-import"))
    step = ap.parse_args(argv).step
    if step == "pick":
        if DEV2.exists() or REAL2.exists():
            raise SystemExit("the sets are picked once")
        for path, d in zip((DEV2, REAL2), pick()):
            path.write_text(json.dumps(d, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
            print(f"{len(d['questions'])} questions from a pool of {d['pool']} -> {path}")
        return
    OUT.mkdir(parents=True, exist_ok=True)
    if step == "ask":
        (OUT / "rules.md").write_text(rt.rules(), encoding="utf-8")
        texts = batches(codes())
        for n, t in enumerate(texts, 1):
            (OUT / f"batch_{n}.txt").write_text(t, encoding="utf-8")
        print(f"rules.md and {len(texts)} batches, {len(codes())} questions -> {OUT}")
        return
    from vqa.reasoning.engine import Engine

    engine = Engine()
    if step == "read":
        got, info = rt.read([f.read_text(encoding="utf-8") for f in sorted(OUT.glob("reply_*.txt"))], engine, codes(), known={})
        (OUT / "drafts.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in got), encoding="utf-8")
        print(info)
    elif step == "sheet":
        write_sheet(OUT / "review.csv", pd.sheet(c.jsonl(OUT / "drafts.jsonl"), list(codes().values()), engine))
    elif step == "import":
        from eval.finetune.trial_data import reply_text

        done = pd.imported(list(csv.DictReader((OUT / "review.csv").open(encoding="utf-8-sig"))), engine)
        dev, text = set(pd._split("parser_dev2")["questions"]), {q["id"]: q["question"] for q in codes().values()}
        if {r["id"] for r in done} != set(text):
            raise SystemExit("the sheet doesn't hold exactly the two sets' questions")
        lock(PROGRAMS, [r for r in done if r["id"] in dev], lambda _: "train")
        out = [{"id": f"real_{r['id']}", "type": (r["program"].get("program") or {"intent": "out_of_scope"})["intent"], "template": "real", "source": "real",
                "question": text[r["id"]], "reply": reply_text(r["program"], engine), "keep": []} for r in done if r["id"] not in dev]
        (OUT / "real.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in out), encoding="utf-8")
        print(f"{len(out)} training rows -> {OUT / 'real.jsonl'}")
    elif step == "test-sheet":
        rs = holdout_records()
        write_sheet(OUT / "test" / "review.csv", pd.sheet(test_drafts(rs), rs, engine))
    else:
        done = pd.imported(list(csv.DictReader((OUT / "test" / "review.csv").open(encoding="utf-8-sig"))), engine)
        if {r["id"] for r in done} != holdout_ids():
            raise SystemExit("the sheet doesn't hold exactly the public_holdout questions")
        lock(TEST_PROGRAMS, done, lambda _: "public_holdout")


if __name__ == "__main__":
    main()
