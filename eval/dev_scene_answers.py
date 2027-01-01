"""The 87 train_dev questions from stored scenes and stored parser programs (owner, 2026-12-31): engine and
template answers only, no API call, no fallback, no writer.

    python eval/dev_scene_answers.py run \\
        --scenes direction_b=eval/runs/vlsp_test3/scenes [--scenes haiku=eval/runs/e2e/dev_frozen_….jsonl] \\
        --programs parser=<file> [--programs gold=<file>] [--profile phase54] [--label name]
        -> eval/runs/dev_scene_answers/<time>-<label>/{answers.jsonl, summary.json, hand_grading.csv,
           hand_grading_key.json, report.md}
    python eval/dev_scene_answers.py check-programs <program file>   # ids, wire.py and validator; nothing fixed
    python eval/dev_scene_answers.py strip-plates <scene folder> <new folder>   # the same scenes, no sign plates
    python eval/dev_scene_answers.py score <run folder>               # after the owner fills hand_grading.csv
    python eval/dev_scene_answers.py run … --reuse-grades <graded run folder>
        # grades of that run reused for the same question and answer text; only new answers go to
        # hand_grading_new.csv (shuffled, no source), its key hand_grading_new_key.json, the reused ones in
        # reused_grades.json; `score` combines both. The graded run is only read.

Every scene source is crossed with every program source, so perception and parsing can be compared apart.

Scene sources (one per name, any of):
- a folder of <image_id>.json files, each a SceneGraph or {"scene": SceneGraph, ...} (eval/vlsp_test3.py report
  writes this form);
- a .json file {image_id: SceneGraph | {"scene": ...}};
- a .jsonl of run records with "image_id" and "scene" (an e2e dev run's records; the first scene per image).
Program sources (one per name, any of):
- a .json file {question id: program};
- a .jsonl of rows {"id", "program"} (gold-intents form), or run records with "id" and trace.parser.program;
a map's or row's program is the parser's wire reply (vqa/parsing/wire.py: {"program": {...}} or {"out_of_scope":
true}), taken the parser's way: from_wire, to_query with the dataset's context year, validator.check (an error
makes it parse_failed, as in the parser); a run record's program is the QueryProgram that run's parser made,
used as stored (its status other than ok / out_of_scope is parse_failed).

Each question goes the pipeline's way with the answer fallback off (vqa/pipeline.py, the profile's switches:
reading policy, unread plates, time-window completion, suspected copies, "no signs" reply, missing slots, the
sign-meaning template), except that the writer's text is replaced by the template answer
(vqa/answer/template.py). `decided` means the rules' answer ships (the pipeline's answered_by "rules").

Grading: a decided answer is graded automatically when the dataset answer and the system answer both open with
a yes / no word (eval/e2e_eval.yes_no): right when they agree. Every other decided answer goes to
hand_grading.csv, one row per question and distinct answer text (identical answers graded once), shuffled and
with no source name, with the question, the dataset answer and an empty `grade` column for the owner (1 / 0.5 /
0); which sources gave each row is in hand_grading_key.json, read by `score` only. Not decided answers are
counted, not graded.

train_dev may be read question by question (owner, 2026-11-17); nothing here reads validation, public or private.
Run it where the engine runs (janus-swi and SWI-Prolog; in WSL: .venv-linux/bin/python).
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

OUT = ROOT / "eval" / "runs" / "dev_scene_answers"
DEV_SPLIT = ROOT / "data" / "splits" / "train_dev.json"
CONTEXT_YEAR = 2025            # eval/parser_eval.CONTEXT_YEAR: the dataset's questions are from 2025
DEFAULT_PROFILE = "phase54"    # the API's profile (app/api/profiles.py); its rule switches, fallback off


# ---------------------------------------------------------------- sources
def _scene_obj(x: Any):
    from vqa.schemas import SceneGraph
    if isinstance(x, dict) and "scene" in x and isinstance(x["scene"], dict):
        x = x["scene"]
    if not isinstance(x, dict) or "scene_id" not in x:
        return None
    return SceneGraph.model_validate(x)


def load_scenes(path: Path) -> dict[str, Any]:
    """image_id -> SceneGraph (an unreadable entry is left out and so counts as no scene)."""
    path = Path(path)
    out: dict[str, Any] = {}
    if path.is_dir():
        for f in sorted(path.glob("*.json")):
            sc = _scene_obj(json.loads(f.read_text(encoding="utf-8")))
            if sc is not None:
                out[f.stem] = sc
    elif path.suffix == ".jsonl":
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("image_id") and r["image_id"] not in out and r.get("scene"):
                sc = _scene_obj(r["scene"])
                if sc is not None:
                    out[r["image_id"]] = sc
    else:
        for k, v in json.loads(path.read_text(encoding="utf-8")).items():
            sc = _scene_obj(v)
            if sc is not None:
                out[k] = sc
    return out


def load_programs(path: Path) -> dict[str, dict]:
    """question id -> {"form": "wire" | "query", "raw": program} or {"status": <parser status>}.

    A run record's program (trace.parser.program) is the QueryProgram the parser made, already converted and
    validated: "query", used as stored. A .json map or a row's "program" is the parser's wire reply: "wire",
    converted and checked here as the parser does (vqa/parsing/claude_parser.py `_convert`)."""
    path = Path(path)
    if path.suffix == ".jsonl":
        out: dict[str, dict] = {}
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            qid = r.get("id")
            if not qid or qid in out:
                continue
            if "program" in r:
                out[qid] = {"form": "wire", "raw": r["program"]}
            elif isinstance(r.get("trace"), dict) and isinstance(r["trace"].get("parser"), dict):
                p = r["trace"]["parser"]
                out[qid] = ({"form": "query", "raw": p.get("program")} if p.get("status") == "ok"
                            else {"status": p.get("status"), "errors": p.get("errors") or []})
        return out
    return {k: {"form": "wire", "raw": v} for k, v in json.loads(path.read_text(encoding="utf-8")).items()}


def to_query(entry: dict | None, engine=None) -> tuple[Any, str, list[str]]:
    """(QueryProgram or None, status, errors); status: ok | out_of_scope | no_program | parse_failed | invalid_program.

    A wire program goes the parser's way: from_wire, to_query with the dataset's year, then (given an engine)
    validator.check, whose errors make it invalid as they would in the parser."""
    from pydantic import ValidationError
    from vqa.parsing.wire import explain, from_wire, to_query as wire_to_query
    from vqa.schemas import QueryProgram
    if entry is None:
        return None, "no_program", []
    if "status" in entry:
        return None, ("out_of_scope" if entry["status"] == "out_of_scope" else "parse_failed"), list(entry.get("errors") or [])
    raw = entry.get("raw")
    if not isinstance(raw, dict):
        return None, "invalid_program", ["not an object"]
    try:
        if entry.get("form") == "query":
            q = QueryProgram.model_validate(raw)
        else:
            q = wire_to_query(from_wire(raw), CONTEXT_YEAR)
    except ValidationError as e:
        return None, "invalid_program", [explain(e) if entry.get("form") != "query" else str(e).splitlines()[0]]
    except (ValueError, TypeError, KeyError) as e:
        return None, "invalid_program", [str(e)]
    if entry.get("form") != "query" and engine is not None and not q.out_of_scope:
        from vqa.parsing import validator
        errs = validator.check(q, engine)
        if errs:
            return None, "invalid_program", errs
    return q, ("out_of_scope" if q.out_of_scope else "ok"), []


def check_programs(path: Path, questions: list[dict], engine) -> dict[str, Any]:
    """Ids against train_dev and each program's status, nothing fixed."""
    progs = load_programs(path)
    ids = {q["id"] for q in questions}
    per = {}
    for qid in sorted(ids):
        _, status, errs = to_query(progs.get(qid), engine)
        per[qid] = {"status": status, "errors": errs}
    return {"path": str(path), "programs": len(progs), "train_dev": len(ids),
            "missing": sorted(ids - set(progs)), "not_in_train_dev": sorted(set(progs) - ids),
            "status": dict(Counter(v["status"] for v in per.values())),
            "problems": {k: v for k, v in per.items() if v["status"] not in ("ok", "out_of_scope")}}


def strip_plates(src: Path, dst: Path) -> dict[str, int]:
    """A copy of a scene folder with every sign's plates (and condition groups) removed; nothing else changed."""
    dst = Path(dst)
    dst.mkdir(parents=True, exist_ok=True)
    n = {"images": 0, "signs_with_plates": 0, "plates": 0}
    for f in sorted(Path(src).glob("*.json")):
        d = json.loads(f.read_text(encoding="utf-8"))
        sc = d["scene"] if isinstance(d.get("scene"), dict) else d
        for s in sc.get("signs") or []:
            if s.get("plates") or s.get("rules"):
                n["signs_with_plates"] += 1
                n["plates"] += len(s.get("plates") or [])
            s.pop("plates", None)
            s.pop("rules", None)
        (dst / f.name).write_text(json.dumps(d, ensure_ascii=False, indent=1), encoding="utf-8")
        n["images"] += 1
    return n


def load_questions(split: Path = DEV_SPLIT) -> list[dict]:
    from eval import e2e_dev
    return sorted(e2e_dev.load_questions(split), key=lambda q: q["id"])


# ---------------------------------------------------------------- one answer, the pipeline's way
def answer_one(engine, cfg, scene, query, status: str, question: str) -> dict[str, Any]:
    """The pipeline's rules path with the fallback off and the template in the writer's place."""
    from vqa import pipeline as P
    from vqa.answer.asked import prune_unasked
    from vqa.answer.digest import build as build_digest
    from vqa.answer.fallback import trigger
    from vqa.answer.template import missing_fact_question, missing_slot_question, template_answer
    from vqa.perception import copies as scene_copies, time_text
    from vqa.reasoning.engine import EngineError
    from vqa.schemas import Answer, Verdict

    if scene is None:
        return {"decided": False, "why": "perception_failed", "answered_by": "not_decided", "verdict": None,
                "text": P._NOT_DECIDED_TEXT.get("perception_failed") or ""}
    completed: set = set()
    if cfg.complete_time_windows:
        scene, added = time_text.complete(scene)
        completed = {a["sign"] for a in added}
    copies = scene_copies.suspected(scene, engine.catalog) if cfg.suspected_copies else []
    engine_answer, engine_error = None, None
    if status == "ok":
        try:
            engine_answer = prune_unasked(engine.answer(scene, query, **({"copies": copies} if copies else {})), question)
        except EngineError as e:
            engine_error = str(e)
        if engine_answer is not None and completed & {r.sign_id for r in engine_answer.reasons}:
            engine_answer = engine_answer.model_copy(update={"basis": [*engine_answer.basis, time_text.BASIS]})
    if copies:
        scene = scene_copies.without(scene, copies)
    if cfg.no_signs_direct and engine_answer is not None and "no_signs_in_image" in engine_answer.basis:
        return {"decided": True, "why": None, "answered_by": "rules", "verdict": engine_answer.verdict.value,
                "basis": ["no_signs_in_image"], "text": P.NO_SIGNS_TEXT}
    parse_status = {"ok": "ok", "out_of_scope": "out_of_scope"}.get(status, "parse_failed")
    why = trigger(scene_ok=True, parse_status=parse_status, answer=engine_answer, engine_error=engine_error is not None)
    slots = list(getattr(query, "missing_slots", None) or []) if query is not None else []
    if (cfg.missing_slot_guard and slots and why != "unreadable_sign"
            and (engine_answer is not None or why == "out_of_scope")):
        why = P._SLOTS_MISSING
    if why == "unknown" and cfg.ask_missing_fact and engine_answer is not None and not P._multiple_choice(query):
        digest = build_digest(engine_answer, scene, engine.catalog, with_open_checks=True,
                              action=P._asked_action(query), parents=engine.vehicle_parents())
        if (ask := missing_fact_question(digest)) and template_answer(digest, question) == ask:
            return {"decided": True, "why": None, "answered_by": "rules", "verdict": engine_answer.verdict.value,
                    "basis": ["missing_fact", *engine_answer.basis], "text": ask}
    if why is not None:
        if engine_answer is None:
            engine_answer = Answer(verdict=Verdict.unknown, note=P._NO_ANSWER.get(why or "") or None)
        digest = build_digest(engine_answer, scene, engine.catalog, with_open_checks=True,
                              action=P._asked_action(query), parents=engine.vehicle_parents())
        text = (missing_slot_question(slots) if why == P._SLOTS_MISSING
                else P._NOT_DECIDED_TEXT.get(why or "") or template_answer(digest, question))
        return {"decided": False, "why": why, "answered_by": "not_decided", "verdict": engine_answer.verdict.value,
                "basis": list(engine_answer.basis), "text": text, "engine_error": engine_error}
    if (cfg.sign_meaning_template and engine_answer.verdict is Verdict.value and query is not None
            and getattr(query.program, "intent", None) == "meaning"
            and getattr(query.program, "aspect", "name") == "name" and isinstance(engine_answer.value, list)):
        from vqa.answer.template import sign_meaning_answer
        text = sign_meaning_answer(engine_answer.value, scene)
    else:
        text = template_answer(build_digest(engine_answer, scene, engine.catalog), question)
    return {"decided": True, "why": None, "answered_by": "rules", "verdict": engine_answer.verdict.value,
            "basis": list(engine_answer.basis), "text": text}


# ---------------------------------------------------------------- grading and sheets
def auto_grade(gold: str | None, text: str | None) -> float | None:
    """1 / 0 when both open with a yes / no word, else None (hand grading)."""
    from vqa.answer.faithfulness import leading_polarity
    g, p = leading_polarity(gold or ""), leading_polarity(text or "")
    if g is None or p is None:
        return None
    return float(g == p)


SHEET_FIELDS = ["row", "id", "image_id", "question", "gold_answer", "system_answer", "grade"]


def hand_rows(records: list[dict], questions: dict[str, dict], seed: int = 0) -> tuple[list[dict], dict[str, dict]]:
    """The blind sheet and its key. One row per question and distinct decided answer text that needs a person
    (identical answers to the same question are graded once), shuffled with `seed`; the sheet has no source name,
    verdict or order by source; the key (row -> question id, answer text, sources) is for the scoring code."""
    import random
    rows: dict[tuple[str, str], dict] = {}
    for r in records:
        if not r["decided"] or r["auto_grade"] is not None:
            continue
        key = (r["id"], r["text"])
        q = questions[r["id"]]
        row = rows.setdefault(key, {"row": "", "id": r["id"], "image_id": q["image_id"], "question": q["question"],
                                    "gold_answer": q.get("answer", ""), "system_answer": r["text"], "grade": "",
                                    "_sources": []})
        row["_sources"].append(f"{r['scenes']}×{r['programs']}")
    out = sorted(rows.values(), key=lambda x: (x["id"], x["system_answer"]))
    random.Random(seed).shuffle(out)
    key_map = {}
    for k, row in enumerate(out, 1):
        row["row"] = k
        key_map[str(k)] = {"id": row["id"], "text": row["system_answer"], "sources": sorted(set(row.pop("_sources")))}
    return out, key_map


GRADES = ("1", "0.5", "0", "1.0", "0.0")


def graded(run_dir: Path, sheet: str = "hand_grading") -> dict[tuple[str, str], float]:
    """(question id, answer text) -> the owner's grade, from a run's filled sheet and its key."""
    run_dir = Path(run_dir)
    key = json.loads((run_dir / f"{sheet}_key.json").read_text(encoding="utf-8"))["rows"]
    with (run_dir / f"{sheet}.csv").open(encoding="utf-8-sig") as f:
        grades = {r["row"]: (r["grade"] or "").strip().replace(",", ".") for r in csv.DictReader(f)}
    if set(grades) != set(key):
        raise SystemExit(f"{run_dir / sheet}.csv: rows do not match its key")
    bad = {k: v for k, v in grades.items() if v not in GRADES}
    if bad:
        raise SystemExit(f"{sheet}.csv: {len(bad)} rows without a grade of 1 / 0.5 / 0, e.g. rows {sorted(bad, key=int)[:10]}")
    return {(k["id"], k["text"]): float(grades[r]) for r, k in key.items()}


def reused_grades(records: list[dict], old: dict[tuple[str, str], float], source: str) -> list[dict]:
    """The decided, not auto-graded answers of `records` whose exact text the old run graded for the same question."""
    need = sorted({(r["id"], r["text"]) for r in records if r["decided"] and r["auto_grade"] is None})
    return [{"id": i, "text": t, "grade": old[(i, t)], "from": source} for i, t in need if (i, t) in old]


def run_grades(run_dir: Path) -> dict[tuple[str, str], float]:
    """Every grade a graded run holds: its filled hand_grading.csv, or, for a --reuse-grades run, the grades it
    reused plus its filled hand_grading_new.csv."""
    run_dir = Path(run_dir)
    if not (run_dir / "reused_grades.json").exists():
        return graded(run_dir)
    reused = json.loads((run_dir / "reused_grades.json").read_text(encoding="utf-8"))["grades"]
    hand = {(g["id"], g["text"]): float(g["grade"]) for g in reused}
    if json.loads((run_dir / "hand_grading_new_key.json").read_text(encoding="utf-8"))["rows"]:
        hand.update(graded(run_dir, "hand_grading_new"))
    return hand


def merged_grades(runs: list[Path]) -> tuple[dict[tuple[str, str], float], dict[tuple[str, str], str]]:
    """The grades of several graded runs; the same answer graded differently in two of them stops the run."""
    grades, source = {}, {}
    for run_dir in runs:
        for k, g in run_grades(run_dir).items():
            if k in grades and grades[k] != g:
                raise SystemExit(f"question {k[0]}: the same answer is graded {grades[k]} in {source[k]} "
                                 f"and {g} in {Path(run_dir).name}")
            if k not in grades:
                grades[k], source[k] = g, Path(run_dir).name
    return grades, source


def score(run_dir: Path) -> dict[str, Any]:
    """Accuracy on decided per source pair: (auto right + hand grades) / decided, from the owner's filled sheet
    (a --reuse-grades run: the reused grades plus hand_grading_new.csv)."""
    run_dir = Path(run_dir)
    hand = run_grades(run_dir)
    records = [json.loads(l) for l in (run_dir / "answers.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    out = {}
    for pair in sorted({(r["scenes"], r["programs"]) for r in records}):
        dec = [r for r in records if (r["scenes"], r["programs"]) == pair and r["decided"]]
        pts = [r["auto_grade"] if r["auto_grade"] is not None else hand[(r["id"], r["text"])] for r in dec]
        n = sum((r["scenes"], r["programs"]) == pair for r in records)
        out[f"{pair[0]}×{pair[1]}"] = {"questions": n, "decided": len(dec), "points": sum(pts),
                                      "accuracy_on_decided": round(sum(pts) / len(dec), 4) if dec else None,
                                      "points_over_all": round(sum(pts) / n, 4) if n else None}
    (run_dir / "scores.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    return out


def summarize(records: list[dict]) -> dict[str, Any]:
    out = {}
    for key in sorted({(r["scenes"], r["programs"]) for r in records}):
        rs = [r for r in records if (r["scenes"], r["programs"]) == key]
        dec = [r for r in rs if r["decided"]]
        auto = [r for r in dec if r["auto_grade"] is not None]
        out[f"{key[0]}×{key[1]}"] = {
            "questions": len(rs), "decided": len(dec),
            "auto_graded": len(auto), "auto_right": sum(r["auto_grade"] for r in auto),
            "for_hand_grading": len(dec) - len(auto),
            "not_decided_by_reason": dict(Counter(r["why"] for r in rs if not r["decided"])),
            "no_scene": sum(r["why"] == "perception_failed" for r in rs),
            "program_status": dict(Counter(r["program_status"] for r in rs)),
        }
    return out


def report_md(summary: dict, meta: dict, reused: int | None = None) -> str:
    lines = [f"# train_dev from stored scenes and programs ({meta['made']})", "",
             f"Profile `{meta['profile']}` (fallback off, template answers, no API call). Questions: {meta['questions']}.", "",
             "| scenes × programs | decided | auto-graded (yes/no) | auto right | for hand grading | not decided |",
             "|---|---|---|---|---|---|"]
    for k, s in summary.items():
        nd = s["questions"] - s["decided"]
        lines.append(f"| {k} | {s['decided']}/{s['questions']} | {s['auto_graded']} | {s['auto_right']:.0f} | "
                     f"{s['for_hand_grading']} | {nd} {s['not_decided_by_reason']} |")
    if reused is not None:
        lines += ["", f"Grades reused from `{meta['reuse_grades']}` for {reused} (question, identical answer text) pairs"
                  " (`reused_grades.json`); only new answers are in `hand_grading_new.csv`, shuffled, no source names"
                  " (column `grade`: 1 / 0.5 / 0); the key `hand_grading_new_key.json` is for `score` only."]
        return "\n".join(lines) + "\n"
    lines += ["", "Hand grading: `hand_grading.csv`, shuffled, no source names (column `grade`: 1 / 0.5 / 0); the key"
              " `hand_grading_key.json` is for `score` only. Accuracy on decided = (auto right + hand grades) / decided."]
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------- run
def _named(pairs: list[str], what: str) -> dict[str, Path]:
    out = {}
    for p in pairs:
        if "=" not in p:
            raise SystemExit(f"--{what} wants name=path, got {p!r}")
        name, path = p.split("=", 1)
        if name in out:
            raise SystemExit(f"--{what} {name!r} given twice")
        out[name] = Path(path)
    return out


def sha256_path(path: Path) -> str:
    h = hashlib.sha256()
    files = sorted(path.rglob("*.json")) if path.is_dir() else [path]
    for f in files:
        h.update(f.name.encode())
        h.update(f.read_bytes())
    return h.hexdigest()


def run(scene_paths: dict[str, Path], program_paths: dict[str, Path], profile: str = DEFAULT_PROFILE,
        label: str = "run", out_dir: Path = OUT, questions: list[dict] | None = None, engine=None,
        reuse: Path | list[Path] | None = None) -> Path:
    from app.api.profiles import PROFILES
    from vqa.pipeline import PipelineConfig
    cfg = PipelineConfig(**PROFILES[profile], answer_fallback=False)
    if engine is None:
        from vqa.reasoning.engine import Engine
        engine = Engine(reading_policy=cfg.reading_policy, unread_plates=cfg.unread_plates)
    qs = questions if questions is not None else load_questions()
    by_id = {q["id"]: q for q in qs}
    scenes = {n: load_scenes(p) for n, p in scene_paths.items()}
    programs = {n: load_programs(p) for n, p in program_paths.items()}
    records = []
    for sn, sc_map in scenes.items():
        for pn, pr_map in programs.items():
            for q in qs:
                query, status, perrs = to_query(pr_map.get(q["id"]), engine)
                a = answer_one(engine, cfg, sc_map.get(q["image_id"]), query, status, q["question"])
                a.update(id=q["id"], image_id=q["image_id"], scenes=sn, programs=pn, program_status=status, program_errors=perrs,
                         auto_grade=auto_grade(q.get("answer"), a["text"]) if a["decided"] else None)
                records.append(a)
    made = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    run_dir = Path(out_dir) / f"{made}-{label}"
    run_dir.mkdir(parents=True, exist_ok=True)
    meta = {"made": made, "profile": profile, "questions": len(qs),
            "scenes": {n: {"path": str(p), "sha256": sha256_path(p), "images": len(scenes[n])} for n, p in scene_paths.items()},
            "programs": {n: {"path": str(p), "sha256": sha256_path(p), "programs": len(programs[n])} for n, p in program_paths.items()}}
    summary = summarize(records)
    (run_dir / "answers.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False, default=str) + "\n" for r in records),
                                           encoding="utf-8")
    (run_dir / "summary.json").write_text(json.dumps({**meta, "summary": summary}, ensure_ascii=False, indent=1), encoding="utf-8")
    seed = int(hashlib.sha256(made.encode()).hexdigest()[:8], 16)
    sheet, todo = "hand_grading", records
    if reuse is not None:
        reuse = [Path(reuse)] if isinstance(reuse, (str, Path)) else [Path(x) for x in reuse]
        old, source = merged_grades(reuse)
        kept = [{**g, "from": source[(g["id"], g["text"])]} for g in reused_grades(records, old, "")]
        done = {(g["id"], g["text"]) for g in kept}
        (run_dir / "reused_grades.json").write_text(json.dumps(
            {"from": ", ".join(map(str, reuse)), "rule": "same question id and exactly the same answer text", "grades": kept},
            ensure_ascii=False, indent=1), encoding="utf-8")
        sheet, todo = "hand_grading_new", [r for r in records if (r["id"], r["text"]) not in done]
        print(f"reused grades: {len(kept)}")
    rows, key_map = hand_rows(todo, by_id, seed)
    with (run_dir / f"{sheet}.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=SHEET_FIELDS)
        w.writeheader()
        w.writerows(rows)
    (run_dir / f"{sheet}_key.json").write_text(json.dumps({"seed": seed, "rows": key_map}, ensure_ascii=False, indent=1),
                                               encoding="utf-8")
    print(f"{sheet}.csv: {len(rows)} rows to grade")
    n_reused = len(kept) if reuse is not None else None
    if reuse is not None:
        meta["reuse_grades"] = ", ".join(map(str, reuse))
    (run_dir / "report.md").write_text(report_md(summary, meta, n_reused), encoding="utf-8")
    print(report_md(summary, meta, n_reused))
    print(f"-> {run_dir}")
    return run_dir


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--scenes", action="append", required=True, help="name=path (repeat)")
    r.add_argument("--programs", action="append", required=True, help="name=path (repeat)")
    r.add_argument("--profile", default=DEFAULT_PROFILE)
    r.add_argument("--label", default="run")
    r.add_argument("--reuse-grades", action="append",
                   help="a graded run folder (repeat for several): its grades are reused for identical answers")
    c = sub.add_parser("check-programs", help="ids against train_dev, wire.py and validator; nothing fixed")
    c.add_argument("path")
    t = sub.add_parser("strip-plates", help="copy a scene folder without any sign plates")
    t.add_argument("src")
    t.add_argument("dst")
    g = sub.add_parser("score", help="combine the filled hand_grading.csv with the automatic grades")
    g.add_argument("run_dir")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    if args.cmd == "run":
        run(_named(args.scenes, "scenes"), _named(args.programs, "programs"), args.profile, args.label,
            reuse=[Path(x) for x in args.reuse_grades] if args.reuse_grades else None)
    elif args.cmd == "check-programs":
        from vqa.reasoning.engine import Engine
        print(json.dumps(check_programs(Path(args.path), load_questions(), Engine()), ensure_ascii=False, indent=1))
    elif args.cmd == "strip-plates":
        print(json.dumps(strip_plates(Path(args.src), Path(args.dst))))
    else:
        print(json.dumps(score(Path(args.run_dir)), ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
