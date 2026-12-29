"""The perception comparison on train_dev: B-YOLO against B-Qwen (owner, 2026-12-02;
docs/plans/committee-review-3.md part 5). Eval code only; not inference code.

Only the perception differs between the two systems:

- `system_b_yolo` (B-YOLO): YOLO's class is every sign's code; the local vision model (reader v2)
  reads the number on each sign and the plates below it.
- `system_b_qwen` (B-Qwen): the local vision model reads the whole photo and its guide boards, with
  no YOLO backup.

Everything after perception is the same: each question is parsed **once** (`parse`) and both systems
run on those stored programs, with the same rules, the same writer and the answer fallback off.
train_dev may be read question by question; records go to the gitignored `eval/runs/perception/`.

    .venv/bin/python eval/compare_perception.py reader-check
    .venv/bin/python eval/compare_perception.py parse
    .venv/bin/python eval/compare_perception.py run --system system_b_yolo
    .venv/bin/python eval/compare_perception.py run --system system_b_qwen
    .venv/bin/python eval/compare_perception.py run --system claude_scenes   # plan part 7: Claude's stored scenes
    .venv/bin/python eval/compare_perception.py run --system system_b_ft     # B-Qwen with the fine-tuned parser
    .venv/bin/python eval/compare_perception.py estimate --runs RUN_A RUN_B
    .venv/bin/python eval/compare_perception.py judge --runs RUN_A RUN_B --max-spend 1
    .venv/bin/python eval/compare_perception.py report --runs RUN_A RUN_B

The GPU check of the system switch (owner, 2026-12-06; plan part 10): the B systems on the RAG
service's shared 27B (`/llm/v1`, one slot, build b11624) against the stored runs above (own server,
build b12900, three slots). Not a measurement and nothing is graded: it reports agreement.

    .venv/bin/python eval/compare_perception.py parse-check --limit 20
    .venv/bin/python eval/compare_perception.py run --system system_b_qwen --cache-dir cache/scenes/gpu_check --threads 1
    .venv/bin/python eval/compare_perception.py agree --runs NEW_RUN STORED_RUN

`reader-check` runs B-YOLO's perception alone on the reader's development photos
(`data/splits/reader_dev.json`, train images apart from train_dev) and writes each scene for a look by
eye; reader v2's prompt is fixed there, before train_dev. `reader-check`, `parse` and `run` make no Claude call (every model is local, `VQA_LOCAL_*`). `judge` grades the
decided Natural QA answers with the Claude judge (`eval/judge.py`, the private runs' judge), behind
the spend guard; Yes/No answers are graded by mapping, for free. An answer text graded once is not
graded again, so a question both systems answer alike costs one call.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import random
import sys
import threading
import time
import uuid
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eval import e2e_dev as ed  # noqa: E402
from eval import e2e_eval as ee  # noqa: E402
from eval import freeze  # noqa: E402
from eval.report import wilson_ci  # noqa: E402

OUT = ROOT / "eval" / "runs" / "perception"
PROGRAMS = OUT / "programs.jsonl"
SCENE_CACHE = ROOT / "cache" / "scenes" / "system_b_dev"
SYSTEMS = ("system_b_yolo", "system_b_qwen", "claude_scenes", "system_b_ft", "qwen_signs")
# claude_scenes (plan part 7, owner 2026-12-05): B-Qwen's pipeline with System A's own train_dev scenes, as
# stored in its v18 dev run, in place of perception: Claude's perception with the 27B's parses and writer.
CLAUDE_SCENES = ROOT / "eval" / "runs" / "e2e" / "dev_reparse_v18_916b52fcedf2.jsonl"
PROFILE_OF = {"system_b_yolo": "system_b_yolo", "system_b_qwen": "system_b_qwen", "claude_scenes": "system_b_qwen",
              "system_b_ft": "system_b_ft", "qwen_signs": "system_b_qwen"}
# qwen_signs (docs/plans/finetune-perception-joined.md): B-Qwen's cached scenes with the fine-tuned 9B's sign names (`names`).
# docs/plans/finetune-parser.md, part 6: B-Qwen with the fine-tuned parser. It parses each question itself,
# through the whole pipeline, unless a programs file it parsed earlier is named (one model on the GPU at a
# time). With the default scene cache its photos are read as B-Qwen's were.
LIVE_PARSER = frozenset({"system_b_ft"})
DECIDED = ("yes", "no", "value")


class NoClaude:
    """An SDK that refuses every Claude call: parse and run are local only."""

    def __init__(self):
        self.messages = self

    def create(self, **kw):
        raise AssertionError("a Claude call in a local-only step")

    def count_tokens(self, **kw):
        raise AssertionError("a Claude call in a local-only step")


class StoredParser:
    """Returns the stored parse of a question, so every system runs the same program."""

    def __init__(self, programs: dict[str, dict]):
        self.by_question = {p["question"]: p for p in programs.values()}

    def parse(self, question: str):
        from vqa.parsing.claude_parser import ParseResult
        from vqa.schemas import QueryProgram

        p = self.by_question.get(question)
        if p is None:
            raise KeyError(f"no stored program for {question[:60]!r}")
        query = QueryProgram.model_validate(p["query"]) if p.get("query") is not None else None
        return ParseResult(status=p["status"], query=query, errors=list(p.get("errors") or []),
                           attempts=p.get("attempts", 0))


_PROLOG = threading.Lock()


def serialize_prolog(pipe) -> None:
    """Run every engine call of `pipe` (its answers and the parser's dry runs) under one lock.

    janus keeps one Prolog per process and a scene's facts are global in it, so two questions
    answered at once in threads could mix their scenes (the API locks the same way, app/api/runner.py).
    Before 2026-12-06 this script had no lock: the 2 December train_dev runs (3 threads) each have one
    answer that a one-at-a-time replay on their own code does not give (docs/status.md)."""
    engines = {id(e): e for e in (getattr(pipe, "engine", None), getattr(getattr(pipe, "parser", None), "engine", None))
               if e is not None}
    for eng in engines.values():
        if getattr(eng.answer, "_prolog_locked", False):
            continue
        answer = eng.answer

        def locked(*a, _answer=answer, **kw):
            with _PROLOG:
                return _answer(*a, **kw)
        locked._prolog_locked = True
        eng.answer = locked


def _pipeline(system: str, *, sdk=None, cache_dir: Path | None = None):
    from app.api.profiles import PROFILES
    from vqa.pipeline import Pipeline, PipelineConfig

    cfg = PipelineConfig(**{**PROFILES[PROFILE_OF[system]], "cache_dir": cache_dir or SCENE_CACHE,
                            "answer_fallback": False})
    pipe = Pipeline(cfg, sdk=sdk or NoClaude())
    serialize_prolog(pipe)
    return pipe


def _jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def load_programs(path: Path = PROGRAMS) -> dict[str, dict]:
    rows = _jsonl(path)
    return {r["id"]: r for r in rows[1:]}


# ---------------------------------------------------------------- reader check (development photos)

READER_DEV = ROOT / "data" / "splits" / "reader_dev.json"


def reader_check(*, out_dir: Path = OUT, ids: list[str] | None = None, sdk=None, image_path=None) -> Path:
    """B-YOLO's perception on the reader's development photos: detections, numbers and plates per sign."""
    from eval import gold_signs as gs

    ids = ids if ids is not None else json.loads(READER_DEV.read_text(encoding="utf-8"))["images"]
    pipe = _pipeline("system_b_yolo", sdk=sdk)
    image_path = image_path or (lambda i: gs.image_path(i, "train"))
    recs = []
    for i in ids:
        res, info = pipe._perceive(image_path(i))
        recs.append({"image_id": i, "detections": info.get("detections"), "reader": info.get("reader"),
                     "signs": [s.model_dump(mode="json", exclude_none=True, exclude_defaults=True)
                               for s in (res.scene.signs if res.scene else [])]})
    out = out_dir / f"reader_check_{uuid.uuid4().hex[:12]}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in recs), encoding="utf-8")
    print(f"{len(recs)} photos, {sum(len(r['signs']) for r in recs)} signs, "
          f"{sum(len(s.get('plates', [])) for r in recs for s in r['signs'])} plates -> {out}")
    return out


# ---------------------------------------------------------------- parse (once)

def parse(*, out: Path = PROGRAMS, questions: list[dict] | None = None, sdk=None, threads: int = 3,
          git=freeze.git_state, system: str = "system_b_yolo") -> Path:
    """Parse every train_dev question once with the profiles' local parser (parser v18 on the 27B), or with
    the fine-tuned parser (`system_b_ft`, to its own file)."""
    if system in LIVE_PARSER and out == PROGRAMS:
        raise SystemExit(f"{system} has its own parser: name another file with --programs")
    if out.exists():
        raise SystemExit(f"{out} exists: the programs are parsed once, and both systems use them")
    qs = questions if questions is not None else ed.load_questions(with_answers=False)
    pipe = _pipeline(system, sdk=sdk)
    from vqa.parsing.claude_parser import ClaudeParser   # noqa: F401  (the profile's own parser)

    def one(q):
        t = time.monotonic()
        r = pipe.parser.parse(q["question"])
        return {"id": q["id"], "question": q["question"], "status": r.status, "attempts": r.attempts,
                "errors": r.errors, "seconds": round(time.monotonic() - t, 1),
                "query": r.query.model_dump(mode="json", by_alias=True) if r.query is not None else None}

    with ThreadPoolExecutor(threads) as ex:
        recs = list(ex.map(one, qs))
    c = pipe.config
    head = {"what": "train_dev programs for the perception comparison (committee-review-3 part 5)",
            "parser_version": c.parser_version, "parser_model": getattr(pipe.parser.llm, "model", c.parser_model),
            "git": git()["commit"], "created": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
            "status": dict(Counter(r["status"] for r in recs))}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in [head, *recs]), encoding="utf-8")
    print(f"{len(recs)} questions parsed: {head['status']} -> {out}")
    return out


def parse_check(*, limit: int = 20, programs: Path = PROGRAMS, out_dir: Path = OUT,
                questions: list[dict] | None = None, sdk=None, threads: int = 1) -> dict[str, Any]:
    """Parse the first `limit` train_dev questions again with the configured local server and compare
    them with the stored programs. Writes nothing to `programs`; the records go to their own file."""
    stored = load_programs(programs)
    qs = (questions if questions is not None else ed.load_questions(with_answers=False))[:limit]
    pipe = _pipeline("system_b_qwen", sdk=sdk)

    def one(q):
        t = time.monotonic()
        try:
            r = pipe.parser.parse(q["question"])
            new = {"status": r.status, "attempts": r.attempts, "errors": r.errors,
                   "query": r.query.model_dump(mode="json", by_alias=True) if r.query is not None else None}
        except Exception as e:      # a context overflow or a server error is the finding
            new = {"status": "error", "attempts": 0, "errors": [f"{type(e).__name__}: {e}"], "query": None}
        old = stored.get(q["id"]) or {}
        return {"id": q["id"], **new, "seconds": round(time.monotonic() - t, 1),
                "same_status": new["status"] == old.get("status"),
                "same_program": new["query"] == old.get("query")}

    with ThreadPoolExecutor(threads) as ex:
        recs = list(ex.map(one, qs))
    rep = {"questions": len(recs), "same_status": sum(r["same_status"] for r in recs),
           "same_program": sum(r["same_program"] for r in recs),
           "errors": [r["id"] for r in recs if r["status"] == "error"],
           "different": [r["id"] for r in recs if not r["same_program"] and r["status"] != "error"],
           "seconds_median": _median([r["seconds"] for r in recs]),
           "parser_model": getattr(pipe.parser.llm, "model", pipe.config.parser_model)}
    out = out_dir / f"parse_check_{uuid.uuid4().hex[:12]}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in [rep, *recs]), encoding="utf-8")
    print(json.dumps(rep, ensure_ascii=False, indent=1), f"-> {out}", sep="\n")
    return rep


def _median(xs: list[float]) -> float | None:
    xs = sorted(x for x in xs if x is not None)
    if not xs:
        return None
    m = len(xs) // 2
    return xs[m] if len(xs) % 2 else round((xs[m - 1] + xs[m]) / 2, 1)


# ---------------------------------------------------------------- run one system

def record(q: dict, a, seconds: float, scene: Any = None) -> dict[str, Any]:
    tr = a.trace or {}
    per = tr.get("perception") or {}
    return {"id": q["id"], "image_id": q["image_id"], "question_type": q["question_type"],
            "question": q["question"], "text": a.text, "verdict": a.verdict, "answered_by": a.answered_by,
            "decided": a.answered_by == "rules" and a.verdict in DECIDED,
            "trigger": (tr.get("fallback") or {}).get("trigger"),
            "program": (tr.get("parser") or {}).get("program"),
            "perception": {k: per.get(k) for k in ("backend", "ok", "error", "detections", "reader", "plates",
                                                   "vlm", "guide", "yolo_backup") if k in per},
            "scene": scene,
            "scope": tr.get("scope"), "seconds": round(seconds, 1)}


def stored_claude_scenes(path: Path = CLAUDE_SCENES) -> dict[str, dict]:
    """System A's scene for each train_dev image, as its v18 dev run answered from (model outputs)."""
    out: dict[str, dict] = {}
    for r in _jsonl(Path(path))[1:]:
        if r.get("scene"):
            out.setdefault(r["image_id"], r["scene"])
    return out


def use_stored_scenes(pipe, scenes: dict[str, dict], image_path) -> None:
    """Perception becomes a lookup of the stored scene; a photo with none stops the answer."""
    import hashlib

    from vqa.perception.scene import PerceptionResult
    from vqa.schemas import SceneGraph

    def lookup(path, **kw):
        image_id = Path(path).stem
        if image_id not in scenes:
            raise KeyError(f"no stored Claude scene for {image_id}")
        res = PerceptionResult(scene=SceneGraph.model_validate(scenes[image_id]),
                               image_sha256=hashlib.sha256(Path(path).read_bytes()).hexdigest(),
                               model="claude (stored)", effort=None, prompt_id=f"stored:{CLAUDE_SCENES.stem}")
        return res, {"ok": True, "error": None, "cache_hit": True, "image_sha256": res.image_sha256,
                     "prompt_id": res.prompt_id, "scene_id": res.scene.scene_id, "cost_usd": 0.0,
                     "backend": "stored_claude_scenes"}

    pipe._perceive = lookup


def use_sign_names(pipe, path: Path, qs: list[dict], reader: dict | None = None) -> None:
    """Every scene gets the fine-tuned 9B's sign names (vqa/perception/sign_names.py)."""
    from eval.finetune import sign_photos as sp
    from vqa.perception.sign_names import join

    reader = reader or sp.reader_id()
    named, listed, perceive = sp.names(path, {q["image_id"] for q in qs}, reader), set(reader["listed"]), pipe._perceive

    def joined(photo, **kw):
        res, info = perceive(photo, **kw)
        if res.ok and res.scene is not None:
            res.scene, info["sign_names"] = join(res.scene, named[Path(photo).stem], listed, pipe.engine.catalog)
        return res, info

    pipe._perceive = joined


def _parser_of(system: str) -> tuple[str, str]:
    from app.api.profiles import PROFILES

    p = PROFILES[PROFILE_OF[system]]
    return p["parser_model"], p["parser_version"]


def run(system: str, *, programs: Path | None = None, out_dir: Path = OUT, questions: list[dict] | None = None,
        sdk=None, image_path=None, threads: int = 3, git=freeze.git_state, cache_dir: Path | None = None,
        claude_scenes: Path = CLAUDE_SCENES, names: Path | None = None, reader: dict | None = None) -> Path:
    if system not in SYSTEMS:
        raise SystemExit(f"--system must be one of {SYSTEMS}")
    g = git()
    if not g["clean"]:
        raise SystemExit("the git working tree is not clean: commit first, so the run records its code:\n  "
                         + "\n  ".join(g["dirty"]))
    live = system in LIVE_PARSER and programs is None      # with a programs file: one model on the GPU at a time
    programs = programs or PROGRAMS
    if system in LIVE_PARSER and not live:
        want, got = _parser_of(system), _jsonl(programs)[0]
        if (got.get("parser_model"), got.get("parser_version")) != want:
            raise SystemExit(f"{programs} was not parsed by {system}'s parser {want}")
    progs = {} if live else load_programs(programs)
    qs = questions if questions is not None else ed.load_questions(with_answers=False)
    if not live and (missing := [q["id"] for q in qs if q["id"] not in progs]):
        raise SystemExit(f"{len(missing)} questions have no stored program: run parse first")
    pipe = _pipeline(system, sdk=sdk, cache_dir=cache_dir)
    if not live:
        pipe.parser = StoredParser(progs)
    parser_model = getattr(pipe.parser.llm, "model", None) if live else None
    image_path = image_path or ed.ev.image_file
    if system == "claude_scenes":
        use_stored_scenes(pipe, stored_claude_scenes(claude_scenes), image_path)
    if (system == "qwen_signs") != (names is not None):
        raise SystemExit("qwen_signs needs the 9B's sign names, and only it takes them (--names)")
    if names is not None:
        use_sign_names(pipe, names, qs, reader)
    scenes: dict[str, Any] = {}                 # the scene each photo was answered from, for the report
    perceive = pipe._perceive

    def keep_scene(path, **kw):
        res, info = perceive(path, **kw)
        scenes[str(path)] = res.scene.model_dump(mode="json", exclude_none=True) if res.scene is not None else None
        return res, info

    pipe._perceive = keep_scene

    def one(q):
        t = time.monotonic()
        try:
            a = pipe.answer(image_path(q["image_id"]), q["question"])
        except Exception as e:      # recorded, never retried: the run is what it is
            return {"id": q["id"], "image_id": q["image_id"], "question_type": q["question_type"],
                    "question": q["question"], "decided": False, "trigger": "error",
                    "error": f"{type(e).__name__}: {e}", "seconds": round(time.monotonic() - t, 1)}
        return record(q, a, time.monotonic() - t, scenes.get(str(image_path(q["image_id"]))))

    t0 = time.monotonic()
    with ThreadPoolExecutor(threads) as ex:
        recs = list(ex.map(one, qs))
    run_id = uuid.uuid4().hex[:12]
    c = pipe.config
    head = {"what": f"perception comparison on train_dev: {system}", "system": system, "run_id": run_id,
            "git": g["commit"], "programs": f"parsed live by {parser_model}" if live
            else str(programs.relative_to(ROOT)) if programs.is_relative_to(ROOT) else str(programs),
            "created": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
            "config": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(c).items()},
            "vision_model": getattr(pipe._vision_client, "model", c.vision_model),
            "writer_model": getattr(pipe.writer.llm, "model", c.writer_model),
            "minutes": round((time.monotonic() - t0) / 60, 1)}
    out = out_dir / f"{system}_{run_id}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps(x, ensure_ascii=False, default=str) + "\n" for x in [head, *recs]),
                   encoding="utf-8")
    print(f"{system}: {sum(r['decided'] for r in recs)} / {len(recs)} decided, "
          f"{sum('error' in r for r in recs)} errors -> {out}")
    return out


# ---------------------------------------------------------------- agreement (the GPU check)

def _codes(rec: dict) -> list[str] | None:
    scene = rec.get("scene")
    return sorted(s.get("code", "?") for s in scene.get("signs") or []) if isinstance(scene, dict) else None


def agree(new: Path, old: Path) -> dict[str, Any]:
    """Per question, whether a new run decided, answered and read the photo as a stored run did."""
    a = {r["id"]: r for r in _jsonl(Path(new))[1:]}
    b = {r["id"]: r for r in _jsonl(Path(old))[1:]}
    ids = [i for i in b if i in a]
    rows = []
    for i in ids:
        x, y = a[i], b[i]
        rows.append({"id": i, "same_decided": x.get("decided") == y.get("decided"),
                     "same_verdict": x.get("verdict") == y.get("verdict"),
                     "same_text": (x.get("text") or "").strip() == (y.get("text") or "").strip(),
                     "same_signs": _codes(x) == _codes(y),
                     "new": x.get("verdict") or x.get("trigger"), "old": y.get("verdict") or y.get("trigger")})
    n = len(rows)
    rep = {"new": str(new), "old": str(old), "questions": n, "missing_in_new": sorted(set(b) - set(a)),
           **{k: sum(r[k] for r in rows) for k in ("same_decided", "same_verdict", "same_text", "same_signs")},
           "decided": {"new": sum(bool(a[i].get("decided")) for i in ids),
                       "old": sum(bool(b[i].get("decided")) for i in ids)},
           "errors_new": sum("error" in a[i] for i in ids),
           "seconds_median": {"new": _median([a[i].get("seconds") for i in ids]),
                              "old": _median([b[i].get("seconds") for i in ids])},
           "verdict_changes": [f"{r['id']}: {r['old']} -> {r['new']}" for r in rows if not r["same_verdict"]]}
    print(json.dumps(rep, ensure_ascii=False, indent=1))
    return rep


# ---------------------------------------------------------------- grading

def _to_judge(runs: list[Path], grades: dict) -> list[tuple[str, str]]:
    """(question id, answer text) of the decided Natural QA answers not graded yet, once each."""
    need = []
    for path in runs:
        for r in _jsonl(path)[1:]:
            key = (r["id"], (r.get("text") or "").strip())
            if r["decided"] and r["question_type"] != "Yes/No" and key not in grades and key not in need:
                need.append(key)
    return need


def grades_file(out_dir: Path = OUT) -> Path:
    return out_dir / "grades.jsonl"


def load_grades(path: Path) -> dict[tuple[str, str], dict]:
    return {(g["id"], g["text"]): g for g in _jsonl(path)} if path.exists() else {}


def estimate(runs: list[Path], *, out_dir: Path = OUT, per_call: float | None = None) -> dict[str, Any]:
    from vqa.llm.spend import log_path

    need = _to_judge(runs, load_grades(grades_file(out_dir)))
    if per_call is None:
        rows = [json.loads(x) for x in log_path().read_text(encoding="utf-8").splitlines() if x.strip()] \
            if log_path().exists() else []
        costs = [c["cost_usd"] for c in rows if c.get("purpose") == "judge" and c.get("cost_usd")]
        per_call = sum(costs[-200:]) / len(costs[-200:]) if costs else 0.01
    est = {"answers_to_judge": len(need), "usd_per_call": round(per_call, 4),
           "estimate_usd": round(len(need) * per_call * 1.2, 2)}   # 20% for retries
    print(json.dumps(est))
    return est


def judge(runs: list[Path], max_spend: float, *, out_dir: Path = OUT, judge_obj=None) -> Path:
    from eval.judge import Judge
    from vqa.llm.spend import SpendGuard

    path = grades_file(out_dir)
    grades = load_grades(path)
    need = _to_judge(runs, grades)
    qs = {q["id"]: q for q in ed.load_questions()}
    j = judge_obj or Judge(guard=SpendGuard(max_spend))
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        for qid, text in need:
            q = qs[qid]
            v = j.grade(q["question"], q["answer"], text)
            row = {"id": qid, "text": text, "label": v.label, "score": v.score, "strict": v.strict,
                   "reason": v.reason, "cost_usd": v.cost_usd}
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()
    print(f"{len(need)} answers graded -> {path}")
    return path


def graded(path: Path, *, out_dir: Path = OUT, questions: dict | None = None) -> list[dict]:
    """A run's records with `correct` / `strict`: Yes/No by mapping, Natural QA from the grades;
    an undecided question counts as wrong."""
    qs = questions or {q["id"]: q for q in ed.load_questions()}
    grades = load_grades(grades_file(out_dir))
    out = []
    for r in _jsonl(path)[1:]:
        r = dict(r)
        if not r["decided"]:
            r["correct"] = r["strict"] = 0.0
        elif r["question_type"] == "Yes/No":
            g = ee.grade(qs[r["id"]], r["text"], None)
            r["correct"], r["strict"] = g["correct"], g["strict"]
        else:
            g = grades.get((r["id"], (r.get("text") or "").strip()))
            r["correct"] = g["score"] if g else None
            r["strict"] = g["strict"] if g else None
            r["judge_label"] = g["label"] if g else None
        out.append(r)
    return out


# ---------------------------------------------------------------- report

def figures(recs: list[dict]) -> dict[str, Any]:
    n = len(recs)
    dec = [r for r in recs if r["decided"]]
    ungraded = [r["id"] for r in dec if r.get("correct") is None]
    right = sum(r["correct"] or 0 for r in dec)
    return {"questions": n, "decided": len(dec), "ungraded": ungraded,
            "decided_share": len(dec) / n, "decided_ci95": list(wilson_ci(len(dec), n)),
            "right_on_decided": right / len(dec) if dec else None,
            "overall": right / n, "overall_ci95": list(wilson_ci(right, n)),
            "not_decided_by_cause": dict(Counter(r.get("trigger") or r.get("answered_by") for r in recs
                                                 if not r["decided"])),
            "seconds_per_question": sum(r.get("seconds") or 0 for r in recs) / n}


def paired(a: list[dict], b: list[dict], *, draws: int = 10000, seed: int = 20261202) -> dict[str, Any]:
    """b minus a, question by question: who wins where, and a bootstrap 95% interval of the
    difference in overall."""
    A, B = {r["id"]: r["correct"] or 0 for r in a}, {r["id"]: r["correct"] or 0 for r in b}
    ids = sorted(A)
    diffs = [B[i] - A[i] for i in ids]
    rng = random.Random(seed)
    boots = sorted(sum(rng.choice(diffs) for _ in ids) / len(ids) for _ in range(draws))
    return {"overall_difference": sum(diffs) / len(ids),
            "difference_ci95": [boots[int(0.025 * draws)], boots[int(0.975 * draws) - 1]],
            "b_better": [i for i in ids if B[i] > A[i]], "a_better": [i for i in ids if A[i] > B[i]],
            "same": sum(A[i] == B[i] for i in ids)}


def report(runs: list[Path], *, out_dir: Path = OUT) -> dict[str, Any]:
    heads = {_jsonl(p)[0]["system"]: p for p in runs}
    if len(heads) != len(runs) or not {"system_b_yolo", "system_b_qwen"} <= set(heads) <= set(SYSTEMS):
        raise SystemExit("report takes one run each of B-YOLO and B-Qwen, and optionally claude_scenes (part 7)")
    qs = {q["id"]: q for q in ed.load_questions()}
    y, q = graded(heads["system_b_yolo"], out_dir=out_dir, questions=qs), \
        graded(heads["system_b_qwen"], out_dir=out_dir, questions=qs)
    rep = {"system_b_yolo": figures(y), "system_b_qwen": figures(q),
           "qwen_minus_yolo": paired(y, q), "runs": {k: str(v) for k, v in heads.items()}}
    if "claude_scenes" in heads:
        c = graded(heads["claude_scenes"], out_dir=out_dir, questions=qs)
        rep.update(claude_scenes=figures(c), claude_scenes_minus_qwen=paired(q, c))
    print(json.dumps(rep, indent=1, ensure_ascii=False))
    return rep


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("cmd", choices=["reader-check", "parse", "parse-check", "run", "agree", "estimate",
                                        "judge", "report"])
    ap.add_argument("--system", choices=SYSTEMS)
    ap.add_argument("--runs", nargs="+", type=Path, default=[])
    ap.add_argument("--max-spend", type=float)
    ap.add_argument("--threads", type=int, default=3)
    ap.add_argument("--cache-dir", type=Path, help="run: a fresh scene cache, so every photo is read again")
    ap.add_argument("--programs", type=Path, help="parse / run system_b_ft: its own programs file, so the 9B and "
                                                  "the 27B need not be served together")
    ap.add_argument("--names", type=Path, help="run qwen_signs: the 9B's sign names for the train_dev photos")
    ap.add_argument("--limit", type=int, default=20, help="parse-check: how many train_dev questions")
    a = ap.parse_args()
    if a.cmd == "reader-check":
        reader_check()
    elif a.cmd == "parse":
        parse(threads=a.threads, system=a.system or "system_b_yolo",
              out=a.programs.resolve() if a.programs else PROGRAMS)
    elif a.cmd == "run":
        if not a.system:
            raise SystemExit("run needs --system")
        run(a.system, threads=a.threads, programs=a.programs.resolve() if a.programs else None,
            cache_dir=a.cache_dir.resolve() if a.cache_dir else None, names=a.names)
    elif a.cmd == "parse-check":
        parse_check(limit=a.limit)
    elif a.cmd == "agree":
        if len(a.runs) != 2:
            raise SystemExit("agree needs --runs NEW_RUN STORED_RUN")
        agree(*a.runs)
    elif a.cmd == "estimate":
        estimate(a.runs)
    elif a.cmd == "judge":
        if a.max_spend is None:
            raise SystemExit("judge needs --max-spend (the owner approves the estimate first)")
        judge(a.runs, a.max_spend)
    else:
        report(a.runs)


if __name__ == "__main__":
    main()
