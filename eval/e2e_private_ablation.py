"""The ablation on the private test (owner, 2026-12-05; docs/plans/committee-review-3.md part 7). Aggregate only.

One table, one change per step, on the 146 private questions with the Claude Opus judge:

    row      perception                                   parser + writer
    yolo     B-YOLO: YOLO + the 27B reading numbers/plates  the 27B (stored parses, live writer)
    qwen     B-Qwen: the 27B's stored whole-photo scenes    the 27B (stored parses, live writer)
    claude   System A run 1's stored Claude scenes          the 27B (stored parses, live writer)
    a        System A run 1 as answered (stored answers, graded again)

Rows yolo, qwen and claude run the same programs: the 27B's parses stored by System B v2's private
run 1 (`B2_RUN`). Row qwen reads that run's stored vision-model scenes and row claude System A's
run 1 scenes (`A_RUN`), both from copies of their scene caches with a client that refuses every
perception call, so neither reads a photo again; row claude makes no Claude call. Row yolo reads
the photos live (YOLO on this machine, the 27B reader on the GPU server). Row a calls no model but
the judge.

It is scoring code like `eval/e2e_private.py` and `eval/e2e_private_system_b.py`, whose loading,
grading, owner sheet and aggregate it reuses. The two source replay folders are read here only, in
memory, and only their model outputs (parses, scenes, answer texts); their owner sheets are never
opened. The private answers are read only to grade. Per-question grades go only to the owner sheet
and to `paired_grades.jsonl` in the row's gitignored replay folder (id, grade, decided: no question
text, gold or answer), which only `report` reads, to pair the rows; nothing per question is printed.

**Guards**, before the sentinel: a clean tree, `--confirm-frozen` against `eval/frozen_ablation.json`
(both profiles, every prompt id, the engine code, the YOLO weights, the local model, row claude's
perception prompts, and the sha256 of both source runs' records), the row's sentinel absent, the
source records complete (a stored parse for every question; a stored scene for every photo in rows
qwen and claude), the local server serving the model (rows yolo, qwen, claude), git ignoring the
replay folder. Each row runs once; the sentinel is written before the first call.

    .venv/bin/python eval/e2e_private_ablation.py preflight            # counts only, no call
    .venv/bin/python eval/e2e_private_ablation.py estimate
    .venv/bin/python eval/e2e_private_ablation.py freeze                # once, on the GPU session
    .venv/bin/python eval/e2e_private_ablation.py run --row claude --confirm-frozen --max-spend 0.6
    .venv/bin/python eval/e2e_private_ablation.py run --row qwen --confirm-frozen --max-spend 0.6
    .venv/bin/python eval/e2e_private_ablation.py run --row yolo --confirm-frozen --max-spend 0.6
    .venv/bin/python eval/e2e_private_ablation.py run --row a --confirm-frozen --max-spend 0.6
    .venv/bin/python eval/e2e_private_ablation.py report
"""

from __future__ import annotations

import argparse
import copy
import datetime as dt
import hashlib
import json
import random
import shutil
import sys
import uuid
from collections import Counter
from pathlib import Path
from typing import Any, Callable

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eval import e2e_eval as ee  # noqa: E402
from eval import e2e_private as ep  # noqa: E402
from eval import freeze  # noqa: E402
from eval.compare_perception import NoClaude  # noqa: E402

ROWS = ("yolo", "qwen", "claude", "a")
ORDER = ("yolo", "qwen", "claude", "a")                         # the table's order
STEPS = (("yolo", "qwen"), ("qwen", "claude"), ("claude", "a"))  # the paired steps
PROFILE = {"yolo": "system_b_yolo", "qwen": "system_b_qwen", "claude": "system_b_qwen"}
LABEL = {"yolo": "B-YOLO (YOLO perception, 27B parser and writer)",
         "qwen": "B-Qwen (27B perception, 27B parser and writer)",
         "claude": "Claude perception (System A run 1's scenes), 27B parser and writer",
         "a": "System A run 1 (Claude perception, parser and writer), graded again"}
B2_RUN = "system-b2-f5d2fdda3b4c"     # System B v2, private run 1: the 27B's parses and scenes
A_RUN = "a51605785ace"                # System A, private run 1: Claude's scenes and answers
FROZEN = freeze.FROZEN_ABLATION
SENTINEL_DIR = ROOT / "eval"
OUT = ep.OUT
REPLAY = ep.REPLAY
RUN_PREFIX = "ablation-"
AGGREGATE_PREFIX = "private_ablation_aggregate_"
REPORT_PREFIX = "private_ablation_report_"
GRADES = "paired_grades.jsonl"
JUDGE_PER_ANSWER = ep.RATES_47["judge_per_answer"]
BOOTSTRAP = 10_000
SEED = 20261205


def sentinel_for(row: str, folder: Path = SENTINEL_DIR) -> Path:
    return Path(folder) / f"private_ablation_{row}_ran.json"


def owner_sheet(row: str) -> str:
    return f"owner_grading_ablation_{row}.csv"


# ---------------------------------------------------------------- the stored source runs (code only)

def source_records(run: str, replay_root: Path = REPLAY) -> dict[str, dict]:
    """A source run's records by question id: model outputs only (records.jsonl holds no gold)."""
    path = Path(replay_root) / run / "records.jsonl"
    if not path.exists():
        raise SystemExit(f"the source run {run} has no records in {replay_root}")
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return {r["id"]: r for r in rows}


def source_sha(run: str, replay_root: Path = REPLAY) -> str:
    return hashlib.sha256((Path(replay_root) / run / "records.jsonl").read_bytes()).hexdigest()


def stored_parses(qs: list[dict], replay_root: Path = REPLAY) -> dict[str, dict]:
    """B2_RUN's parse of every question: {id: {status, attempts, errors, query}}. Stops on a gap."""
    recs = source_records(B2_RUN, replay_root)
    out, missing = {}, 0
    for q in qs:
        p = ((recs.get(q["id"]) or {}).get("trace") or {}).get("parser")
        if p is None or "status" not in p or (p["status"] == "ok" and not p.get("program")):
            missing += 1
            continue
        out[q["id"]] = {"status": p["status"], "attempts": p.get("attempts", 0), "errors": p.get("errors") or [],
                        "query": p.get("program") if p["status"] == "ok" else None}
    if missing:
        raise SystemExit(f"{missing} of {len(qs)} questions have no stored parse in {B2_RUN}")
    return out


class IdParser:
    """Returns the stored parse of the question being answered (`current`), so every row runs the
    same program even when two questions share their text. Questions are answered one at a time."""

    def __init__(self, parses: dict[str, dict]):
        self.parses = parses
        self.current: str | None = None

    def parse(self, question: str):
        from vqa.parsing.claude_parser import ParseResult
        from vqa.schemas import QueryProgram

        p = self.parses[self.current]
        query = QueryProgram.model_validate(p["query"]) if p["query"] is not None else None
        return ParseResult(status=p["status"], query=query, errors=list(p["errors"]), attempts=p["attempts"])


class _Refuse:
    """A vision client that refuses every call: a stored scene that isn't in the cache shows up as a
    refused call (counted), never as a new read."""

    def __init__(self, model: str):
        self.model, self.last_usage, self.refused = model, None, 0

    def json_reply(self, **kw):
        from vqa.llm.client import LLMRefusal
        self.refused += 1
        raise LLMRefusal("ablation: a stored scene is read from the cache only")


def copy_scenes(run: str, dest: Path, replay_root: Path = REPLAY) -> Path:
    """A copy of a source run's scene cache, so the source folder is never written to."""
    src = Path(replay_root) / run / "scenes"
    if not src.is_dir():
        raise SystemExit(f"the source run {run} has no scene cache")
    shutil.copytree(src, dest)
    return dest


def stored_failed_reads(replay_root: Path = REPLAY) -> set[str]:
    """Images whose vision-model read failed in B2_RUN (its YOLO backup answered them instead). A failed
    read isn't cached, so B-Qwen, which has no backup, keeps it as a failed read."""
    return {r["image_id"] for r in source_records(B2_RUN, replay_root).values()
            if (((r.get("trace") or {}).get("perception") or {}).get("vlm") or {}).get("ok") is False}


def qwen_scenes(pipe, images: dict[str, Path], failed_reads: set[str] = frozenset()) -> tuple[dict[str, Any], int]:
    """Row qwen: B2_RUN's vision-model scenes and boards from the pipeline's (copied) cache, with a
    refusing client. An image in `failed_reads` keeps its failed read, as B-Qwen (no backup) would;
    any other refused call is a missing scene. Returns ({path: (result, info)}, missing)."""
    live = pipe._vision_client
    refuse = _Refuse(getattr(live, "model", pipe._vision_model))
    pipe._vision_client = refuse
    out, missing = {}, 0
    try:
        for image_id, path in images.items():
            before = refuse.refused
            res, info = pipe._perceive(path)
            if image_id in failed_reads:
                if res.ok and res.scene is not None and refuse.refused == before:
                    missing += 1                  # a read B2_RUN recorded as failed is in the cache: inconsistent
                else:
                    info = {**info, "stored_failed_read": True}
            elif not res.ok or res.scene is None or refuse.refused > before:
                missing += 1
            out[str(path)] = (res, info)
    finally:
        pipe._vision_client = live
    return out, missing


def claude_scenes(images: dict[str, Path], cache_dir: Path) -> tuple[dict[str, Any], int]:
    """Row claude: System A run 1's scenes (pass 1, its tiles and crops, its boards) from a copy of its
    scene cache, with phase52's perception settings and no Claude client. Returns ({path: (result,
    info)}, missing)."""
    from vqa.pipeline import CacheMissError, Pipeline

    pa = Pipeline(freeze.pipeline_config("phase52", cache_dir=cache_dir, cache_only=True, answer_fallback=False),
                  sdk=NoClaude())
    out, missing = {}, 0
    for path in images.values():
        try:
            res, info = pa._perceive(path)
        except CacheMissError:
            missing += 1
            continue
        if not res.ok or res.scene is None or info.get("refused_calls"):
            missing += 1
        out[str(path)] = (res, info)
    return out, missing


def use_scenes(pipe, scenes: dict[str, Any]) -> None:
    """The pipeline answers from the stored scenes: perception is a lookup."""
    def lookup(path, **kw):
        res, info = scenes[str(path)]
        return copy.deepcopy(res), {**copy.deepcopy(info), "stored": True}
    pipe._perceive = lookup


def engine_check(qs: list[dict], scenes: dict[str, Any], image_path: Callable[[str], Path],
                 replay_root: Path = REPLAY) -> dict[str, int]:
    """Counts only: System A run 1's own scenes and programs through today's engine (phase52's
    options), against the verdict run 1 recorded. Says how much the post-benchmark engine changes
    could move row a against row claude."""
    from vqa.reasoning.engine import Engine
    from vqa.schemas import QueryProgram

    recs = source_records(A_RUN, replay_root)
    eng = Engine(reading_policy="higher_confidence")
    c = Counter()
    for q in qs:
        r = recs.get(q["id"]) or {}
        prog = ((r.get("trace") or {}).get("parser") or {}).get("program")
        then = r.get("engine_verdict")
        got = scenes.get(str(image_path(q["image_id"])))
        if prog is None or then is None or got is None or got[0].scene is None:
            c["not_run_by_the_engine"] += 1
            continue
        try:
            now = eng.answer(got[0].scene, QueryProgram.model_validate(prog)).verdict
            now = getattr(now, "value", now)
        except Exception:
            now = "error"
        c["same_verdict" if now == then else "different_verdict"] += 1
        if (then in ep.DECIDED) != (now in ep.DECIDED):
            c["decided_changed"] += 1
    return dict(c)


# ---------------------------------------------------------------- the freeze record

def live_record(replay_root: Path = REPLAY) -> dict[str, Any]:
    """What fixes the ablation's answers, from the code and the two source runs."""
    a = freeze.live(profile="phase52")
    rec = {"what": "the ablation on the private test (owner, 2026-12-05; plan part 7): its frozen configuration",
           "profile": "ablation",
           "rows": {"yolo": freeze.live(profile="system_b_yolo"), "qwen": freeze.live(profile="system_b_qwen")},
           "row_claude_perception": {k: a["prompts"][k] for k in ("scene", "scene_tile", "scene_crop", "guide")},
           "sources": {B2_RUN: {"records_sha256": source_sha(B2_RUN, replay_root),
                                "takes": "the 27B's parses (rows yolo, qwen, claude) and scenes (row qwen)"},
                       A_RUN: {"records_sha256": source_sha(A_RUN, replay_root),
                               "takes": "Claude's scenes (row claude) and answers (row a)"}}}
    return json.loads(json.dumps(rec, default=str))


def write_frozen(path: Path = FROZEN, replay_root: Path = REPLAY) -> Path:
    if Path(path).exists():
        raise SystemExit(f"{Path(path).name} exists; the freeze is written once")
    Path(path).write_text(json.dumps(live_record(replay_root), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"freeze record -> {path}")
    return Path(path)


def check_frozen(path: Path = FROZEN, replay_root: Path = REPLAY) -> list[str]:
    rec = freeze.load(path)
    if rec.get("profile") != "ablation":
        raise SystemExit(f"the ablation runs with its own freeze record only; {Path(path).name} is {rec.get('profile')}")
    return freeze.diff(rec, live_record(replay_root))


# ---------------------------------------------------------------- running a row

def guards(row: str, *, frozen: Path = FROZEN, sentinel_dir: Path = SENTINEL_DIR, replay_root: Path = REPLAY,
           out_dir: Path = OUT, git=freeze.git_state, ignored=ep.git_ignores) -> dict:
    if row not in ROWS:
        raise SystemExit(f"--row must be one of {list(ROWS)}; got {row}")
    g = git()
    if not g["clean"]:
        raise SystemExit("the git working tree is not clean: commit or remove these first:\n  " + "\n  ".join(g["dirty"]))
    if d := check_frozen(frozen, replay_root):
        raise SystemExit("the live configuration differs from the freeze record:\n  " + "\n  ".join(d))
    if sentinel_for(row, sentinel_dir).exists():
        raise SystemExit(f"ablation row {row} has already run ({sentinel_for(row, sentinel_dir).name}); each row runs once")
    if Path(out_dir).exists() and list(Path(out_dir).glob(f"{AGGREGATE_PREFIX}{row}_*.json")):
        raise SystemExit(f"an aggregate of ablation row {row} already exists in {out_dir}; each row runs once")
    if not ignored(Path(replay_root) / "probe"):
        raise SystemExit(f"git does not ignore {replay_root}: the replay records must stay local")
    return g


def check_local(pipe, *, yolo: bool) -> dict[str, Any]:
    """The local server serves the writer's and the vision model's id (the parser doesn't run: its
    parses are stored); row yolo also loads the YOLO weights."""
    from vqa.llm.local_client import LocalLLMClient

    served: dict[str, Any] = {}
    for role, c in (("writer", pipe.writer.llm), ("vision", pipe._vision_client)):
        if not isinstance(c, LocalLLMClient):
            raise SystemExit(f"rows yolo, qwen and claude run the {role} locally; it is {type(c).__name__}")
        try:
            c.ensure_model()
        except Exception as e:
            raise SystemExit(f"the local {role} model is not ready: {e}") from e
        served[role] = {"model": c.model, "base_url": c.base_url}
    return {"detector": getattr(pipe.detector(), "model_id", None) if yolo else None, "local": served}


def run_row(row: str, max_spend: float, *, confirm_frozen: bool = False, sdk=None, questions: list[dict] | None = None,
            out_dir: Path = OUT, image_path: Callable[[str], Path] | None = None, sentinel_dir: Path = SENTINEL_DIR,
            frozen: Path = FROZEN, replay_root: Path = REPLAY, git=freeze.git_state, ignored=ep.git_ignores,
            expected: dict | None = ep.EXPECTED, detector: Any = None, scenes_for_claude=claude_scenes,
            judge: bool = True) -> Path:
    """`sdk` serves the judge only (the pipeline gets a client that refuses every Claude call);
    `detector` and `scenes_for_claude` replace YOLO and row claude's cache reader (tests only).
    `judge=False` (owner, 2026-12-05: the owner grades every row by hand): no Claude call at all; Yes/No
    answers are graded by mapping, Natural QA answers are left for `blind-sheet` and `import-grades`."""
    if not confirm_frozen:
        raise SystemExit("the ablation uses its frozen configuration: pass --confirm-frozen")
    g = guards(row, frozen=frozen, sentinel_dir=sentinel_dir, replay_root=replay_root, out_dir=out_dir, git=git,
               ignored=ignored)
    image_path = image_path or ep.image_file
    qs = questions if questions is not None else ep.load_questions()
    counts = ep.preflight(qs, image_path, expected=expected)
    images = {i: image_path(i) for i in sorted({q["image_id"] for q in qs})}

    from eval.judge import Judge
    from vqa.llm.client import LLMClient
    from vqa.llm.spend import SpendGuard
    from vqa.pipeline import Pipeline

    run_id = f"{RUN_PREFIX}{row}-{uuid.uuid4().hex[:12]}"
    replay = Path(replay_root) / run_id
    if replay.exists():
        raise SystemExit(f"the replay folder {replay} already exists")
    guard = SpendGuard(max_spend)
    a_recs = source_records(A_RUN, replay_root)
    extra: dict[str, Any] = {}
    pipe, parser = None, None
    try:
        if row == "a":
            if missing := sum(1 for q in qs if not (a_recs.get(q["id"]) or {}).get("text")):
                raise SystemExit(f"{missing} of {len(qs)} questions have no stored answer in {A_RUN}")
            replay.mkdir(parents=True)
        else:
            parser = IdParser(stored_parses(qs, replay_root))
            replay.mkdir(parents=True)
            if row == "qwen":
                copy_scenes(B2_RUN, replay / "scenes", replay_root)
            else:
                (replay / "scenes").mkdir()
            pipe = Pipeline(freeze.pipeline_config(PROFILE[row], cache_dir=replay / "scenes", cache_only=False,
                                                   answer_fallback=False), sdk=NoClaude(), guard=guard)
            if detector is not None:
                pipe._detector = detector
            pipe.parser = parser
            if row == "qwen":
                scenes, missing = qwen_scenes(pipe, images, stored_failed_reads(replay_root))
                extra["stored_failed_reads"] = len(stored_failed_reads(replay_root))
            elif row == "claude":
                scenes, missing = scenes_for_claude(images, copy_scenes(A_RUN, replay / "claude_scenes", replay_root))
                extra["engine_check"] = engine_check(qs, scenes, image_path, replay_root)
            else:
                scenes, missing = None, 0
            if missing:
                raise SystemExit(f"{missing} of {len(images)} photos have no stored scene for row {row}")
            if scenes is not None:
                use_scenes(pipe, scenes)
            extra["backends"] = check_local(pipe, yolo=row == "yolo")
    except SystemExit:
        shutil.rmtree(replay, ignore_errors=True)
        raise

    started = dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")
    mark = {"what": f"ablation row {row} on the private test (owner, 2026-12-05: plan part 7); "
                    f"its existence blocks a second run of this row",
            "row": row, "run_id": run_id, "started": started, "git_commit": g["commit"], "status": "started",
            "frozen_record_sha256": hashlib.sha256(Path(frozen).read_bytes()).hexdigest(),
            "replay_dir": f"{Path(replay_root).name}/{run_id}"}
    sentinel = sentinel_for(row, sentinel_dir)
    sentinel.write_text(json.dumps(mark, indent=2) + "\n", encoding="utf-8")

    judge_ = Judge(llm=LLMClient(model="claude-opus-5-5", guard=guard, sdk=sdk)) if judge else None
    system = f"ablation_{row}"
    records: list[dict] = []
    sheet_f, sheet = ep.open_owner_sheet(replay / owner_sheet(row))
    with sheet_f, open(replay / "records.jsonl", "w", encoding="utf-8") as f, \
            open(replay / GRADES, "w", encoding="utf-8") as gf:
        for n, q in enumerate(qs, 1):
            if row == "a":
                r = a_recs[q["id"]]
                rec = {k: r.get(k) for k in ("text", "verdict", "answered_by", "trigger", "fallback_status",
                                             "writer_status", "engine_verdict", "parse_status")}
                rec.update(id=q["id"], image_id=q["image_id"], question_type=q["question_type"], cost_usd=0.0,
                           seconds=0.0, trace={"from": A_RUN})
            else:
                parser.current = q["id"]
                a = pipe.answer(image_path(q["image_id"]), q["question"])
                t = a.trace
                rec = {"id": q["id"], "image_id": q["image_id"], "question_type": q["question_type"],
                       "text": a.text, "verdict": a.verdict, "answered_by": a.answered_by,
                       "trigger": t["fallback"]["trigger"] if "fallback" in t else None,
                       "fallback_status": (t.get("fallback") or {}).get("status"),
                       "writer_status": (t.get("writer") or {}).get("status"),
                       "engine_verdict": (t.get("engine") or {}).get("verdict"),
                       "parse_status": (t.get("parser") or {}).get("status"),
                       "cost_usd": a.cost_usd, "seconds": a.seconds, "trace": t}
                del a, t
            f.write(json.dumps({k: rec.get(k) for k in ep.RECORD_FIELDS}, ensure_ascii=False, default=str) + "\n")
            f.flush()
            rec["features"] = ep.features(q["question"])
            rec["decided"] = (rec["answered_by"] == "rules" and rec["trigger"] is None
                              and rec["engine_verdict"] in ep.DECIDED)
            if rec["answered_by"] == "scope_check":
                rec["trigger"] = "scope_check"
            grade = ee.grade(q, rec["text"], judge_)
            rec.update(grade)
            sheet.writerow(ep.owner_sheet_row(q, system, rec["text"], rec["answered_by"], rec["trigger"], grade))
            sheet_f.flush()
            gf.write(json.dumps({"id": q["id"], "question_type": q["question_type"], "correct": rec.get("correct"),
                                 "decided": rec["decided"]}) + "\n")
            gf.flush()
            records.append({k: rec.get(k) for k in ep._KEEP})
            del rec
            print(f"[{n}/{len(qs)}]  judge spend ${guard.spent:.4f}")        # a counter only
    report = {"what": f"ablation row {row} on the private test, aggregate only (plan part 7)", "row": row,
              "label": LABEL[row], "run_id": run_id, "answer_fallback": False, **counts, "started": started,
              "finished": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"), "git_commit": g["commit"],
              "sources": {"parses": B2_RUN if row != "a" else None,
                          "scenes": {"qwen": B2_RUN, "claude": A_RUN}.get(row), "answers": A_RUN if row == "a" else None},
              "frozen_record_sha256": mark["frozen_record_sha256"], **extra,
              "grading": ("Claude judge" if judge else
                          "Yes/No by mapping; Natural QA by the owner's hand (blind-sheet, import-grades)"),
              "spent_usd": round(guard.spent, 4), **ep.aggregate(records)}
    records.clear()
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    out = Path(out_dir) / f"{AGGREGATE_PREFIX}{row}_{run_id}.json"
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    mark.update(status="finished", finished=report["finished"], report=out.name, spent_usd=report["spent_usd"])
    sentinel.write_text(json.dumps(mark, indent=2) + "\n", encoding="utf-8")
    print(f"aggregate report -> {out}")
    return out


# ---------------------------------------------------------------- the paired report

def _bootstrap(diffs: list[float], n: int = BOOTSTRAP, seed: int = SEED) -> list[float]:
    rnd = random.Random(seed)
    k = len(diffs)
    means = sorted(sum(diffs[rnd.randrange(k)] for _ in range(k)) / k for _ in range(n))
    return [means[int(0.025 * n)], means[int(0.975 * n) - 1]]


OWNER_GRADES = "owner_grades.jsonl"
BLIND = "ablation_blind"                    # cache/private_run/ablation_blind/: the owner's blind sheet and its key


def finished_runs(sentinel_dir: Path = SENTINEL_DIR) -> dict[str, str]:
    runs: dict[str, str] = {}
    for row in ORDER:
        s = sentinel_for(row, sentinel_dir)
        if not s.exists():
            raise SystemExit(f"ablation row {row} hasn't run")
        mark = json.loads(s.read_text(encoding="utf-8"))
        if mark.get("status") != "finished":
            raise SystemExit(f"ablation row {row} didn't finish")
        runs[row] = mark["run_id"]
    return runs


def _jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def report(*, sentinel_dir: Path = SENTINEL_DIR, replay_root: Path = REPLAY, out_dir: Path = OUT,
           grades: str = "owner") -> Path:
    """Pairs the four rows by question, in memory; writes aggregates only. A question's score is its
    grade when the rules decided it, else 0 (undecided counts as wrong), as the private table.
    `grades`: "owner" (the owner's hand grades, after `import-grades`) or "judge" (the Claude judge's)."""
    runs = finished_runs(sentinel_dir)
    graded: dict[str, list[dict]] = {}
    for row, run_id in runs.items():
        path = Path(replay_root) / run_id / (OWNER_GRADES if grades == "owner" else GRADES)
        if not path.exists():
            raise SystemExit(f"row {row} has no {path.name}: run import-grades first")
        graded[row] = _jsonl(path)
        if any(r["decided"] and r["correct"] is None for r in graded[row]):
            raise SystemExit(f"row {row} has decided answers without a grade in {path.name}")
    scores = {row: {r["id"]: float(r["correct"]) if r["decided"] else 0.0 for r in rs} for row, rs in graded.items()}
    ids = sorted(set.intersection(*(set(v) for v in scores.values())))
    if any(len(v) != len(ids) for v in scores.values()):
        raise SystemExit("the rows were not run on the same questions")

    def figs(rs: list[dict]) -> dict[str, Any]:
        dec = [r for r in rs if r["decided"]]
        right = sum(float(r["correct"]) for r in dec)
        return {"questions": len(rs), "decided": len(dec), "accuracy_on_decided": right / len(dec) if dec else None,
                "overall_non_decided_wrong": right / len(rs) if rs else None}

    rep: dict[str, Any] = {"what": "the ablation on the private test, paired by question, aggregate only (plan part 7)",
                           "grades": grades, "runs": runs, "questions": len(ids),
                           "rows": {r: {"label": LABEL[r], **figs(graded[r]),
                                        "by_question_type": {t: figs([x for x in graded[r] if x["question_type"] == t])
                                                             for t in sorted({x["question_type"] for x in graded[r]})}}
                                    for r in ORDER},
                           "steps": {}}
    for x, y in STEPS:
        d = [scores[y][i] - scores[x][i] for i in ids]
        rep["steps"][f"{x}->{y}"] = {"difference": sum(d) / len(d), "ci95_bootstrap": _bootstrap(d),
                                     "better": sum(v > 0 for v in d), "worse": sum(v < 0 for v in d),
                                     "same": sum(v == 0 for v in d)}
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    out = Path(out_dir) / f"{REPORT_PREFIX}{grades}_{dt.datetime.now(dt.timezone.utc).strftime('%Y%m%d-%H%M%S')}.json"
    out.write_text(json.dumps(rep, indent=2), encoding="utf-8")
    print(json.dumps(rep, indent=1))
    print("->", out)
    return out


# ---------------------------------------------------------------- the owner's blind grading (owner, 2026-12-05)

SHEET_FIELDS = ("item", "question", "gold_answer", "system_answer", "grade", "note")
GRADE_VALUES = {"1": 1.0, "1.0": 1.0, "0.5": 0.5, ".5": 0.5, "0": 0.0, "0.0": 0.0}


def blind_sheet(*, questions: list[dict] | None = None, sentinel_dir: Path = SENTINEL_DIR,
                replay_root: Path = REPLAY) -> Path:
    """One sheet for the owner's hand grading of every row's decided Natural QA answers: no row label,
    identical answers to the same question merged, shuffled (seeded). The key (sheet item -> rows and
    question ids) is a separate file read only by `import-grades`. Both stay in the gitignored replay
    folder; nothing per question is printed. Undecided answers count as wrong and are not graded;
    Yes/No answers are graded by mapping."""
    import csv

    runs = finished_runs(sentinel_dir)
    folder = Path(replay_root) / BLIND
    if folder.exists():
        raise SystemExit(f"{folder} exists: the blind sheet is written once")
    qs = {q["id"]: q for q in (questions if questions is not None else ep.load_questions())}
    merged: dict[tuple[str, str], list[str]] = {}
    for row, run_id in runs.items():
        texts = {r["id"]: r.get("text") or "" for r in _jsonl(Path(replay_root) / run_id / "records.jsonl")}
        for g in _jsonl(Path(replay_root) / run_id / GRADES):
            if g["decided"] and g["question_type"] == "Natural QA":
                merged.setdefault((g["id"], texts[g["id"]].strip()), []).append(row)
    keys = sorted(merged)
    random.Random(SEED).shuffle(keys)
    folder.mkdir(parents=True)
    with open(folder / "blind_sheet.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=SHEET_FIELDS)
        w.writeheader()
        for n, (qid, text) in enumerate(keys, 1):
            w.writerow({"item": n, "question": qs[qid]["question"], "gold_answer": qs[qid]["answer"],
                        "system_answer": text, "grade": "", "note": ""})
    (folder / "key.json").write_text(json.dumps({str(n): {"id": qid, "rows": merged[(qid, text)]}
                                                 for n, (qid, text) in enumerate(keys, 1)}), encoding="utf-8")
    per_row = Counter(r for v in merged.values() for r in v)
    print(json.dumps({"items_to_grade": len(keys), "answers_covered": sum(per_row.values()),
                      "per_row": dict(per_row)}, indent=1))
    print("->", folder / "blind_sheet.csv", "(the owner's only: grade 1, 0.5 or 0)")
    return folder / "blind_sheet.csv"


def import_grades(sheet: Path | None = None, *, sentinel_dir: Path = SENTINEL_DIR, replay_root: Path = REPLAY,
                  out_dir: Path = OUT) -> Path:
    """Reads the owner's filled blind sheet by code, maps each grade back to its rows through the key, and
    writes each row's `owner_grades.jsonl` (id, type, grade, decided), then the paired report."""
    import csv

    runs = finished_runs(sentinel_dir)
    folder = Path(replay_root) / BLIND
    sheet = Path(sheet) if sheet else folder / "blind_sheet.csv"
    key = json.loads((folder / "key.json").read_text(encoding="utf-8"))
    with open(sheet, encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    if {r["item"] for r in rows} != set(key):
        raise SystemExit(f"the sheet has {len(rows)} items, the key {len(key)}: is it the blind sheet, complete?")
    bad = sum(1 for r in rows if (r.get("grade") or "").strip() not in GRADE_VALUES)
    if bad:
        raise SystemExit(f"{bad} items have no grade or a grade other than 1, 0.5 or 0")
    owner: dict[tuple[str, str], float] = {}
    for r in rows:
        k = key[r["item"]]
        for row in k["rows"]:
            owner[(row, k["id"])] = GRADE_VALUES[r["grade"].strip()]
    for row, run_id in runs.items():
        out = []
        for g in _jsonl(Path(replay_root) / run_id / GRADES):
            if not g["decided"]:
                c = None
            elif g["question_type"] == "Natural QA":
                c = owner[(row, g["id"])]
            else:
                c = g["correct"]                    # Yes/No: by mapping
            out.append({"id": g["id"], "question_type": g["question_type"], "correct": c, "decided": g["decided"]})
        (Path(replay_root) / run_id / OWNER_GRADES).write_text("".join(json.dumps(x) + "\n" for x in out),
                                                                encoding="utf-8")
    print(f"owner grades imported for {len(runs)} rows ({len(rows)} sheet items)")
    return report(sentinel_dir=sentinel_dir, replay_root=replay_root, out_dir=out_dir, grades="owner")


# ---------------------------------------------------------------- free checks

def preflight(*, questions: list[dict] | None = None, image_path: Callable[[str], Path] | None = None,
              replay_root: Path = REPLAY) -> dict[str, Any]:
    """Counts only, no model call: every question has a stored parse and a stored answer, and every
    photo a stored Claude scene (row claude). Row qwen's scenes are checked by `run` itself (its cache
    key needs the local model id); it stops before the sentinel on a gap."""
    import tempfile

    image_path = image_path or ep.image_file
    qs = questions if questions is not None else ep.load_questions(with_answers=False)
    parses = stored_parses(qs, replay_root)
    a_recs = source_records(A_RUN, replay_root)
    images = {i: image_path(i) for i in sorted({q["image_id"] for q in qs})}
    with tempfile.TemporaryDirectory() as tmp:
        scenes, missing = claude_scenes(images, copy_scenes(A_RUN, Path(tmp) / "scenes", replay_root))
        check = engine_check(qs, scenes, image_path, replay_root)
    out = {"questions": len(qs), "images": len(images),
           "stored_parses": dict(Counter(p["status"] for p in parses.values())),
           "stored_answers": sum(1 for q in qs if (a_recs.get(q["id"]) or {}).get("text")),
           "claude_scenes_missing": missing, "engine_check": check}
    print(json.dumps(out, indent=1))
    return out


def estimate() -> dict[str, Any]:
    """Counts only (DESIGN.md: 146 questions, 76 Natural QA): the judge is the only API spend."""
    per_row = ep.EXPECTED_TYPES["Natural QA"] * JUDGE_PER_ANSWER * ep.CALIBRATION
    return {"rows": list(ORDER), "natural_qa_judged_per_row_at_most": ep.EXPECTED_TYPES["Natural QA"],
            "api_usd_per_row_at_most": round(per_row, 2), "api_usd_all_rows_at_most": round(len(ORDER) * per_row, 2),
            "note": "rows yolo, qwen and claude make no Claude call; GPU rental is the other cost"}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("preflight")
    sub.add_parser("estimate")
    sub.add_parser("freeze")
    rp = sub.add_parser("report")
    rp.add_argument("--grades", choices=["owner", "judge"], default="owner")
    sub.add_parser("blind-sheet")
    ig = sub.add_parser("import-grades")
    ig.add_argument("--sheet", type=Path, help="the filled blind sheet (default: the one blind-sheet wrote)")
    r = sub.add_parser("run")
    r.add_argument("--row", required=True, choices=ROWS)
    r.add_argument("--confirm-frozen", action="store_true")
    r.add_argument("--max-spend", type=float, default=0.0)
    r.add_argument("--no-judge", action="store_true",
                   help="no Claude call: the owner grades Natural QA by hand (owner, 2026-12-05)")
    a = ap.parse_args()
    if a.cmd == "preflight":
        preflight()
    elif a.cmd == "estimate":
        print(json.dumps(estimate(), indent=2))
    elif a.cmd == "freeze":
        write_frozen()
    elif a.cmd == "report":
        report(grades=a.grades)
    elif a.cmd == "blind-sheet":
        blind_sheet()
    elif a.cmd == "import-grades":
        import_grades(a.sheet)
    else:
        if not a.no_judge and a.max_spend <= 0:
            raise SystemExit("with the judge, run needs --max-spend (the owner approves the estimate first)")
        run_row(a.row, a.max_spend, confirm_frozen=a.confirm_frozen, judge=not a.no_judge)


if __name__ == "__main__":
    main()
