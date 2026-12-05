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

**Runs 2 and 3 (owner, 2026-12-05: "Approve, 3 runs").** Run k of every row takes run k of its sources
(`SOURCES`: B v2's and System A's private runs k), so each repeat varies perception and parsing too. They
have their own freeze record (`eval/frozen_ablation_runs23.json`: run 1's configuration, checked equal,
with the four source runs pinned), sentinels (`private_ablation_<row>_ran_<k>.json`) and run ids
(`ablation-<row>-r<k>-…`). All rows run with `--no-judge`; the owner grades by hand:

    .venv/bin/python eval/e2e_private_ablation.py freeze --runs 2,3
    .venv/bin/python eval/e2e_private_ablation.py preflight --run 2
    .venv/bin/python eval/e2e_private_ablation.py run --row a --run 2 --confirm-frozen --no-judge
    .venv/bin/python eval/e2e_private_ablation.py blind-sheet --runs 2,3     # carries run 1's grades over
    .venv/bin/python eval/e2e_private_ablation.py import-grades --runs 2,3   # then the 3-run report
    .venv/bin/python eval/e2e_private_ablation.py report --runs 1,2,3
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
         "claude": "Claude perception (System A's stored scenes), 27B parser and writer",
         "a": "System A (Claude perception, parser and writer), its stored answers graded again"}
# Run k of every row takes run k of its source systems (owner, 2026-12-05: "Approve, 3 runs"), so each
# repeat varies perception and parsing too, not only the writer's wording.
RUNS = (1, 2, 3)
SOURCES = {1: {"b2": "system-b2-f5d2fdda3b4c", "a": "a51605785ace"},     # B v2 / System A private run 1
           2: {"b2": "system-b2-66e9b25a313b", "a": "3163188d23b7"},     # run 2
           3: {"b2": "system-b2-47736314a201", "a": "e243362cb98e"}}     # run 3
B2_RUN, A_RUN = SOURCES[1]["b2"], SOURCES[1]["a"]
FROZEN = freeze.FROZEN_ABLATION
FROZEN_23 = freeze.FROZEN_ABLATION_23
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


def sentinel_for(row: str, folder: Path = SENTINEL_DIR, run: int = 1) -> Path:
    return Path(folder) / (f"private_ablation_{row}_ran.json" if run == 1 else f"private_ablation_{row}_ran_{run}.json")


def frozen_for(run: int) -> Path:
    return FROZEN if run == 1 else FROZEN_23


def run_tag(row: str, run: int) -> str:
    """The run id's stem: `ablation-<row>-` for run 1, `ablation-<row>-r<k>-` for runs 2 and 3."""
    return f"{RUN_PREFIX}{row}-" if run == 1 else f"{RUN_PREFIX}{row}-r{run}-"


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


def stored_parses(qs: list[dict], replay_root: Path = REPLAY, b2: str = B2_RUN) -> dict[str, dict]:
    """The B v2 run's parse of every question: {id: {status, attempts, errors, query}}. Stops on a gap."""
    recs = source_records(b2, replay_root)
    out, missing = {}, 0
    for q in qs:
        p = ((recs.get(q["id"]) or {}).get("trace") or {}).get("parser")
        if p is None or "status" not in p or (p["status"] == "ok" and not p.get("program")):
            missing += 1
            continue
        out[q["id"]] = {"status": p["status"], "attempts": p.get("attempts", 0), "errors": p.get("errors") or [],
                        "query": p.get("program") if p["status"] == "ok" else None}
    if missing:
        raise SystemExit(f"{missing} of {len(qs)} questions have no stored parse in {b2}")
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


def stored_failed_reads(replay_root: Path = REPLAY, b2: str = B2_RUN) -> set[str]:
    """Images whose vision-model read failed in B2_RUN (its YOLO backup answered them instead). A failed
    read isn't cached, so B-Qwen, which has no backup, keeps it as a failed read."""
    return {r["image_id"] for r in source_records(b2, replay_root).values()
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
                 replay_root: Path = REPLAY, a_run: str = A_RUN) -> dict[str, int]:
    """Counts only: System A run 1's own scenes and programs through today's engine (phase52's
    options), against the verdict run 1 recorded. Says how much the post-benchmark engine changes
    could move row a against row claude."""
    from vqa.reasoning.engine import Engine
    from vqa.schemas import QueryProgram

    recs = source_records(a_run, replay_root)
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

def live_record(replay_root: Path = REPLAY, runs: tuple[int, ...] = (1,)) -> dict[str, Any]:
    """What fixes the ablation's answers, from the code and the source runs (run 1's record, or runs
    2 and 3's: the same configuration with their source runs)."""
    a = freeze.live(profile="phase52")
    what = ("the ablation on the private test (owner, 2026-12-05; plan part 7): its frozen configuration"
            if runs == (1,) else
            "the ablation's runs 2 and 3 on the private test (owner, 2026-12-05: \"Approve, 3 runs\"): "
            "run 1's frozen configuration with source runs 2 and 3")
    if runs == (1,):
        sources = {B2_RUN: {"records_sha256": source_sha(B2_RUN, replay_root),
                            "takes": "the 27B's parses (rows yolo, qwen, claude) and scenes (row qwen)"},
                   A_RUN: {"records_sha256": source_sha(A_RUN, replay_root),
                           "takes": "Claude's scenes (row claude) and answers (row a)"}}
    else:
        sources = {}
        for k in runs:
            sources[SOURCES[k]["b2"]] = {"records_sha256": source_sha(SOURCES[k]["b2"], replay_root),
                                         "takes": f"run {k}: the 27B's parses (rows yolo, qwen, claude) and scenes (row qwen)"}
            sources[SOURCES[k]["a"]] = {"records_sha256": source_sha(SOURCES[k]["a"], replay_root),
                                        "takes": f"run {k}: Claude's scenes (row claude) and answers (row a)"}
    rec = {"what": what,
           "profile": "ablation",
           "rows": {"yolo": freeze.live(profile="system_b_yolo"), "qwen": freeze.live(profile="system_b_qwen")},
           "row_claude_perception": {k: a["prompts"][k] for k in ("scene", "scene_tile", "scene_crop", "guide")},
           "sources": sources}
    return json.loads(json.dumps(rec, default=str))


def write_frozen(path: Path | None = None, replay_root: Path = REPLAY, runs: tuple[int, ...] = (1,),
                 run1_record: Path = FROZEN) -> Path:
    path = Path(path) if path else (FROZEN if runs == (1,) else FROZEN_23)
    if path.exists():
        raise SystemExit(f"{path.name} exists; the freeze is written once")
    rec = live_record(replay_root, runs)
    if runs != (1,):
        if d := _config_diff(rec, run1_record):
            raise SystemExit("the live configuration is not run 1's; runs 2 and 3 must repeat it:\n  " + "\n  ".join(d))
    path.write_text(json.dumps(rec, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"freeze record -> {path}")
    return Path(path)


def _config_diff(rec: dict, run1_record: Path) -> list[str]:
    """Runs 2 and 3 repeat run 1's configuration: everything but `what` and `sources` must match."""
    one = freeze.load(run1_record)
    return freeze.diff({k: v for k, v in one.items() if k not in ("what", "sources")},
                       {k: v for k, v in rec.items() if k not in ("what", "sources")})


def check_frozen(path: Path = FROZEN, replay_root: Path = REPLAY, runs: tuple[int, ...] = (1,),
                 run1_record: Path = FROZEN) -> list[str]:
    rec = freeze.load(path)
    if rec.get("profile") != "ablation":
        raise SystemExit(f"the ablation runs with its own freeze record only; {Path(path).name} is {rec.get('profile')}")
    d = freeze.diff(rec, live_record(replay_root, runs))
    if runs != (1,):
        d += [f"not run 1's: {x}" for x in _config_diff(rec, run1_record)]
    return d


# ---------------------------------------------------------------- running a row

def existing_aggregates(row: str, run: int, out_dir: Path) -> list[Path]:
    import re
    pat = re.compile(re.escape(f"{AGGREGATE_PREFIX}{row}_{run_tag(row, run)}") + r"[0-9a-f]{12}\.json")
    return [p for p in Path(out_dir).glob(f"{AGGREGATE_PREFIX}{row}_*.json") if pat.fullmatch(p.name)] \
        if Path(out_dir).exists() else []


def guards(row: str, *, run: int = 1, frozen: Path | None = None, sentinel_dir: Path = SENTINEL_DIR,
           replay_root: Path = REPLAY, out_dir: Path = OUT, git=freeze.git_state, ignored=ep.git_ignores,
           run1_record: Path = FROZEN) -> dict:
    if row not in ROWS:
        raise SystemExit(f"--row must be one of {list(ROWS)}; got {row}")
    if run not in RUNS:
        raise SystemExit(f"--run must be one of {list(RUNS)}; got {run}")
    frozen = Path(frozen) if frozen else frozen_for(run)
    runs = (1,) if run == 1 else (2, 3)
    g = git()
    if not g["clean"]:
        raise SystemExit("the git working tree is not clean: commit or remove these first:\n  " + "\n  ".join(g["dirty"]))
    if not Path(frozen).exists():
        raise SystemExit(f"{Path(frozen).name} is missing: write it first (freeze{'' if run == 1 else ' --runs 2,3'})")
    if d := check_frozen(frozen, replay_root, runs, run1_record):
        raise SystemExit("the live configuration differs from the freeze record:\n  " + "\n  ".join(d))
    s = sentinel_for(row, sentinel_dir, run)
    if s.exists():
        raise SystemExit(f"ablation row {row} run {run} has already run ({s.name}); each run of a row runs once")
    if existing_aggregates(row, run, out_dir):
        raise SystemExit(f"an aggregate of ablation row {row} run {run} already exists in {out_dir}; each runs once")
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
            frozen: Path | None = None, replay_root: Path = REPLAY, git=freeze.git_state, ignored=ep.git_ignores,
            expected: dict | None = ep.EXPECTED, detector: Any = None, scenes_for_claude=claude_scenes,
            judge: bool = True, run: int = 1, run1_record: Path = FROZEN) -> Path:
    """`sdk` serves the judge only (the pipeline gets a client that refuses every Claude call);
    `detector` and `scenes_for_claude` replace YOLO and row claude's cache reader (tests only).
    `judge=False` (owner, 2026-12-05: the owner grades every row by hand): no Claude call at all; Yes/No
    answers are graded by mapping, Natural QA answers are left for `blind-sheet` and `import-grades`."""
    if not confirm_frozen:
        raise SystemExit("the ablation uses its frozen configuration: pass --confirm-frozen")
    frozen = Path(frozen) if frozen else frozen_for(run)
    g = guards(row, run=run, frozen=frozen, sentinel_dir=sentinel_dir, replay_root=replay_root, out_dir=out_dir,
               git=git, ignored=ignored, run1_record=run1_record)
    src = SOURCES[run]
    image_path = image_path or ep.image_file
    qs = questions if questions is not None else ep.load_questions()
    counts = ep.preflight(qs, image_path, expected=expected)
    images = {i: image_path(i) for i in sorted({q["image_id"] for q in qs})}

    from eval.judge import Judge
    from vqa.llm.client import LLMClient
    from vqa.llm.spend import SpendGuard
    from vqa.pipeline import Pipeline

    run_id = f"{run_tag(row, run)}{uuid.uuid4().hex[:12]}"
    replay = Path(replay_root) / run_id
    if replay.exists():
        raise SystemExit(f"the replay folder {replay} already exists")
    guard = SpendGuard(max_spend)
    a_recs = source_records(src["a"], replay_root)
    extra: dict[str, Any] = {}
    pipe, parser = None, None
    try:
        if row == "a":
            if missing := sum(1 for q in qs if not (a_recs.get(q["id"]) or {}).get("text")):
                raise SystemExit(f"{missing} of {len(qs)} questions have no stored answer in {src['a']}")
            replay.mkdir(parents=True)
        else:
            parser = IdParser(stored_parses(qs, replay_root, src["b2"]))
            replay.mkdir(parents=True)
            if row == "qwen":
                copy_scenes(src["b2"], replay / "scenes", replay_root)
            else:
                (replay / "scenes").mkdir()
            pipe = Pipeline(freeze.pipeline_config(PROFILE[row], cache_dir=replay / "scenes", cache_only=False,
                                                   answer_fallback=False), sdk=NoClaude(), guard=guard)
            if detector is not None:
                pipe._detector = detector
            pipe.parser = parser
            if row == "qwen":
                failed = stored_failed_reads(replay_root, src["b2"])
                scenes, missing = qwen_scenes(pipe, images, failed)
                extra["stored_failed_reads"] = len(failed)
            elif row == "claude":
                scenes, missing = scenes_for_claude(images, copy_scenes(src["a"], replay / "claude_scenes", replay_root))
                extra["engine_check"] = engine_check(qs, scenes, image_path, replay_root, src["a"])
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
    mark = {"what": f"ablation row {row}, run {run}, on the private test (owner, 2026-12-05: plan part 7); "
                    f"its existence blocks a second run {run} of this row",
            "row": row, "run": run, "sources": src, "run_id": run_id, "started": started, "git_commit": g["commit"], "status": "started",
            "frozen_record_sha256": hashlib.sha256(Path(frozen).read_bytes()).hexdigest(),
            "replay_dir": f"{Path(replay_root).name}/{run_id}"}
    sentinel = sentinel_for(row, sentinel_dir, run)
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
                           seconds=0.0, trace={"from": src["a"]})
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
    report = {"what": f"ablation row {row}, run {run}, on the private test, aggregate only (plan part 7)",
              "row": row, "run": run,
              "label": LABEL[row], "run_id": run_id, "answer_fallback": False, **counts, "started": started,
              "finished": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"), "git_commit": g["commit"],
              "sources": {"parses": src["b2"] if row != "a" else None,
                          "scenes": {"qwen": src["b2"], "claude": src["a"]}.get(row),
                          "answers": src["a"] if row == "a" else None},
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


def finished_runs(sentinel_dir: Path = SENTINEL_DIR, run: int = 1) -> dict[str, str]:
    runs: dict[str, str] = {}
    which = "" if run == 1 else f" run {run}"
    for row in ORDER:
        s = sentinel_for(row, sentinel_dir, run)
        if not s.exists():
            raise SystemExit(f"ablation row {row}{which} hasn't run")
        mark = json.loads(s.read_text(encoding="utf-8"))
        if mark.get("status") != "finished":
            raise SystemExit(f"ablation row {row}{which} didn't finish")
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


# ---------------------------------------------------------------- runs 2 and 3 (owner, 2026-12-05: "Approve, 3 runs")

BLIND_23 = "ablation_blind_r23"             # the owner's sheet for runs 2 and 3: only answers not graded in run 1


def _graded(row: str, run_id: str, replay_root: Path, name: str) -> list[dict]:
    path = Path(replay_root) / run_id / name
    if not path.exists():
        raise SystemExit(f"row {row} ({run_id}) has no {name}: run import-grades first")
    rs = _jsonl(path)
    if any(r["decided"] and r["correct"] is None for r in rs):
        raise SystemExit(f"row {row} ({run_id}) has decided answers without a grade in {name}")
    return rs


def report_runs(*, runs: tuple[int, ...] = RUNS, sentinel_dir: Path = SENTINEL_DIR, replay_root: Path = REPLAY,
                out_dir: Path = OUT) -> Path:
    """The 3-run table from the owner's grades, aggregate only: each row's figures per run, their mean
    and sample sd, and the paired steps on each question's mean score over the runs (bootstrap over
    questions). Undecided counts as wrong, as in run 1's report."""
    import statistics

    ids_by_run = {k: finished_runs(sentinel_dir, k) for k in runs}
    per: dict[str, dict[int, list[dict]]] = {row: {} for row in ORDER}
    for k, rr in ids_by_run.items():
        for row, run_id in rr.items():
            per[row][k] = _graded(row, run_id, replay_root, OWNER_GRADES)

    def figs(rs: list[dict]) -> dict[str, Any]:
        dec = [r for r in rs if r["decided"]]
        right = sum(float(r["correct"]) for r in dec)
        return {"questions": len(rs), "decided": len(dec), "accuracy_on_decided": right / len(dec) if dec else None,
                "overall_non_decided_wrong": right / len(rs) if rs else None}

    def spread(vals: list[float]) -> dict[str, Any]:
        return {"mean": statistics.fmean(vals), "sd": statistics.stdev(vals) if len(vals) > 1 else None,
                "min": min(vals), "max": max(vals)}

    score = {row: {k: {r["id"]: float(r["correct"]) if r["decided"] else 0.0 for r in rs} for k, rs in d.items()}
             for row, d in per.items()}
    ids = sorted(set.intersection(*(set(v) for d in score.values() for v in d.values())))
    if any(len(v) != len(ids) for d in score.values() for v in d.values()):
        raise SystemExit("the runs were not run on the same questions")
    mean = {row: {i: statistics.fmean(score[row][k][i] for k in runs) for i in ids} for row in ORDER}
    rows: dict[str, Any] = {}
    for row in ORDER:
        f = {k: figs(per[row][k]) for k in runs}
        by_type = {}
        for qt in sorted({x["question_type"] for x in per[row][runs[0]]}):
            ft = {k: figs([x for x in per[row][k] if x["question_type"] == qt]) for k in runs}
            by_type[qt] = {"overall": spread([v["overall_non_decided_wrong"] for v in ft.values()]),
                           "decided": spread([v["decided"] for v in ft.values()])}
        rows[row] = {"label": LABEL[row], "per_run": {str(k): v for k, v in f.items()},
                     "overall": spread([v["overall_non_decided_wrong"] for v in f.values()]),
                     "decided": spread([v["decided"] for v in f.values()]),
                     "accuracy_on_decided": spread([v["accuracy_on_decided"] for v in f.values()]),
                     "by_question_type": by_type}
    steps = {}
    for x, y in STEPS:
        d = [mean[y][i] - mean[x][i] for i in ids]
        steps[f"{x}->{y}"] = {"difference": sum(d) / len(d), "ci95_bootstrap": _bootstrap(d),
                              "better": sum(v > 0 for v in d), "worse": sum(v < 0 for v in d),
                              "same": sum(v == 0 for v in d),
                              "per_run_difference": {str(k): sum(score[y][k][i] - score[x][k][i] for i in ids) / len(ids)
                                                     for k in runs}}
    rep_ = {"what": "the ablation on the private test, 3 runs per row, paired by question, aggregate only "
                    "(plan part 7; owner, 2026-12-05: \"Approve, 3 runs\")",
            "grades": "owner", "runs": {str(k): v for k, v in ids_by_run.items()}, "questions": len(ids),
            "rows": rows, "steps_on_mean_scores": steps}
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    out = Path(out_dir) / f"{REPORT_PREFIX}owner_3runs_{dt.datetime.now(dt.timezone.utc).strftime('%Y%m%d-%H%M%S')}.json"
    out.write_text(json.dumps(rep_, indent=2), encoding="utf-8")
    print(json.dumps(rep_, indent=1))
    print("->", out)
    return out


def _decided_texts(run_id: str, replay_root: Path) -> dict[str, str]:
    """{id: text} of a row-run's decided Natural QA answers (model outputs, by code only)."""
    texts = {r["id"]: (r.get("text") or "").strip() for r in _jsonl(Path(replay_root) / run_id / "records.jsonl")}
    return {g["id"]: texts[g["id"]] for g in _jsonl(Path(replay_root) / run_id / GRADES)
            if g["decided"] and g["question_type"] == "Natural QA"}


def blind_sheet_23(*, questions: list[dict] | None = None, sentinel_dir: Path = SENTINEL_DIR,
                   replay_root: Path = REPLAY) -> Path:
    """The owner's sheet for runs 2 and 3: every row-run's decided Natural QA answer, except those whose
    text the owner already graded for the same question in run 1 (that grade is carried over, by code).
    Merged across rows and runs, shuffled, no row or run label; the key (and the carried grades) are
    read by `import-grades --runs 2,3` only. Counts only are printed."""
    import csv

    one = finished_runs(sentinel_dir, 1)
    later = {k: finished_runs(sentinel_dir, k) for k in (2, 3)}
    folder = Path(replay_root) / BLIND_23
    if folder.exists():
        raise SystemExit(f"{folder} exists: the blind sheet is written once")
    graded: dict[tuple[str, str], float] = {}
    for row, run_id in one.items():
        texts = _decided_texts(run_id, replay_root)
        for g in _graded(row, run_id, replay_root, OWNER_GRADES):
            if g["id"] in texts:
                graded[(g["id"], texts[g["id"]])] = float(g["correct"])
    qs = {q["id"]: q for q in (questions if questions is not None else ep.load_questions())}
    merged: dict[tuple[str, str], list[list]] = {}
    carried: list[list] = []
    for k, rr in later.items():
        for row, run_id in rr.items():
            for qid, text in _decided_texts(run_id, replay_root).items():
                if (qid, text) in graded:
                    carried.append([row, k, qid, graded[(qid, text)]])
                else:
                    merged.setdefault((qid, text), []).append([row, k])
    keys = sorted(merged)
    random.Random(SEED + 23).shuffle(keys)
    folder.mkdir(parents=True)
    with open(folder / "blind_sheet.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=SHEET_FIELDS)
        w.writeheader()
        for n, (qid, text) in enumerate(keys, 1):
            w.writerow({"item": n, "question": qs[qid]["question"], "gold_answer": qs[qid]["answer"],
                        "system_answer": text, "grade": "", "note": ""})
    (folder / "key.json").write_text(json.dumps({
        "items": {str(n): {"id": qid, "rows": merged[(qid, text)]} for n, (qid, text) in enumerate(keys, 1)},
        "carried": carried}), encoding="utf-8")
    print(json.dumps({"items_to_grade": len(keys), "answers_on_the_sheet": sum(len(v) for v in merged.values()),
                      "answers_carried_from_run_1": len(carried)}, indent=1))
    print("->", folder / "blind_sheet.csv", "(the owner's only: grade 1, 0.5 or 0)")
    return folder / "blind_sheet.csv"


def import_grades_23(sheet: Path | None = None, *, sentinel_dir: Path = SENTINEL_DIR, replay_root: Path = REPLAY,
                     out_dir: Path = OUT) -> Path:
    """Maps the owner's runs-2-and-3 sheet (and run 1's carried grades) back to each row-run, writes
    their `owner_grades.jsonl`, then the 3-run report."""
    import csv

    later = {k: finished_runs(sentinel_dir, k) for k in (2, 3)}
    folder = Path(replay_root) / BLIND_23
    sheet = Path(sheet) if sheet else folder / "blind_sheet.csv"
    key = json.loads((folder / "key.json").read_text(encoding="utf-8"))
    with open(sheet, encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    if {(r.get("item") or "").strip() for r in rows} != set(key["items"]):
        raise SystemExit(f"the sheet has {len(rows)} items, the key {len(key['items'])}: is it the runs-2-and-3 sheet, complete?")
    bad = sum(1 for r in rows if (r.get("grade") or "").strip() not in GRADE_VALUES)
    if bad:
        raise SystemExit(f"{bad} items have no grade or a grade other than 1, 0.5 or 0")
    owner: dict[tuple[str, int, str], float] = {(row, k, qid): float(c) for row, k, qid, c in key["carried"]}
    for r in rows:
        item = key["items"][r["item"].strip()]
        for row, k in item["rows"]:
            owner[(row, k, item["id"])] = GRADE_VALUES[r["grade"].strip()]
    for k, rr in later.items():
        for row, run_id in rr.items():
            out = []
            for g in _jsonl(Path(replay_root) / run_id / GRADES):
                c = None if not g["decided"] else (owner[(row, k, g["id"])] if g["question_type"] == "Natural QA"
                                                   else g["correct"])
                out.append({"id": g["id"], "question_type": g["question_type"], "correct": c, "decided": g["decided"]})
            (Path(replay_root) / run_id / OWNER_GRADES).write_text("".join(json.dumps(x) + "\n" for x in out),
                                                                    encoding="utf-8")
    print(f"owner grades imported for runs 2 and 3 ({len(rows)} sheet items, {len(key['carried'])} carried)")
    return report_runs(sentinel_dir=sentinel_dir, replay_root=replay_root, out_dir=out_dir)


# ---------------------------------------------------------------- free checks

def preflight(*, questions: list[dict] | None = None, image_path: Callable[[str], Path] | None = None,
              replay_root: Path = REPLAY, run: int = 1) -> dict[str, Any]:
    """Counts only, no model call: every question has a stored parse and a stored answer, and every
    photo a stored Claude scene (row claude). Row qwen's scenes are checked by `run` itself (its cache
    key needs the local model id); it stops before the sentinel on a gap."""
    import tempfile

    image_path = image_path or ep.image_file
    qs = questions if questions is not None else ep.load_questions(with_answers=False)
    src = SOURCES[run]
    parses = stored_parses(qs, replay_root, src["b2"])
    a_recs = source_records(src["a"], replay_root)
    images = {i: image_path(i) for i in sorted({q["image_id"] for q in qs})}
    with tempfile.TemporaryDirectory() as tmp:
        scenes, missing = claude_scenes(images, copy_scenes(src["a"], Path(tmp) / "scenes", replay_root))
        check = engine_check(qs, scenes, image_path, replay_root, src["a"])
    out = {"run": run, "sources": src, "stored_failed_reads": len(stored_failed_reads(replay_root, src["b2"])),
           "questions": len(qs), "images": len(images),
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
    def runs_arg(s: str) -> tuple[int, ...]:
        return tuple(int(x) for x in s.split(","))

    pf = sub.add_parser("preflight")
    pf.add_argument("--run", type=int, choices=RUNS, default=1)
    sub.add_parser("estimate")
    fz = sub.add_parser("freeze")
    fz.add_argument("--runs", type=runs_arg, default=(1,), help="1 (run 1's record) or 2,3")
    rp = sub.add_parser("report")
    rp.add_argument("--grades", choices=["owner", "judge"], default="owner")
    rp.add_argument("--runs", type=runs_arg, default=(1,), help="1 (run 1's table) or 1,2,3 (the 3-run table)")
    bs = sub.add_parser("blind-sheet")
    bs.add_argument("--runs", type=runs_arg, default=(1,), help="1, or 2,3 (carries run 1's grades over)")
    ig = sub.add_parser("import-grades")
    ig.add_argument("--sheet", type=Path, help="the filled blind sheet (default: the one blind-sheet wrote)")
    ig.add_argument("--runs", type=runs_arg, default=(1,))
    r = sub.add_parser("run")
    r.add_argument("--row", required=True, choices=ROWS)
    r.add_argument("--run", type=int, choices=RUNS, default=1)
    r.add_argument("--confirm-frozen", action="store_true")
    r.add_argument("--max-spend", type=float, default=0.0)
    r.add_argument("--no-judge", action="store_true",
                   help="no Claude call: the owner grades Natural QA by hand (owner, 2026-12-05)")
    a = ap.parse_args()
    if a.cmd == "preflight":
        preflight(run=a.run)
    elif a.cmd == "estimate":
        print(json.dumps(estimate(), indent=2))
    elif a.cmd in ("freeze", "report", "blind-sheet", "import-grades") and a.runs not in ((1,), (2, 3), (1, 2, 3)):
        raise SystemExit("--runs is 1, 2,3 or 1,2,3")
    elif a.cmd == "freeze":
        write_frozen(runs=a.runs)
    elif a.cmd == "report":
        if a.runs == (1,):
            report(grades=a.grades)
        else:
            report_runs(runs=(1, 2, 3))
    elif a.cmd == "blind-sheet":
        blind_sheet() if a.runs == (1,) else blind_sheet_23()
    elif a.cmd == "import-grades":
        import_grades(a.sheet) if a.runs == (1,) else import_grades_23(a.sheet)
    else:
        if not a.no_judge and a.max_spend <= 0:
            raise SystemExit("with the judge, run needs --max-spend (the owner approves the estimate first)")
        run_row(a.row, a.max_spend, confirm_frozen=a.confirm_frozen, judge=not a.no_judge, run=a.run)


if __name__ == "__main__":
    main()
