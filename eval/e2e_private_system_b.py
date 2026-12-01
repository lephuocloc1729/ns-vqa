"""System B on the private test: 3 runs for the committee comparison. Aggregate only.

The owner's exception of 2026-12-01 (CLAUDE.md, "Dataset rules"; docs/plans/committee-review-3.md
part 4): System B (YOLO26 perception and self-hosted models with the same rules; profile
`system_b`) runs 3 times on the private test, reported as mean and spread like System A's 3
frozen phase52 runs. Nothing is tuned between runs, and all three are reported, never the best.

It is scoring code like `eval/e2e_private.py`, whose question loading, grading, owner sheet,
features and aggregate it reuses: the private answers are read here, in memory, graded and summed,
and never printed or written outside the owner's gitignored grading sheet.

**Guards**, all checked before the sentinel is written:
- `--confirm-frozen` and a clean git working tree;
- the live configuration equals `eval/frozen_system_b.json` (profile `system_b`). The record pins
  the pipeline switches, every prompt id, the engine code, the YOLO manifest's sha256, the reader
  and scope prompts, and the local model id of each role (from `VQA_LOCAL_*`);
- the YOLO weights match the manifest, and the local server serves each role's model id
  (`--alias`), so no output is ever recorded under the wrong model;
- the run has never run: run N's sentinel (`eval/private_system_b_ran.json`, `..._2.json`,
  `..._3.json`) doesn't exist, every earlier run finished on the same freeze record, and every
  System B aggregate present belongs to an earlier run;
- 146 questions on 104 images, every image resolves (counts only); git ignores the replay folder.

The sentinel is written before the first call, so a run that stops part way still counts.

**It never touches System A's benchmark records**: its sentinels, run ids (`system-b-…`),
replay folders (`cache/private_run/system-b-<id>/`), owner sheet (`owner_grading_system_b.csv`)
and aggregates (`eval/runs/e2e/private_system_b_aggregate_<id>.json`) all have their own names.

**Answer fallback off**, as System A's runs: the rules-only figures. **The judge** is System A's
(Claude Opus, `eval/judge.py`), so both systems are graded alike; it is the only Claude call, behind
the spend guard (`--max-spend`). System B itself makes none.

    .venv/bin/python eval/e2e_private_system_b.py estimate
    .venv/bin/python eval/e2e_private_system_b.py run --run 1 --confirm-frozen --max-spend 1
    .venv/bin/python eval/e2e_private_system_b.py run --run 2 --confirm-frozen --max-spend 1
    .venv/bin/python eval/e2e_private_system_b.py run --run 3 --confirm-frozen --max-spend 1
    .venv/bin/python eval/e2e_private_system_b.py run --system system_b2 --run 1 --confirm-frozen --max-spend 1

System B v2 (`--system system_b2`, owner 2026-12-01) has the same guards with its own names:
`eval/frozen_system_b2.json`, `eval/private_system_b2_ran*.json`, run ids `system-b2-…`,
`owner_grading_system_b2.csv` and `private_system_b2_aggregate_<id>.json`.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import sys
import uuid
from pathlib import Path
from typing import Any, Callable

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eval import e2e_eval as ee  # noqa: E402
from eval import e2e_private as ep  # noqa: E402
from eval import freeze  # noqa: E402

PROFILE = "system_b"
SYSTEM = "system_b_rules_only"
RUNS = (1, 2, 3)
SENTINEL = ROOT / "eval" / "private_system_b_ran.json"
OUT = ep.OUT
AGGREGATE_PREFIX = "private_system_b_aggregate_"
REPLAY = ep.REPLAY
RUN_PREFIX = "system-b-"
OWNER_SHEET = "owner_grading_system_b.csv"
ANSWER_FALLBACK = False
# The judge on Natural QA answers is the only spend: about $0.0056 an answer (RATES_47).
JUDGE_PER_ANSWER = ep.RATES_47["judge_per_answer"]

# System B v2 (owner, 2026-12-01: "Yes, 3 v2 runs"): its own freeze record, sentinels, run ids,
# aggregates and owner sheet, so neither system's records ever meet the other's.
VARIANTS: dict[str, dict[str, Any]] = {
    "system_b": {"profile": PROFILE, "system": SYSTEM, "sentinel": SENTINEL, "prefix": AGGREGATE_PREFIX,
                 "run_prefix": RUN_PREFIX, "sheet": OWNER_SHEET, "frozen": freeze.FROZEN_SYSTEM_B,
                 "label": "System B"},
    "system_b2": {"profile": "system_b2", "system": "system_b2_rules_only",
                  "sentinel": ROOT / "eval" / "private_system_b2_ran.json",
                  "prefix": "private_system_b2_aggregate_", "run_prefix": "system-b2-",
                  "sheet": "owner_grading_system_b2.csv", "frozen": freeze.FROZEN_SYSTEM_B2,
                  "label": "System B v2"},
}


def sentinel_for(run: int, base: Path = SENTINEL) -> Path:
    return ep.sentinel_for(run, base)


def local_clients(pipe) -> dict[str, Any]:
    """The pipeline's self-hosted clients by role."""
    from vqa.llm.local_client import LocalLLMClient

    cs = {"parser": pipe.parser.llm, "writer": pipe.writer.llm, "vision": pipe._vision_client,
          "answer_fallback": pipe.fallback.llm}
    return {k: c for k, c in cs.items() if isinstance(c, LocalLLMClient)}


def check_backends(pipe) -> dict[str, Any]:
    """Before the sentinel: the YOLO weights load (checked against the manifest), and the local
    server serves every role's model id. Returns what each server says it serves."""
    det = pipe.detector()
    served: dict[str, Any] = {}
    clients = local_clients(pipe)
    if len(clients) != 4:
        raise SystemExit(f"System B runs every model locally; local roles: {sorted(clients)}")
    for role, c in clients.items():
        try:
            c.ensure_model()
        except Exception as e:                       # LocalCallError or a refused connection
            raise SystemExit(f"the local {role} model is not ready: {e}") from e
        served[role] = {"model": c.model, "base_url": c.base_url, "served": c.served_models()}
    return {"detector": getattr(det, "model_id", None), "local": served}


def guards(*, run: int, out_dir: Path = OUT, sentinel: Path | None = None, frozen: Path | None = None,
           replay_root: Path = REPLAY, git=freeze.git_state, ignored=ep.git_ignores,
           system: str = "system_b") -> dict:
    v = VARIANTS[system]
    sentinel = sentinel or v["sentinel"]
    frozen = frozen or v["frozen"]
    if run not in RUNS:
        raise SystemExit(f"--run must be one of {list(RUNS)}; got {run}")
    g = git()
    if not g["clean"]:
        raise SystemExit("the git working tree is not clean: commit or remove these first:\n  "
                         + "\n  ".join(g["dirty"]))
    if (prof := freeze.profile_of(freeze.load(frozen))) != v["profile"]:
        raise SystemExit(f"{v['label']} runs with the {v['profile']} freeze only; {Path(frozen).name} is {prof}")
    if d := freeze.check(frozen):
        raise SystemExit("the live configuration differs from the freeze record:\n  " + "\n  ".join(d))
    mine = sentinel_for(run, sentinel)
    if mine.exists():
        raise SystemExit(f"{v['label']} private run {run} has already run ({mine.name}); each run runs once")
    allowed = ep._earlier_runs(run, Path(sentinel), Path(frozen))
    present = ({p.name for p in Path(out_dir).glob(f"{v['prefix']}*.json")}
               if Path(out_dir).exists() else set())
    if extra := sorted(present - allowed):
        raise SystemExit(f"a {v['label']} aggregate file already exists in {out_dir} that no earlier run wrote "
                         f"({', '.join(extra)}); run {run} runs once")
    if not ignored(Path(replay_root) / "probe"):
        raise SystemExit(f"git does not ignore {replay_root}: the replay records must stay local")
    return g


def run_private(max_spend: float, *, run: int, confirm_frozen: bool = False, sdk=None,
                questions: list[dict] | None = None, out_dir: Path = OUT,
                image_path: Callable[[str], Path] | None = None, sentinel: Path | None = None,
                frozen: Path | None = None, replay_root: Path = REPLAY, git=freeze.git_state,
                ignored=ep.git_ignores, expected: dict | None = ep.EXPECTED, detector: Any = None,
                system: str = "system_b") -> Path:
    """`detector` replaces the YOLO detector (tests only). `system` is system_b or system_b2."""
    if system not in VARIANTS:
        raise SystemExit(f"--system must be one of {sorted(VARIANTS)}; got {system}")
    v = VARIANTS[system]
    sentinel = sentinel or v["sentinel"]
    frozen = frozen or v["frozen"]
    if not confirm_frozen:
        raise SystemExit(f"{v['label']}'s private runs use its frozen configuration: pass --confirm-frozen")
    g = guards(run=run, out_dir=out_dir, sentinel=sentinel, frozen=frozen, replay_root=replay_root, git=git,
               ignored=ignored, system=system)
    config = freeze.live(profile=v["profile"])
    image_path = image_path or ep.image_file
    qs = questions if questions is not None else ep.load_questions()
    counts = ep.preflight(qs, image_path, expected=expected)

    from eval.judge import Judge
    from vqa.llm.client import LLMClient
    from vqa.llm.spend import SpendGuard
    from vqa.pipeline import Pipeline

    run_id = v["run_prefix"] + uuid.uuid4().hex[:12]
    replay = Path(replay_root) / run_id
    if replay.exists():
        raise SystemExit(f"the replay folder {replay} already exists")
    guard = SpendGuard(max_spend)
    pipe = Pipeline(freeze.pipeline_config(v["profile"], cache_dir=replay / "scenes", cache_only=False,
                                           answer_fallback=ANSWER_FALLBACK), sdk=sdk, guard=guard)
    if detector is not None:
        pipe._detector = detector
    backends = check_backends(pipe)

    started = dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")
    sentinel = sentinel_for(run, sentinel)
    mark = {"what": (f"{v['label']} private run {run} of 3 (owner, 2026-12-01: the committee comparison); "
                     f"its existence blocks a second run {run}"),
            "run": run, "run_id": run_id, "started": started, "git_commit": g["commit"], "status": "started",
            "frozen_record_sha256": hashlib.sha256(Path(frozen).read_bytes()).hexdigest(),
            "replay_dir": f"{Path(replay_root).name}/{run_id}"}
    Path(sentinel).write_text(json.dumps(mark, indent=2) + "\n", encoding="utf-8")

    (replay / "scenes").mkdir(parents=True)
    judge = Judge(llm=LLMClient(model="claude-opus-5-5", guard=guard, sdk=sdk))
    records: list[dict] = []
    sheet_f, sheet = ep.open_owner_sheet(replay / v["sheet"])
    with sheet_f, open(replay / "records.jsonl", "w", encoding="utf-8") as f:
        for n, q in enumerate(qs, 1):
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
            f.write(json.dumps({k: rec[k] for k in ep.RECORD_FIELDS}, ensure_ascii=False, default=str) + "\n")
            f.flush()
            rec["features"] = ep.features(q["question"])
            # a scope-check reply (not a road photo) is not decided by the rules
            rec["decided"] = (rec["answered_by"] == "rules" and rec["trigger"] is None
                              and rec["engine_verdict"] in ep.DECIDED)
            if rec["answered_by"] == "scope_check":
                rec["trigger"] = "scope_check"
            grade = ee.grade(q, a.text, judge)
            rec.update(grade)
            sheet.writerow(ep.owner_sheet_row(q, v["system"], a.text, rec["answered_by"], rec["trigger"], grade))
            sheet_f.flush()
            records.append({k: rec.get(k) for k in ep._KEEP})
            del a, t, rec
            print(f"[{n}/{len(qs)}]  judge spend ${guard.spent:.4f}")        # a counter only
    report = {"what": f"{v['label']} on the private test, aggregate only (committee Review 3, owner 2026-12-01)",
              "system": v["system"], "run": run, "run_id": run_id, "answer_fallback": ANSWER_FALLBACK, **counts,
              "started": started, "finished": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
              "git_commit": g["commit"], "frozen_config": config, "backends": backends,
              "prompt_ids": {k: v["id"] for k, v in config["prompts"].items()},
              "catalog_review": ep.catalog_review(),
              "feature_rules": {k: v.pattern for k, v in ep.FEATURES.items()},
              "spent_usd": round(guard.spent, 4), **ep.aggregate(records)}
    records.clear()
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    out = Path(out_dir) / f"{v['prefix']}{run_id}.json"
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    mark.update(status="finished", finished=report["finished"], report=out.name, spent_usd=report["spent_usd"])
    Path(sentinel).write_text(json.dumps(mark, indent=2) + "\n", encoding="utf-8")
    print(f"aggregate report -> {out}")
    return out


def estimate() -> dict[str, Any]:
    """Counts only (DESIGN.md's 146 questions, 76 Natural QA): no read of the private file. The judge
    is the only API spend; GPU time is counted outside the code."""
    nqa = ep.EXPECTED_TYPES["Natural QA"]
    per_run = nqa * JUDGE_PER_ANSWER * ep.CALIBRATION
    return {"questions": ep.EXPECTED["questions"], "natural_qa_judged_at_most": nqa,
            "judge_per_answer_usd": JUDGE_PER_ANSWER, "calibration": ep.CALIBRATION,
            "api_usd_per_run_at_most": round(per_run, 2), "api_usd_three_runs_at_most": round(3 * per_run, 2),
            "note": "System B makes no Claude call; GPU rental is the other cost"}


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("estimate")
    r = sub.add_parser("run")
    r.add_argument("--run", type=int, required=True, choices=RUNS)
    r.add_argument("--confirm-frozen", action="store_true")
    r.add_argument("--max-spend", type=float, required=True)
    r.add_argument("--system", choices=sorted(VARIANTS), default="system_b",
                   help="system_b (YOLO first) or system_b2 (VLM first, YOLO backup)")
    a = ap.parse_args()
    if a.cmd == "estimate":
        print(json.dumps(estimate(), indent=2))
    else:
        run_private(a.max_spend, run=a.run, confirm_frozen=a.confirm_frozen, system=a.system)


if __name__ == "__main__":
    main()
