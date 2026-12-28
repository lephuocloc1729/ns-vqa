"""The self-hosted system with the fine-tuned parser on the private test, once (owner, 2026-12-28: "Run private
test only"; docs/plans/finetune-parser.md, part 6). Aggregate only.

`system_b_ft` as one more row beside the ablation's B-Qwen (eval/e2e_private_ablation.py, row qwen, run 1), whose
reader, scenes and records it reuses: the 27B's stored scenes of the same source run, the tuned 9B parsing live, the
27B writing live, today's rules, no fallback, no Claude call. Only the parser differs from B-Qwen, as long as today's
rules still give B-Qwen's recorded verdicts (`preflight` counts that).

It is scoring code. The private answers are read only to grade (Yes/No by mapping) and to write the owner's grading
files; Natural QA is graded by the owner. Nothing per question is printed.

**Guards**, before the sentinel: a clean tree, `--confirm-frozen` against `eval/frozen_private_ft.json` (the profile,
every prompt, the rules' code, the local model ids, the approved adapter, the source run's records), no sentinel or
aggregate yet, a stored scene for every photo, both local servers serving their model with the adapter on, git
ignoring the replay folder. It runs once; the sentinel is written before the first call.

    .venv/bin/python eval/e2e_private_ft.py preflight               # counts only, no model call
    .venv/bin/python eval/e2e_private_ft.py freeze                  # once, on the GPU session
    .venv/bin/python eval/e2e_private_ft.py run --confirm-frozen

**The "before" row (owner, 2026-12-28: "untuned 9B full prompt on private test only").** The same system with the
untuned 9B and the full prompt, once, with `--row untuned` after `freeze` and `run`: its own freeze record, sentinel,
run id and aggregate, the same scenes, and a parser server without the adapter.

**The fine-tuned parser with the full prompt (owner, 2026-12-28: "run on the private test").** `--row ft_full`, once: the
approved adapter with the full prompt, on a server with 32,768 tokens per slot. It was decided after the scores of the
other two runs were known, so it is an extra comparison and doesn't replace the fine-tuned row.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import sys
import tempfile
import urllib.request
import uuid
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eval import e2e_eval as ee  # noqa: E402
from eval import e2e_private as ep  # noqa: E402
from eval import e2e_private_ablation as ab  # noqa: E402
from eval import freeze  # noqa: E402
from eval.compare_perception import NoClaude  # noqa: E402

SOURCE = ab.B2_RUN                                      # its scenes, as row qwen's run 1 read them
QWEN_SENTINEL = ROOT / "eval" / "private_ablation_qwen_ran.json"
FINAL_MODEL = ROOT / "eval" / "finetune" / "final_model.json"
TRAIN = ROOT / "eval" / "runs" / "finetune" / "data" / "train.jsonl"


@dataclass(frozen=True)
class Row:
    profile: str
    what: str
    frozen: Path
    sentinel: Path
    run_prefix: str
    aggregate_prefix: str
    adapter: bool                                       # the parser's server has the approved adapter, or none


ROWS = {
    "ft": Row("system_b_ft", "the self-hosted system with the fine-tuned parser on the private test, one run (owner, 2026-12-28)",
              ROOT / "eval" / "frozen_private_ft.json", ROOT / "eval" / "private_ft_ran.json", "private-ft-",
              "private_ft_aggregate_", True),
    "untuned": Row("system_b_9b", "the self-hosted system with the untuned 9B parser and the full prompt on the private "
                                  "test, one run (owner, 2026-12-28)",
                   ROOT / "eval" / "frozen_private_untuned9b.json", ROOT / "eval" / "private_untuned9b_ran.json",
                   "private-untuned9b-", "private_untuned9b_aggregate_", False),
    "ft_full": Row("system_b_ft_full", "the self-hosted system with the fine-tuned parser and the full prompt on the private "
                                       "test, one run (owner, 2026-12-28; decided after the other two runs' scores were known)",
                   ROOT / "eval" / "frozen_private_ft_full.json", ROOT / "eval" / "private_ft_full_ran.json",
                   "private-ftfull-", "private_ft_full_aggregate_", True)}
SENTINEL = ROWS["ft"].sentinel


def qwen_run(sentinel: Path = QWEN_SENTINEL) -> str:
    return json.loads(Path(sentinel).read_text(encoding="utf-8"))["run_id"]


# ---------------------------------------------------------------- free checks (counts only)

def engine_check(replay_root: Path = ab.REPLAY, sentinel: Path = QWEN_SENTINEL, engine: Any = None) -> dict[str, int]:
    """B-Qwen's stored programs and scenes through today's rules, against the verdicts it recorded in December."""
    from vqa.pipeline import Pipeline
    from vqa.schemas import QueryProgram

    run = qwen_run(sentinel)
    recs = ab.source_records(run, replay_root)
    c: Counter = Counter()
    with tempfile.TemporaryDirectory() as tmp:
        pipe = Pipeline(freeze.pipeline_config("system_b_qwen", cache_dir=ab.copy_scenes(SOURCE, Path(tmp) / "s", replay_root),
                                               answer_fallback=False), sdk=NoClaude())
        images = {r["image_id"]: ep.image_file(r["image_id"]) for r in recs.values()}
        scenes, missing = ab.qwen_scenes(pipe, images, ab.stored_failed_reads(replay_root, SOURCE))
        c["scenes_missing"] = missing
        for r in recs.values():
            prog, then = ((r.get("trace") or {}).get("parser") or {}).get("program"), r.get("engine_verdict")
            scene = scenes[str(images[r["image_id"]])][0].scene
            if prog is None or then is None or scene is None:
                c["not_run_by_the_rules"] += 1
                continue
            try:
                now = pipe.engine.answer(scene, QueryProgram.model_validate(prog)).verdict
                now = getattr(now, "value", now)
            except Exception:
                now = "error"
            c["same_verdict" if now == then else "different_verdict"] += 1
            c["decided_changed"] += (then in ep.DECIDED) != (now in ep.DECIDED)
    return dict(c)


def training_overlap(questions: list[str], train: Path = TRAIN) -> dict[str, int]:
    """How many private questions the training data holds, word for word or nearly (the near-copy rule the training
    data was built with). Questions only; no answer is read."""
    from eval.finetune import gen_data as gd

    final = json.loads(FINAL_MODEL.read_text(encoding="utf-8"))
    if hashlib.sha256(train.read_bytes()).hexdigest() != final["train_sha256"]:
        raise SystemExit(f"{train} is not the final model's training data")
    seen = set()
    for line in train.read_text(encoding="utf-8").splitlines():
        user = next(m["content"] for m in json.loads(line)["messages"] if m["role"] == "user")
        seen.add(user.removeprefix("Question: ").split("\nSigns in the scene")[0])
    exact, grams = {gd.norm(s) for s in seen}, [gd.words(s) for s in seen]
    return {"training_questions": len(seen), "private_questions": len(questions),
            "word_for_word": sum(gd.norm(q) in exact for q in questions),
            "near_copies": sum(gd.norm(q) not in exact and gd.near(gd.words(q), grams) for q in questions)}


def preflight() -> dict[str, Any]:
    qs = ep.load_questions(with_answers=False)
    out = {"questions": len(qs), "types": dict(Counter(q["question_type"] for q in qs)),
           "rules_against_december": engine_check(), "training_overlap": training_overlap([q["question"] for q in qs])}
    print(json.dumps(out, indent=1))
    return out


# ---------------------------------------------------------------- the freeze record

def live_record(replay_root: Path = ab.REPLAY, sentinel: Path = QWEN_SENTINEL, row: str = "ft") -> dict[str, Any]:
    final = json.loads(FINAL_MODEL.read_text(encoding="utf-8"))
    rec = {"what": ROWS[row].what,
           "profile": f"private_{row}",
           "system": freeze.live(profile=ROWS[row].profile),
           **({"final_model": final} if ROWS[row].adapter else
              {"parser_file": {k: final[k] for k in ("model", "model_sha256")}, "adapter": None}),
           "scenes_from": {"run": SOURCE, "records_sha256": ab.source_sha(SOURCE, replay_root)},
           "compared_with": {"row": "ablation row qwen, run 1", "run": qwen_run(sentinel)}}
    return json.loads(json.dumps(rec, default=str))


def write_frozen(path: Path | None = None, replay_root: Path = ab.REPLAY, sentinel: Path = QWEN_SENTINEL,
                 row: str = "ft") -> Path:
    path = path or ROWS[row].frozen
    if Path(path).exists():
        raise SystemExit(f"{Path(path).name} exists; the freeze is written once")
    Path(path).write_text(json.dumps(live_record(replay_root, sentinel, row), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"freeze record -> {path}")
    return Path(path)


# ---------------------------------------------------------------- the run

def guards(*, row: str = "ft", frozen: Path | None = None, sentinel: Path | None = None, qwen_sentinel: Path = QWEN_SENTINEL,
           replay_root: Path = ab.REPLAY, out_dir: Path = ep.OUT, git=freeze.git_state, ignored=ep.git_ignores) -> dict:
    frozen, sentinel = frozen or ROWS[row].frozen, sentinel or ROWS[row].sentinel
    g = git()
    if not g["clean"]:
        raise SystemExit("the git working tree is not clean: commit or remove these first:\n  " + "\n  ".join(g["dirty"]))
    if not Path(frozen).exists():
        raise SystemExit(f"{Path(frozen).name} is missing: write it first (freeze)")
    if d := freeze.diff(freeze.load(frozen), live_record(replay_root, qwen_sentinel, row)):
        raise SystemExit("the live configuration differs from the freeze record:\n  " + "\n  ".join(d))
    if Path(sentinel).exists() or list(Path(out_dir).glob(f"{ROWS[row].aggregate_prefix}*.json")):
        raise SystemExit(f"row {row} has already run on the private test; it runs once")
    if not ignored(Path(replay_root) / "probe"):
        raise SystemExit(f"git does not ignore {replay_root}: the replay records must stay local")
    return g


def adapter_on(base_url: str, wanted: bool = True) -> None:
    """The parser's server must have the approved adapter loaded, alone and at full strength, or (`wanted=False`) none."""
    url = f"{base_url.rstrip('/').removesuffix('/v1')}/lora-adapters"
    with urllib.request.urlopen(url, timeout=30) as r:
        got = json.loads(r.read())
    if not wanted:
        if got:
            raise SystemExit(f"the untuned parser's server must serve no adapter, not {got}")
        return
    want = json.loads(FINAL_MODEL.read_text(encoding="utf-8"))["adapter"]
    if len(got) != 1 or got[0].get("scale") != 1.0 or not str(got[0].get("path", "")).endswith(want):
        raise SystemExit(f"the parser's server must serve {want} alone at scale 1, not {got}")


def check_servers(pipe, adapter: Callable[[str], None] = adapter_on) -> dict[str, str]:
    from vqa.llm.local_client import LocalLLMClient

    served = {}
    for role, c in (("parser", pipe.parser.llm), ("writer", pipe.writer.llm), ("vision", pipe._vision_client)):
        if not isinstance(c, LocalLLMClient):
            raise SystemExit(f"the {role} must be local; it is {type(c).__name__}")
        try:
            c.ensure_model()
        except Exception as e:
            raise SystemExit(f"the local {role} model is not ready: {e}") from e
        served[role] = c.model
    adapter(pipe.parser.llm.base_url)
    return served


def run(*, row: str = "ft", confirm_frozen: bool = False, questions: list[dict] | None = None, image_path=None,
        out_dir: Path = ep.OUT, frozen: Path | None = None, sentinel: Path | None = None,
        qwen_sentinel: Path = QWEN_SENTINEL, replay_root: Path = ab.REPLAY, git=freeze.git_state, ignored=ep.git_ignores,
        expected: dict | None = ep.EXPECTED, adapter: Callable[[str], None] | None = None) -> Path:
    from vqa.pipeline import Pipeline

    if not confirm_frozen:
        raise SystemExit("the private run uses its frozen configuration: pass --confirm-frozen")
    spec = ROWS[row]
    frozen, sentinel = frozen or spec.frozen, sentinel or spec.sentinel
    adapter = adapter or (lambda url: adapter_on(url, spec.adapter))
    g = guards(row=row, frozen=frozen, sentinel=sentinel, qwen_sentinel=qwen_sentinel, replay_root=replay_root, out_dir=out_dir,
               git=git, ignored=ignored)
    image_path = image_path or ep.image_file
    qs = questions if questions is not None else ep.load_questions()
    counts = ep.preflight(qs, image_path, expected=expected)
    images = {i: image_path(i) for i in sorted({q["image_id"] for q in qs})}

    run_id = f"{spec.run_prefix}{uuid.uuid4().hex[:12]}"
    replay = Path(replay_root) / run_id
    replay.mkdir(parents=True)
    ab.copy_scenes(SOURCE, replay / "scenes", replay_root)
    pipe = Pipeline(freeze.pipeline_config(spec.profile, cache_dir=replay / "scenes", cache_only=False, answer_fallback=False),
                    sdk=NoClaude())
    served = check_servers(pipe, adapter)                      # stops here, before the sentinel, on any gap
    failed = ab.stored_failed_reads(replay_root, SOURCE)
    scenes, missing = ab.qwen_scenes(pipe, images, failed)
    if missing:
        raise SystemExit(f"{missing} of {len(images)} photos have no stored scene; nothing was run")
    ab.use_scenes(pipe, scenes)

    now = lambda: dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")  # noqa: E731
    mark = {"what": f"{spec.what}; its existence blocks a second run",
            "run_id": run_id, "started": now(), "git_commit": g["commit"], "status": "started",
            "frozen_record_sha256": hashlib.sha256(Path(frozen).read_bytes()).hexdigest(),
            "replay_dir": f"{Path(replay_root).name}/{run_id}"}
    Path(sentinel).write_text(json.dumps(mark, indent=2) + "\n", encoding="utf-8")

    records: list[dict] = []
    with open(replay / "records.jsonl", "w", encoding="utf-8") as f, open(replay / ab.GRADES, "w", encoding="utf-8") as gf:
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
            f.write(json.dumps({k: rec.get(k) for k in ep.RECORD_FIELDS}, ensure_ascii=False, default=str) + "\n")
            f.flush()
            rec["features"] = ep.features(q["question"])
            rec["decided"] = (rec["answered_by"] == "rules" and rec["trigger"] is None
                              and rec["engine_verdict"] in ep.DECIDED)
            if rec["answered_by"] == "scope_check":
                rec["trigger"] = "scope_check"
            rec.update(ee.grade(q, rec["text"], None))          # Yes/No by mapping; Natural QA waits for the owner
            gf.write(json.dumps({"id": q["id"], "question_type": q["question_type"], "correct": rec.get("correct"),
                                 "decided": rec["decided"]}) + "\n")
            gf.flush()
            records.append({k: rec.get(k) for k in (*ep._KEEP, "parse_status")})
            print(f"[{n}/{len(qs)}]", flush=True)               # a counter only
    report = {"what": f"{spec.profile} on the private test, one run, aggregate only", "run_id": run_id, **counts,
              "started": mark["started"], "finished": now(), "git_commit": g["commit"], "served": served,
              "stored_failed_reads": len(failed), "parse_status": dict(Counter(r["parse_status"] for r in records)),
              "frozen_record_sha256": mark["frozen_record_sha256"],
              "grading": "Yes/No by mapping; Natural QA by the owner's hand", **ep.aggregate(records)}
    out = Path(out_dir) / f"{spec.aggregate_prefix}{run_id}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    mark.update(status="finished", finished=report["finished"], report=out.name)
    Path(sentinel).write_text(json.dumps(mark, indent=2) + "\n", encoding="utf-8")
    print(f"aggregate report -> {out}")
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("preflight")
    fz, rn = sub.add_parser("freeze"), sub.add_parser("run")
    rn.add_argument("--confirm-frozen", action="store_true")
    for x in (fz, rn):
        x.add_argument("--row", choices=list(ROWS), default="ft")
    a = ap.parse_args()
    if a.cmd == "preflight":
        preflight()
    elif a.cmd == "freeze":
        write_frozen(row=a.row)
    else:
        run(row=a.row, confirm_frozen=a.confirm_frozen)


if __name__ == "__main__":
    main()
