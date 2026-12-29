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

**The fine-tuned sign model joined to the 27B (owner, 2026-12-29: "Prepare both rows";
docs/plans/finetune-perception-joined.md).** The fine-tuned 9B's sign names are put into the 27B's stored scenes
(vqa/perception/sign_names.py), and nothing is parsed: `--row signs` runs the 27B's stored parses and is compared with
B-Qwen's run 1; `--row both` runs the stored parses of the fine-tuned parser's run and is compared with that run. A
question whose photo the join leaves unchanged has the same scene, program and rules as in the compared run, so it keeps
that run's stored answer; only the others are answered again, by the rules and the 27B writer.

    .venv/bin/python eval/e2e_private_ft.py check-joined                 # counts only, no model call
    .venv/bin/python eval/e2e_private_ft.py freeze --row signs           # and --row both; commit both
    .venv/bin/python eval/e2e_private_ft.py photos                       # only after both records exist
    .venv/bin/python eval/e2e_private_ft.py run --row signs --confirm-frozen --names FILE       # and --row both

**The fine-tuned 9B reading alone (owner, 2026-12-29: "I want the finetuned model run alone without 27B in the
perception", "Read twice").** `--row alone`, once: the fine-tuned 9B reads every photo and its boards with today's
prompts (`read-alone`, kept in the replay folder), and its own sign names are joined to that reading. No 27B reading is
used. The 27B's stored parses and the 27B writer are B-Qwen's, so only perception differs from B-Qwen's run 1. It was
decided after the Yes/No and decided counts of rows signs and both were seen. Set for all three steps:
VQA_LOCAL_MODEL (the 27B), VQA_LOCAL_VISION_MODEL (the 9B, see NINE) and the URLs of their servers.

    .venv/bin/python eval/e2e_private_ft.py freeze --row alone
    .venv/bin/python eval/e2e_private_ft.py read-alone                   # the 9B's server
    .venv/bin/python eval/e2e_private_ft.py run --row alone --confirm-frozen --names FILE       # the 27B's server

**The untuned 9B reading alone (owner, 2026-12-29: "run the untuned 9B on the private photos").** `--row alone_untuned`,
once: the "before" row of row alone. The same model file without the adapter reads every photo and its boards with today's
prompts (`read-alone --row alone_untuned`); it has no sign names to join, so `run` takes no `--names`. It was decided after
row alone's graded accuracy was known.
"""

from __future__ import annotations

import argparse
import copy
import datetime as dt
import hashlib
import json
import shutil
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
    joined: str | None = None                           # the row whose stored parses and answers it starts from: qwen | ft
    alone: bool = False                                 # the 9B's own readings in place of the 27B's
    names: bool = True                                  # a joined row takes the fine-tuned 9B's sign names (--names)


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
                   "private-ftfull-", "private_ft_full_aggregate_", True),
    "signs": Row("system_b_qwen", "B-Qwen with the fine-tuned 9B's sign names on the private test, one run (owner, 2026-12-29)",
                 ROOT / "eval" / "frozen_private_signs.json", ROOT / "eval" / "private_signs_ran.json", "private-signs-",
                 "private_signs_aggregate_", False, "qwen"),
    "both": Row("system_b_ft", "the self-hosted system with the fine-tuned parser and the fine-tuned 9B's sign names on the "
                               "private test, one run (owner, 2026-12-29)",
                ROOT / "eval" / "frozen_private_signs_parser.json", ROOT / "eval" / "private_signs_parser_ran.json",
                "private-both-", "private_signs_parser_aggregate_", True, "ft"),
    "alone": Row("system_b_qwen", "B-Qwen with the fine-tuned 9B reading the photos alone (its full reading and its sign names) "
                                  "on the private test, one run (owner, 2026-12-29)",
                 ROOT / "eval" / "frozen_private_9b_alone.json", ROOT / "eval" / "private_9b_alone_ran.json", "private-alone-",
                 "private_9b_alone_aggregate_", False, "qwen", True),
    "alone_untuned": Row("system_b_qwen", "B-Qwen with the untuned 9B reading the photos alone on the private test, one run "
                                          "(owner, 2026-12-29; decided after row alone's accuracy was known)",
                         ROOT / "eval" / "frozen_private_untuned9b_alone.json", ROOT / "eval" / "private_untuned9b_alone_ran.json",
                         "private-aloneuntuned-", "private_untuned9b_alone_aggregate_", False, "qwen", True, False)}
JOINED = tuple(k for k, r in ROWS.items() if r.joined and not r.alone)
# the fine-tuned 9B as its server runs it, and where its readings of the private photos are kept
NINE = {"model": "qwen3.5-9b-signs-ft", "model_file_sha256": "d784ce9eda1a5a7b51e8f705a9e6310844bf4f173654d115823c775fdea56d43",
        "mmproj_sha256": "97f420245a85ce129bb764e86a5e21e27d782fe6d6056c6839b9c5fdb8f38289",
        "adapter_gguf_sha256": "b3fe1bd48d950eda3c99d33988da547867120be3809454adb871106a034f4961", "llama_cpp": "441d0459869d534e94919e61c2193b4b7e8ef4a4"}
UNTUNED_NINE = {**NINE, "model": "qwen3.5-9b-q4_k_m", "adapter_gguf_sha256": None}
READER = {"alone": NINE, "alone_untuned": UNTUNED_NINE}
READING = {"alone": "alone-reading", "alone_untuned": "alone-untuned-reading"}
JOIN_CODE = ROOT / "vqa" / "perception" / "sign_names.py"
SENTINEL = ROWS["ft"].sentinel


def qwen_run(sentinel: Path = QWEN_SENTINEL) -> str:
    return json.loads(Path(sentinel).read_text(encoding="utf-8"))["run_id"]


def base_run(row: str, sentinel: Path = QWEN_SENTINEL, ft_sentinel: Path | None = None) -> str:
    """The run a joined row starts from and is compared with."""
    return qwen_run(sentinel if ROWS[row].joined == "qwen" else ft_sentinel or SENTINEL)


def parse_run(row: str, sentinel: Path = QWEN_SENTINEL, ft_sentinel: Path | None = None) -> str:
    """The run whose stored parses a joined row uses: the 27B's (as B-Qwen did) or the fine-tuned parser's."""
    return SOURCE if ROWS[row].joined == "qwen" else base_run(row, sentinel, ft_sentinel)


# ---------------------------------------------------------------- free checks (counts only)

def engine_check(replay_root: Path = ab.REPLAY, sentinel: Path = QWEN_SENTINEL, engine: Any = None,
                 image_path=ep.image_file) -> dict[str, int]:
    """A run's stored programs and B-Qwen's scenes through today's rules, against the verdicts the run recorded."""
    from vqa.pipeline import Pipeline
    from vqa.schemas import QueryProgram

    run = qwen_run(sentinel)
    recs = ab.source_records(run, replay_root)
    c: Counter = Counter()
    with tempfile.TemporaryDirectory() as tmp:
        pipe = Pipeline(freeze.pipeline_config("system_b_qwen", cache_dir=ab.copy_scenes(SOURCE, Path(tmp) / "s", replay_root),
                                               answer_fallback=False), sdk=NoClaude())
        images = {r["image_id"]: image_path(r["image_id"]) for r in recs.values()}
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

def live_record(replay_root: Path = ab.REPLAY, sentinel: Path = QWEN_SENTINEL, row: str = "ft",
                ft_sentinel: Path | None = None, reader: dict | None = None) -> dict[str, Any]:
    from eval.finetune import sign_photos as sp

    final = json.loads(FINAL_MODEL.read_text(encoding="utf-8"))
    rec = {"what": ROWS[row].what,
           "profile": f"private_{row}",
           "system": freeze.live(profile=ROWS[row].profile),
           **({"final_model": final} if ROWS[row].adapter else
              {"parser_file": {k: final[k] for k in ("model", "model_sha256")}, "adapter": None}),
           "scenes_from": {"run": SOURCE, "records_sha256": ab.source_sha(SOURCE, replay_root)},
           "compared_with": {"row": "ablation row qwen, run 1", "run": qwen_run(sentinel)}}
    if ROWS[row].joined:
        base, parses = base_run(row, sentinel, ft_sentinel), parse_run(row, sentinel, ft_sentinel)
        rec |= {"compared_with": {"row": ROWS[row].joined, "run": base, "records_sha256": ab.source_sha(base, replay_root)},
                "parses_from": {"run": parses, "records_sha256": ab.source_sha(parses, replay_root)},
                "sign_names": {**(reader or sp.reader_id()), "join_sha256": hashlib.sha256(JOIN_CODE.read_bytes()).hexdigest()}}
        if ROWS[row].joined == "qwen":
            rec = {k: v for k, v in rec.items() if k not in ("parser_file", "adapter")}
        if ROWS[row].alone:
            rec["scenes_from"] = {"run": None, "read_by": READER[row]}
        if not ROWS[row].names:
            del rec["sign_names"]
    return json.loads(json.dumps(rec, default=str))


def write_frozen(path: Path | None = None, replay_root: Path = ab.REPLAY, sentinel: Path = QWEN_SENTINEL,
                 row: str = "ft", **joined: Any) -> Path:
    path = path or ROWS[row].frozen
    if Path(path).exists():
        raise SystemExit(f"{Path(path).name} exists; the freeze is written once")
    Path(path).write_text(json.dumps(live_record(replay_root, sentinel, row, **joined), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"freeze record -> {path}")
    return Path(path)


# ---------------------------------------------------------------- the run

def guards(*, row: str = "ft", frozen: Path | None = None, sentinel: Path | None = None, qwen_sentinel: Path = QWEN_SENTINEL,
           replay_root: Path = ab.REPLAY, out_dir: Path = ep.OUT, git=freeze.git_state, ignored=ep.git_ignores,
           resume: bool = False, **joined: Any) -> dict:
    frozen, sentinel = frozen or ROWS[row].frozen, sentinel or ROWS[row].sentinel
    g = git()
    if not g["clean"]:
        raise SystemExit("the git working tree is not clean: commit or remove these first:\n  " + "\n  ".join(g["dirty"]))
    if not Path(frozen).exists():
        raise SystemExit(f"{Path(frozen).name} is missing: write it first (freeze)")
    if d := freeze.diff(freeze.load(frozen), live_record(replay_root, qwen_sentinel, row, **joined)):
        raise SystemExit("the live configuration differs from the freeze record:\n  " + "\n  ".join(d))
    if resume:                                                   # only a run that stopped before its aggregate
        mark = json.loads(Path(sentinel).read_text(encoding="utf-8")) if Path(sentinel).exists() else {}
        if mark.get("status") != "started" or mark["frozen_record_sha256"] != hashlib.sha256(Path(frozen).read_bytes()).hexdigest():
            raise SystemExit(f"row {row} has no stopped run with this freeze record to finish")
    if (Path(sentinel).exists() and not resume) or list(Path(out_dir).glob(f"{ROWS[row].aggregate_prefix}*.json")):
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
        expected: dict | None = ep.EXPECTED, adapter: Callable[[str], None] | None = None, names: Path | None = None,
        resume: bool = False, **joined: Any) -> Path:
    """`resume` finishes the row's one run after the program stopped: same run id and scenes, the answers it already
    gave are kept as they are, and only the questions after them are answered."""
    from eval.finetune import sign_photos as sp

    if not confirm_frozen:
        raise SystemExit("the private run uses its frozen configuration: pass --confirm-frozen")
    spec = ROWS[row]
    if (bool(spec.joined) and spec.names) != bool(names):
        raise SystemExit(f"row {row} {'takes no' if names else 'needs'} --names")
    frozen, sentinel = frozen or spec.frozen, sentinel or spec.sentinel
    adapter = adapter or (lambda url: adapter_on(url, spec.adapter))
    g = guards(row=row, frozen=frozen, sentinel=sentinel, qwen_sentinel=qwen_sentinel, replay_root=replay_root, out_dir=out_dir,
               git=git, ignored=ignored, resume=resume, **joined)
    image_path = image_path or ep.image_file
    qs = questions if questions is not None else ep.load_questions()
    counts = ep.preflight(qs, image_path, expected=expected)
    images = {i: image_path(i) for i in sorted({q["image_id"] for q in qs})}
    base: dict[str, dict] = {}
    if spec.joined:
        if spec.names:
            reader = joined.get("reader") or sp.reader_id()
            named = sp.names(names, images, reader)
        base = ab.source_records(base_run(row, qwen_sentinel, joined.get("ft_sentinel")), replay_root)
        if set(q["id"] for q in qs) - set(base):
            raise SystemExit("the compared run doesn't hold every question")

    unread, no_boards = None, 0
    if spec.alone:
        mark_ = Path(replay_root) / READING[row] / "reading.json"
        reading = json.loads(mark_.read_text(encoding="utf-8")) if mark_.exists() else {}
        if not reading.get("finished") or reading.get("model") != READER[row]:
            raise SystemExit("the 9B hasn't read all the private photos: read-alone first")
        unread, no_boards = set(reading["failed"]), len(reading["no_boards"])

    stopped = json.loads(Path(sentinel).read_text(encoding="utf-8")) if resume else None
    run_id = stopped["run_id"] if stopped else f"{spec.run_prefix}{uuid.uuid4().hex[:12]}"
    replay = Path(replay_root) / run_id
    done: dict[str, dict] = {}
    if stopped:
        done = ab.source_records(run_id, replay_root)
        if list(done) != [q["id"] for q in qs][:len(done)]:
            raise SystemExit("the stopped run's answers aren't the first questions, in order")
        shutil.copy(replay / "records.jsonl", replay / f"records_first_{len(done)}.jsonl")
    else:
        replay.mkdir(parents=True)
        ab.copy_scenes(READING[row] if spec.alone else SOURCE, replay / "scenes", replay_root)
    pipe, scenes, failed = stored_scenes(spec.profile, images, replay / "scenes", replay_root, unread, no_boards)
    # all stop here, before the sentinel, on any gap
    served = (writer_ready(pipe, row) if spec.alone else ab.check_local(pipe, yolo=False)["local"] if spec.joined
              else check_servers(pipe, adapter))
    changed, join_counts = set(images), Counter()
    if spec.joined:
        if spec.names:
            scenes, changed, join_counts = joined_scenes(scenes, images, named, set(reader["listed"]), pipe.engine.catalog)
            shutil.copy(names, replay / "sign_names.jsonl")
        if spec.alone:
            changed = set(images)                              # another reader: no answer of the compared run is kept
        # a photo the 27B couldn't read keeps its stored result, so its questions need no parse; with another reader
        # every question is answered again, and the pipeline parses it even when its photo couldn't be read
        pipe.parser = ab.IdParser(ab.stored_parses([q for q in qs if spec.alone or q["image_id"] not in failed], replay_root,
                                                   parse_run(row, qwen_sentinel, joined.get("ft_sentinel"))))
    ab.use_scenes(pipe, scenes)

    now = lambda: dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")  # noqa: E731
    mark = {"what": f"{spec.what}; its existence blocks a second run",
            "run_id": run_id, "started": now(), "git_commit": g["commit"], "status": "started",
            "frozen_record_sha256": hashlib.sha256(Path(frozen).read_bytes()).hexdigest(),
            "replay_dir": f"{Path(replay_root).name}/{run_id}"}
    if stopped:
        mark = {**stopped, "resumed": now(), "resumed_git_commit": g["commit"], "answers_kept": len(done)}
    Path(sentinel).write_text(json.dumps(mark, indent=2) + "\n", encoding="utf-8")

    records: list[dict] = []
    with open(replay / "records.jsonl", "w", encoding="utf-8") as f, open(replay / ab.GRADES, "w", encoding="utf-8") as gf:
        for n, q in enumerate(qs, 1):
            if q["id"] in done:
                rec = dict(done[q["id"]])
            elif spec.joined and q["image_id"] not in changed:   # same scene, program and rules as the compared run
                rec = dict(base[q["id"]])
            else:
                if spec.joined:
                    pipe.parser.current = q["id"]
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
              "stored_failed_reads": len(failed),
              **({"resumed": mark["resumed"], "answers_kept": len(done)} if stopped else {}),
              **({"join": {"photos_changed": len(changed), "photos": len(images), **join_counts,
                           "questions_answered_again": sum(q["image_id"] in changed for q in qs),
                           "names_sha256": hashlib.sha256(Path(names).read_bytes()).hexdigest()}} if names else {}),
              "parse_status": dict(Counter(r["parse_status"] for r in records)),
              "frozen_record_sha256": mark["frozen_record_sha256"],
              "grading": "Yes/No by mapping; Natural QA by the owner's hand", **ep.aggregate(records)}
    out = Path(out_dir) / f"{spec.aggregate_prefix}{run_id}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    mark.update(status="finished", finished=report["finished"], report=out.name)
    Path(sentinel).write_text(json.dumps(mark, indent=2) + "\n", encoding="utf-8")
    print(f"aggregate report -> {out}")
    return out


# ---------------------------------------------------------------- the joined rows

def photos(*, questions: list[dict] | None = None, image_path=ep.image_file, folder: Path | None = None,
           frozen: list[Path] | None = None) -> Path:
    """The private photos for the 9B on the GPU machine, outside the repo. Only once both rows are frozen."""
    from eval.finetune import sign_photos as sp

    if missing := [p.name for p in frozen or [ROWS[r].frozen for r in JOINED] if not p.exists()]:
        raise SystemExit(f"freeze both rows before any model reads a private photo; missing: {', '.join(missing)}")
    qs = questions if questions is not None else ep.load_questions(with_answers=False)
    return sp.export("private", {i: image_path(i) for i in sorted({q["image_id"] for q in qs})}, folder or sp.OUT)


def read_alone(*, row: str = "alone", questions: list[dict] | None = None, image_path=ep.image_file, replay_root: Path = ab.REPLAY,
               adapter: Callable[[str], None] | None = None, **guard: Any) -> Path:
    """The row's 9B reads each private photo (and its boards) once, after the freeze. A lost connection stops it;
    started again, it goes on with the photos not read yet. A photo it can't read stays unread."""
    from vqa.pipeline import Pipeline

    guards(row=row, replay_root=replay_root, **guard)
    folder, nine = Path(replay_root) / READING[row], READER[row]
    mark = folder / "reading.json"
    done = json.loads(mark.read_text(encoding="utf-8")) if mark.exists() else {"model": nine, "failed": {}, "no_boards": [], "finished": False}
    if done["finished"]:
        raise SystemExit("the 9B has already read the private photos; it reads them once")
    pipe = Pipeline(freeze.pipeline_config(ROWS[row].profile, cache_dir=folder / "scenes", cache_only=False, answer_fallback=False),
                    sdk=NoClaude())
    client = pipe._vision_client
    if client.model.removeprefix("local:") != nine["model"]:
        raise SystemExit(f"the photos must be read by {nine['model']}, not {client.model}")
    client.ensure_model()
    (adapter or (nine_on if nine["adapter_gguf_sha256"] else lambda url: adapter_on(url, False)))(client.base_url)
    qs = questions if questions is not None else ep.load_questions(with_answers=False)
    images = {i: image_path(i) for i in sorted({q["image_id"] for q in qs})}
    folder.mkdir(parents=True, exist_ok=True)
    for n, (i, path) in enumerate(images.items(), 1):
        if i not in done["failed"]:
            res, info = pipe._perceive(path)
            if not res.ok or res.scene is None:
                error = str(info.get("error"))
                if "LocalCallError" in error and "no reply within" not in error:
                    raise SystemExit(f"the server was lost at photo {n}: start read-alone again")
                done["failed"][i] = error.split(":")[0]
            elif (info.get("guide") or {}).get("ok") is False and i not in done["no_boards"]:
                done["no_boards"].append(i)                      # the scene is used without its boards, as in the pipeline
        mark.write_text(json.dumps(done), encoding="utf-8")
        print(f"[{n}/{len(images)}]", flush=True)                # a counter only
    done["finished"] = True
    mark.write_text(json.dumps(done), encoding="utf-8")
    print(f"{len(images)} photos, {len(done['failed'])} it couldn't read -> {folder.name}")
    return folder


def nine_on(base_url: str) -> None:
    """The 9B's server must have the sign adapter loaded, alone and at full strength."""
    with urllib.request.urlopen(f"{base_url.rstrip('/').removesuffix('/v1')}/lora-adapters", timeout=30) as r:
        got = json.loads(r.read())
    if len(got) != 1 or got[0].get("scale") != 1.0 or not str(got[0].get("path", "")).endswith("signs_adapter.gguf"):
        raise SystemExit(f"the 9B's server must serve signs_adapter.gguf alone at scale 1, not {got}")


def writer_ready(pipe, row: str) -> dict[str, str]:
    from vqa.llm.local_client import LocalLLMClient

    c = pipe.writer.llm
    if not isinstance(c, LocalLLMClient):
        raise SystemExit(f"the writer must be local; it is {type(c).__name__}")
    try:
        c.ensure_model()
    except Exception as e:
        raise SystemExit(f"the local writer model is not ready: {e}") from e
    return {"writer": c.model, "vision": f"{READER[row]['model']} (stored readings)"}


def stored_scenes(profile: str, images: dict[str, Path], cache_dir: Path, replay_root: Path,
                  failed: set[str] | None = None, no_boards: int = 0) -> tuple[Any, dict[str, Any], set[str]]:
    """(the pipeline, the stored scenes, the photos whose reading failed). Stops on a missing scene."""
    from vqa.pipeline import Pipeline

    pipe = Pipeline(freeze.pipeline_config(profile, cache_dir=cache_dir, cache_only=False, answer_fallback=False), sdk=NoClaude())
    failed = ab.stored_failed_reads(replay_root, SOURCE) if failed is None else failed
    scenes, missing = ab.qwen_scenes(pipe, images, failed)
    if missing != no_boards:
        raise SystemExit(f"{missing - no_boards} of {len(images)} photos have no stored scene; nothing was run")
    return pipe, scenes, failed


def check_joined(*, questions: list[dict] | None = None, image_path=ep.image_file, replay_root: Path = ab.REPLAY,
                 qwen_sentinel: Path = QWEN_SENTINEL, ft_sentinel: Path | None = None) -> dict[str, Any]:
    """Counts only, before renting: every stored input is there, and today's rules still give the compared runs' verdicts."""
    qs = questions if questions is not None else ep.load_questions(with_answers=False)
    images, out = {i: image_path(i) for i in sorted({q["image_id"] for q in qs})}, {"questions": len(qs)}
    out["photos"] = len(images)
    with tempfile.TemporaryDirectory() as tmp:
        for row in JOINED:
            _, _, failed = stored_scenes(ROWS[row].profile, images, ab.copy_scenes(SOURCE, Path(tmp) / row, replay_root), replay_root)
            readable = [q for q in qs if q["image_id"] not in failed]
            base = ab.source_records(base_run(row, qwen_sentinel, ft_sentinel), replay_root)
            out[row] = {"unreadable_photos": len(failed), "stored_parses": len(ab.stored_parses(readable, replay_root, parse_run(row, qwen_sentinel, ft_sentinel))),
                        "stored_answers": sum(q["id"] in base for q in qs),
                        "rules": engine_check(replay_root, qwen_sentinel if ROWS[row].joined == "qwen" else ft_sentinel or SENTINEL,
                                              image_path=image_path)}
            if out[row]["stored_answers"] != len(qs) or out[row]["rules"].get("different_verdict"):
                raise SystemExit(f"row {row} can't start from its compared run: {out[row]}")
    print(json.dumps(out, indent=1))
    return out


def joined_scenes(scenes: dict[str, Any], images: dict[str, Path], named: dict[str, list[str]], listed: set[str],
                  catalog: Any) -> tuple[dict[str, Any], set[str], Counter]:
    """The scenes with the 9B's names, and the photos they changed. A failed reading stays failed, as in the compared run."""
    from vqa.perception.sign_names import join

    out, changed, n = {}, set(), Counter()
    for i, path in images.items():
        res, info = scenes[str(path)]
        if res.ok and res.scene is not None:
            res = copy.copy(res)
            res.scene, d = join(res.scene, named[i], listed, catalog)
            n.update(d)
            if any(d.values()):
                changed.add(i)
                info = {**info, "sign_names": d}
        out[str(path)] = (res, info)
    return out, changed, n


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("preflight")
    fz, rn = sub.add_parser("freeze"), sub.add_parser("run")
    rn.add_argument("--confirm-frozen", action="store_true")
    for x in (fz, rn):
        x.add_argument("--row", choices=list(ROWS), default="ft")
    rn.add_argument("--names", type=Path, help="rows signs and both: the 9B's sign names (train_signs.py answer)")
    rn.add_argument("--resume", action="store_true", help="finish the row's one run after the program stopped")
    sub.add_parser("check-joined")
    sub.add_parser("photos")
    sub.add_parser("read-alone").add_argument("--row", choices=list(READER), default="alone")
    a = ap.parse_args()
    if a.cmd == "preflight":
        preflight()
    elif a.cmd == "freeze":
        write_frozen(row=a.row)
    elif a.cmd == "check-joined":
        check_joined()
    elif a.cmd == "photos":
        photos()
    elif a.cmd == "read-alone":
        read_alone(row=a.row)
    else:
        run(row=a.row, confirm_frozen=a.confirm_frozen, names=a.names, resume=a.resume)


if __name__ == "__main__":
    main()
