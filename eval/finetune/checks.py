"""The checks before fine-tuning (docs/runbooks/finetune-checks.md). Local models only: no Claude
call, no private data, nothing trained here.

Test 2, parsing (83 reviewed gold programs):
    .venv/bin/python -m eval.finetune.checks parse --model qwen3.5-9b-q4_k_m --prompt full
    .venv/bin/python -m eval.finetune.checks parse-score RUN [RUN ...]
Test 3, effect on answers (train_dev, System A's stored scenes, engine only):
    .venv/bin/python -m eval.finetune.checks dev-parse --model qwen3.5-9b-q4_k_m --prompt full
    .venv/bin/python -m eval.finetune.checks dev-score [RUN ...]
Test 4, sign reading (set T, 36 hand-checked train photos):
    .venv/bin/python -m eval.finetune.checks signs --model qwen3.5-9b-q4_k_m
    .venv/bin/python -m eval.finetune.checks signs-score [RUN ...]
Test 5, after eval/finetune/train_lora.py (held-out synthetic questions):
    .venv/bin/python -m eval.finetune.checks lora --model qwen3.5-9b-q4_k_m --hf hf_predictions.jsonl
Choosing the fine-tuned model (parser_dev, 60 real train questions; docs/plans/finetune-parser.md, part 5):
    .venv/bin/python -m eval.finetune.checks choose --model qwen3.5-9b-q4_k_m [--untuned]
    .venv/bin/python -m eval.finetune.checks choose-score RUN [RUN ...]
The gold and train_dev are for the final model only: with an adapter loaded, `parse` and `dev-parse` need --final.

Every run command takes --base-url (default http://127.0.0.1:18080/v1), --threads and --limit (a
quick try; a limited run is marked and refused by the score commands).

Reading the parsing score: the gold was reviewed on 2026-11-15 for an earlier version of the query
language. Later prompts express questions it marks out of scope, so even Claude's v18 parses score
76.6% on its public_dev half. Compare models with each other, not with 100%; `in scope` leaves out
the questions the gold marks out of scope.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
import time
import urllib.request
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eval import gold_signs as gs  # noqa: E402
from eval import parser_eval as pe  # noqa: E402
from eval.finetune import common as c  # noqa: E402
from eval.report import wilson_ci  # noqa: E402

GOLD = ROOT / "data" / "annotations" / "gold_intents_v1" / "gold_intents_v3.jsonl"
# locked on 2026-12-27, before any training (docs/plans/finetune-parser.md, part 3)
GOLD_SHA256 = "8d7e5944e71d99e636553f24d566455df6535bc9ee8ad1e0879a5cffc632c3e1"
# the model the owner approved for the single run on the gold and train_dev
FINAL_MODEL = ROOT / "eval" / "finetune" / "final_model.json"
VALIDATION = ROOT / "data" / "splits" / "train_validation.json"
# stored references (gitignored model outputs); a missing one is skipped with a note
CLAUDE_PARSES = ROOT / "logs" / "parser_eval" / "pred_claude-sonnet-5-5_medium_v18_20261120-163440.jsonl"
SYSTEM_A_DEV = ROOT / "eval" / "runs" / "e2e" / "dev_reparse_v18_916b52fcedf2.jsonl"
PROGRAMS_27B = ROOT / "eval" / "runs" / "perception" / "programs.jsonl"
SCENE_VERSION = "v5"                               # B-Qwen's scene prompt
DECIDED = ("yes", "no", "value")


# ---------------------------------------------------------------- test 2: parsing

def gold_rows() -> list[dict]:
    """The reviewed gold programs, without the parser prompt's own examples."""
    if hashlib.sha256(GOLD.read_bytes()).hexdigest() != GOLD_SHA256:
        raise SystemExit(f"{GOLD.name} differs from the version locked before training")
    shots = pe.fewshot_ids(c.PARSER_VERSION)
    return [g for g in pe.load_gold(GOLD) if g["id"] not in shots]


def gold_questions(gold: list[dict] | None = None) -> list[dict]:
    """Question text for the gold rows, read from public_dev and train only. A validation-set id
    stops the run (CLAUDE.md: aggregate only)."""
    gold = gold if gold is not None else gold_rows()
    pub = pe.load_dev_questions({g["id"] for g in gold if g["split"] == "public_dev"})
    want = {g["id"] for g in gold if g["split"] == "train"}
    held = set(json.loads(VALIDATION.read_text(encoding="utf-8"))["questions"])
    if want & held:
        raise SystemExit("a gold row is in the validation set: refusing to read it")
    train = {q["id"]: q for q in json.loads(gs.TRAIN_QA.read_text(encoding="utf-8")) if q["id"] in want}
    text = {**{i: q["question"] for i, q in pub.items()}, **{i: q["question"] for i, q in train.items()}}
    return [{"id": g["id"], "split": g["split"], "question": text[g["id"]]} for g in gold]


def bootstrap(diffs: list[float], draws: int = 10000, seed: int = 20261227) -> list[float]:
    rng = random.Random(seed)
    b = sorted(sum(rng.choices(diffs, k=len(diffs))) / len(diffs) for _ in range(draws))
    return [b[int(0.025 * draws)], b[int(0.975 * draws) - 1]]


def parse_figures(rows: list[dict], gold: list[dict]) -> dict[str, Any]:
    by = {r["id"]: r for r in rows}
    gold = [g for g in gold if g["id"] in by]
    res = [pe.score_one(g, by[g["id"]]) for g in gold]
    inscope = [r for r in res if not r["gold_oos"]]
    tp, fp, fn = (sum(r[k] for r in res) for k in ("tp", "fp", "fn"))

    def share(xs):
        return {"right": sum(x["correct"] for x in xs), "n": len(xs),
                "accuracy": sum(x["correct"] for x in xs) / len(xs) if xs else None,
                "ci95": list(wilson_ci(sum(x["correct"] for x in xs), len(xs))) if xs else None}

    runs = [by[g["id"]] for g in gold]
    return {"all": share(res), "in_scope": share(inscope),
            "public_dev": share([r for r in res if r["split"] == "public_dev"]),
            "train": share([r for r in res if r["split"] == "train"]),
            "slot_f1": 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else None,
            "failed": sum(r["failed"] for r in res), "retried": sum(r.get("attempts", 1) > 1 for r in runs),
            "seconds_median": c.median([r["seconds"] for r in runs if r.get("seconds") is not None]),
            "input_tokens_median": c.median([r["input_tokens"] for r in runs if r.get("input_tokens")]),
            "wrong": [r["id"] for r in res if not r["correct"]],
            "correct_by_id": {r["id"]: r["correct"] for r in res}}


def _load_full_run(path: Path, kind: str) -> tuple[dict, list[dict]]:
    head, *rows = c.jsonl(path)
    if head.get("kind") != kind:
        raise SystemExit(f"{path} is not a {kind} run")
    if head.get("limit"):
        raise SystemExit(f"{path} was a --limit {head['limit']} try, not a full run")
    return head, rows


def _pct(x: float | None) -> str:
    return "n/a" if x is None else f"{100 * x:.1f}%"


def _label(head: dict) -> str:
    return " / ".join(str(head[k]) for k in ("model", "prompt", "adapter", "names_retry", "run_id") if head.get(k))


def choose_score(paths: list[Path], gold: list[dict] | None = None) -> dict[str, Any]:
    """parser_dev: every candidate on the same questions. For choosing only, never a reported score."""
    from eval.finetune import parser_dev as pd

    if not paths:
        raise SystemExit("name the runs to compare")
    return parse_score(paths, gold if gold is not None else pd.programs(), claude=None, kind="choose")


def parse_score(paths: list[Path], gold: list[dict] | None = None, claude: Path | None = CLAUDE_PARSES,
                kind: str = "parse") -> dict[str, Any]:
    gold = gold if gold is not None else gold_rows()
    out: dict[str, Any] = {}
    for p in paths:
        head, rows = _load_full_run(p, kind)
        if kind == "choose" and {r["id"] for r in rows} != {g["id"] for g in gold}:
            raise SystemExit(f"{p} doesn't hold exactly the {len(gold)} parser_dev questions")
        out[_label(head)] = parse_figures(rows, gold)
    if claude is None:
        pass
    elif claude.exists():
        out["Claude v18 (stored, public_dev only)"] = parse_figures(c.jsonl(claude), gold)
    else:
        print(f"(no stored Claude parses at {claude})")
    print("| Parser | Right | All (95% CI) | In scope | public_dev | train | Slot F1 | Failed | Retried | s | Input tokens |")
    print("|" + "---|" * 11)
    for name, f in out.items():
        lo, hi = f["all"]["ci95"]
        print(f"| {name} | {f['all']['right']}/{f['all']['n']} | {_pct(f['all']['accuracy'])} ({_pct(lo)}-{_pct(hi)}) | "
              f"{_pct(f['in_scope']['accuracy'])} | {_pct(f['public_dev']['accuracy'])} | {_pct(f['train']['accuracy'])} | "
              f"{_pct(f['slot_f1'])} | {f['failed']} | {f['retried']} | {f['seconds_median'] or 'n/a'} | "
              f"{f['input_tokens_median'] or 'n/a'} |")
    names = list(out)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            A, B = out[a]["correct_by_id"], out[b]["correct_by_id"]
            ids = sorted(set(A) & set(B))
            d = [B[k] - A[k] for k in ids]
            lo, hi = bootstrap(d)
            print(f"{b} minus {a}: {100 * sum(d) / len(d):+.1f} points on {len(ids)} questions "
                  f"[{100 * lo:+.1f}, {100 * hi:+.1f}]; better {d.count(1)}, worse {d.count(-1)}")
    for name, f in out.items():
        print(f"wrong, {name}: {', '.join(f['wrong'])}")
    return out


# ---------------------------------------------------------------- test 3: effect on answers

def dev_reference(path: Path = SYSTEM_A_DEV) -> list[dict]:
    if not path.exists():
        raise SystemExit(f"System A's stored train_dev run is missing: {path}")
    return c.jsonl(path)[1:]


def dev_engine() -> Any:
    """The rule engine with B-Qwen's settings (the profile of the stored 27B figure), no model client."""
    from app.api.profiles import PROFILES
    from vqa.pipeline import Pipeline, PipelineConfig

    settings = {**PROFILES["system_b_qwen"], "parser_model": "local:none", "vision_model": "local:none",
                "writer_model": "local:none", "answer_fallback_model": "local:none", "answer_fallback": False}
    return Pipeline(PipelineConfig(**settings)).engine      # the clients are built but never called


def dev_decisions(programs: dict[str, dict], ref: list[dict], engine: Any = None) -> list[dict]:
    """The rules' decision for each train_dev question: the given program on System A's stored scene.
    No model call and no writer. An answer System A also gave keeps System A's grade."""
    from eval import dev_replay as dr
    from vqa.answer.fallback import trigger
    from vqa.pipeline import prune_unasked
    from vqa.reasoning.engine import EngineError
    from vqa.schemas import QueryProgram, SceneGraph

    engine = engine or dev_engine()
    text = {q["id"]: q["question"] for q in _dev_questions()}
    out = []
    for r in ref:
        p = programs[r["id"]]
        scene = SceneGraph.model_validate(r["scene"]) if r.get("scene") else None
        ans, err = None, False
        if scene is not None and p["status"] == "ok":
            try:
                ans = prune_unasked(engine.answer(scene, QueryProgram.model_validate(p["query"])), text[r["id"]])
            except EngineError:
                err = True
        why = trigger(scene_ok=scene is not None, parse_status=p["status"], answer=ans, engine_error=err)
        decided = why is None and ans is not None and ans.verdict.value in DECIDED
        same = decided and r["decided"] and dr.decision(ans) == dr.stored_decision(r)
        out.append({"id": r["id"], "decided": decided, "cause": why if not decided else None,
                    "same_as_a": same, "grade": r["correct"] if same else None})
    return out


def _dev_questions() -> list[dict]:
    from eval import e2e_dev as ed

    return ed.load_questions(with_answers=False)


def dev_figures(rows: list[dict]) -> dict[str, Any]:
    dec = [r for r in rows if r["decided"]]
    new = [r["id"] for r in dec if r["grade"] is None]
    right = sum(r["grade"] or 0 for r in dec)
    return {"questions": len(rows), "decided": len(dec), "same_answer_as_a": sum(r["same_as_a"] for r in rows),
            "right_known": right, "answers_to_grade": new,
            "overall_at_least": right / len(rows), "overall_at_most": (right + len(new)) / len(rows),
            "not_decided": dict(Counter(r["cause"] for r in rows if not r["decided"]))}


def dev_score(paths: list[Path], ref: list[dict] | None = None, programs_27b: Path = PROGRAMS_27B,
              engine: Any = None) -> dict[str, Any]:
    ref = ref if ref is not None else dev_reference()
    sets: dict[str, dict[str, dict]] = {}
    for p in paths:
        head, rows = _load_full_run(p, "dev-parse")
        sets[_label(head)] = {r["id"]: r for r in rows}
    if programs_27b.exists():
        sets["Qwen3.5-27B / full (stored)"] = {r["id"]: r for r in c.jsonl(programs_27b)[1:]}
    sets["Claude (System A, stored)"] = {
        r["id"]: {"status": (r["trace"].get("parser") or {}).get("status"),
                  "query": (r["trace"].get("parser") or {}).get("program")} for r in ref}
    engine = engine or dev_engine()
    out = {name: dev_figures(dev_decisions(progs, ref, engine)) for name, progs in sets.items()}
    print("| Parser | Decided | Same answer as System A | Right, already graded | New answers to grade | Overall, range |")
    print("|" + "---|" * 6)
    for name, f in out.items():
        print(f"| {name} | {f['decided']}/{f['questions']} | {f['same_answer_as_a']} | {f['right_known']:g} | "
              f"{len(f['answers_to_grade'])} | {_pct(f['overall_at_least'])}-{_pct(f['overall_at_most'])} |")
    for name, f in out.items():
        print(f"{name}: not decided {f['not_decided']}; new answers: {', '.join(f['answers_to_grade']) or 'none'}")
    return out


# ---------------------------------------------------------------- test 4: sign reading

def signs(model: str, base_url: str, *, limit: int | None = None, out_dir: Path = c.OUT,
          images: list[tuple[str, str]] | None = None, image_path=gs.image_path) -> Path:
    """Read the 36 hand-checked train photos (set T) with a local vision model and B-Qwen's scene
    prompt, one call each (no low-confidence re-run). The file has perception_eval's format."""
    from eval import perception_eval as pev
    from vqa.llm.client import LLMError
    from vqa.llm.local_client import LocalCallError, LocalLLMClient
    from vqa.perception import prompt as scene_prompt
    from vqa.perception.scene import perceive

    client = LocalLLMClient(model=f"local:{model.removeprefix('local:')}", base_url=base_url, timeout=600)
    client.ensure_model()
    images = (images if images is not None else pev.set_images("T"))[:limit]
    rows = []
    for n, (image_id, split) in enumerate(images, 1):
        t = time.monotonic()
        try:
            res = perceive(image_path(image_id, split), model=client.model, version=SCENE_VERSION, client=client,
                           use_cache=False, rerun=False)
        except LocalCallError as e:
            if not e.timeout:
                raise SystemExit(f"{image_id}: {e}")
            rows.append({"image_id": image_id, "ok": False, "error": str(e), "cost_usd": 0.0, "scene": None,
                         "seconds": round(time.monotonic() - t, 1)})
        except LLMError as e:
            rows.append({"image_id": image_id, "ok": False, "error": str(e), "cost_usd": 0.0, "scene": None,
                         "seconds": round(time.monotonic() - t, 1)})
        else:
            rows.append({"image_id": image_id, "ok": res.ok, "error": res.error, "retried": res.retried,
                         "cost_usd": 0.0, "issues": res.issues, "raw_codes": res.raw_codes,
                         "scene": res.scene.model_dump(mode="json", by_alias=True) if res.scene else None,
                         "seconds": round(time.monotonic() - t, 1)})
        print(f"[{n}/{len(images)}] {image_id}: {'ok' if rows[-1]['ok'] else rows[-1]['error']}")
    return c.write_run(f"signs_{model.replace(':', '_')}",
                       {"kind": "signs", "set": "T", "model": client.model, "limit": limit,
                        "prompt_id": scene_prompt.prompt_id(SCENE_VERSION)}, rows, out_dir)


def claude_sign_runs() -> list[Path]:
    """System A's perception model on the same photos, single pass, prompt v5 (stored runs)."""
    return sorted(p for p in (ROOT / "eval" / "runs" / "perception").glob("T_claude-haiku-5-5_v5_*.jsonl")
                  if p.stem.count("_") == 3 and not p.stem.endswith(".stopped"))


def signs_score(paths: list[Path], claude: list[Path] | None = None) -> dict[str, Any]:
    from eval import perception_eval as pev

    for p in paths:
        _load_full_run(p, "signs")
    out: dict[str, Any] = {}
    print("| Model | Run | Failed photos | Sign recall (95% CI) | Code F1 (95% CI) | Value accuracy | Predicted signs |")
    print("|" + "---|" * 7)
    for p in [*paths, *(claude_sign_runs() if claude is None else claude)]:
        rep = pev.score_run(p)
        m = rep["all_images"]
        rows = pev.load_run(p)[1]
        out[f"{rep['model']} / {rep['run_id']}"] = {**m, "errors": rep["errors"],
                                                  "seconds_median": c.median([r["seconds"] for r in rows if "seconds" in r])}

        def ci(k):
            v = m.get(k)
            return f" ({_pct(v[0])}-{_pct(v[1])})" if v else ""
        print(f"| {rep['model']} | {rep['run_id']} | {rep['errors']} | {_pct(m['sign_recall'])}{ci('sign_recall_ci95')} | "
              f"{_pct(m['sign_code_f1'])}{ci('sign_code_f1_ci95')} | {_pct(m.get('value_accuracy'))} | {m['predicted']} |")
    return out


# ---------------------------------------------------------------- test 5: does the adapter work when served

def _adapters(base_url: str, body: list[dict] | None = None) -> list[dict]:
    """The server's LoRA adapters (id, path, scale); with a body, sets their scales instead."""
    req = urllib.request.Request(f"{base_url.rstrip('/').removesuffix('/v1')}/lora-adapters",
                                 method="GET" if body is None else "POST",
                                 data=None if body is None else json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.loads(r.read() or b"null")


def use_adapter(base_url: str, which: int | None) -> None:
    """Switch on the adapter with this id and every other one off (None: all off), and check it took effect."""
    want = {a["id"]: float(a["id"] == which) for a in _adapters(base_url)}
    _adapters(base_url, [{"id": i, "scale": s} for i, s in want.items()])
    now = {a["id"]: a["scale"] for a in _adapters(base_url)}
    if now != want:
        raise SystemExit(f"the adapter scales are {now}, not {want}")


def set_adapter(base_url: str, scale: float) -> None:
    """Switch the server's one LoRA adapter on (1) or off (0), and check it took effect."""
    have = _adapters(base_url)
    if len(have) != 1:
        raise SystemExit(f"the server has {len(have)} LoRA adapters, expected 1: start it with --lora")
    use_adapter(base_url, have[0]["id"] if scale else None)


def adapter_name(a: dict) -> str:
    """The name in the run's record: folder and file, e.g. run1/epoch2.gguf."""
    return "/".join(Path(a["path"]).parts[-2:])


def final_adapter(base_url: str, final: bool) -> str | None:
    """The adapter in use on the gold and train_dev. Those are for the final model only, so a loaded
    adapter needs --final, and only one may be loaded, fully on."""
    have = _adapters(base_url)
    if not have:
        if final:
            raise SystemExit("--final, but the server has no adapter: start it with --lora")
        return None
    if not final:
        raise SystemExit("the server has a LoRA adapter: choose on parser_dev (`choose`); the gold and train_dev "
                         "are for the final model, once (--final)")
    if len(have) != 1 or have[0]["scale"] != 1:
        raise SystemExit("--final needs exactly one adapter, at scale 1")
    want = json.loads(FINAL_MODEL.read_text(encoding="utf-8"))["adapter"]
    if adapter_name(have[0]) != want:
        raise SystemExit(f"the server has {adapter_name(have[0])}, not the approved {want}")
    return want


def choose(model: str, base_url: str, prompt: str = "mini", *, untuned: bool = False, threads: int = 3,
           limit: int | None = None, out_dir: Path = c.OUT, questions: list[dict] | None = None,
           names_retry: str | None = None) -> list[Path]:
    """parser_dev with each adapter the server holds, one at a time, and without any (`untuned`).
    `names_retry`: the second try lists the real sign names (prompts/parser-retry/<version>)."""
    if questions is None:
        from eval.finetune import parser_dev as pd

        questions = pd.questions()
    qs = [{"id": q["id"], "split": "train", "question": q["question"]} for q in questions][:limit]
    have = _adapters(base_url)
    names = [adapter_name(a) for a in have]
    if not have and not untuned:
        raise SystemExit("the server has no LoRA adapter: start it with --lora, or give --untuned")
    if len(set(names)) < len(names):
        raise SystemExit(f"two adapters have the same name: {names}")
    print(f"{len(qs)} parser_dev questions, prompt {prompt}, adapters: {', '.join(names) or 'none'}")
    out = []
    for name, which in [*([("untuned", None)] if untuned else []), *zip(names, (a["id"] for a in have))]:
        if have:
            use_adapter(base_url, which)
        print(f"{name}:")
        rows = c.parse_all(c.make_parser(model, prompt, base_url, names_retry=names_retry), qs, threads)
        out.append(c.write_run(f"choose_{name.removesuffix('.gguf').replace('/', '-')}_{prompt}"
                               + (f"_names-{names_retry}" if names_retry else ""),
                               {"kind": "choose", "model": model, "prompt": prompt, "adapter": name, "limit": limit,
                                **({"names_retry": names_retry} if names_retry else {}), "prompt_chars": len(c.prompt_text(prompt))}, rows, out_dir))
        print("->", out[-1])
    return out


def canonical_reply(text: str) -> dict | None:
    """A raw reply as a comparable program, or None when it isn't a valid one."""
    from pydantic import ValidationError

    from vqa.llm.client import LLMBadJSON, parse_json_reply
    from vqa.parsing.wire import from_wire, to_query

    try:
        return pe.canonical(to_query(from_wire(parse_json_reply(text)), c.CONTEXT_YEAR))
    except (LLMBadJSON, ValidationError, ValueError):
        return None


def lora(model: str, base_url: str, heldout: Path, hf: Path, *, threads: int = 3, out_dir: Path = c.OUT,
         switch=set_adapter) -> dict[str, Any]:
    """The held-out synthetic questions with the adapter off and on, against their known programs and
    against what the trainer's own copy of the model answered. Passes when the adapter clearly helps
    and the served model agrees with the trained one."""
    data = c.jsonl(heldout)
    want = {d["id"]: canonical_reply(d["messages"][-1]["content"]) for d in data}
    qs = [{"id": d["id"], "split": "synthetic", "question": d["messages"][1]["content"].removeprefix("Question: ")}
          for d in data]
    got: dict[str, dict[str, Any]] = {}
    for name, scale in (("off", 0.0), ("on", 1.0)):
        switch(base_url, scale)
        print(f"adapter {name}:")
        rows = c.parse_all(c.make_parser(model, "mini", base_url), qs, threads)
        c.write_run(f"lora_{name}", {"kind": "lora", "model": model, "adapter": name}, rows, out_dir)
        # the first reply only: the trainer's copy has no validator retry
        got[name] = {r["id"]: canonical_reply(r["raw"][0]) if r["raw"] else None for r in rows}
    trained = {r["id"]: canonical_reply(r["reply"]) for r in c.jsonl(hf)}
    n = len(want)
    both = [i for i in want if i in trained]
    rep = {"questions": n, "right_adapter_off": sum(got["off"][i] == want[i] for i in want),
           "right_adapter_on": sum(got["on"][i] == want[i] for i in want),
           "right_in_trainer": sum(trained[i] == want[i] for i in both),
           "served_same_as_trainer": sum(trained[i] is not None and got["on"][i] == trained[i] for i in both),
           "compared_with_trainer": len(both)}
    rep["passed"] = bool(both) and (rep["right_adapter_on"] - rep["right_adapter_off"] >= 0.2 * n
                                    and rep["served_same_as_trainer"] >= 0.8 * len(both))
    print(json.dumps(rep, indent=1))
    print("PASS: the adapter trains, converts and serves" if rep["passed"] else
          "NOT PASSED: see docs/runbooks/finetune-checks.md, 'If test 5 fails'")
    return rep


# ---------------------------------------------------------------- command line

def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("parse", "dev-parse", "signs", "lora", "choose"):
        s = sub.add_parser(name)
        s.add_argument("--model", required=True, help="the server's --alias")
        s.add_argument("--base-url", default=c.DEFAULT_BASE_URL)
        s.add_argument("--threads", type=int, default=3)
        if name != "lora":
            s.add_argument("--limit", type=int)
        if name in ("parse", "dev-parse"):
            s.add_argument("--prompt", choices=c.PROMPTS, required=True)
            s.add_argument("--final", action="store_true", help="the chosen fine-tuned model's single run")
        if name == "choose":
            s.add_argument("--prompt", choices=c.PROMPTS, default="mini")
            s.add_argument("--untuned", action="store_true", help="also without any adapter")
            s.add_argument("--names-retry", metavar="VERSION", help="the second try lists the real sign names (v1)")
        if name == "lora":
            s.add_argument("--heldout", type=Path, default=c.OUT / "trial" / "heldout.jsonl")
            s.add_argument("--hf", type=Path, required=True, help="hf_predictions.jsonl from train_lora.py")
    for name in ("parse-score", "dev-score", "signs-score", "choose-score"):
        sub.add_parser(name).add_argument("runs", nargs="*", type=Path)
    a = ap.parse_args(argv)
    if a.cmd in ("parse", "dev-parse"):
        adapter, name = final_adapter(a.base_url, a.final), f"{a.cmd}_{'final_' if a.final else ''}{a.model}_{a.prompt}"
        if a.final and a.limit:
            raise SystemExit("--final is one full run: no --limit")
        if a.final:
            ok = json.loads(FINAL_MODEL.read_text(encoding="utf-8"))
            if (a.model, a.prompt) != (ok["model"], ok["prompt"]):
                raise SystemExit(f"--final is for {ok['model']} with the prompt {ok['prompt']}")
        if a.final and (old := sorted(c.OUT.glob(f"{a.cmd}_final_*.jsonl"))):
            raise SystemExit(f"the final model already had its one run: {old[0].name}")
        qs = (gold_questions() if a.cmd == "parse" else _dev_questions())[:a.limit]
        print(f"{len(qs)} questions, {a.model}, prompt {a.prompt}")
        rows = c.parse_all(c.make_parser(a.model, a.prompt, a.base_url), qs, a.threads)
        print("->", c.write_run(name, {"kind": a.cmd, "model": a.model, "prompt": a.prompt, "adapter": adapter,
              "limit": a.limit, "prompt_chars": len(c.prompt_text(a.prompt))}, rows))
    elif a.cmd == "signs":
        print("->", signs(a.model, a.base_url, limit=a.limit))
    elif a.cmd == "choose":
        runs = choose(a.model, a.base_url, a.prompt, untuned=a.untuned, threads=a.threads, limit=a.limit,
                      names_retry=a.names_retry)
        if a.limit is None:
            choose_score(runs)
    elif a.cmd == "lora":
        lora(a.model, a.base_url, a.heldout, a.hf, threads=a.threads)
    else:
        {"parse-score": parse_score, "dev-score": dev_score, "signs-score": signs_score, "choose-score": choose_score}[a.cmd](a.runs)


if __name__ == "__main__":
    main()
