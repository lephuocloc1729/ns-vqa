"""Shared pieces of the checks before fine-tuning (docs/runbooks/finetune-checks.md): the three
prompt sizes, a parser that uses them on a local server, and the run files. Eval code only."""

from __future__ import annotations

import datetime as dt
import json
import subprocess
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Iterable

from vqa.llm.local_client import DEFAULT_BASE_URL, LocalLLMClient
from vqa.parsing.claude_parser import ClaudeParser
from vqa.parsing.prompt import catalog_table, system_prompt

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "eval" / "runs" / "finetune"          # gitignored with eval/runs/
PARSER_VERSION = "v18"                              # the live parser prompt
CONTEXT_YEAR = 2025                                 # as in the gold and every dev run
PROMPTS = ("full", "short", "mini")


def prompt_text(size: str) -> str:
    """full: today's parser prompt (rules, catalog, examples). short: brief rules and the catalog.
    mini: brief rules only, so sign keys must come from the model itself (the fine-tuned one)."""
    if size == "full":
        return system_prompt(PARSER_VERSION)
    brief = (Path(__file__).parent / "short_prompt.md").read_text(encoding="utf-8").strip()
    if size == "mini":
        return brief + "\n"
    if size == "short":
        return f"{brief}\n\n## Sign catalog\n\n{catalog_table(PARSER_VERSION)}\n"
    raise ValueError(f"prompt must be one of {PROMPTS}")


def make_parser(model: str, prompt: str, base_url: str = DEFAULT_BASE_URL, *, timeout: float = 300.0,
                engine: Any = None, names_retry: str | None = None) -> ClaudeParser:
    """The production parser (schema-constrained reply, validator, one retry) on a local server,
    with the chosen prompt size. `model` is the server's --alias."""
    llm = LocalLLMClient(model=f"local:{model.removeprefix('local:')}", base_url=base_url, timeout=timeout)
    p = ClaudeParser(llm=llm, effort=None, prompt_version=PARSER_VERSION, context_year=CONTEXT_YEAR, engine=engine,
                     names_retry_version=names_retry)
    p._system = prompt_text(prompt)
    from eval.compare_perception import serialize_prolog   # Prolog is global per process: one call at a time

    serialize_prolog(SimpleNamespace(engine=p.engine, parser=p))
    return p


def git_note() -> dict[str, Any]:
    def g(*a):
        return subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True).stdout.strip()

    return {"commit": g("rev-parse", "HEAD"), "clean": not g("status", "--porcelain")}


def jsonl(path: Path) -> list[dict]:
    return [json.loads(x) for x in Path(path).read_text(encoding="utf-8").splitlines() if x.strip()]


def write_run(name: str, head: dict, rows: list[dict], out_dir: Path = OUT) -> Path:
    run_id = uuid.uuid4().hex[:12]
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"{name}_{run_id}.jsonl"
    head = {**head, "run_id": run_id, "git": git_note(),
            "created": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")}
    out.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in [head, *rows]), encoding="utf-8")
    return out


def parse_all(parser: ClaudeParser, questions: Iterable[dict], threads: int = 3,
              progress: Callable[[str], None] = print) -> list[dict]:
    """One record per question: id, split, status, query, attempts, seconds and tokens. No question
    text, so a record can be shared. A server error is raised at once: a run with holes is no baseline."""
    qs, lock, done = list(questions), threading.Lock(), [0]

    def one(q):
        t = time.monotonic()
        r = parser.parse(q["question"])
        if r.status == "error" and any("local server" in e or "serves [" in e for e in r.errors):
            raise SystemExit(f"{q['id']}: {r.errors[0]}")
        with lock:
            done[0] += 1
            if done[0] % 10 == 0 or done[0] == len(qs):
                progress(f"  {done[0]}/{len(qs)}")
        return {"id": q["id"], "split": q.get("split"), "status": r.status, "attempts": r.attempts,
                "errors": r.errors, "seconds": round(time.monotonic() - t, 2),
                "input_tokens": sum(u.get("input_tokens", 0) for u in r.usage),
                "output_tokens": sum(u.get("output_tokens", 0) for u in r.usage), "raw": r.raw,
                "query": r.query.model_dump(mode="json", by_alias=True) if r.query is not None else None}

    with ThreadPoolExecutor(threads) as ex:
        return list(ex.map(one, qs))


def median(xs: list[float]) -> float | None:
    xs = sorted(xs)
    m = len(xs) // 2
    return None if not xs else xs[m] if len(xs) % 2 else (xs[m - 1] + xs[m]) / 2
