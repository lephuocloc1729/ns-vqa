"""The dataset survey for phase54's road check (docs/plans/committee-review-3.md part 6, measurement 1).

Only the road check (prompt v2), on dataset road photos we may read one by one: the train_dev photos,
the public_dev photos and the reader's development photos (`data/splits/reader_dev.json`). No
question is answered. Never on public_holdout question by question, the validation set or private.

Target: no photo called `other`, and `sign_chart` only on real charts. That supports "phase54 answers
dataset photos as phase52 does".

    .venv/bin/python eval/scope_survey.py estimate
    .venv/bin/python eval/scope_survey.py run --max-spend 0.3

Results are cached in the scene cache (model outputs only, keyed by image hash, model, effort and the
prompt id), so a re-run of the same prompt costs nothing; records go to the gitignored
`eval/runs/scope_survey/`.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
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
from eval import gold_signs as gs  # noqa: E402

OUT = ROOT / "eval" / "runs" / "scope_survey"
READER_DEV = ROOT / "data" / "splits" / "reader_dev.json"
VERSION = "v4"   # v2: the first survey, v3: the second (2026-12-04)
MODEL = "claude-haiku-5-5"          # phase54's vision model for System A (its perception model)
USD_PER_PHOTO = 0.0012              # a Haiku image call at low effort, with a 20% margin


def survey_photos() -> list[tuple[str, str, Path]]:
    """(set, image id, path), each image once: train_dev, public_dev, reader_dev."""
    out, seen = [], set()
    for i in sorted({q["image_id"] for q in ed.load_questions(with_answers=False)}):
        out.append(("train_dev", i, ed.ev.image_file(i)))
        seen.add(i)
    for i in sorted({q["image_id"] for q in ee.load_dev()}):
        out.append(("public_dev", i, gs.image_path(i, "public_dev")))
    for i in json.loads(READER_DEV.read_text(encoding="utf-8"))["images"]:
        if i not in seen:
            out.append(("reader_dev", i, gs.image_path(i, "train")))
    return out


def estimate() -> dict[str, Any]:
    ps = survey_photos()
    est = {"photos": dict(Counter(s for s, _, _ in ps)), "total": len(ps),
           "estimate_usd": round(len(ps) * USD_PER_PHOTO, 2)}
    print(json.dumps(est))
    return est


def run(max_spend: float, *, sdk=None, photos: list | None = None, out_dir: Path = OUT,
        cache_dir: Path | None = None, threads: int = 4) -> Path:
    from vqa.llm.client import LLMClient
    from vqa.llm.spend import SpendGuard
    from vqa.perception import scope
    from vqa.perception.cache import SceneCache
    from vqa.perception.image import prepare_file

    ps = photos if photos is not None else survey_photos()
    client = LLMClient(model=MODEL, guard=SpendGuard(max_spend), sdk=sdk)
    cache = SceneCache(cache_dir)

    def one(p):
        s, i, path = p
        r = scope.check(prepare_file(path), model=MODEL, client=client, cache=cache, version=VERSION)
        return {"set": s, "image_id": i, "kind": r.kind, "place": r.place, "ok": r.ok, "called": r.called,
                "cost_usd": r.cost_usd, "issues": r.issues}

    with ThreadPoolExecutor(threads) as ex:
        recs = list(ex.map(one, ps))
    summary = {"photos": len(recs), "kinds": dict(Counter(r["kind"] for r in recs)),
               "by_set": {s: dict(Counter(r["kind"] for r in recs if r["set"] == s))
                          for s in dict.fromkeys(r["set"] for r in recs)},
               "not_road": [(r["set"], r["image_id"], r["kind"], r["place"]) for r in recs if r["kind"] != "road"],
               "failed": sum(not r["ok"] for r in recs), "cost_usd": round(sum(r["cost_usd"] for r in recs), 4)}
    head = {"what": "phase54 road check (scope v2) on dataset photos (plan part 6, measurement 1)",
            "prompt_id": scope.prompt_id(VERSION), "model": MODEL, "git": freeze.git_state()["commit"],
            "created": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"), "summary": summary}
    out = Path(out_dir) / f"scope_survey_{uuid.uuid4().hex[:12]}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in [head, *recs]), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=1))
    print("->", out)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("cmd", choices=["estimate", "run"])
    ap.add_argument("--max-spend", type=float)
    a = ap.parse_args()
    if a.cmd == "estimate":
        estimate()
    else:
        if a.max_spend is None:
            raise SystemExit("run needs --max-spend (the owner approves the estimate first)")
        run(a.max_spend)


if __name__ == "__main__":
    main()
