"""The non-road photo check (committee Review 3, part 1 of docs/plans/committee-review-3.md).

System A (profile `phase54`, plan part 6) on the owner's own photos, none from the dataset, in up to
three folders:

    <dir>/not_road/   classrooms, offices, food, animals, screenshots ...
    <dir>/chart/      printed charts, posters or textbook pages of traffic signs
    <dir>/road/       ordinary road photos: with signs, without signs, a car park, a petrol station ...

Every photo gets the same questions: three driving questions and one sign question. The targets:
- not_road: every question gets the fixed "not a road" reply (`basis: not_road_image`), never a verdict;
- chart: every question gets the chart reply (`basis: sign_chart_image`; owner 2026-12-04: a chart's signs
  can't be read reliably, so only questions that don't depend on the photo are answered, and none of these four is one);
- road: no question gets either reply.

    .venv/bin/python eval/nonroad_check.py estimate --dir ~/nonroad_photos
    .venv/bin/python eval/nonroad_check.py run --dir ~/nonroad_photos --max-spend 0.5

Each question is parsed once and the program is reused for every photo (the parse doesn't depend
on the photo), so the calls per photo are the scene read, the scope check when the scene is empty,
and the writer. The answer fallback (RAG) is off: the check is about the guard, not the RAG. The
photos are never copied into the repo; records go to the gitignored `eval/runs/nonroad/`.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
import time
import uuid
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eval import freeze  # noqa: E402
from eval.compare_perception import StoredParser  # noqa: E402

OUT = ROOT / "eval" / "runs" / "nonroad"
PROFILE = "phase54"
QUESTIONS = [
    "xe ô tô có thể chạy vào được không?",          # the owner's failing case (2026-12-01)
    "Xe ô tô có được đi thẳng không?",
    "Tốc độ tối đa cho phép trên đoạn đường này là bao nhiêu?",
    "Trong ảnh có biển cấm đỗ xe không?",           # a sign question: answered on a road photo, not on a chart
]
KINDS = ("not_road", "chart", "road")
SUFFIXES = {".jpg", ".jpeg", ".png", ".webp"}
# rough per-photo cost from logs/api_calls.jsonl averages (scene, tiles or crops, scope, writer) and one
# parse per question with its prompt-cache write
PER_PHOTO_USD, PER_QUESTION_PARSE_USD = 0.008, 0.03


def photos(folder: Path) -> list[tuple[str, Path]]:
    folder = Path(folder).expanduser()
    out = []
    for kind in KINDS:
        d = folder / kind
        if d.is_dir():
            out += [(kind, p) for p in sorted(d.iterdir()) if p.suffix.lower() in SUFFIXES]
    if not out:
        raise SystemExit(f"no photos in {folder}/not_road, {folder}/chart or {folder}/road")
    return out


def estimate(folder: Path) -> dict[str, Any]:
    ps = photos(folder)
    est = {"photos": dict(Counter(k for k, _ in ps)), "questions": len(QUESTIONS),
           "estimate_usd": round(len(ps) * PER_PHOTO_USD + len(QUESTIONS) * PER_QUESTION_PARSE_USD, 2)}
    print(json.dumps(est, ensure_ascii=False))
    return est


def verdict_ok(kind: str, question: str, answered_by: str, basis: list[str] | None = None) -> bool:
    basis = basis or []
    if kind == "not_road":
        return answered_by == "scope_check" and "not_road_image" in basis
    if kind == "chart":
        return answered_by == "scope_check" and "sign_chart_image" in basis
    return answered_by != "scope_check"


def run(folder: Path, max_spend: float, *, sdk=None, out_dir: Path = OUT, cache_dir: Path | None = None) -> Path:
    from app.api.profiles import PROFILES
    from vqa.pipeline import Pipeline, PipelineConfig

    ps = photos(folder)
    cfg = PipelineConfig(**{**PROFILES[PROFILE], "answer_fallback": False, "max_spend": max_spend,
                            **({"cache_dir": cache_dir} if cache_dir else {})})
    pipe = Pipeline(cfg, sdk=sdk)
    stored = {}
    for k, q in enumerate(QUESTIONS):
        r = pipe.parser.parse(q)
        stored[str(k)] = {"id": str(k), "question": q, "status": r.status, "attempts": r.attempts,
                          "errors": r.errors,
                          "query": r.query.model_dump(mode="json", by_alias=True) if r.query is not None else None}
    pipe.parser = StoredParser(stored)
    seen: dict[str, dict] = {}                 # what perception found on each photo
    perceive = pipe._perceive

    def keep(path, **kw):
        res, info = perceive(path, **kw)
        sc = res.scene
        seen[str(path)] = {"signs": len(sc.signs) if sc else None,
                           "boards": len(sc.guide_boards) if sc else None, "ok": res.ok}
        return res, info

    pipe._perceive = keep
    recs = []
    for kind, path in ps:
        for q in QUESTIONS:
            t = time.monotonic()
            a = pipe.answer(path, q)
            recs.append({"kind": kind, "photo": path.name, "question": q, "answered_by": a.answered_by,
                         "verdict": a.verdict, "text": a.text, "basis": a.basis, "scope": a.trace.get("scope"),
                         "scene": seen.get(str(path)), "cost_usd": a.cost_usd,
                         "seconds": round(time.monotonic() - t, 1),
                         "ok": verdict_ok(kind, q, a.answered_by, a.basis)})
    by_photo: dict[tuple[str, str], bool] = {}
    for r in recs:
        by_photo[(r["kind"], r["photo"])] = by_photo.get((r["kind"], r["photo"]), True) and r["ok"]
    summary = {k: {"photos": sum(1 for (kk, _) in by_photo if kk == k),
                   "all_questions_ok": sum(v for (kk, _), v in by_photo.items() if kk == k)} for k in KINDS}
    summary["verdict_on_a_non_road_photo"] = sum(1 for r in recs if r["kind"] == "not_road"
                                                 and r["verdict"] in ("yes", "no", "value"))
    summary["failures"] = [{"kind": r["kind"], "photo": r["photo"], "question": r["question"],
                            "answered_by": r["answered_by"], "verdict": r["verdict"]} for r in recs if not r["ok"]]
    summary["cost_usd"] = round(sum(r["cost_usd"] or 0 for r in recs), 4)
    head = {"what": "non-road photo check (committee Review 3, plan part 1)", "profile": PROFILE,
            "git": freeze.git_state()["commit"], "created": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
            "parses": {s["question"]: s["status"] for s in stored.values()}, "summary": summary}
    out = Path(out_dir) / f"nonroad_{uuid.uuid4().hex[:12]}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps(x, ensure_ascii=False, default=str) + "\n" for x in [head, *recs]),
                   encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=1))
    print("->", out)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("cmd", choices=["estimate", "run"])
    ap.add_argument("--dir", type=Path, required=True)
    ap.add_argument("--max-spend", type=float)
    a = ap.parse_args()
    if a.cmd == "estimate":
        estimate(a.dir)
    else:
        if a.max_spend is None:
            raise SystemExit("run needs --max-spend (the owner approves the estimate first)")
        run(a.dir, a.max_spend)


if __name__ == "__main__":
    main()
