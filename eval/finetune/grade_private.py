"""Grading the fine-tuned system's one private run (eval/e2e_private_ft.py; docs/plans/finetune-parser.md, part 6).
ChatGPT grades first, then the owner; the owner's grades are the result.

    .venv/bin/python -m eval.finetune.grade_private sheet                  # chatgpt_1.md, ... and the key
    pbpaste | .venv/bin/python -m eval.finetune.grade_private regrade      # ChatGPT's reply lines -> sheet.html
    pbpaste | .venv/bin/python -m eval.finetune.grade_private score        # the owner's line -> aggregate only

The owner runs `regrade` and `score` with the grades on the clipboard. The assistant never opens the folder's files
or the grades: only counts and aggregates are printed.

- Only decided Natural QA answers are graded; Yes/No is graded by mapping and an undecided question counts as wrong.
- An answer the owner already graded for the same question in the ablation, word for word, keeps that grade.
- Where B-Qwen answered a graded question differently, its answer is mixed in, so the page doesn't show whose answer a
  row is. Those rows only say how steady the grading is: B-Qwen keeps its recorded grades.

Everything stays in the gitignored replay folder (cache/private_run/ft_grading/).
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eval import e2e_private as ep  # noqa: E402
from eval import e2e_private_ablation as ab  # noqa: E402
from eval import e2e_private_ft as ft  # noqa: E402
from eval.finetune import grade_answers as ga  # noqa: E402

FOLDER = "ft_grading"
SEED = 20261229
REPORT_PREFIX = "private_ft_report_"


def ft_run(sentinel: Path = ft.SENTINEL) -> str:
    if not Path(sentinel).exists():
        raise SystemExit("the private run hasn't been made")
    mark = json.loads(Path(sentinel).read_text(encoding="utf-8"))
    if mark.get("status") != "finished":
        raise SystemExit("the private run didn't finish")
    return mark["run_id"]


def earlier_grades(replay_root: Path, sentinel_dir: Path) -> dict[tuple[str, str], float]:
    """The owner's ablation grades by (question id, answer text), every row and run."""
    out: dict[tuple[str, str], float] = {}
    for k in ab.RUNS:
        for row, run_id in ab.finished_runs(sentinel_dir, k).items():
            texts = ab._decided_texts(run_id, replay_root)
            for g in ab._graded(row, run_id, replay_root, ab.OWNER_GRADES):
                if g["id"] in texts:
                    out[(g["id"], texts[g["id"]])] = float(g["correct"])
    return out


def sheet(*, replay_root: Path = ab.REPLAY, sentinel: Path = ft.SENTINEL, sentinel_dir: Path = ab.SENTINEL_DIR,
          questions: list[dict] | None = None) -> dict[str, int]:
    folder = Path(replay_root) / FOLDER
    if folder.exists():
        raise SystemExit(f"{folder} exists: the grading files are made once")
    run, graded = ft_run(sentinel), earlier_grades(replay_root, sentinel_dir)
    mine = ab._decided_texts(run, replay_root)
    qwen = ab._decided_texts(ab.finished_runs(sentinel_dir)["qwen"], replay_root)
    qs = {q["id"]: q for q in (questions if questions is not None else ep.load_questions())}
    carried = {i: graded[(i, t)] for i, t in mine.items() if (i, t) in graded}
    items = [(i, t, "new") for i, t in mine.items() if i not in carried]
    items += [(i, qwen[i], "check") for i, _, _ in list(items) if i in qwen]
    items.sort()
    random.Random(SEED).shuffle(items)
    rows = [{"id": i, "image_id": qs[i]["image_id"], "question": qs[i]["question"], "reference": qs[i]["answer"],
             "answer": t, "kind": kind, **({"earlier": graded[(i, t)]} if kind == "check" else {})} for i, t, kind in items]
    folder.mkdir(parents=True)
    parts = ga.chatgpt_parts(rows)
    for n, text in enumerate(parts, 1):
        (folder / f"chatgpt_{n}.md").write_text(text, encoding="utf-8")
    (folder / "key.json").write_text(json.dumps({"run": run, "rows": rows, "carried": carried}, ensure_ascii=False), encoding="utf-8")
    rep = {"rows": len(rows), "new_answers": sum(r["kind"] == "new" for r in rows),
           "check_rows": sum(r["kind"] == "check" for r in rows), "keep_an_earlier_grade": len(carried),
           "chatgpt_messages": len(parts)}
    print(json.dumps(rep), "->", folder)
    return rep


def _load(replay_root: Path) -> tuple[Path, dict]:
    folder = Path(replay_root) / FOLDER
    if not (folder / "key.json").exists():
        raise SystemExit("make the grading files first (sheet)")
    return folder, json.loads((folder / "key.json").read_text(encoding="utf-8"))


def regrade(text: str, *, replay_root: Path = ab.REPLAY, image_path=ep.image_file) -> Path:
    folder, key = _load(replay_root)
    first = folder / "chatgpt.json"
    if first.exists():
        raise SystemExit("ChatGPT's grades were already imported")
    grades = ga.read_grades(text, len(key["rows"]))
    out = folder / "sheet.html"
    out.write_text(ga.page(key["rows"], folder, lambda i, _split: image_path(i), store=f"grades-{key['run']}", first=grades),
                   encoding="utf-8")
    first.write_text(json.dumps(grades), encoding="utf-8")
    print(f"{len(grades)} grades read -> {out}")
    return out


def score(text: str, *, replay_root: Path = ab.REPLAY, sentinel_dir: Path = ab.SENTINEL_DIR, out_dir: Path = ep.OUT) -> dict[str, Any]:
    folder, key = _load(replay_root)
    if not (folder / "chatgpt.json").exists():
        raise SystemExit("import ChatGPT's grades first (regrade)")
    owner = ga.read_grades(text, len(key["rows"]))
    chatgpt = {int(i): g for i, g in json.loads((folder / "chatgpt.json").read_text(encoding="utf-8")).items()}
    base = ab._jsonl(Path(replay_root) / key["run"] / ab.GRADES)
    qwen = {g["id"]: float(g["correct"]) if g["decided"] else 0.0
            for g in ab._graded("qwen", ab.finished_runs(sentinel_dir)["qwen"], replay_root, ab.OWNER_GRADES)}
    if set(qwen) != {g["id"] for g in base}:
        raise SystemExit("the two runs don't hold the same questions")

    def grade_all(grades: dict[int, float]) -> list[dict]:
        new = {r["id"]: grades[n] for n, r in enumerate(key["rows"], 1) if r["kind"] == "new"}
        new.update(key["carried"])
        return [{**g, "correct": None if not g["decided"] else new[g["id"]] if g["question_type"] == "Natural QA"
                 else g["correct"]} for g in base]

    def figures(rs: list[dict]) -> dict[str, Any]:
        dec = [float(r["correct"]) for r in rs if r["decided"]]
        return {"questions": len(rs), "decided": len(dec), "right": sum(dec), "accuracy_on_decided": sum(dec) / len(dec) if dec else None,
                "overall_non_decided_wrong": sum(dec) / len(rs) if rs else None}

    def against_qwen(rs: list[dict]) -> dict[str, Any]:
        d = [(float(r["correct"]) if r["decided"] else 0.0) - qwen[r["id"]] for r in rs]
        return {"difference": sum(d) / len(d), "ci95_bootstrap": ab._bootstrap(d), "better": sum(x > 0 for x in d),
                "worse": sum(x < 0 for x in d), "same": sum(x == 0 for x in d)}

    mine = grade_all(owner)
    checks = [(n, r) for n, r in enumerate(key["rows"], 1) if r["kind"] == "check"]
    rep = {"what": "system_b_ft on the private test, one run, the owner's grades, aggregate only", "run": key["run"],
           "system_b_ft": {**figures(mine), "by_question_type": {t: figures([r for r in mine if r["question_type"] == t])
                                                                 for t in sorted({r["question_type"] for r in mine})}},
           "b_qwen_run_1_overall": sum(qwen.values()) / len(qwen), "minus_b_qwen_run_1": against_qwen(mine),
           "with_chatgpts_grades": {**figures(grade_all(chatgpt)), "minus_b_qwen_run_1": against_qwen(grade_all(chatgpt))},
           "grading": {"rows": len(key["rows"]), "owner_changed_chatgpts_grade": sum(owner[n] != chatgpt[n] for n in owner),
                       "kept_an_earlier_grade": len(key["carried"]), "check_rows": len(checks),
                       "check_rows_same_as_december": sum(owner[n] == r["earlier"] for n, r in checks),
                       "check_rows_sum_now_and_december": [sum(owner[n] for n, _ in checks), sum(r["earlier"] for _, r in checks)]}}
    out = Path(out_dir) / f"{REPORT_PREFIX}{key['run']}.json"
    if out.exists():
        raise SystemExit(f"{out.name} exists: the run is scored once")
    (Path(replay_root) / key["run"] / ab.OWNER_GRADES).write_text("".join(json.dumps(r) + "\n" for r in mine), encoding="utf-8")
    out.write_text(json.dumps(rep, indent=1), encoding="utf-8")
    print(json.dumps(rep, indent=1), "->", out)
    return rep


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("cmd", choices=["sheet", "regrade", "score"])
    a = ap.parse_args(argv)
    if a.cmd == "sheet":
        sheet()
    else:
        {"regrade": regrade, "score": score}[a.cmd](sys.stdin.read())


if __name__ == "__main__":
    main()
