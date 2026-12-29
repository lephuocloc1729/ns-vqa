"""Grading the private runs of the fine-tuned and the untuned 9B parser, one run each (eval/e2e_private_ft.py;
docs/plans/finetune-parser.md, part 6), on one page.
ChatGPT grades first, then the owner; the owner's grades are the result.

    .venv/bin/python -m eval.finetune.grade_private sheet                  # chatgpt_1.md, ... and the key
    pbpaste | .venv/bin/python -m eval.finetune.grade_private regrade      # ChatGPT's reply lines -> sheet.html
    pbpaste | .venv/bin/python -m eval.finetune.grade_private score        # the owner's line -> aggregate only

The owner runs `regrade` and `score` with the grades on the clipboard. The assistant never opens the folder's files
or the grades: only counts and aggregates are printed.

- Only decided Natural QA answers are graded; Yes/No is graded by mapping and an undecided question counts as wrong.
- An answer the owner already graded for the same question in the ablation, word for word, keeps that grade.
- An answer both systems gave is one row. Where B-Qwen answered a graded question differently, its answer is mixed in,
  so the page doesn't show whose answer a row is. Those rows only say how steady the grading is: B-Qwen keeps its
  recorded grades.

Everything stays in the gitignored replay folder (cache/private_run/ft_grading_both/).

`halves` and `score-halves` (owner, 2026-12-28): the thesis scores every answer right or wrong, so the owner marks the
fine-tuned run's half-point answers 1 or 0 on their own page. The recorded grades and the first report stay as they are.

`--page full` does the same for the later run of the fine-tuned parser with the full prompt (row ft_full), in its own
folder ft_grading_full/. The grades given on the first page are kept for the same answers, and the run is compared with
the three rows of that page, whose recorded grades don't change.

`--page alone` (owner, 2026-12-29) does it for the fine-tuned 9B reading the photos alone (row alone), in
ft_grading_alone/, and `--page alone-untuned` for the untuned 9B reading alone, in ft_grading_alone_untuned/, and `--page signs` for the two runs with its sign names in the 27B's scenes (rows signs and both), in
ft_grading_signs/, after that. Grades given on an earlier page are kept for the same answers.
"""

from __future__ import annotations

import argparse
import json
import random
import re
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

FOLDER = "ft_grading_both"
SEED = 20261229
REPORT_PREFIX = "private_ft_report_"


LABEL = {"ft": "fine-tuned 9B parser, short prompt", "untuned": "untuned 9B parser, full prompt"}
SENTINELS = {row: ft.ROWS[row].sentinel for row in LABEL}
LABEL["ft_full"] = "fine-tuned 9B parser, full prompt"
FULL = {"folder": "ft_grading_full", "sentinels": {"ft_full": ft.ROWS["ft_full"].sentinel}, "graded_runs": SENTINELS}
LABEL |= {"alone": "photos read by the fine-tuned 9B alone, 27B parser", "signs": "photos read by the 27B with the fine-tuned 9B's sign names, 27B parser",
          "both": "photos read by the 27B with the fine-tuned 9B's sign names, fine-tuned 9B parser"}
BEFORE = {**SENTINELS, **FULL["sentinels"]}
ALONE = {"folder": "ft_grading_alone", "sentinels": {"alone": ft.ROWS["alone"].sentinel}, "graded_runs": BEFORE}
SIGNS = {"folder": "ft_grading_signs", "sentinels": {r: ft.ROWS[r].sentinel for r in ("signs", "both")},
         "graded_runs": {**BEFORE, **ALONE["sentinels"]}}
LABEL["alone_untuned"] = "photos read by the untuned 9B alone, 27B parser"
ALONE_UNTUNED = {"folder": "ft_grading_alone_untuned", "sentinels": {"alone_untuned": ft.ROWS["alone_untuned"].sentinel},
                 "graded_runs": {**BEFORE, **ALONE["sentinels"]}}
SIGNS["graded_runs"] = {**ALONE_UNTUNED["graded_runs"], **ALONE_UNTUNED["sentinels"]}      # graded last: every earlier grade is kept
PAGES = {"both": {}, "full": FULL, "alone": ALONE, "signs": SIGNS, "alone-untuned": ALONE_UNTUNED}


def private_runs(sentinels: dict[str, Path]) -> dict[str, str]:
    out = {}
    for row, path in sentinels.items():
        if not Path(path).exists():
            raise SystemExit(f"the private run of row {row} hasn't been made")
        mark = json.loads(Path(path).read_text(encoding="utf-8"))
        if mark.get("status") != "finished":
            raise SystemExit(f"the private run of row {row} didn't finish")
        out[row] = mark["run_id"]
    return out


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


def sheet(*, replay_root: Path = ab.REPLAY, sentinels: dict[str, Path] = SENTINELS, sentinel_dir: Path = ab.SENTINEL_DIR,
          questions: list[dict] | None = None, folder: str = FOLDER, graded_runs: dict[str, Path] | None = None) -> dict[str, int]:
    folder = Path(replay_root) / folder
    if folder.exists():
        raise SystemExit(f"{folder} exists: the grading files are made once")
    runs, graded = private_runs(sentinels), earlier_grades(replay_root, sentinel_dir)
    for row, run in private_runs(graded_runs or {}).items():                         # the first page's grades
        texts = ab._decided_texts(run, replay_root)
        for r in ab._graded(row, run, replay_root, ab.OWNER_GRADES):
            if r["id"] in texts:
                graded.setdefault((r["id"], texts[r["id"]]), float(r["correct"]))
    qwen = ab._decided_texts(ab.finished_runs(sentinel_dir)["qwen"], replay_root)
    qs = {q["id"]: q for q in (questions if questions is not None else ep.load_questions())}
    new: dict[tuple[str, str], list[str]] = {}
    carried: dict[str, dict[str, float]] = {}
    for row, run in runs.items():
        carried[row] = {}
        for i, t in ab._decided_texts(run, replay_root).items():
            if (i, t) in graded:
                carried[row][i] = graded[(i, t)]
            else:
                new.setdefault((i, t), []).append(row)
    items = [(i, t, who) for (i, t), who in new.items()]
    items += [(i, qwen[i], []) for i in {i for i, _ in new} if i in qwen]            # [] = a check row
    items.sort()
    random.Random(SEED).shuffle(items)
    rows = [{"id": i, "image_id": qs[i]["image_id"], "question": qs[i]["question"], "reference": qs[i]["answer"],
             "answer": t, "rows": who, **({} if who else {"earlier": graded[(i, t)]})} for i, t, who in items]
    folder.mkdir(parents=True)
    parts = ga.chatgpt_parts(rows)
    for n, text in enumerate(parts, 1):
        (folder / f"chatgpt_{n}.md").write_text(text, encoding="utf-8")
    (folder / "key.json").write_text(json.dumps({"runs": runs, "rows": rows, "carried": carried}, ensure_ascii=False), encoding="utf-8")
    rep = {"rows": len(rows), "new_answers": len(new), "check_rows": len(rows) - len(new),
           "keep_an_earlier_grade": {row: len(c) for row, c in carried.items()},
           "chatgpt_messages": len(parts)}
    print(json.dumps(rep), "->", folder)
    return rep


def _load(replay_root: Path, folder: str = FOLDER) -> tuple[Path, dict]:
    folder = Path(replay_root) / folder
    if not (folder / "key.json").exists():
        raise SystemExit("make the grading files first (sheet)")
    return folder, json.loads((folder / "key.json").read_text(encoding="utf-8"))


def regrade(text: str, *, replay_root: Path = ab.REPLAY, image_path=ep.image_file, folder: str = FOLDER) -> Path:
    folder, key = _load(replay_root, folder)
    first = folder / "chatgpt.json"
    if first.exists():
        raise SystemExit("ChatGPT's grades were already imported")
    grades = ga.read_grades(text, len(key["rows"]))
    out = folder / "sheet.html"
    out.write_text(ga.page(key["rows"], folder, lambda i, _split: image_path(i), store="grades-private-both" if folder.name == FOLDER else f"grades-private-{folder.name}", first=grades),
                   encoding="utf-8")
    first.write_text(json.dumps(grades), encoding="utf-8")
    print(f"{len(grades)} grades read -> {out}")
    return out


def score(text: str, *, replay_root: Path = ab.REPLAY, sentinel_dir: Path = ab.SENTINEL_DIR, out_dir: Path = ep.OUT,
          folder: str = FOLDER, graded_runs: dict[str, Path] | None = None) -> dict[str, Any]:
    folder, key = _load(replay_root, folder)
    earlier = {row: ab._graded(row, run, replay_root, ab.OWNER_GRADES) for row, run in private_runs(graded_runs or {}).items()}
    if not (folder / "chatgpt.json").exists():
        raise SystemExit("import ChatGPT's grades first (regrade)")
    owner = ga.read_grades(text, len(key["rows"]))
    chatgpt = {int(i): g for i, g in json.loads((folder / "chatgpt.json").read_text(encoding="utf-8")).items()}
    base = {row: ab._jsonl(Path(replay_root) / run / ab.GRADES) for row, run in key["runs"].items()}
    qwen = ab._graded("qwen", ab.finished_runs(sentinel_dir)["qwen"], replay_root, ab.OWNER_GRADES)
    ids = sorted(g["id"] for g in qwen)
    if any(sorted(g["id"] for g in b) != ids for b in [*base.values(), *earlier.values()]):
        raise SystemExit("the runs don't hold the same questions")

    def grade_all(row: str, grades: dict[int, float]) -> list[dict]:
        got = {r["id"]: grades[n] for n, r in enumerate(key["rows"], 1) if row in r["rows"]}
        got.update(key["carried"][row])
        return [{**g, "correct": None if not g["decided"] else got[g["id"]] if g["question_type"] == "Natural QA"
                 else g["correct"]} for g in base[row]]

    def figures(rs: list[dict]) -> dict[str, Any]:
        dec = [float(r["correct"]) for r in rs if r["decided"]]
        return {"questions": len(rs), "decided": len(dec), "right": sum(dec), "accuracy_on_decided": sum(dec) / len(dec) if dec else None,
                "overall_non_decided_wrong": sum(dec) / len(rs) if rs else None}

    def minus(a: list[dict], b: list[dict]) -> dict[str, Any]:
        x, y = ({r["id"]: float(r["correct"]) if r["decided"] else 0.0 for r in rs} for rs in (a, b))
        d = [x[i] - y[i] for i in ids]
        return {"difference": sum(d) / len(d), "ci95_bootstrap": ab._bootstrap(d), "better": sum(v > 0 for v in d),
                "worse": sum(v < 0 for v in d), "same": sum(v == 0 for v in d)}

    def table(grades: dict[int, float]) -> tuple[dict[str, list[dict]], dict[str, Any]]:
        g = {row: grade_all(row, grades) for row in base}
        if "alone_untuned" in g:                                 # before and after the sign training
            u = g["alone_untuned"]
            return g, {"rows": {LABEL["alone_untuned"]: figures(u), LABEL["alone"]: figures(earlier["alone"]),
                                "27B parser (B-Qwen, run 1)": figures(qwen)},
                       "alone_tuned_minus_untuned": minus(earlier["alone"], u), "alone_untuned_minus_qwen": minus(u, qwen)}
        if set(g) & {"alone", "signs", "both"}:                  # each against the run that differs only in perception
            return g, {"rows": {**{LABEL[row]: figures(rs) for row, rs in g.items()}, LABEL["ft"]: figures(earlier["ft"]),
                                "27B parser (B-Qwen, run 1)": figures(qwen)},
                       **{f"{row}_minus_{ft.ROWS[row].joined}": minus(rs, qwen if ft.ROWS[row].joined == "qwen" else earlier["ft"])
                          for row, rs in g.items()}}
        if "ft_full" in g:
            full = g["ft_full"]
            return g, {"rows": {LABEL["ft_full"]: figures(full), **{LABEL[row]: figures(rs) for row, rs in earlier.items()},
                                "27B parser (B-Qwen, run 1)": figures(qwen)},
                       **{f"full_prompt_minus_{row}": minus(full, rs) for row, rs in (*earlier.items(), ("27b", qwen))}}
        return g, {"rows": {**{LABEL[row]: figures(rs) for row, rs in g.items()}, "27B parser (B-Qwen, run 1)": figures(qwen)},
                   "fine_tuned_minus_untuned": minus(g["ft"], g["untuned"]), "fine_tuned_minus_27b": minus(g["ft"], qwen),
                   "untuned_minus_27b": minus(g["untuned"], qwen)}

    mine, result = table(owner)
    checks = [(n, r) for n, r in enumerate(key["rows"], 1) if not r["rows"]]
    rep = {"what": "the fine-tuned 9B parser with the full prompt on the private test, one run, the owner's grades, aggregate only"
                   if "ft_full" in base else
                   "the fine-tuned 9B in perception on the private test, one run per row, the owner's grades, aggregate only"
                   if set(base) & set(LABEL) - {"ft", "untuned"} else
                   "the fine-tuned and the untuned 9B parser on the private test, one run each, the owner's grades, aggregate only",
           "runs": key["runs"], **result, "with_chatgpts_grades": table(chatgpt)[1],
           "grading": {"rows": len(key["rows"]), "owner_changed_chatgpts_grade": sum(owner[n] != chatgpt[n] for n in owner),
                       "kept_an_earlier_grade": {row: len(c) for row, c in key["carried"].items()}, "check_rows": len(checks),
                       "check_rows_same_as_december": sum(owner[n] == r["earlier"] for n, r in checks),
                       "check_rows_sum_now_and_december": [sum(owner[n] for n, _ in checks), sum(r["earlier"] for _, r in checks)]}}
    out = Path(out_dir) / f"{REPORT_PREFIX}{key['runs'].get('ft') or next(iter(key['runs'].values()))}.json"
    if out.exists():
        raise SystemExit(f"{out.name} exists: the runs are scored once")
    for row, rs in mine.items():
        (Path(replay_root) / key["runs"][row] / ab.OWNER_GRADES).write_text("".join(json.dumps(r) + "\n" for r in rs), encoding="utf-8")
    out.write_text(json.dumps(rep, indent=1), encoding="utf-8")
    print(json.dumps(rep, indent=1), "->", out)
    return rep


# ---------------------------------------------------------------- half points settled as right or wrong (thesis, 4.4)

HALVES = "ft_grading_halves"


def _half_rows(run: str, replay_root: Path) -> list[dict]:
    return [r for r in ab._graded("ft", run, replay_root, ab.OWNER_GRADES) if r["decided"] and float(r["correct"]) == 0.5]


def halves(*, replay_root: Path = ab.REPLAY, sentinels: dict[str, Path] = SENTINELS, questions: list[dict] | None = None,
           image_path=ep.image_file) -> int:
    """A page with only the fine-tuned run's half-point answers, to be marked 1 or 0. The recorded grades don't change."""
    folder = Path(replay_root) / HALVES
    if folder.exists():
        raise SystemExit(f"{folder} exists: the page is made once")
    run = private_runs({"ft": sentinels["ft"]})["ft"]
    rows, texts = _half_rows(run, replay_root), ab._decided_texts(run, replay_root)
    if not rows:
        raise SystemExit("no answer has a half point")
    qs = {q["id"]: q for q in (questions if questions is not None else ep.load_questions())}
    items = [{"id": r["id"], "image_id": qs[r["id"]]["image_id"], "question": qs[r["id"]]["question"],
              "reference": qs[r["id"]]["answer"], "answer": texts[r["id"]]} for r in rows]
    page = ga.page(items, folder, lambda i, _split: image_path(i), store="grades-private-halves")
    page = re.sub(r'<button data-r="\d+" data-g="0\.5">0\.5</button>', "", page).replace(
        f"<b>0.5</b>: {ga.RUBRIC['0.5']}<br>\n", "<b>No half points here:</b> 1 if it agrees with the correct answer on the key facts, else 0<br>\n")
    folder.mkdir(parents=True)
    (folder / "sheet.html").write_text(page, encoding="utf-8")
    (folder / "key.json").write_text(json.dumps({"run": run, "ids": [r["id"] for r in rows]}), encoding="utf-8")
    print(f"{len(rows)} half-point answers -> {folder / 'sheet.html'}")
    return len(rows)


def score_halves(text: str, *, replay_root: Path = ab.REPLAY, sentinel_dir: Path = ab.SENTINEL_DIR, out_dir: Path = ep.OUT) -> dict[str, Any]:
    f = Path(replay_root) / HALVES / "key.json"
    if not f.exists():
        raise SystemExit("make the page first (halves)")
    key = json.loads(f.read_text(encoding="utf-8"))
    grades = ga.read_grades(text, len(key["ids"]))
    if set(grades.values()) - {0.0, 1.0}:
        raise SystemExit("every answer must be 1 or 0")
    out = Path(out_dir) / f"{REPORT_PREFIX}{key['run']}_right_or_wrong.json"
    if out.exists():
        raise SystemExit(f"{out.name} exists: the half points are settled once")
    new = {i: grades[n] for n, i in enumerate(key["ids"], 1)}
    mine = [{**r, "correct": new.get(r["id"], r["correct"])} for r in ab._graded("ft", key["run"], replay_root, ab.OWNER_GRADES)]
    qwen = ab._graded("qwen", ab.finished_runs(sentinel_dir)["qwen"], replay_root, ab.OWNER_GRADES)
    a, b = ({r["id"]: float(r["correct"]) if r["decided"] else 0.0 for r in rs} for rs in (mine, qwen))
    if set(a) != set(b) or (set(a.values()) | set(b.values())) - {0.0, 1.0}:
        raise SystemExit("the two runs don't hold the same questions, or a grade is still not 1 or 0")
    d = [a[i] - b[i] for i in sorted(a)]

    def figures(rs: list[dict], g: dict[str, float]) -> dict[str, Any]:
        n = sum(r["decided"] for r in rs)
        kind = {t: sum(g[r["id"]] for r in rs if r["question_type"] == t) for t in ("Yes/No", "Natural QA")}
        return {"questions": len(rs), "decided": n, "right": sum(g.values()), **kind, "accuracy_on_decided": sum(g.values()) / n,
                "overall_non_decided_wrong": sum(g.values()) / len(rs)}

    rep = {"what": "the fine-tuned 9B parser on the private test, every half point settled as 1 or 0 by the owner, aggregate only",
           "run": key["run"], "half_points_settled": len(new),
           "rows": {LABEL["ft"]: figures(mine, a), "27B parser (B-Qwen, run 1)": figures(qwen, b)},
           "fine_tuned_minus_27b": {"difference": sum(d) / len(d), "ci95_bootstrap": ab._bootstrap(d), "better": sum(v > 0 for v in d),
                                    "worse": sum(v < 0 for v in d), "same": sum(v == 0 for v in d)}}
    out.write_text(json.dumps(rep, indent=1), encoding="utf-8")
    print(json.dumps(rep, indent=1), "->", out)
    return rep


# ---------------------------------------------------------------- the half points of the later rows (owner, 2026-12-29)

LAST_HALVES = "ft_grading_halves_2"
PAIRS = (("ft", "qwen"), ("ft", "untuned"), ("ft", "ft_full"), ("ft_full", "untuned"), ("untuned", "qwen"), ("both", "ft"))


def _run_ids(sentinels: dict[str, Path]) -> dict[str, str]:
    return {k: json.loads(Path(p).read_text(encoding="utf-8"))["run_id"] for k, p in sentinels.items()}


def _settled_first(run: str, replay_root: Path, out_dir: Path) -> dict[str, float]:
    """The grades given on the first page (halves), from its report: only totals were kept, so they must all be alike."""
    report = Path(out_dir) / f"{REPORT_PREFIX}{run}_right_or_wrong.json"
    if not report.exists():
        raise SystemExit("settle the fine-tuned run's half points first (halves, score-halves)")
    ids = [r["id"] for r in _half_rows(run, replay_root)]
    before = sum(float(r["correct"]) for r in ab._graded("ft", run, replay_root, ab.OWNER_GRADES) if r["decided"])
    ones = json.loads(report.read_text(encoding="utf-8"))["rows"][LABEL["ft"]]["right"] - (before - 0.5 * len(ids))
    if ones not in (0, len(ids)):
        raise SystemExit("the first page's grades can't be told apart from its totals")
    return {i: float(ones > 0) for i in ids}


def last_halves(rows: tuple[str, ...] = ("untuned", "both"), *, replay_root: Path = ab.REPLAY, sentinels: dict[str, Path] | None = None,
                out_dir: Path = ep.OUT, questions: list[dict] | None = None, image_path=ep.image_file) -> int:
    """One page with the half points left in `rows`, to be marked 1 or 0. An answer that is word for word one the owner
    settled on the first page takes that grade; the same answer in two rows is shown once. Recorded grades don't change."""
    folder = Path(replay_root) / LAST_HALVES
    if folder.exists():
        raise SystemExit(f"{folder} exists: the page is made once")
    runs = _run_ids(sentinels or {r: ft.ROWS[r].sentinel for r in ("ft", "ft_full", *rows)})
    settled = _settled_first(runs["ft"], replay_root, out_dir)
    ft_texts = ab._decided_texts(runs["ft"], replay_root)
    qs = {q["id"]: q for q in (questions if questions is not None else ep.load_questions())}
    keep, show = [], {}
    for row in rows:
        texts = ab._decided_texts(runs[row], replay_root)
        for r in ab._graded("ft", runs[row], replay_root, ab.OWNER_GRADES):
            if r["decided"] and float(r["correct"]) == 0.5:
                i, text = r["id"], texts[r["id"]]
                if i in settled and ft_texts.get(i) == text:
                    keep.append({"row": row, "id": i, "grade": settled[i]})
                else:
                    show.setdefault((i, text), []).append(row)
    folder.mkdir(parents=True)
    key = {"runs": runs, "kept": keep, "settled_ft": settled, "shown": [{"id": i, "rows": v} for (i, _), v in show.items()]}
    (folder / "key.json").write_text(json.dumps(key), encoding="utf-8")
    if show:
        items = [{"id": i, "image_id": qs[i]["image_id"], "question": qs[i]["question"], "reference": qs[i]["answer"], "answer": t} for i, t in show]
        page = ga.page(items, folder, lambda i, _split: image_path(i), store="grades-private-halves-2")
        page = re.sub(r'<button data-r="\d+" data-g="0\.5">0\.5</button>', "", page).replace(
            f"<b>0.5</b>: {ga.RUBRIC['0.5']}<br>\n", "<b>No half points here:</b> 1 if it agrees with the correct answer on the key facts, else 0<br>\n")
        (folder / "sheet.html").write_text(page, encoding="utf-8")
    print(f"{len(show)} answers to settle, {len(keep)} already settled on the first page -> {folder}")
    return len(show)


def score_last_halves(text: str, *, replay_root: Path = ab.REPLAY, sentinel_dir: Path = ab.SENTINEL_DIR, out_dir: Path = ep.OUT) -> dict[str, Any]:
    f = Path(replay_root) / LAST_HALVES / "key.json"
    if not f.exists():
        raise SystemExit("make the page first (last-halves)")
    out = Path(out_dir) / f"{REPORT_PREFIX}right_or_wrong_all_rows.json"
    if out.exists():
        raise SystemExit(f"{out.name} exists: the half points are settled once")
    key = json.loads(f.read_text(encoding="utf-8"))
    grades = ga.read_grades(text, len(key["shown"])) if key["shown"] else {}
    if set(grades.values()) - {0.0, 1.0}:
        raise SystemExit("every answer must be 1 or 0")
    new: dict[str, dict[str, float]] = {r: {} for r in key["runs"]}
    new["ft"] = dict(key["settled_ft"])
    for k in key["kept"]:
        new[k["row"]][k["id"]] = k["grade"]
    for n, s in enumerate(key["shown"], 1):
        for row in s["rows"]:
            new[row][s["id"]] = grades[n]
    g = {"qwen": ab._graded("qwen", ab.finished_runs(sentinel_dir)["qwen"], replay_root, ab.OWNER_GRADES)}
    for row, run in key["runs"].items():
        g[row] = [{**r, "correct": new[row].get(r["id"], r["correct"])} for r in ab._graded("ft", run, replay_root, ab.OWNER_GRADES)]
    v = {row: {r["id"]: float(r["correct"]) if r["decided"] else 0.0 for r in rs} for row, rs in g.items()}
    if len({frozenset(x) for x in v.values()}) != 1 or any(set(x.values()) - {0.0, 1.0} for x in v.values()):
        raise SystemExit("the runs don't hold the same questions, or a grade is still not 1 or 0")
    rep: dict[str, Any] = {"what": "every row that had a half point, settled as 1 or 0 by the owner, and the parser rows, aggregate only",
                           "runs": key["runs"], "rows": {}, "paired": {}}
    for row, rs in g.items():
        rep["rows"][row] = {"questions": len(rs), "decided": sum(r["decided"] for r in rs), "right": sum(v[row].values()),
                            **{t: sum(v[row][r["id"]] for r in rs if r["question_type"] == t) for t in ("Yes/No", "Natural QA")},
                            "accuracy": sum(v[row].values()) / len(rs)}
    for a, b in PAIRS:
        if a in v and b in v:
            d = [v[a][i] - v[b][i] for i in sorted(v[a])]
            rep["paired"][f"{a}_minus_{b}"] = {"difference": sum(d) / len(d), "ci95_bootstrap": ab._bootstrap(d), "better": sum(x > 0 for x in d),
                                               "worse": sum(x < 0 for x in d), "same": sum(x == 0 for x in d)}
    out.write_text(json.dumps(rep, indent=1), encoding="utf-8")
    print(json.dumps(rep, indent=1), "->", out)
    return rep


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("cmd", choices=["sheet", "regrade", "score", "halves", "score-halves", "last-halves", "score-last-halves"])
    ap.add_argument("--page", choices=list(PAGES), default="both")
    a = ap.parse_args(argv)
    if a.cmd == "last-halves":
        last_halves()
        return
    if a.cmd == "score-last-halves":
        score_last_halves(sys.stdin.read())
        return
    if a.cmd == "halves":
        halves()
        return
    if a.cmd == "score-halves":
        score_halves(sys.stdin.read())
        return
    page = dict(PAGES[a.page])
    if a.cmd == "sheet":
        sheet(**page)
    elif a.cmd == "regrade":
        regrade(sys.stdin.read(), **({"folder": page["folder"]} if page else {}))
    else:
        page.pop("sentinels", None)
        score(sys.stdin.read(), **page)


if __name__ == "__main__":
    main()
