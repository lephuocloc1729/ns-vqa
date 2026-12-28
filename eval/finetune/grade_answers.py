"""The owner's blind grading of new train_dev answers (docs/plans/finetune-parser.md, part 6, item 4).

    .venv/bin/python -m eval.finetune.grade_answers sheet            # grading/sheet.html and key.json
    .venv/bin/python -m eval.finetune.grade_answers score grades.txt # the grades as the page gives them: 1=1 2=0.5 3=0

Only answers System A didn't give are graded: the others keep their grade. Every parser's new answers are
merged and shuffled; the same answer to the same question is one row, and the page names no parser.
Answers are worded by the code, the same way for every parser (no writer model). Everything stays in eval/runs/
(gitignored): the page holds dataset questions, and links to the photos where they are.

The full self-hosted run (`system_b_ft` against `system_b_qwen`, eval/compare_perception.py) is graded with
`--runs`, in its own folder (grading_full/). ChatGPT grades first, then the owner regrades every row, seeing
ChatGPT's grade; the owner's grades are the result (owner, 2026-12-28):

    .venv/bin/python -m eval.finetune.grade_answers sheet --runs FT_RUN QWEN_RUN        # chatgpt_1.md, chatgpt_2.md, ...
    .venv/bin/python -m eval.finetune.grade_answers regrade chatgpt.txt --runs FT_RUN QWEN_RUN     # sheet.html
    .venv/bin/python -m eval.finetune.grade_answers score grades.txt --runs FT_RUN QWEN_RUN

There the 27B worded the answers. Every decided answer of both systems is graded in this round, so both have the
same graders; the stored grades of earlier B-Qwen runs aren't used.
"""

from __future__ import annotations

import argparse
import hashlib
import html
import json
import os
import random
import re
import sys
from pathlib import Path
from typing import Any
from urllib.parse import quote

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eval import gold_signs as gs  # noqa: E402
from eval.finetune import checks as k  # noqa: E402
from eval.finetune import common as c  # noqa: E402

OUT = c.OUT / "grading"
OUT_FULL = c.OUT / "grading_full"
SEED = 20261228
RUNS = {"fine-tuned 9B, mini": "dev-parse_final_*.jsonl", "untuned 9B, full": "dev-parse_qwen3.5-9b-q4_k_m_full_*.jsonl"}


def parses() -> dict[str, dict[str, dict]]:
    out = {}
    for name, pattern in RUNS.items():
        found = sorted(c.OUT.glob(pattern))
        if len(found) != 1:
            raise SystemExit(f"{name}: {len(found)} runs match {pattern}, expected 1")
        out[name] = {r["id"]: r for r in k._load_full_run(found[0], "dev-parse")[1]}
    out["untuned 27B, full"] = {r["id"]: r for r in c.jsonl(k.PROGRAMS_27B)[1:]}
    return out


NO_WORDS = "Kết quả theo quy tắc."                  # the template's text for a value it has no sentence for


def spell_out(text: str, value: Any) -> str:
    """Say the rules' result where the template can't: the vehicles a sign applies to, or a driver's duties."""
    from vqa.answer.template import VEHICLE_VI

    if NO_WORDS not in text:
        return text
    if isinstance(value, dict) and value.get("applies_to"):
        said = "Áp dụng cho: " + ", ".join(VEHICLE_VI.get(v, v) for v in value["applies_to"]) + "."
    elif isinstance(value, dict) and value.get("duties"):
        said = "Phải: " + "; ".join(value["duties"]) + "."
    else:
        raise SystemExit(f"no wording for this result: {value}")
    return text.replace(NO_WORDS, said)


def answer_text(engine: Any, row: dict, question: str, parse: dict) -> str:
    """The pipeline's own wording without a writer: the sign-meaning answer or the template."""
    from vqa.answer.digest import build
    from vqa.answer.template import sign_meaning_answer, template_answer
    from vqa.pipeline import prune_unasked
    from vqa.schemas import QueryProgram, SceneGraph

    scene, query = SceneGraph.model_validate(row["scene"]), QueryProgram.model_validate(parse["query"])
    ans = prune_unasked(engine.answer(scene, query), question)
    p = query.program
    if (ans.verdict.value == "value" and getattr(p, "intent", None) == "meaning"
            and getattr(p, "aspect", "name") == "name" and isinstance(ans.value, list)):
        return sign_meaning_answer(ans.value, scene)
    return spell_out(template_answer(build(ans, scene, engine.catalog), question), ans.value)


def collect(sets: dict[str, dict[str, dict]], ref: list[dict], questions: dict[str, dict], engine: Any) -> list[dict]:
    """One row per new answer: the question, its reference and the parsers that gave it."""
    by_id, rows = {r["id"]: r for r in ref}, {}
    for name, programs in sets.items():
        for d in k.dev_decisions(programs, ref, engine):
            if d["decided"] and d["grade"] is None:
                q = questions[d["id"]]
                text = answer_text(engine, by_id[d["id"]], q["question"], programs[d["id"]])
                rows.setdefault((d["id"], text), {"id": d["id"], "image_id": q["image_id"], "question": q["question"],
                                                  "reference": q["answer"], "answer": text, "parsers": []})["parsers"].append(name)
    out = [rows[x] for x in sorted(rows)]
    random.Random(SEED).shuffle(out)
    return out


FULL = {"system_b_ft": "B-Qwen with the fine-tuned 9B parser", "system_b_qwen": "B-Qwen (27B parser)"}


def full_runs(paths: list[Path]) -> tuple[dict[str, dict[str, dict]], dict[str, str]]:
    """The two runs' records by question, and each file's sha256. They must be one run of each system, on the
    same questions, code and models, so that only the parser differs."""
    from eval.compare_perception import _jsonl

    heads, runs, shas = {}, {}, {}
    for path in paths:
        head, *recs = _jsonl(path)
        heads[head["system"]], runs[head["system"]] = head, {r["id"]: r for r in recs}
        shas[head["system"]] = hashlib.sha256(Path(path).read_bytes()).hexdigest()
    if len(paths) != 2 or set(heads) != set(FULL):
        raise SystemExit(f"--runs takes one run of each of {list(FULL)}, not {sorted(heads)}")
    a, b = (heads[x] for x in FULL)
    if differ := [x for x in ("git", "vision_model", "writer_model") if a.get(x) != b.get(x)]:
        raise SystemExit(f"the two runs differ in {differ}: run both in the same session, on the same commit")
    ft, qwen = (runs[x] for x in FULL)
    if set(ft) != set(qwen):
        raise SystemExit("the two runs don't hold the same questions")
    if bad := [f"{x}: {i}" for x in FULL for i, r in runs[x].items() if "error" in r]:
        print(f"WARNING: {len(bad)} questions stopped with an error and count as not decided: {bad}")
    return {x: runs[x] for x in FULL}, {x: shas[x] for x in FULL}


def collect_full(runs: dict[str, dict[str, dict]], questions: dict[str, dict]) -> list[dict]:
    """The rows to grade: every decided answer, one row per question and answer text, shuffled."""
    rows: dict[tuple[str, str], dict] = {}
    for name, recs in runs.items():
        for i, r in recs.items():
            if r["decided"]:
                q, text = questions[i], r["text"].strip()
                rows.setdefault((i, text), {"id": i, "image_id": q["image_id"], "question": q["question"],
                                            "reference": q["answer"], "answer": text, "parsers": []})["parsers"].append(name)
    out = [rows[x] for x in sorted(rows)]
    random.Random(SEED).shuffle(out)
    return out


RUBRIC = {"1": "every key fact of the correct answer is there, and nothing contradicts it. Extra correct detail and "
               "different wording are fine.",
          "0.5": "some key facts are there and others are missing, or the right answer comes with a wrong extra claim.",
          "0": "the main fact is missing or wrong."}
PART = 50                                            # rows per message to ChatGPT


def chatgpt_parts(rows: list[dict]) -> list[str]:
    """The messages for ChatGPT: the owner's rubric and the rows, numbered as on the owner's page. No system is
    named, and nothing says that two systems are compared."""
    parts = []
    for at in range(0, len(rows), PART):
        chunk = list(enumerate(rows, 1))[at:at + PART]
        a, b = chunk[0][0], chunk[-1][0]
        body = "\n\n".join(f"### {i}\nQuestion: {x['question']}\nCorrect answer: {x['reference']}\nAnswer to grade: {x['answer']}"
                           for i, x in chunk)
        parts.append("Grade each answer to a Vietnamese question about road signs in a photo. You don't see the photo: "
                     "compare the answer only with the correct answer given. The same question can appear twice with "
                     "different answers; grade each on its own.\n\n"
                     + "\n".join(f"- {g}: {what}" for g, what in RUBRIC.items())
                     + f"\n\nReply with one line only, a grade for every number from {a} to {b}, like this: "
                       f"{a}=1 {a + 1}=0.5 {a + 2}=0\n\n{body}\n")
    return parts


def score_full(runs: dict[str, dict[str, dict]], rows: list[dict], grades: dict[int, float]) -> dict[str, list[float]]:
    """Each system's score per question (not decided: 0), in the same question order."""
    got = {(p, r["id"]): grades[i] for i, r in enumerate(rows, 1) for p in r["parsers"]}
    ids = sorted(next(iter(runs.values())))
    return {name: [got[(name, i)] if recs[i]["decided"] else 0.0 for i in ids] for name, recs in runs.items()}


def print_full(who: str, runs: dict[str, dict[str, dict]], per: dict[str, list[float]]) -> None:
    print(f"\n{who}\n\n| System | Decided | Right when decided | Overall accuracy |\n|---|---|---|---|")
    for name, xs in per.items():
        n = sum(r["decided"] for r in runs[name].values())
        print(f"| {FULL[name]} | {n}/{len(xs)} | {sum(xs):g}/{n} | {k._pct(sum(xs) / len(xs))} |")
    ft, qwen = per.values()
    print(difference("Fine-tuned minus 27B parser", ft, qwen))
    print(f"Fine-tuned better on {sum(x > y for x, y in zip(ft, qwen))}, worse on {sum(x < y for x, y in zip(ft, qwen))}, "
          f"the same on {sum(x == y for x, y in zip(ft, qwen))}.")


def main_full(a: argparse.Namespace) -> None:
    from eval import e2e_dev as ed

    out = OUT_FULL
    runs, shas = full_runs(a.runs)
    if a.cmd == "sheet":
        if (out / "key.json").exists():
            raise SystemExit(f"{out / 'key.json'} exists: the sheet was already made")
        rows = collect_full(runs, {q["id"]: q for q in ed.load_questions()})
        out.mkdir(parents=True, exist_ok=True)
        parts = chatgpt_parts(rows)
        for i, text in enumerate(parts, 1):
            (out / f"chatgpt_{i}.md").write_text(text, encoding="utf-8")
        (out / "key.json").write_text(json.dumps({"runs": shas, "rows": rows}, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"{len(rows)} rows -> {len(parts)} messages for ChatGPT in {out}")
        return
    key = json.loads((out / "key.json").read_text(encoding="utf-8"))
    if key["runs"] != shas:
        raise SystemExit("these are not the runs the sheet was made from")
    rows, first = key["rows"], out / "chatgpt.json"
    grades = read_grades(a.grades.read_text(encoding="utf-8"), len(rows))
    if a.cmd == "regrade":
        if first.exists():
            raise SystemExit(f"{first} exists: ChatGPT's grades were already imported")
        first.write_text(json.dumps(grades), encoding="utf-8")
        (out / "sheet.html").write_text(page(rows, out, gs.image_path, store=f"grades-full-{shas['system_b_ft'][:12]}",
                                             first=grades), encoding="utf-8")
        print(f"{len(rows)} rows for the owner -> {out / 'sheet.html'}")
        return
    if not first.exists():
        raise SystemExit("import ChatGPT's grades first (regrade)")
    chatgpt = {int(i): g for i, g in json.loads(first.read_text(encoding="utf-8")).items()}
    print_full("The owner's grades (the result):", runs, score_full(runs, rows, grades))
    print_full("ChatGPT's grades, before the owner's:", runs, score_full(runs, rows, chatgpt))
    changed = [f"{i}: {chatgpt[i]:g} -> {grades[i]:g}" for i in grades if grades[i] != chatgpt[i]]
    print(f"\nThe owner kept {len(rows) - len(changed)} of {len(rows)} grades and changed {len(changed)}: {', '.join(changed) or '-'}")


def difference(label: str, a: list[float], b: list[float]) -> str:
    diffs = [x - y for x, y in zip(a, b)]
    lo, hi = k.bootstrap(diffs)
    return f"{label}: {100 * sum(diffs) / len(diffs):+.1f} points on {len(diffs)} questions [{100 * lo:+.1f}, {100 * hi:+.1f}]"


PAGE = """<!doctype html><html lang="vi"><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>Grade the answers</title><style>
body{font:17px/1.5 system-ui;max-width:900px;margin:0 auto;padding:20px 20px 170px;background:#f5f5f3;color:#1c1c1a}
section{background:#fff;border:1px solid #ddd;border-radius:10px;padding:18px;margin:18px 0}section.done{border-color:#2d7d46}
img{max-width:100%;max-height:480px;display:block;margin:10px 0;border-radius:6px}
b.t{display:block;font-size:13px;color:#666;margin-top:12px;font-weight:600}
button{font:inherit;padding:8px 16px;margin:14px 8px 0 0;border:1px solid #999;border-radius:8px;background:#fff;cursor:pointer}
button.on{background:#2d7d46;border-color:#2d7d46;color:#fff}
footer{position:fixed;bottom:0;left:0;right:0;background:#fff;border-top:1px solid #ccc;padding:10px 20px}
textarea{width:100%;height:52px;font:14px ui-monospace,monospace;box-sizing:border-box}</style>
<h1>Grade the answers</h1>
<p>RUBRIC</p><p>Your grades are kept in this browser as you go.</p>
ROWS<footer><span id="n"></span> graded. When all are done, copy this line and paste it in the chat:
<textarea id="out" readonly onclick="this.select()"></textarea></footer>
<script>const N=COUNT,K="KEY";let g={};try{g=JSON.parse(localStorage.getItem(K)||"{}")}catch(e){}
function show(){for(let i=1;i<=N;i++){const s=document.getElementById("r"+i);s.classList.toggle("done",i in g);
s.querySelectorAll("button").forEach(b=>b.classList.toggle("on",g[i]===b.dataset.g))}
document.getElementById("n").textContent=Object.keys(g).length+" of "+N;
document.getElementById("out").value=Object.keys(g).map(i=>i+"="+g[i]).join(" ")}
document.addEventListener("click",e=>{const b=e.target.closest("button");if(!b)return;g[b.dataset.r]=b.dataset.g;
try{localStorage.setItem(K,JSON.stringify(g))}catch(e){}show()});show()</script></html>"""


def page(rows: list[dict], folder: Path, image_path=gs.image_path, store: str = f"grades-{SEED}",
         first: dict[int, float] | None = None) -> str:
    parts = []
    for i, r in enumerate(rows, 1):
        src = quote(os.path.relpath(image_path(r["image_id"], "train"), folder))
        e = {x: html.escape(r[x]) for x in ("question", "reference", "answer")}
        parts.append(f'<section id="r{i}"><b>{i} of {len(rows)}</b><img loading="lazy" src="{src}" alt="photo {i}">'
                     f'<b class="t">Question</b>{e["question"]}<b class="t">Correct answer</b>{e["reference"]}'
                     f'<b class="t">System\'s answer</b>{e["answer"]}'
                     + (f'<b class="t">ChatGPT\'s grade</b>{first[i]:g}' if first else "") + "<br>"
                     + "".join(f'<button data-r="{i}" data-g="{g}">{g}</button>' for g in ("1", "0.5", "0")) + "</section>")
    rubric = "<br>\n".join(f"<b>{g}</b>: {what}" for g, what in RUBRIC.items())
    return PAGE.replace("RUBRIC", rubric).replace("COUNT", str(len(rows))).replace("KEY", store).replace("ROWS", "\n".join(parts))


def read_grades(text: str, n: int) -> dict[int, float]:
    got = re.findall(r"(\d+)\s*=\s*(0\.5|0,5|1|0)(?![\d.,])", text)
    grades = {int(i): float(g.replace(",", ".")) for i, g in got}
    if len(got) != len(grades) or sorted(grades) != list(range(1, n + 1)):
        raise SystemExit(f"need one grade for each of rows 1 to {n}; missing: {sorted(set(range(1, n + 1)) - set(grades))}")
    return grades


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sheet, regrade, score = (sub.add_parser(x) for x in ("sheet", "regrade", "score"))
    for x in (regrade, score):
        x.add_argument("grades", type=Path)
    for x in (sheet, regrade, score):
        x.add_argument("--runs", nargs=2, type=Path, metavar=("FT_RUN", "QWEN_RUN"), required=x is regrade,
                       help="grade the full self-hosted run")
    a = ap.parse_args(argv)
    if a.runs:
        return main_full(a)
    ref, sets, engine = k.dev_reference(), parses(), k.dev_engine()
    if a.cmd == "sheet":
        from eval import e2e_dev as ed

        if (OUT / "key.json").exists():
            raise SystemExit(f"{OUT / 'key.json'} exists: the sheet was already made")
        rows = collect(sets, ref, {q["id"]: q for q in ed.load_questions()}, engine)
        OUT.mkdir(parents=True, exist_ok=True)
        (OUT / "sheet.html").write_text(page(rows, OUT), encoding="utf-8")
        (OUT / "key.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"{len(rows)} rows, {len({r['id'] for r in rows})} questions -> {OUT / 'sheet.html'}")
        return
    rows = json.loads((OUT / "key.json").read_text(encoding="utf-8"))
    grades = read_grades(a.grades.read_text(encoding="utf-8"), len(rows))
    new = {(p, r["id"]): grades[i] for i, r in enumerate(rows, 1) for p in r["parsers"]}
    per: dict[str, list[float]] = {}
    print("| Parser | Decided | Right when decided | Overall accuracy |\n|---|---|---|---|")
    for name, programs in sets.items():
        ds = k.dev_decisions(programs, ref, engine)
        per[name] = [0.0 if not d["decided"] else d["grade"] if d["grade"] is not None else new[(name, d["id"])] for d in ds]
        n = sum(d["decided"] for d in ds)
        print(f"| {name} | {n}/{len(ds)} | {sum(per[name]):g}/{n} | {k._pct(sum(per[name]) / len(ds))} |")
    first, *rest = per
    for name in rest:
        print(difference(f"{first} minus {name}", per[first], per[name]))


if __name__ == "__main__":
    main()
