"""The owner's blind grading of new train_dev answers (docs/plans/finetune-parser.md, part 6, item 4).

    .venv/bin/python -m eval.finetune.grade_answers sheet            # grading/sheet.html and key.json
    .venv/bin/python -m eval.finetune.grade_answers score grades.txt # the grades as the page gives them: 1=1 2=0.5 3=0

Only answers System A didn't give are graded: the others keep their grade. Every parser's new answers are
merged and shuffled; the same answer to the same question is one row, and the page names no parser.
Answers are worded by the code, the same way for every parser (no writer model). Everything stays in eval/runs/
(gitignored): the page holds dataset questions, and links to the photos where they are.
"""

from __future__ import annotations

import argparse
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
<p><b>1</b>: every key fact of the correct answer is there, and nothing contradicts it. Extra correct detail and different wording are fine.<br>
<b>0.5</b>: some key facts are there and others are missing, or the right answer comes with a wrong extra claim.<br>
<b>0</b>: the main fact is missing or wrong.</p><p>Your grades are kept in this browser as you go.</p>
ROWS<footer><span id="n"></span> graded. When all are done, copy this line and paste it in the chat:
<textarea id="out" readonly onclick="this.select()"></textarea></footer>
<script>const N=COUNT,K="KEY";let g={};try{g=JSON.parse(localStorage.getItem(K)||"{}")}catch(e){}
function show(){for(let i=1;i<=N;i++){const s=document.getElementById("r"+i);s.classList.toggle("done",i in g);
s.querySelectorAll("button").forEach(b=>b.classList.toggle("on",g[i]===b.dataset.g))}
document.getElementById("n").textContent=Object.keys(g).length+" of "+N;
document.getElementById("out").value=Object.keys(g).map(i=>i+"="+g[i]).join(" ")}
document.addEventListener("click",e=>{const b=e.target.closest("button");if(!b)return;g[b.dataset.r]=b.dataset.g;
try{localStorage.setItem(K,JSON.stringify(g))}catch(e){}show()});show()</script></html>"""


def page(rows: list[dict], folder: Path, image_path=gs.image_path) -> str:
    parts = []
    for i, r in enumerate(rows, 1):
        src = quote(os.path.relpath(image_path(r["image_id"], "train"), folder))
        e = {x: html.escape(r[x]) for x in ("question", "reference", "answer")}
        parts.append(f'<section id="r{i}"><b>{i} of {len(rows)}</b><img loading="lazy" src="{src}" alt="photo {i}">'
                     f'<b class="t">Question</b>{e["question"]}<b class="t">Correct answer</b>{e["reference"]}'
                     f'<b class="t">System\'s answer</b>{e["answer"]}<br>'
                     + "".join(f'<button data-r="{i}" data-g="{g}">{g}</button>' for g in ("1", "0.5", "0")) + "</section>")
    return PAGE.replace("COUNT", str(len(rows))).replace("KEY", f"grades-{SEED}").replace("ROWS", "\n".join(parts))


def read_grades(text: str, n: int) -> dict[int, float]:
    got = re.findall(r"(\d+)\s*=\s*(0\.5|0,5|1|0)(?![\d.,])", text)
    grades = {int(i): float(g.replace(",", ".")) for i, g in got}
    if len(got) != len(grades) or sorted(grades) != list(range(1, n + 1)):
        raise SystemExit(f"need one grade for each of rows 1 to {n}; missing: {sorted(set(range(1, n + 1)) - set(grades))}")
    return grades


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("sheet")
    sub.add_parser("score").add_argument("grades", type=Path)
    a = ap.parse_args(argv)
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
        diffs = [x - y for x, y in zip(per[first], per[name])]
        lo, hi = k.bootstrap(diffs)
        print(f"{first} minus {name}: {100 * sum(diffs) / len(diffs):+.1f} points on {len(diffs)} questions [{100 * lo:+.1f}, {100 * hi:+.1f}]")


if __name__ == "__main__":
    main()
