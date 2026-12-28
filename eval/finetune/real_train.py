"""Real train questions for training (docs/plans/finetune-parser.md, part 4): ChatGPT drafts each program, the owner corrects it
(owner, 2026-12-27; the 27B through `draft` is the other way).

    .venv/bin/python -m eval.finetune.real_train pick     # -> data/splits/finetune_real.json (ids only)
    .venv/bin/python -m eval.finetune.real_train ask      # -> rules.md and batch_N.txt, for ChatGPT
    .venv/bin/python -m eval.finetune.real_train read     # reply_N.txt (ChatGPT's replies) -> drafts.jsonl
    .venv/bin/python -m eval.finetune.real_train again    # the flagged drafts -> again_N.txt, for ChatGPT; its replies go in fixed_N.txt, then `read`
    .venv/bin/python -m eval.finetune.real_train draft --model M --base-url URL    # the 27B, full prompt -> drafts.jsonl
    .venv/bin/python -m eval.finetune.real_train sheet    # drafts.jsonl -> review.csv, for the owner
    .venv/bin/python -m eval.finetune.real_train import   # review.csv -> real.jsonl (local: it holds question text)

Never a question of the validation set, the gold, train_dev or parser_dev, nor a near copy of one, nor one about a parser_dev photo.
Questions of train_dev2 and the parser prompt's examples are allowed. Question text stays in local files.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import re
from pathlib import Path
from typing import Any

from eval.finetune import common as c
from eval.finetune import gen_data as g
from eval.finetune import parser_dev as pd

SPLIT = pd.SPLITS / "finetune_real.json"
OUT = c.OUT / "real"                                # gitignored
SEED, SIZE = 20261229, 150


def pick() -> dict[str, Any]:
    from eval.finetune.checks import gold_questions

    dev = pd._split("parser_dev")
    taken = {q["id"] for q in gold_questions()} | set(pd._split("train_dev")["questions"]) | set(dev["questions"])
    tests = [g.words(t) for t in g.test_questions()]
    pool = sorted((q for q in pd.train_questions() if q["id"] not in taken and q["image_id"] not in set(dev["images"])
                   and not g.near(g.words(q["question"]), tests)), key=lambda q: q["id"])
    got = random.Random(SEED).sample(pool, min(SIZE, len(pool)))
    return {"what": "real train questions for training the fine-tuned parser (docs/plans/finetune-parser.md, part 4)", "seed": SEED,
            "method": "train questions outside the validation set (ids and photos), the gold, train_dev and parser_dev (ids and photos), "
                      "without near copies of a test question; random sample", "pool": len(pool),
            "questions": sorted((q["id"] for q in got), key=lambda i: int(i.split("_")[-1]))}


def questions() -> list[dict]:
    d = pd._split("finetune_real")
    want = set(d["questions"]) - set(d.get("left_out", {}))
    return [q for q in pd.train_questions() if q["id"] in want]


def drafts(rows: list[dict]) -> list[dict]:
    """The model's replies as sheet drafts. A failed parse becomes an empty out-of-scope program with a note."""
    from vqa.llm.client import parse_json_reply
    from vqa.parsing.wire import compact, from_wire

    out = []
    for r in rows:                                  # raw: the reply of every attempt; the last one was accepted
        p = compact(from_wire(parse_json_reply(r["raw"][-1]))) if r["query"] is not None else None
        out.append({"id": r["id"], "program": p or {"out_of_scope": True, "out_of_scope_reason": "?"}, "note": "" if p else "the 27B gave no valid program"})
    return out


BATCH = 50
ASK = """Đọc hết tệp rules.md đính kèm trước khi trả lời. Tệp đó là luật chuyển một câu hỏi tiếng Việt về biển báo giao thông thành một chương trình JSON.
Áp dụng đúng luật đó cho từng câu hỏi bên dưới. Không trả lời câu hỏi. Tự đọc và suy luận từng câu, không viết mã để xử lý hàng loạt.

CÁCH LÀM
1. Chỉ dùng intent, trường và giá trị có trong rules.md. Khóa biển (meaning) phải chép đúng từ cột khóa của Sign catalog. Không tự đặt khóa mới.
2. Không thêm điều câu hỏi không nói (loại xe, làn đường, giờ, vị trí biển...).
3. Không có dạng nào diễn đạt đúng câu hỏi thì dùng {"out_of_scope": true, "out_of_scope_reason": "..."}, không ép.
4. Khi hai mục của rules.md khác nhau, mục "Parser v13/v17/v18 additions" có số lớn hơn được ưu tiên.

ĐẦU RA
Chỉ in một khối mã, mỗi câu hỏi đúng một dòng JSON, đủ mọi câu, đúng thứ tự:
{"q": "q001", "reply": {"program": {...}}, "nghia": "chương trình này hỏi gì, viết bằng một câu tiếng Việt ngắn", "chua_chac": false}
"reply" là đúng đối tượng mà rules.md yêu cầu. Đặt "chua_chac" là true khi luật không nói rõ hoặc có hai cách hiểu.
Nếu dài quá thì dừng ở cuối một dòng; khi tôi nhắn "tiếp" thì in tiếp từ câu kế.

CÂU HỎI
"""

AGAIN = ASK.partition("CÂU HỎI\n")[0].replace("cho từng câu hỏi bên dưới.", "để kiểm tra lại từng bản nháp bên dưới.") + """KIỂM TRA LẠI
Mỗi câu có câu hỏi, bản nháp cũ và lý do cần xem lại. Đọc lại câu hỏi và rules.md rồi tự quyết định: bản nháp sai thì sửa, đúng thì giữ nguyên.
Lý do chỉ là dấu hiệu cần xem lại, không có nghĩa là bản nháp chắc chắn sai. In lại đủ mọi câu, kể cả câu giữ nguyên.
Chỉ đặt "chua_chac" là true khi sau khi xem lại vẫn có hai cách hiểu.

CÁC CÂU CẦN XEM LẠI
"""
# what ChatGPT is told about each kind of note: the reason to look again, never a program
WHY = {
    "refused": "bộ phân tích từ chối chương trình này",
    "uses vehicle_class": 'có vehicle_class "vehicle"; câu hỏi chỉ nói "xe" chung chung thì bỏ hẳn trường vehicle',
    "out of scope": "được xếp là out_of_scope; xem lại lần lượt mọi intent trong rules.md, chỉ giữ out_of_scope khi không có intent nào hợp",
    "ChatGPT wasn't sure": "bản nháp được đánh dấu là chưa chắc",
    "differs": "đối chiếu lại từng trường của chương trình với câu hỏi, xem có thiếu hoặc thừa điều gì không",
}


def again(texts: list[str], engine: Any, qs: dict[str, dict], known: dict[str, dict]) -> list[str]:
    """One block per flagged draft: the question, ChatGPT's own program and why to look at it again."""
    old, out = replies(texts)[0], []
    for (k, q), r in zip(qs.items(), read(texts, engine, qs, known)[0]):
        if r["note"]:
            why = [w for start, w in WHY.items() if any(n.startswith(start) for n in r["note"].split("; "))]
            if m := re.search(r"refused: (.*?) \| it was: ", r["note"]):
                why[0] += f" ({m[1]})"
            draft = json.dumps(old.get(k, {}).get("reply"), ensure_ascii=False)
            out.append(f"{k}: {q['question']}\nBản nháp: {draft}\nLý do: {'; '.join(why) or 'chưa có chương trình'}\n")
    return out


def rules() -> str:
    """The parser prompt's rules and catalog, with made-up examples only: its own ones are dataset questions, many of them among the 150."""
    text, _, _ = c.prompt_text("full").partition("## Examples")
    seen: dict[str, dict] = {}
    for r in c.jsonl(g.OUT / "plain.jsonl"):
        seen.setdefault(r["template"], r)               # one per question form
    shown = "\n\n".join(f"Question: {r['question']}\nAnswer: {r['reply']}" for _, r in sorted(seen.items()) if len(r["reply"]) < 700)
    return f"{text.rstrip()}\n\n## Examples\n\n{shown}\n"


def codes() -> dict[str, dict]:
    """q001... -> question, in the split's order: no dataset id leaves this machine."""
    by_id = {q["id"]: q for q in questions()}
    return {f"q{n:03d}": by_id[i] for n, i in enumerate(pd._split("finetune_real")["questions"], 1) if i in by_id}   # a question left out keeps its number


def without_empty(x: Any) -> Any:
    """"lane": null says the same as no lane, but the parser's schema refuses it."""
    if isinstance(x, dict):
        return {k: without_empty(v) for k, v in x.items() if v is not None}
    return [without_empty(v) for v in x] if isinstance(x, list) else x


def replies(texts: list[str]) -> tuple[dict[str, dict], int]:
    """q001... -> ChatGPT's line for it, and how many lines could not be read. A later line replaces an earlier one."""
    got: dict[str, dict] = {}
    broken = 0
    for line in "\n".join(texts).splitlines():
        if line.strip().startswith("{"):
            try:
                d = json.loads(line.strip().rstrip(","))
                got[d["q"]] = d
            except (json.JSONDecodeError, KeyError, TypeError):
                broken += 1
    return got, broken


def read(texts: list[str], engine: Any, qs: dict[str, dict] | None = None, known: dict[str, dict] | None = None,
         fixed: list[str] | None = None) -> tuple[list[dict], dict[str, Any]]:
    """ChatGPT's replies as sheet drafts. A program the parser would refuse, a missing one, an unsure one and one that differs
    from a program already reviewed (`known`: the parser prompt's examples) get a note, so they come first in the sheet.
    `fixed` holds the replies of the second pass (`again`): they replace the first ones, and a changed program is noted."""
    from eval.finetune.checks import canonical_reply

    qs = codes() if qs is None else qs
    first, broken = replies(texts)
    second, more = replies(fixed or [])
    got, broken = first | second, broken + more
    out, same, compared = [], 0, 0
    for k, q in qs.items():
        d, notes = got.get(k, {}), []
        p = without_empty(d.get("reply"))
        if p is None:
            notes.append("ChatGPT gave no program")
        else:
            try:
                bad = pd.problems(p, engine)
            except ValueError as e:                     # not the parser's schema
                bad = [" ".join(str(e).split())[:300]]
            if bad:
                notes.append(f"refused: {'; '.join(bad)} | it was: {json.dumps(p, ensure_ascii=False)}")
                p = None
        if p is not None and '"vehicle_class": "vehicle"' in json.dumps(p):      # plain "xe" names no vehicle: our other questions leave the field out
            notes.append('uses vehicle_class "vehicle": leave the vehicle out if the question only says "xe"')
        if p is not None and p.get("out_of_scope"):
            notes.append("out of scope: check that no query type fits")
        if d.get("chua_chac"):
            notes.append("ChatGPT wasn't sure")
        if p is not None and q["id"] in (known or {}):
            compared += 1
            if canonical_reply(json.dumps(p)) == canonical_reply(json.dumps(known[q["id"]])):
                same += 1
            else:
                notes.append("differs from this question's program in the parser prompt")
        was = without_empty(first.get(k, {}).get("reply")) or {}
        if k in second and p is not None and p != was and not (p.get("out_of_scope") and was.get("out_of_scope")):  # a reworded reason is no change
            notes.append(f"changed in the second pass, it was: {json.dumps(was, ensure_ascii=False)}")
        out.append({"id": q["id"], "program": p or {"out_of_scope": True, "out_of_scope_reason": "?"}, "meaning": d.get("nghia", ""), "note": "; ".join(notes)})
    return out, {"answered": len(set(got) & set(qs)), "of": len(qs), "unreadable_lines": broken, "same_as_reviewed": f"{same}/{compared}",
                 "with_a_note": sum(bool(r["note"]) for r in out)}


def rows() -> list[dict]:
    """Training rows from the reviewed programs, or none before the review."""
    f = OUT / "real.jsonl"
    return c.jsonl(f) if f.exists() else []


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=("pick", "ask", "again", "read", "draft", "sheet", "import"))
    ap.add_argument("--model")
    ap.add_argument("--base-url", default=c.DEFAULT_BASE_URL)
    a = ap.parse_args(argv)
    if a.step == "pick":
        if SPLIT.exists():
            raise SystemExit(f"{SPLIT.name} exists: the set is picked once")
        d = pick()
        SPLIT.write_text(json.dumps(d, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        print(f"{len(d['questions'])} questions from a pool of {d['pool']} -> {SPLIT}")
        return
    OUT.mkdir(parents=True, exist_ok=True)
    review = OUT / "review.csv"
    if a.step == "ask":
        (OUT / "rules.md").write_text(rules(), encoding="utf-8")
        items = [f"{k}: {q['question']}" for k, q in codes().items()]
        for n in range(0, len(items), BATCH):
            (OUT / f"batch_{n // BATCH + 1}.txt").write_text(ASK + "\n".join(items[n:n + BATCH]) + "\n", encoding="utf-8")
        print(f"rules.md and {-(-len(items) // BATCH)} batches -> {OUT}")
        return
    if a.step == "draft":
        if not a.model:
            raise SystemExit("name the served 27B with --model")
        qs = [{"id": q["id"], "split": "train", "question": q["question"]} for q in questions()]
        got = drafts(c.parse_all(c.make_parser(a.model, "full", a.base_url), qs, 3))
        (OUT / "drafts.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in got), encoding="utf-8")
        print(f"{len(got)} drafts, {sum(bool(r['note']) for r in got)} without a valid program -> {OUT / 'drafts.jsonl'}")
        return
    from vqa.reasoning.engine import Engine

    if a.step in ("again", "read"):
        known = {r["id"]: r["output"] for r in c.jsonl(c.ROOT / "prompts" / "parser" / c.PARSER_VERSION / "fewshot.jsonl")}
        texts, fixed = ([f.read_text(encoding="utf-8") for f in sorted(OUT.glob(p))] for p in ("reply_*.txt", "fixed_*.txt"))
        if a.step == "again":
            blocks = again(texts, Engine(), codes(), known)
            half = -(-len(blocks) // 2)                 # two chats
            for n in (1, 2):
                (OUT / f"again_{n}.txt").write_text(AGAIN + "\n".join(blocks[(n - 1) * half:n * half]), encoding="utf-8")
            print(f"{len(blocks)} flagged drafts -> again_1.txt and again_2.txt in {OUT}")
            return
        got, info = read(texts, Engine(), known=known, fixed=fixed)
        (OUT / "drafts.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in got), encoding="utf-8")
        print(info)
        return
    if a.step == "sheet":
        if review.exists() and any(r["ok (y/n)"] or r["what is wrong"] for r in csv.DictReader(review.open(encoding="utf-8-sig"))):
            raise SystemExit(f"{review} has the owner's answers: not overwritten")
        rs = pd.sheet(c.jsonl(OUT / "drafts.jsonl"), questions(), Engine())
        with review.open("w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, pd.FIELDS)
            w.writeheader()
            w.writerows(rs)
        print(f"{len(rs)} rows -> {review}")
        return
    from eval.finetune.trial_data import reply_text

    engine, text = Engine(), {q["id"]: q["question"] for q in questions()}
    done = pd.imported(list(csv.DictReader(review.open(encoding="utf-8-sig"))), engine)
    out = [{"id": f"real_{r['id']}", "type": (r["program"].get("program") or {"intent": "out_of_scope"})["intent"], "template": "real", "source": "real",
            "question": text[r["id"]], "reply": reply_text(r["program"], engine), "keep": []} for r in done]
    (OUT / "real.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in out), encoding="utf-8")
    print(f"{len(out)} training rows -> {OUT / 'real.jsonl'}")


if __name__ == "__main__":
    main()
