"""Builds the training files and the review sheet (`assemble`, `sample`).

`run`, the 27B rewording the questions, was tried on 50 and dropped (2026-12-27): stiff wording,
and 6% changed the meaning. The patterns of from_patterns.py replace it
(docs/plans/finetune-parser.md, part 4).

    .venv/bin/python -m eval.finetune.reword run --model qwen3.5-27b-q4_k_m     # GPU; resumes if stopped
    .venv/bin/python -m eval.finetune.reword assemble                           # train.jsonl, heldout_chat.jsonl
    .venv/bin/python -m eval.finetune.reword sample                             # review_200.csv for the owner

The program never changes: a rewording is kept only if it keeps the vehicle, action, place and
sign named in the question, the same numbers, the same ban or permission wording and the same
kind of question. These checks can't catch every change of meaning, so the owner reads 200.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eval.finetune import common as c  # noqa: E402
from eval.finetune import gen_data as g  # noqa: E402
from vqa.llm.client import LLMError  # noqa: E402
from vqa.llm.local_client import DEFAULT_BASE_URL, LocalCallError, LocalLLMClient  # noqa: E402

TOTAL = 5500                    # training rows in the end; the plan says 4,000 to 6,000
PLAIN_SHARE = 0.3               # the rest are rewordings
FLOOR = 80                      # rows per query type at least, where enough can be made
MAX_VARIANTS = 8
SCHEMA = {"type": "object", "additionalProperties": False, "required": ["rewordings"],
          "properties": {"rewordings": {"type": "array", "items": {"type": "string"}}}}
STYLES = ("ngắn gọn, như gõ nhanh trên điện thoại", "tự nhiên, như hỏi một người bạn đi cùng xe",
          "lịch sự, rõ ràng, như trong bài thi", "có một câu dẫn ngắn nêu tình huống rồi mới hỏi",
          "đổi trật tự câu so với câu gốc")
SYSTEM = """Bạn viết lại câu hỏi về biển báo và luật giao thông bằng tiếng Việt tự nhiên. Không trả lời câu hỏi.

Mỗi câu viết lại phải hỏi đúng điều câu gốc hỏi:
- Giữ nguyên các cụm từ được yêu cầu giữ, mọi con số, giờ giấc, đơn vị và tên riêng. Không thêm con số, loại xe, biển, làn hay thời gian mới.
- Giữ đúng nghĩa cho phép hoặc cấm: câu hỏi "có được" vẫn là "có được", câu hỏi "bị cấm" vẫn là "bị cấm".
- Câu hỏi đúng/sai hoặc có/không vẫn là câu hỏi đúng/sai hoặc có/không. Câu hỏi mở vẫn là câu hỏi mở.
- Các câu viết lại phải khác nhau và khác câu gốc.

Trả về JSON: {"rewordings": ["...", "..."]}"""

BAN = re.compile(r"\b(cấm|không được|không cho|vi phạm|phạm luật|phạm lỗi|sai luật|trái luật|sai quy định|không đúng)\b")
TRUE_FALSE = re.compile(r"đúng (hay|hoặc) sai|đúng không|phải không|đúng chứ|có phải|đúng chưa")
YES_NO = re.compile(r"\bkhông\b|đúng (hay|hoặc) sai|\bcó phải\b|\bchưa\b|\bchứ\b|\bà\b|\bhả\b")
CLAIMS = {"permitted", "forbidden", "speed_ok", "required", "exists_violation", "present", "guide_claim", "speed_limit_is", "is_sign",
          "count_is", "sign_applies", "rule_permitted", "marking_is", "all_of", "any_of", "verify", "lanes_only", "lane_reserved_is",
          "officer_permits", "precedence_is", "must_yield", "vehicle_class_is"}


TOPIC = ("biển", "làn", "đèn", "vạch", "cảnh sát", "nhường")
MANY = re.compile(r"\b(các|những|mấy|tất cả các|toàn bộ) biển\b")
# things a rewording may not bring in: they would change the program
EXTRA = tuple(sorted({*g.ONE, *g.EVERY, "dừng", "đỗ", "rẽ trái", "rẽ phải", "quay đầu", "đi thẳng", "vượt", "bấm còi", "ngày chẵn", "ngày lẻ",
                      "sáng", "chiều", "tối", "đêm", "trưa", "khu dân cư", "cao tốc", "xe ưu tiên"}, key=len, reverse=True))


def extras(s: str) -> set[str]:
    s = re.sub(r"\btối (đa|thiểu)\b", "", s)                   # "at most", not "evening"
    return {x for x in EXTRA if re.search(rf"\b{x}\b", s)}


def numbers(s: str) -> Counter:
    return Counter(re.findall(r"\d+(?:[.,:h]\d+)*", s.casefold()))


def problem(row: dict, text: str) -> str | None:
    """Why this rewording is refused, or None."""
    t, q = " ".join(text.split()).casefold(), row["question"].casefold()
    if not 3 <= len(t.split()) <= 60:
        return "length"
    if g.norm(t) == g.norm(q):
        return "same"
    if any(k.casefold() not in t for k in row["keep"]):
        return "lost a kept text"
    free = {"biển"} if row["type"] in ("guide", "guide_claim") else set()       # a board is meant either way
    if any((w in t) != (w in q) for w in TOPIC if w not in free):
        return "topic"
    if row["type"] not in ("count", "count_is", "guide", "guide_claim") and bool(MANY.search(t)) != bool(MANY.search(q)):
        return "topic"                                         # one sign against several ("mấy biển" in a count is "how many")
    if not row["keep"] and len(g.words(t) & g.words(q)) < 0.4 * len(g.words(q)):
        return "topic"
    if extras(t) - extras(q):
        return "added something"
    if numbers(t) != numbers(q):
        return "numbers"
    if bool(BAN.search(t)) != bool(BAN.search(q)):
        return "ban or permission"
    if row["type"] in CLAIMS:
        if not YES_NO.search(t):
            return "no longer yes/no"
    elif row["type"] != "out_of_scope" and TRUE_FALSE.search(t) and not TRUE_FALSE.search(q):
        return "became yes/no"
    return None


def plan_counts(plain: list[dict], total: int = TOTAL) -> dict[str, tuple[int, int]]:
    """Per type: (rows wanted in training, rewordings to ask for per plain row)."""
    have = Counter(r["type"] for r in plain)
    all_ = sum(have.values())
    out = {}
    for t, n in have.items():
        want = max(FLOOR, round(total * n / all_))
        out[t] = (want, min(MAX_VARIANTS, max(2, -(-int(want * (1 - PLAIN_SHARE) * 1.4) // n))))
    return out


def jobs(plain: list[dict], total: int = TOTAL) -> list[dict]:
    """The rows to reword, enough of each type for its share after refusals."""
    left = {t: int(w * (1 - PLAIN_SHARE) * 1.4) + 1 for t, (w, _) in plan_counts(plain, total).items()}
    k = plan_counts(plain, total)
    out = []
    for r in plain:
        if left[r["type"]] > 0:
            n = k[r["type"]][1]
            left[r["type"]] -= n
            out.append({**r, "ask": n})
    return out


def ask(llm: Any, row: dict, style: str) -> dict:
    keep = "; ".join(row["keep"]) or "(không có)"
    user = f"Câu gốc: {row['question']}\nGiữ nguyên: {keep}\nPhong cách: {style}\nSố câu cần viết: {row['ask']}"
    try:
        data = llm.json_reply(system=SYSTEM, user=user, max_tokens=1200, purpose="reword", output_schema=SCHEMA).data
    except LocalCallError:
        raise                               # the server is gone: stop, the finished rows are saved
    except LLMError as e:
        return {"id": row["id"], "ok": [], "refused": {type(e).__name__: 1}}
    ok, bad, texts = [], Counter(), []
    for t in data.get("rewordings", []):
        why = problem(row, str(t))
        if why:
            bad[why] += 1
            texts.append([why, str(t)])
        else:
            ok.append(" ".join(str(t).split()))
    return {"id": row["id"], "ok": ok, "refused": dict(bad), "refused_texts": texts}


def run(model: str, base_url: str = DEFAULT_BASE_URL, data: Path = g.OUT, threads: int = 3, limit: int | None = None,
        llm: Any = None) -> Path:
    llm = llm or LocalLLMClient(f"local:{model.removeprefix('local:')}", base_url=base_url, timeout=300)
    out = data / "reworded.jsonl"
    done = {r["id"] for r in c.jsonl(out)} if out.exists() else set()
    todo = [r for r in jobs(c.jsonl(data / "plain.jsonl")) if r["id"] not in done][:limit]
    print(f"{len(done)} done, {len(todo)} to reword, {sum(r['ask'] for r in todo)} rewordings asked for")
    with open(out, "a", encoding="utf-8") as f, ThreadPoolExecutor(threads) as ex:
        it = ex.map(lambda x: ask(llm, x[1], STYLES[x[0] % len(STYLES)]), enumerate(todo))
        for n, r in enumerate(it, 1):
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            f.flush()
            if n % 100 == 0:
                print(f"{n}/{len(todo)}", flush=True)
    rows = c.jsonl(out)
    bad = sum((Counter(r["refused"]) for r in rows), Counter())
    print(f"kept {sum(len(r['ok']) for r in rows)}, refused {dict(bad)} -> {out}")
    return out


def typed(q: str, rng: random.Random) -> str:
    """Small differences of real typing: no capital, no question mark."""
    if rng.random() < .15:
        q = q[:1].lower() + q[1:]
    if rng.random() < .12:
        q = q.rstrip("?").rstrip()
    return q


REAL_COPIES = 3


def assemble(data: Path = g.OUT, total: int = TOTAL, seed: int = g.SEED, tests: list[str] | None = None,
             real: list[dict] | None = None) -> dict[str, Any]:
    from eval.finetune import real_train, version2

    rng = random.Random(seed)
    plain = c.jsonl(data / "plain.jsonl")
    by_id = {r["id"]: r for r in plain}
    held = c.jsonl(data / "heldout.jsonl")
    avoid = [g.words(q) for q in (g.test_questions() if tests is None else tests)] + [g.words(r["question"]) for r in held]
    avoid_exact = {g.norm(r["question"]) for r in held}
    new: dict[str, list[dict]] = defaultdict(list)
    dropped = 0
    src = data / "reworded.jsonl"
    if not src.exists():                               # nothing to make room for: keep every row
        total = max(total, len(plain))
    for r in c.jsonl(src) if src.exists() else []:
        for t in r["ok"]:
            if g.norm(t) in avoid_exact or g.near(g.words(t), avoid):
                dropped += 1
            else:
                new[by_id[r["id"]]["type"]].append({**by_id[r["id"]], "question": t, "source": "reworded"})
    old: dict[str, list[dict]] = defaultdict(list)
    for r in plain:
        old[r["type"]].append({"source": "plain", **r})
    rows: list[dict] = []
    seen: set[str] = set()
    for t, (want, _) in plan_counts(plain, total).items():
        rng.shuffle(new[t])
        rng.shuffle(old[t])
        n_new = min(len(new[t]), round(want * (1 - PLAIN_SHARE)))
        for r in [*new[t][:n_new], *old[t][:want - n_new]]:
            if g.norm(r["question"]) not in seen:
                seen.add(g.norm(r["question"]))
                rows.append(r)
    missing = {s for r in plain for s in re.findall(r'"meaning":"(\w+)"', r["reply"])} - \
              {s for r in rows for s in re.findall(r'"meaning":"(\w+)"', r["reply"])}
    for r in plain:                                    # every sign of the catalog stays in training
        got = set(re.findall(r'"meaning":"(\w+)"', r["reply"])) & missing
        if got and g.norm(r["question"]) not in seen:
            seen.add(g.norm(r["question"]))
            rows.append({"source": "plain", **r})
            missing -= got
    for r in [*real_train.rows(), *version2.rows()] if real is None else real:   # each real question REAL_COPIES times: they are few, and closest to use
        if not g.near(g.words(r["question"]), avoid):
            rows += [r] * REAL_COPIES
    rng.shuffle(rows)
    system = c.prompt_text("mini")

    def chat(r: dict, q: str) -> dict:
        return {"id": r["id"], "type": r["type"], "template": r["template"], "source": r.get("source", "heldout"),
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": f"Question: {q}"},
                             {"role": "assistant", "content": r["reply"]}]}
    for name, out in (("train", [chat(r, typed(r["question"], rng)) for r in rows]),
                      ("heldout_chat", [chat(r, r["question"]) for r in held])):
        (data / f"{name}.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in out), encoding="utf-8")
    info = {"train": len(rows), "heldout": len(held), "sources": dict(Counter(r["source"] for r in rows)),
            "rewordings_too_close_to_a_test_question": dropped, "types": dict(Counter(r["type"] for r in rows).most_common())}
    print(json.dumps(info, ensure_ascii=False))
    return info


def sample(data: Path = g.OUT, n: int = 200, seed: int = g.SEED) -> Path:
    """200 random training rows for the owner. Over 5% wrong: fix the generator and repeat."""
    rows = random.Random(seed + 1).sample(c.jsonl(data / "train.jsonl"), n)
    out = data / f"review_{n}.csv"
    g.write_csv(out, [{"id": r["id"], "source": r["source"], "question": r["messages"][1]["content"].removeprefix("Question: "),
                       "program": r["messages"][2]["content"], "ok (y/n)": "", "what is wrong": ""} for r in rows])
    print(out)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("run")
    s.add_argument("--model", required=True)
    s.add_argument("--base-url", default=DEFAULT_BASE_URL)
    s.add_argument("--threads", type=int, default=3)
    s.add_argument("--limit", type=int)
    sub.add_parser("assemble")
    sub.add_parser("sample")
    a = ap.parse_args()
    if a.cmd == "run":
        run(a.model, a.base_url, threads=a.threads, limit=a.limit)
    elif a.cmd == "assemble":
        assemble()
    else:
        sample()


if __name__ == "__main__":
    main()
