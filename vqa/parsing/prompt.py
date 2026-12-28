"""Builds the parser's system prompt from a versioned prompt folder:

    prompts/parser/<version>/spec.md        the DSL spec and conventions
    prompts/parser/<version>/fewshot.jsonl  examples: {id, split, question, output}

plus the sign catalog (code, key, tags, Vietnamese name), rendered in catalog
order so the prompt is byte-identical between runs (prompt caching is a prefix
match). Few-shot examples come only from the train split and the development half
of the public test (checked by the parser tests); they are fixed per version,
never chosen per question.

A version in SPEC_ONLY is its spec.md alone: no catalog and no examples. `v18-mini` is the prompt
the fine-tuned parser was trained with (docs/plans/finetune-parser.md); an untuned model can't use
it well, because the sign keys must come from the model itself.
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

from vqa.kb import load_catalog

SPEC_ONLY = frozenset({"v18-mini"})
PROMPTS_DIR = Path(__file__).resolve().parents[2] / "prompts" / "parser"


def examples(version: str = "v6") -> list[dict]:
    if version in SPEC_ONLY:
        return []
    path = PROMPTS_DIR / version / "fewshot.jsonl"
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()]


def catalog_table(version: str | None = None) -> str:
    """The catalog table. Versions frozen before phase 4.5 (v1-v6) leave out its new rows."""
    from vqa.kb import listed_signs

    lines = ["code | key | tags | name (vi)", "--- | --- | --- | ---"]
    for s in listed_signs(load_catalog(), "parser", version):
        lines.append(f"{s.code} | {s.key} | {', '.join(s.tags)} | {s.name_vi}")
    return "\n".join(lines)


@lru_cache(maxsize=8)
def system_prompt(version: str = "v6") -> str:
    spec = (PROMPTS_DIR / version / "spec.md").read_text(encoding="utf-8").strip()
    if version in SPEC_ONLY:
        return spec + "\n"
    shots = []
    for ex in examples(version):
        shots.append(f"Question: {ex['question']}\nAnswer: "
                     + json.dumps(ex["output"], ensure_ascii=False, separators=(",", ":")))
    return (f"{spec}\n\n## Sign catalog\n\n{catalog_table(version)}\n\n## Examples\n\n"
            + "\n\n".join(shots) + "\n")
