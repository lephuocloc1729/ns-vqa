"""The VLSP side of fine-tuning: a clean train set and the dev set. Reads ids only.

* dev = data/splits/train_dev.json, unchanged. Never train on it.
* clean train = the train images minus
  - the dev images and the phase-4.5 validation images (data/splits/train_validation.json):
    the validation set is aggregate only (CLAUDE.md), so it can't be trained on either;
  - every train image in a group of data/splits/duplicates.json that holds a public, private,
    dev or validation image (the whole group goes, also train images not themselves copies).
  Questions go with their image: a question on a left-out image is left out.

The train question file is read for ids, image ids and question types only, never question text
or answers. No public or private question file is opened. The output names no public or private
image.

    python finetune/make_split.py        # writes data/splits/vlsp_finetune.json
"""

from __future__ import annotations

import json
import os
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SPLITS = ROOT / "data/splits"
DATASET = Path(os.environ.get("VQA_DATASET_DIR", ROOT / "VLSP2025-MLQA-Natural")) / "dataset"
TRAIN_QUESTIONS = DATASET / "train data" / "vlsp_2025_train.json"
OUT = SPLITS / "vlsp_finetune.json"


def read(name: str) -> dict:
    return json.loads((SPLITS / name).read_text(encoding="utf-8"))


def train_questions(path: Path = TRAIN_QUESTIONS) -> list[dict]:
    """id, image_id and question_type of every train question; nothing else is kept."""
    rows = json.loads(path.read_text(encoding="utf-8"))
    return [{"id": r["id"], "image_id": r["image_id"], "question_type": r["question_type"]} for r in rows]


def build(questions: list[dict], groups: list[dict], dev: dict, validation: dict) -> dict:
    images = sorted({q["image_id"] for q in questions})
    held = {"dev": set(dev["images"]), "validation": set(validation["images"])}
    why: dict[str, str] = {}
    for name, ids in held.items():
        for i in ids:
            why.setdefault(i, name)
    for g in groups:
        members = {(m["split"], m["image_id"]) for m in g["images"]}
        touches = sorted({s for s, i in members if s in ("public", "private")}
                         | {name for s, i in members if s == "train" for name, ids in held.items() if i in ids})
        if not touches:
            continue
        for s, i in members:
            if s == "train":
                why.setdefault(i, "same duplicate group as " + "+".join(touches))
    unknown = set(why) - set(images)
    if unknown:
        raise SystemExit(f"split files name train images with no question: {sorted(unknown)[:5]}")
    train = [i for i in images if i not in why]
    dev_q = [q for q in questions if q["image_id"] in held["dev"]]
    if {q["id"] for q in dev_q} != set(dev["questions"]):
        extra = sorted({q["id"] for q in dev_q} - set(dev["questions"]))
        missing = sorted(set(dev["questions"]) - {q["id"] for q in dev_q})
        dev_note = {"dev_image_questions_not_in_dev": extra, "dev_questions_not_found": missing}
    else:
        dev_note = {}
    train_q = [q for q in questions if q["image_id"] in set(train)]

    def types(qs: list[dict]) -> dict:
        return dict(sorted(Counter(q["question_type"] for q in qs).items()))

    return {
        "what": "VLSP fine-tuning split: clean train and dev (finetune/make_split.py); ids only",
        "rule": "train = train images minus dev, validation and every train image in a duplicate group "
                "(data/splits/duplicates.json) with a public, private, dev or validation image; "
                "questions follow their image",
        "train": {"images": train, "questions": sorted(q["id"] for q in train_q)},
        "dev": {"images": sorted(held["dev"]), "questions": sorted(dev["questions"]),
                "note": "data/splits/train_dev.json unchanged; never train on it", **dev_note},
        "left_out": {"images": dict(sorted(Counter(why.values()).items())),
                     "questions": len(questions) - len(train_q)},
        "counts": {"train": {"images": len(train), "questions": len(train_q), "question_types": types(train_q)},
                   "dev": {"images": len(held["dev"]), "questions": len(dev["questions"]),
                           "question_types": types([q for q in questions if q["id"] in set(dev["questions"])])},
                   "all_train": {"images": len(images), "questions": len(questions)}},
    }


def main() -> None:
    out = build(train_questions(), read("duplicates.json")["groups"], read("train_dev.json"),
                read("train_validation.json"))
    OUT.write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({k: out[k] for k in ("counts", "left_out")}, indent=2, ensure_ascii=False))
    print("dev:", {k: v for k, v in out["dev"].items() if k not in ("images", "questions")})
    print(f"-> {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
