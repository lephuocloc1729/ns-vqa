"""finetune/make_split.py: the clean VLSP train set shares no image, duplicate group or question
with dev, validation, public or private. The checks on the real dataset are skipped without it."""

from __future__ import annotations

import json

import pytest

from finetune import make_split as ms

needs_data = pytest.mark.skipif(not ms.TRAIN_QUESTIONS.exists(), reason="no local VLSP dataset")


def q(i: int, image: str) -> dict:
    return {"id": f"q{i}", "image_id": image, "question_type": "Natural QA"}   # not a train id: the repo names none of the validation set


def test_whole_groups_and_their_questions_are_left_out():
    questions = [q(1, "a"), q(2, "a"), q(3, "b"), q(4, "c"), q(5, "d"), q(6, "e"), q(7, "f")]
    groups = [{"images": [{"split": "train", "image_id": "b"}, {"split": "train", "image_id": "c"},
                          {"split": "private", "image_id": "p1"}]},
              {"images": [{"split": "train", "image_id": "d"}, {"split": "train", "image_id": "a"}]},
              {"images": [{"split": "train", "image_id": "e"}, {"split": "train", "image_id": "f"}]}]
    out = ms.build(questions, groups, {"images": ["a"], "questions": ["q1", "q2"]},
                   {"images": [], "questions": []})
    assert out["train"]["images"] == ["e", "f"]
    assert out["train"]["questions"] == ["q6", "q7"]
    assert out["left_out"]["images"] == {"dev": 1, "same duplicate group as dev": 1,
                                         "same duplicate group as private": 2}
    assert "p1" not in json.dumps(out)


@pytest.fixture(scope="module")
def split() -> dict:
    return ms.build(ms.train_questions(), ms.read("duplicates.json")["groups"], ms.read("train_dev.json"),
                    ms.read("train_validation.json"))


@needs_data
def test_no_leak_by_ids(split):
    train, dev = set(split["train"]["images"]), set(split["dev"]["images"])
    validation = set(ms.read("train_validation.json")["images"])
    assert train and dev and not train & dev and not train & validation
    assert not set(split["train"]["questions"]) & set(split["dev"]["questions"])
    for g in ms.read("duplicates.json")["groups"]:
        members = {(m["split"], m["image_id"]) for m in g["images"]}
        if {("train", i) for i in train} & members:
            assert {s for s, _ in members} == {"train"}
            assert not {i for _, i in members} & (dev | validation)
    by_image = {x["id"]: x["image_id"] for x in ms.train_questions()}
    assert all(by_image[i] in train for i in split["train"]["questions"])
    assert all(by_image[i] in dev for i in split["dev"]["questions"])


@needs_data
def test_no_leak_by_fresh_hashes(split):
    """Hashes the images again, so a stale duplicates.json can't hide a copy. Private images are
    hashed only; no private id is kept or shown. Pairs reviewed by eye as different signs
    (eval/find_duplicates.NOT_DUPLICATES) are not copies, as in find_duplicates itself."""
    pytest.importorskip("numpy")
    from finetune.check_external import hash_all, near_pairs
    from eval.find_duplicates import NOT_DUPLICATES, SPLITS

    def hashed(folder, keep=None):
        paths = sorted(p for p in folder.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}
                       and (keep is None or p.stem in keep))
        return [p.stem for p in paths], hash_all(paths, 4)

    train_ids, train = hashed(SPLITS["train"], set(split["train"]["images"]))
    held = set(split["dev"]["images"]) | set(ms.read("train_validation.json")["images"])
    assert len(train) == len(split["train"]["images"])
    held_ids, held_hashes = hashed(SPLITS["train"], held)
    reviewed = [(i, j) for i, j in near_pairs(held_hashes, train)
                if frozenset({f"train:{held_ids[i]}", f"train:{train_ids[j]}"}) in NOT_DUPLICATES]
    assert len(reviewed) <= len(NOT_DUPLICATES)
    assert sorted(set(near_pairs(held_hashes, train)) - set(reviewed)) == [], "dev+validation"
    for name in ("public", "private"):
        assert near_pairs(hashed(SPLITS[name])[1], train) == [], name


@needs_data
def test_the_saved_split_is_current(split):
    if not ms.OUT.exists():
        pytest.skip("run finetune/make_split.py")
    assert json.loads(ms.OUT.read_text(encoding="utf-8")) == json.loads(json.dumps(split, ensure_ascii=False))
