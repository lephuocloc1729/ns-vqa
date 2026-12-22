"""finetune/build_crop_sft.py: the conversation files and the Kaggle zip.

The logic tests run anywhere. The checks on the real zip are skipped where data/external/ is
missing (it is gitignored); the VLSP hash check also needs the dataset folder."""

from __future__ import annotations

import json
import zipfile

import pytest

from finetune import build_crop_sft as b

ZIP_READY = b.ZIP.exists() and (b.CROPS / "crops.jsonl").exists()
needs_zip = pytest.mark.skipif(not ZIP_READY, reason="data/external/ not built here")


def test_codes_sort_by_family_number_and_letter():
    assert sorted(["P.104", "W.201a", "P.103b", "DP.135", "P.103a", "I.409"], key=b.code_key) == \
        ["DP.135", "I.409", "P.103a", "P.103b", "P.104", "W.201a"]


def test_a_row_becomes_one_conversation_with_a_relative_path():
    row = {"crop": "crops/dev/P.102/IMG_1-MOV_0003_7.jpg", "code": "P.102", "video": "IMG_1-MOV",
           "group": "IMG_1-MOV", "split": "dev"}
    c = b.conversation(row, "Q")
    assert c["image"] == "crops/dev/P.102/IMG_1-MOV_0003_7.jpg"
    user, assistant = c["messages"]
    assert user["content"] == [{"type": "image", "image": c["image"]}, {"type": "text", "text": "Q"}]
    assert assistant["content"] == [{"type": "text", "text": "P.102"}]


def test_the_question_lists_every_code_once_and_asks_for_one_code():
    q = b.question(["P.102", "W.224"], {"P.102": "Cấm đi ngược chiều", "W.224": "Đường người đi bộ cắt ngang"})
    assert "- P.102: Cấm đi ngược chiều" in q and "- W.224: Đường người đi bộ cắt ngang" in q
    assert q.startswith(b.QUESTION_HEAD) and q.endswith(b.QUESTION_TAIL)


def test_training_files_need_an_allowed_summary():
    with pytest.raises(SystemExit):
        b.allowed({"status": "DO NOT TRAIN yet: no test record"})
    b.allowed({"status": "ALLOWED to train: ..."})


def test_the_zip_check_refuses_a_vlsp_file(tmp_path):
    z = tmp_path / "x.zip"
    with zipfile.ZipFile(z, "w") as f:
        f.writestr("train.jsonl", b"{}")
        f.writestr("crops/train/P.102/a.jpg", b"vlsp bytes")
    with pytest.raises(SystemExit, match="bytes of a VLSP file"):
        b.check_zip(z, {"train.jsonl", "crops/train/P.102/a.jpg"}, {b.sha256(b"vlsp bytes")})
    with zipfile.ZipFile(z, "a") as f:
        f.writestr("VLSP2025-MLQA-Natural/dataset/x.jpg", b"other")
    with pytest.raises(SystemExit, match="into VLSP"):
        b.check_zip(z, {"train.jsonl", "crops/train/P.102/a.jpg",
                        "VLSP2025-MLQA-Natural/dataset/x.jpg"}, set())


@pytest.fixture(scope="module")
def packed():
    with zipfile.ZipFile(b.ZIP) as z:
        names = [i.filename for i in z.infolist() if not i.is_dir()]
        files = {s: [json.loads(line) for line in z.read(f"{s}.jsonl").decode("utf-8").splitlines()]
                 for s in b.SPLITS}
        meta = json.loads(z.read("meta.json"))
    return names, files, meta


@needs_zip
def test_the_zip_holds_the_crops_and_the_two_files_only(packed):
    names, files, _ = packed
    images = {c["image"] for s in b.SPLITS for c in files[s]}
    assert set(names) == images | {"train.jsonl", "dev.jsonl", "meta.json"}
    assert all(n.startswith("crops/") and n.endswith(".jpg") for n in images)


@needs_zip
def test_the_files_match_crops_jsonl_split_for_split(packed):
    _, files, meta = packed
    rows = [json.loads(line) for line in (b.CROPS / "crops.jsonl").read_text(encoding="utf-8").splitlines()]
    for s in b.SPLITS:
        assert sorted((c["image"], c["code"]) for c in files[s]) == \
            sorted(("crops/" + r["crop"].split("crops/", 1)[1], r["code"]) for r in rows if r["split"] == s)
        assert all(c["image"].startswith(f"crops/{s}/") for c in files[s])
    assert not {c["video"] for c in files["train"]} & {c["video"] for c in files["dev"]}
    assert not {c["group"] for c in files["train"]} & {c["group"] for c in files["dev"]}
    assert meta["counts"] == {s: len(files[s]) for s in b.SPLITS}


@needs_zip
def test_every_row_asks_the_same_question_naming_every_code(packed):
    _, files, meta = packed
    texts = {c["messages"][0]["content"][1]["text"] for s in b.SPLITS for c in files[s]}
    assert texts == {meta["question"]}
    assert all(f"- {code}: " in meta["question"] for code in meta["codes"])
    assert all(c["messages"][1]["content"][0]["text"] == c["code"] for s in b.SPLITS for c in files[s])
    assert set(meta["measurable_codes"]) <= {c["code"] for c in files["dev"]}


@needs_zip
@pytest.mark.skipif(not b.VLSP.is_dir(), reason="VLSP dataset folder missing")
def test_no_file_in_the_zip_comes_from_vlsp():
    names = [i.filename for i in zipfile.ZipFile(b.ZIP).infolist() if not i.is_dir()]
    assert b.check_zip(b.ZIP, set(names), b.vlsp_hashes())["members_matching_vlsp"] == 0
