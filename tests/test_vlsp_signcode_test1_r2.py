"""eval/vlsp_signcode_test1_r2.py: Test 1 again with round 2's question and adapter, on fake data."""

import ast
import json
import re

import pytest

from eval import vlsp_signcode_test1_r2 as T

C55 = ["P.102", "P.103a", "P.127", "W.203b", "W.203c", "W.207c"]
NEW = ["R.306", "R.420", "P.131c"]
CODES = C55[:3] + NEW + C55[3:]
META2 = {"round": 2, "codes": CODES, "codes_55": C55, "other_label": "OTHER", "dropped": ["P.110b"],
         "question": "Biển này có mã nào?\n- " + "\n- ".join(CODES) + "\n- OTHER"}


def box(i, code, small=False):
    return {"id": f"train_0_{i}#1", "key": f"train_0_{i}#1@0,0,9,9", "image_id": f"train_0_{i}", "code": code,
            "in55": code in C55, "small": small, "crop": f"crops/train_0_{i}_1_0_0_9_9.jpg"}


BOXES = [box(1, "P.102"), box(2, "P.127"), box(3, "W.203b", small=True), box(4, "R.306"), box(5, "R.306", small=True),
         box(6, "R.420"), box(7, "P.131c"), box(8, "I.414a"), box(9, "R.412f"), box(10, "IE.452")]
INDEX = {"boxes": BOXES, "labels": {"sha256": "abc"}, "counts": {}}


def preds(base, v2):
    out = {"base": {}, "v2": {}}
    for v, answers in (("base", base), ("v2", v2)):
        for b, a in zip(BOXES, answers):
            out[v][b["key"]] = {"id": b["id"], "key": b["key"], "variant": v, "raw": str(a), "pred": a}
    return out


def test_groups_follow_round_2s_list():
    c55, c82 = set(C55), set(CODES)
    assert [T.group(b["code"], c55, c82) for b in BOXES] == ["r55"] * 3 + ["new"] * 4 + ["other"] * 3
    assert T.target("I.414a", c82) == "OTHER" and T.target("R.306", c82) == "R.306"
    assert T.groups_of_index(INDEX, META2)["counts"] == {"r55": 3, "new": 4, "other": 3}


def test_the_report_scores_three_groups_with_round_1_as_a_column():
    p = preds(base=["P.102", "P.127", "W.203c", "P.127", None, "R.420", "P.131c", "R.420", "P.102", "OTHER"],
              v2=["P.102", "P.127", "W.203b", "R.306", "P.127", "R.420", "OTHER", "OTHER", "P.102", "OTHER"])
    r1 = {b["key"]: f for b, f in zip(BOXES, ["P.102", "P.127", "W.203c", "P.127", "P.127", None, "P.102", None, None, "P.102"])}
    s = T.summarize(INDEX, p, META2, r1)
    g = s["groups"]
    assert s["columns"] == ["base", "r1", "v2"]
    assert g["r55"]["v2"]["right"]["correct"] == 3 and g["r55"]["r1"]["right"]["correct"] == 2
    assert g["new"]["v2"]["right"]["correct"] == 2 and g["new"]["v2"]["called_other"] == 1
    assert g["new"]["r1"]["right"]["correct"] == 0 and g["new"]["r1"]["read_as_another_code"] == 3
    assert g["new"]["base"]["unparsed"] == 1 and g["new"]["v2"]["right_without_small"]["correct"] == 2
    assert g["other"]["v2"]["right"]["correct"] == 2 and g["other"]["r1"]["unparsed"] == 2
    assert g["other"]["by_kind"]["guide"] == {"n": 2, "base": 1, "r1": 0, "v2": 2}
    assert [r["id"] for r in s["watch"]["R.306"]] == ["train_0_4#1", "train_0_5#1"]
    assert [r["r1"] for r in s["watch"]["P.127"]] == ["P.127"]
    wrong = {w["id"]: w["danger"] for w in s["wrong_v2"]}
    # R.306 read as P.127: another code; P.131c read as OTHER: skipped, not dangerous; R.412f read as P.102: unknown sign as a code
    assert wrong == {"train_0_5#1": "đọc nhầm mã", "train_0_7#1": None, "train_0_9#1": "biển lạ đọc thành mã"}
    md = T.markdown(s, {}, T.check_predictions(INDEX, p, META2))
    assert "chỉ 55 mã, không có OTHER" in md and "| R.306 | train_0_5#1 | có |" in md
    assert "## 3 khung lần 2 sai (2 nguy hiểm)" in md and "20 dòng" in md
    assert "| Qwen gốc | lần 1 | lần 2 |" in md


def test_danger_is_a_wrong_code_not_a_skip():
    c82 = set(CODES)
    assert T.danger("I.414a", "P.102", c82) == "biển lạ đọc thành mã"
    assert T.danger("R.306", "P.127", c82) == "đọc nhầm mã"
    assert T.danger("R.306", "OTHER", c82) is None and T.danger("R.306", None, c82) is None
    assert T.danger("I.414a", "OTHER", c82) is None and T.danger("R.306", "R.306", c82) is None


def test_round_1_is_parsed_again_and_must_match_its_summary(tmp_path):
    lines = [{"id": b["id"], "key": b["key"], "variant": v, "raw": a, "pred": a}
             for b, a in zip(BOXES, ["P.102", "P.127", "W.203b", "P.127", "P.127", "P.102", "P.102", "P.102", "P.102", "P.102"])
             for v in ("base", "finetune")]
    path = tmp_path / "p.jsonl"
    path.write_text("".join(json.dumps(x) + "\n" for x in lines))
    summary = {"records": [{"id": b["id"], "finetune": x["pred"]} for b, x in zip(BOXES, lines[1::2])]}
    r1 = T.round1_predictions(path, INDEX, C55, summary)
    assert r1[BOXES[3]["key"]] == "P.127"
    summary["records"][0]["finetune"] = "P.127"
    with pytest.raises(SystemExit, match="differ from vlsp_test1.json"):
        T.round1_predictions(path, INDEX, C55, summary)
    lines[1]["pred"] = "P.127"                 # a stored pred its raw reply does not give
    path.write_text("".join(json.dumps(x) + "\n" for x in lines))
    with pytest.raises(SystemExit, match="parsed again"):
        T.round1_predictions(path, INDEX, C55, None)


def test_kaggles_parse_must_agree_with_the_local_one():
    p = preds(base=["P.102"] * 10, v2=["P.102"] * 10)
    p["v2"][BOXES[0]["key"]]["raw"] = "OTHER"
    with pytest.raises(SystemExit, match="Kaggle parsed"):
        T.summarize(INDEX, p, META2, None)


def test_the_parser_is_round_2s():
    parse = T.make_parser(CODES)
    assert parse("R.306") == "R.306" and parse("other") == "OTHER" and parse("P.102 (không phải OTHER)") == "P.102"
    assert parse("OTHER, không phải P.102") == "OTHER" and parse("P.110b") is None and parse("BROTHER") is None


def test_run_json_must_match_the_setup(tmp_path):
    good = {"labels_sha256": "abc", "question_sha256": __import__("hashlib").sha256(META2["question"].encode()).hexdigest(),
            "model": "unsloth/Qwen3.5-4B", "revision": "3764fa359b9082ea5a1e4a5e3ac3aaf6e9671636", "img_side": 256,
            "max_new_tokens": 12, "decoding": "greedy", "enable_thinking": False, "boxes": 10,
            "adapter": "checkpoint-834", "adapter_sha256": "f" * 64}
    p = tmp_path / "run.json"
    p.write_text(json.dumps(good))
    assert T.kaggle_run(p, INDEX, META2, "f" * 64)["adapter"] == "checkpoint-834"
    p.write_text(json.dumps({**good, "question_sha256": "round1"}))
    with pytest.raises(SystemExit, match="question_sha256"):
        T.kaggle_run(p, INDEX, META2, "f" * 64)
    p.write_text(json.dumps(good))
    with pytest.raises(SystemExit, match="adapter_sha256"):
        T.kaggle_run(p, INDEX, META2, "e" * 64)


def notebook(sha):
    r1 = json.loads(T.NOTEBOOK_R1.read_text(encoding="utf-8"))
    return T.notebook(META2, sha, r1), r1


def test_the_notebook_uses_round_2s_question_and_adapter_and_round_1s_setup():
    nb, r1 = notebook("a" * 64)
    code = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
    for src in code:
        ast.parse(src)
    r1_code = ["".join(c["source"]) for c in r1["cells"]]
    assert r1_code[2] in code and r1_code[5] in code and r1_code[6] in code     # install, model, size check unchanged
    cfg = code[0]
    assert 'ADAPTER_SHA256 = "' + "a" * 64 + '"' in cfg
    ns = {}
    exec(cfg.split("WORK =")[0].replace("os.environ", "dict()"), ns)
    assert ns["QUESTION"] == META2["question"] and ns["CODES"] == CODES
    assert __import__("hashlib").sha256(ns["QUESTION"].encode()).hexdigest() == ns["QUESTION_SHA256"]
    joined = "\n".join(code)
    inputs = next(s for s in code if "Input:" in s)
    assert "meta.json" not in inputs                                           # the question is in the notebook
    assert "sha256_file(p) == ADAPTER_SHA256" in inputs                        # the adapter is chosen by sha256 only
    assert 'predict("v2")' in joined and 'predict("base")' in joined and "results_r2" in joined
    assert not re.search(r"\.save\(", joined)                                  # no image written
    assert "assert not images" in code[-1]


def test_the_notebooks_parse_is_the_local_parse():
    nb, _ = notebook("a" * 64)
    helpers = next("".join(c["source"]) for c in nb["cells"] if "def parse(text)" in "".join(c["source"]))
    ns = {"CODES": CODES, "OTHER": "OTHER"}
    exec("import re\n" + helpers[helpers.find("CODE_RE"):], ns)
    local = T.make_parser(CODES)
    for s in ("R.306", "r306", "OTHER", "Mã: P.131c.", "P.102 (không phải OTHER)", "other P.102", "P.999", "<think>a</think>R.420"):
        assert ns["parse"](s) == local(s), s


def test_without_the_manifest_the_notebook_stops_in_its_first_cell():
    nb, _ = notebook(None)
    cfg = "".join(nb["cells"][1]["source"])
    assert 'ADAPTER_SHA256 = ""' in cfg and "assert ADAPTER_SHA256" in cfg


def test_the_zip_check_compares_with_the_local_index(tmp_path):
    import zipfile
    idx = {"boxes": [{"crop": "crops/a.jpg"}] * 105, "labels": {"sha256": "x"}, "packed": "2026-12-23"}
    local = tmp_path / "index.json"
    local.write_text(json.dumps(idx))
    zp = tmp_path / "t.zip"
    with zipfile.ZipFile(zp, "w") as z:
        z.writestr("index.json", json.dumps(idx))
        z.writestr("crops/a.jpg", b"x")
    monkey_root = T.ROOT
    try:
        T.ROOT = tmp_path
        assert T.check_zip(zp, local)["boxes"] == 105
        with zipfile.ZipFile(zp, "a") as z:
            z.writestr("extra.txt", b"y")
        with pytest.raises(SystemExit, match="other members"):
            T.check_zip(zp, local)
    finally:
        T.ROOT = monkey_root
