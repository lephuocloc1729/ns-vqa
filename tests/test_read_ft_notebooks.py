"""The read_ft training notebook (finetune/make_nb_read_ft.py) and the Test 3 rerun notebook
(eval/vlsp_test3.py notebook-readft): built from round 2's cells, the fixed rules in place."""

import ast
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "finetune"), str(ROOT / "eval"), str(ROOT / "tools" / "annotate_boxes")]


def code_of(nb):
    cells = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
    for c in cells:
        ast.parse(c)
    return "\n".join(cells)


def test_training_notebook():
    import make_nb_read_ft as M
    if not M.R2.is_file():
        pytest.skip("round 2 notebook missing")
    nb = M.build()
    src = code_of(nb)
    assert "SMOKE_TEST = True" in src and "N_CHECKPOINTS = 3" in src
    assert "import read_ft_scorer as SC" in src and "SC.choose(table)" in src          # the fixed rule, the repo's file
    assert 'meta["selection"]["scorer_sha256"]' in src
    assert "for _ in range(REPEAT)" in src and 'DEV = {"synth": synth_dev, "real": real_dev}' in src   # real x4 in train only
    assert "ADAPTERS / ck.name" in src and '"scores.json"' in src                     # all 3 adapters and scores kept
    assert "không checkpoint nào đạt" in src and "ALLOW" not in src                    # no switch to loosen anything
    assert "r=LORA_R, lora_alpha=LORA_R" in src                                       # round 2's LoRA: Test 3 attach fits
    assert "PINS = [" in src and "MODEL_REVISION = \"3764fa359b9082ea5a1e4a5e3ac3aaf6e9671636\"" in src
    assert "same_as_vlsp" in src


def test_base_model_notebook_reuses_the_scoring_cells():
    """The untouched-model dev run (report only) sees and scores exactly what checkpoint-368's scoring did."""
    import make_nb_read_ft as M
    import make_nb_read_ft_base as B
    if not M.R2.is_file():
        pytest.skip("round 2 notebook missing")
    train = B.training_cells()
    nb = B.build(train)
    cells = ["".join(c["source"]) for c in nb["cells"]]
    src = code_of(nb)
    for i in (2, 3, 5, 9, 10, 12):                          # install, data, helpers, model load, probe, predict
        assert train[i] in cells, i
    assert "SMOKE_TEST = False" in src and "SMOKE_TEST = True" not in src   # the full 200 + 72 dev images
    assert "MAX_NEW_TOKENS = 320" in src and "IMG_SIDE = 768" in src
    assert "records(rows, raws)" in src and "SC.summarize_scores" in src
    assert "SC.choose" not in src and "best_adapter" not in src               # chooses nothing
    for word in ("get_peft_model", "set_peft_model_state_dict", "trainer.train(", "load_file("):
        assert word not in src, word                                          # no adapter, no training
    assert 'RESULTS = WORK / "results_readft_base"' in src and "same_as_vlsp" in src
    assert B.NOTEBOOK.read_text(encoding="utf-8") == json.dumps(nb, ensure_ascii=False, indent=1) + "\n"


def test_rerun_jobs_and_notebook():
    from eval import vlsp_test3 as T
    from vqa.kb import load_catalog
    cat = load_catalog()
    preds = {"d1": {"pred": "P.127"}, "d2": {"pred": "OTHER"}, "d3": {"pred": None}, "d4": {"pred": "R.415a"},
             "d5": {"pred": "IE.452"}, "d6": {"pred": "W.207a"}}
    jobs = T.read_ft_jobs(preds, cat)
    assert [j["id"] for j in jobs] == ["d1", "d6"]
    assert jobs[0]["prompt"].count("P.127") >= 1 and "{code}" not in jobs[0]["prompt"]
    if not T.NOTEBOOK_R2.is_file():
        pytest.skip("Test 1 round 2 notebook missing")
    nb = T.notebook_readft("", json.loads(T.NOTEBOOK_R2.read_text(encoding="utf-8")), jobs, 6, "0" * 64)
    src = code_of(nb)
    assert 'assert len(ADAPTER_SHA256) == 64' in src                                  # refuses to run before training
    assert "set_peft_model_state_dict" in src
    assert "JOBS = [" not in src and "N_JOBS = 2" in src and f'JOBS_SHA256 = "{T.jobs_sha256(jobs)}"' in src
    assert all(j["prompt"] not in src for j in jobs)                                 # jobs come from an input file
    assert 'JOBS = json.loads(one(INP.rglob(JOBS_NAME)' in src and 'JOBS_NAME = "readft_jobs.json"' in src
    assert "READ_IMG_SIDE = 768" in src and "MAX_NEW_TOKENS = 320" in src


def test_load_reads_ft_must_cover_the_routed_boxes(tmp_path):
    from eval import vlsp_test3 as T
    from vqa.kb import load_catalog
    cat = load_catalog()
    preds = {"d1": {"pred": "P.127"}, "d2": {"pred": "OTHER"}}
    p = tmp_path / "r.jsonl"
    p.write_text(json.dumps({"id": "d1", "raw": "{}"}) + "\n", encoding="utf-8")
    assert T.load_reads_ft(p, preds, cat) == {"d1": "{}"}
    p.write_text(json.dumps({"id": "d2", "raw": "{}"}) + "\n", encoding="utf-8")
    with pytest.raises(SystemExit):
        T.load_reads_ft(p, preds, cat)


def test_new_token_limit_is_above_the_longest_answer_in_the_data():
    """The longest target, in Qwen3.5-4B tokens (the pinned revision's tokenizer), plus the 8 the notebook
    keeps spare, fits in MAX_NEW_TOKENS of both notebooks. Skips without the tokenizer or the zips."""
    import os
    import zipfile
    tokenizers = pytest.importorskip("tokenizers")
    import read_ft_data as R
    from eval import vlsp_test3 as T
    hub = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface")) / "hub"
    tj = hub / "models--unsloth--Qwen3.5-4B" / "snapshots" / "3764fa359b9082ea5a1e4a5e3ac3aaf6e9671636" / "tokenizer.json"
    if not tj.is_file() or not R.ZIP_MAIN.is_file() or not R.ZIP_VLSP.is_file():
        pytest.skip("tokenizer or zips not on this machine")
    tok = tokenizers.Tokenizer.from_file(str(tj))
    longest = 0
    for z, names in ((R.ZIP_MAIN, ["train.jsonl", "dev.jsonl"]), (R.ZIP_VLSP, ["real_train.jsonl", "real_dev.jsonl"])):
        with zipfile.ZipFile(z) as zz:
            for n in names:
                for line in zz.read(n).decode("utf-8").splitlines():
                    text = json.loads(line)["messages"][1]["content"][0]["text"]
                    longest = max(longest, len(tok.encode(text, add_special_tokens=False).ids))
    limit = R.TRAINING["max_new_tokens"]
    assert longest + 8 <= limit, (longest, limit)
    nb = T.notebook_readft("", json.loads(T.NOTEBOOK_R2.read_text(encoding="utf-8")), [], 0, "")
    assert f"MAX_NEW_TOKENS = {limit}" in code_of(nb)
