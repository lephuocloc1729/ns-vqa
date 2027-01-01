"""Writes finetune/kaggle_read_ft_base.ipynb: the untouched Qwen3.5-4B (no adapter) on the read_ft dev sets.

A before/after figure for the report only: it is never used to choose a model, a checkpoint or a threshold.
Every cell that decides what the model sees or how a reply is scored is the training notebook's own
(finetune/make_nb_read_ft.py, the notebook that scored checkpoint-368): the install, the data checks
(same two Kaggle datasets, same dev id lists, same prompt-template sha256), load_image, prompt_text,
the model load, predict (greedy, MAX_NEW_TOKENS 320, IMG_SIDE 768, enable_thinking False) and records
(read_ft_scorer.parse_read + score_reply, summarize_scores). What is left out: get_peft_model, training,
checkpoints and adapters. The image-size checks run on the dev images only, since nothing is trained.

    python finetune/make_nb_read_ft_base.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
NOTEBOOK = ROOT / "finetune/kaggle_read_ft_base.ipynb"
sys.path[:0] = [str(ROOT / "finetune")]
import make_nb_read_ft as M  # noqa: E402

RESULTS_NAME = "results_readft_base"


def training_cells(nb: dict | None = None) -> list[str]:
    nb = nb or M.build()
    return ["".join(c["source"]) for c in nb["cells"]]


def build(train: list[str] | None = None) -> dict:
    t = train or training_cells()
    config, install, data, helpers, step0, load_model, probe, collator_check, predict, check = (
        t[1], t[2], t[3], t[5], t[7], t[9], t[10], t[11], t[12], t[20])
    assert "SMOKE_TEST = True" in config and "PINS = [" in install and 'DEV = {"synth": synth_dev, "real": real_dev}' in data
    assert "def records(" in helpers and "def check_sizes_step0" in step0 and "FastVisionModel.from_pretrained" in load_model
    assert "PROMPT_TOKENS" in probe and "UnslothVisionDataCollator" in collator_check and "def predict(" in predict
    assert "same_as_vlsp" in check

    # config: the full dev sets, a new output folder. The training constants stay: the data cell checks them
    # against meta.json, and nothing here trains.
    old_out = ('OUT = WORK / ("outputs_readft_smoke" if SMOKE_TEST else "outputs_readft")\n'
               'RESULTS = WORK / ("results_readft_smoke" if SMOKE_TEST else "results_readft")')
    assert old_out in config
    config = (config
              .replace("SMOKE_TEST = True              # True: vài mẫu, vài bước. False: train đầy đủ.",
                       "SMOKE_TEST = False             # luôn False: đủ 200 ảnh tổng hợp + 72 biển thật của dev, không train")
              .replace("EPOCHS, BATCH, GRAD_ACC, LR, LORA_R =",
                       "# Các hằng số train dưới đây chỉ để ô Dữ liệu so với meta.json; notebook này không train.\n"
                       "EPOCHS, BATCH, GRAD_ACC, LR, LORA_R =")
              .replace(old_out, f'RESULTS = WORK / "{RESULTS_NAME}"'))
    assert "SMOKE_TEST = False" in config and RESULTS_NAME in config
    step0 = step0.replace("check_sizes_step0(SIZE_ROWS)", "check_sizes_step0(ALL_DEV)")
    collator_check = collator_check.replace("for r in SIZE_ROWS:", "for r in ALL_DEV:")
    assert "check_sizes_step0(ALL_DEV)" in step0 and "for r in ALL_DEV:" in collator_check

    header = f"""
# Qwen3.5-4B GỐC (không adapter) trên dev bước đọc (read_ft_v1): số liệu "trước" để báo cáo

**Chỉ để báo cáo trước/sau. Không dùng để chọn model, checkpoint hay ngưỡng** (checkpoint-368 đã được chọn trước,
theo công thức chốt trước, không xem kết quả này).

Cùng dữ liệu, prompt, ảnh, `MAX_NEW_TOKENS`, cách chấm như lúc chấm checkpoint-368 trong `kaggle_read_ft.ipynb`: các ô
cài thư viện, dữ liệu, hàm dùng chung, nạp model, `predict` và `records` được chép nguyên từ notebook đó. Khác duy nhất:
không gắn LoRA, không train.

**Input (2 dataset đã có, không tạo gói mới):** `vn-sign-read-ft` (`kaggle_read_ft.zip`: 200 ảnh tổng hợp dev,
`read_ft_scorer.py`, `meta.json`) và `vlsp-read-ft` (`kaggle_read_ft_vlsp.zip`: 72 biển thật dev). Ô Dữ liệu kiểm
sha256 danh sách id dev, sha256 mẫu prompt và sha256 `read_ft_scorer.py` như lúc train.

**Output:** `{RESULTS_NAME}/base_scores.json` (điểm từng tập + câu trả lời từng ảnh), `run.json`, `versions.json`,
`output_check.json`. Không ghi ảnh.
"""
    evaluate = f"""
# ---------- Chấm model gốc trên dev, như lúc chấm checkpoint-368 ----------
assert not SMOKE_TEST and {{k: len(v) for k, v in DEV.items()}} == {{"synth": len(synth_dev), "real": len(real_dev)}}
assert not hasattr(model, "peft_config"), "model đã gắn adapter: notebook này chỉ chấm model gốc"
DEV_SIZES = {{k: len(v) for k, v in DEV.items()}}
sets, recs, secs = {{}}, {{}}, {{}}
for name, rows in DEV.items():
    raws, secs[name] = predict(rows, f"base/{{name}}")
    recs[name] = records(rows, raws)
    sets[name] = SC.summarize_scores(recs[name])
empty = {{"n": 0, "json": None, "value": None, "plates": None, "invented": None}}
ref = SC.checkpoint_score(sets.get("real", empty), sets.get("synth", empty))   # S chỉ để đối chiếu, không chọn gì
(RESULTS / "base_scores.json").write_text(json.dumps({{
    "model": MODEL_ID, "revision": MODEL_REVISION, "adapter": None, "sets": sets, "recs": recs,
    "S_for_reference": ref, "formula": SC.FORMULA, "dev_sizes": DEV_SIZES, "dev_list": meta["dev_list"]}},
    ensure_ascii=False, indent=1), encoding="utf-8")
run = {{"purpose": "before/after report only; never used to choose a model, checkpoint or threshold",
       "model": MODEL_ID, "revision": MODEL_REVISION, "adapter": None, "weight_dtype": WEIGHT_DTYPE,
       "forced_float32": FORCED_FLOAT32, "gpu": GPU.name, "img_side": IMG_SIDE, "max_new_tokens": MAX_NEW_TOKENS,
       "greedy": True, "enable_thinking": False, "prompt_template_sha256": meta["prompt_template_sha256"],
       "scorer_sha256": meta["selection"]["scorer_sha256"], "dev_sizes": DEV_SIZES, "dev_list": meta["dev_list"],
       "prompt_tokens": PROMPT_TOKENS, "image_sizes": IMAGE_SIZES, "seconds_per_image": secs, "versions": VERSIONS}}
(RESULTS / "run.json").write_text(json.dumps(run, ensure_ascii=False, indent=1), encoding="utf-8")
for name in ("real", "synth"):
    s = sets.get(name, empty)
    print(f"{{name}}: n {{s['n']}} | JSON {{s['json']}} | số {{s['value']}} | biển phụ {{s['plates']}} | bịa {{s['invented']}}")
print("S (chỉ để đối chiếu):", ref)
"""
    old_msg = 'print(f"Output đạt. Tải {RESULTS.name}/ (điểm, adapter của cả 3 checkpoint, train_run.json, after.json) về máy.")'
    assert old_msg in check
    check = check.replace(old_msg, 'print(f"Output đạt. Tải {RESULTS.name}/ (base_scores.json, run.json) về máy.")')

    cells = [M._md(header), M._code(config), M._code(install), M._code(data), M._md("### Hàm dùng chung"),
             M._code(helpers), M._md("## Bước 0: so cỡ ảnh dev (chưa nạp model)"), M._code(step0),
             M._md("## Nạp model gốc (fp16), không adapter"), M._code(load_model), M._code(probe),
             M._code(collator_check), M._code(predict), M._md("## Chấm 200 ảnh tổng hợp + 72 biển thật"),
             M._code(evaluate), M._md("### Kiểm tra output"), M._code(check)]
    nb = M.build()
    return {"cells": cells, "metadata": nb["metadata"], "nbformat": 4, "nbformat_minor": nb["nbformat_minor"]}


def main() -> None:
    nb = build()
    NOTEBOOK.write_text(json.dumps(nb, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"{NOTEBOOK.relative_to(ROOT)}: {len(nb['cells'])} cells")


if __name__ == "__main__":
    main()
