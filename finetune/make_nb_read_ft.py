"""Writes finetune/kaggle_read_ft.ipynb: the short reading fine-tune (read_ft_v1) on one Kaggle T4.

The install, model loading, image-size checks and trainer cells are round 2's
(finetune/kaggle_qwen2_signcode.ipynb), so the LoRA (r = alpha = 16, vision + language layers) loads in
the Test 3 notebook exactly as round 2's adapter does. What changes: the data (the two read_ft zips),
the reply (short JSON, up to 320 new tokens), and the checkpoint choice, which runs
finetune/read_ft_scorer.py itself (shipped in the zip, sha256 checked against meta.json).

    python finetune/make_nb_read_ft.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
R2 = ROOT / "finetune/kaggle_qwen2_signcode.ipynb"
NOTEBOOK = ROOT / "finetune/kaggle_read_ft.ipynb"


def _md(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(keepends=True)}


def _code(text: str) -> dict:
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
            "source": text.strip("\n").splitlines(keepends=True)}


def r2_cells() -> list[str]:
    nb = json.loads(R2.read_text(encoding="utf-8"))
    return ["".join(c["source"]) for c in nb["cells"]]


def build(r2: list[str] | None = None) -> dict:
    sys.path[:0] = [str(ROOT / "finetune")]
    import read_ft_data as R
    r2 = r2 or r2_cells()
    install, step0, load_model, collator_check, peft_cell, trainer = r2[2], r2[9], r2[11], r2[13], r2[17], r2[18]
    assert "PINS = [" in install and "FastVisionModel.from_pretrained" in load_model
    assert "def check_sizes_step0" in step0 and "UnslothVisionDataCollator(model, tokenizer" in collator_check
    assert "get_peft_model" in peft_cell and "class SaveRun" in trainer and "trainer.train(" in trainer
    step0 = step0.replace("check_sizes_step0(train_rows + ALL_DEV)", "check_sizes_step0(SIZE_ROWS)")
    collator_check = collator_check.replace("for r in train_rows + ALL_DEV:", "for r in SIZE_ROWS:")
    assert "SIZE_ROWS" in step0 and "SIZE_ROWS" in collator_check
    peft_only = peft_cell.split("\npool = ")[0]
    trainer = trainer.replace("# 1,5 epoch, làm tròn lên bội số của save_steps", "# 2 epoch, làm tròn lên bội số của save_steps")
    t = R.TRAINING

    header = f"""
# Qwen3.5-4B + LoRA mới: đọc SỐ và BIỂN PHỤ (read_ft_v1), trên 1 GPU T4

LoRA mới train từ Qwen3.5-4B **gốc** (không chồng lên adapter mã biển). Vào: vùng cắt đọc của Test 3 (khung + 15% hai bên,
10% trên, 120% chiều cao phía dưới) và mã + tên biển; ra: JSON ngắn `{{"value", "unit", "plates"}}`. Prompt
`prompts/direction_b/read_ft_v1/spec.md` không có số ví dụ. Bảng chỉ dẫn, bảng làn và OTHER vẫn đọc bằng model gốc.

**Input (gắn 2 dataset Private, xoá sau khi train; chủ dự án cho phép 2026-12-31):**
1. `kaggle_read_ft.zip`: {R.N_TRAIN} ảnh tổng hợp train (khung Roboflow TRAIN) + {R.N_DEV} ảnh dev (khung DEV, seed khác),
   `meta.json`, `read_ft_scorer.py` (chấm và chọn checkpoint, công thức chốt trước), `schemas.py`. Không có file VLSP;
2. `kaggle_read_ft_vlsp.zip`: ảnh cắt vlsp_train_clean (44 ảnh train / 26 ảnh dev như Qwen lần 2). Ảnh thật train lặp
   {R.REAL_TRAIN_REPEAT} lần trong tập train; dev không lặp.

**Chọn checkpoint** ({t['checkpoints']} checkpoint cách đều, cái cuối ở bước cuối): `S = {R.FORMULA}`; chỉ xét checkpoint có
tỉ lệ bịa biển phụ trên biển thật dev ≤ {R.INVENT_CAP:.0%} và JSON hợp lệ ≥ {R.JSON_FLOOR:.0%} trên cả hai tập dev. **Không
checkpoint nào đạt thì ghi "không checkpoint nào đạt", không nới điều kiện.** Điểm và adapter của cả {t['checkpoints']} checkpoint
đều được lưu (`results_readft/checkpoints/`, `results_readft/adapters/`), dù đạt hay không.

**SMOKE_TEST = True** trước: vài mẫu, vài bước, in giờ ước lượng cho lần train đầy đủ. Train đầy đủ: đặt `SMOKE_TEST = False`.
"""
    config = f"""
# ---------- Cấu hình ----------
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "0"          # một GPU T4, kể cả khi Kaggle cấp "T4 x2"
os.environ["UNSLOTH_RETURN_LOGITS"] = "0"
from pathlib import Path

SMOKE_TEST = True              # True: vài mẫu, vài bước. False: train đầy đủ.
USE_VLSP = True                # dùng dataset ảnh cắt vlsp_train_clean (chủ dự án cho phép, 2026-12-31)
SEED = {t['seed']}

MODEL_ID = "unsloth/Qwen3.5-4B"
MODEL_REVISION = "3764fa359b9082ea5a1e4a5e3ac3aaf6e9671636"   # như lần 1 và lần 2

IMG_SIDE = {t['img_side']}          # cạnh dài vùng cắt đọc trước smart_resize, như Test 3 (READ_IMG_SIDE)
MAX_NEW_TOKENS = {t['max_new_tokens']}
MAX_LEN = {t['max_len']}

EPOCHS, BATCH, GRAD_ACC, LR, LORA_R = {t['epochs']}, {t['batch']}, {t['grad_acc']}, {t['lr']}, {t['lora_r']}
N_CHECKPOINTS = {t['checkpoints']}
SMOKE_SAMPLES, SMOKE_STEPS, SMOKE_SAVE_STEPS, SMOKE_DEV_PER_SET = 24, 6, 2, 12

WORK = Path("/kaggle/working")
OUT = WORK / ("outputs_readft_smoke" if SMOKE_TEST else "outputs_readft")
RESULTS = WORK / ("results_readft_smoke" if SMOKE_TEST else "results_readft")
RESULTS.mkdir(parents=True, exist_ok=True)
"""
    data = """
# ---------- Dữ liệu ----------
import json, re, random, math, time, shutil, statistics, hashlib, sys
from collections import Counter, defaultdict

def one(pattern, required=True):
    found = sorted({p.parent for p in Path("/kaggle/input").rglob(pattern)})
    assert len(found) <= 1, f"thấy nhiều dataset có {pattern}: {found}"
    assert found or not required, f"không thấy dataset nào có {pattern}"
    return found[0] if found else None

def sha256_file(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

DATA = one("read_ft_scorer.py")
meta = json.loads((DATA / "meta.json").read_text(encoding="utf-8"))
assert meta["version"] == "read_ft_v1", "đây không phải dataset read_ft_v1"
VDATA = one("real_meta.json", required=False) if USE_VLSP else None
assert sha256_file(DATA / "read_ft_scorer.py") == meta["selection"]["scorer_sha256"], "read_ft_scorer.py bị sửa"
assert sha256_file(DATA / "schemas.py") == meta["selection"]["schemas_sha256"], "schemas.py bị sửa"
sys.path.insert(0, str(DATA))
import read_ft_scorer as SC
assert SC.FORMULA == meta["selection"]["formula"] and SC.INVENT_CAP == meta["selection"]["invent_cap"]

def read(root, f):
    rows = [json.loads(l) for l in (root / f).read_text(encoding="utf-8").splitlines() if l.strip()]
    for r in rows:
        r["image"] = str(root / r["image"])          # đường dẫn tuyệt đối; load_image dùng trực tiếp
    return rows

synth_train, synth_dev = read(DATA, "train.jsonl"), read(DATA, "dev.jsonl")
real_train, real_dev = [], []
if VDATA:
    vmeta = json.loads((VDATA / "real_meta.json").read_text(encoding="utf-8"))
    real_train, real_dev = read(VDATA, "real_train.jsonl"), read(VDATA, "real_dev.jsonl")
    assert vmeta["real_train_repeat"] == meta["real_train_repeat"]
REPEAT = meta["real_train_repeat"]
train_rows = synth_train + [r for r in real_train for _ in range(REPEAT)]    # ảnh thật train lặp REPEAT lần; dev không lặp
if VDATA:
    assert len(train_rows) == meta["expected_train_samples"], (len(train_rows), meta["expected_train_samples"])

ids_sha = lambda rows: hashlib.sha256("\\n".join(r["id"] for r in rows).encode()).hexdigest()
assert ids_sha(synth_dev) == meta["dev_list"]["synth_ids_sha256"], "dev.jsonl khác danh sách đã chốt"
if VDATA:
    assert ids_sha(real_dev) == meta["dev_list"]["real_ids_sha256"] == vmeta["dev_ids_sha256"], "real_dev.jsonl khác danh sách đã chốt"
T = meta["training"]
assert (EPOCHS, N_CHECKPOINTS, IMG_SIDE, LORA_R) == (T["epochs"], T["checkpoints"], T["img_side"], T["lora_r"]), \
    "cấu hình khác cấu hình đã chốt trong meta.json"
# MAX_NEW_TOKENS chỉ là giới hạn khi sinh câu trả lời, không đổi dữ liệu train. meta.json của zip ghi 160; câu trả lời
# dài nhất là 270 token nên chủ dự án nâng lên 320 (2026-12-31), zip giữ nguyên. Không được thấp hơn giá trị trong meta.
assert MAX_NEW_TOKENS >= T["max_new_tokens"], "MAX_NEW_TOKENS thấp hơn giá trị trong meta.json"
assert hashlib.sha256(meta["prompt_template"].encode()).hexdigest() == meta["prompt_template_sha256"]
head = meta["prompt_template"].split("{code}")[0]
everything = train_rows + synth_dev + real_dev
assert all(r["messages"][0]["content"][1]["text"].startswith(head) for r in everything), "câu hỏi khác mẫu đã chốt"
assert all(json.loads(r["messages"][1]["content"][0]["text"]) == r["target"] for r in everything)
assert all(r["code"] != "OTHER" for r in everything), "OTHER đọc bằng model gốc, không có trong dữ liệu này"
assert not {r["image_id"] for r in real_train} & {r["image_id"] for r in real_dev}, "một ảnh VLSP ở cả train và dev"
assert all(Path(r["image"]).is_file() for r in everything)

def pick(rows, n):
    rows = sorted(rows, key=lambda r: r["id"])
    return rows if n is None or n >= len(rows) else sorted(random.Random(SEED).sample(rows, n), key=lambda r: r["id"])

DEV = {"synth": synth_dev, "real": real_dev}
if SMOKE_TEST:
    DEV = {k: pick(v, SMOKE_DEV_PER_SET) for k, v in DEV.items()}
ALL_DEV = [r for v in DEV.values() for r in v]
SIZE_ROWS = list({r["id"]: r for r in train_rows + ALL_DEV}.values())      # mỗi ảnh một lần
print(DATA, "| VLSP:", VDATA, "| train", len(train_rows), "(tổng hợp", len(synth_train), "+ thật", len(real_train), "×", REPEAT, ")")
print("dev:", {k: len(v) for k, v in DEV.items()}, "| ước lượng khi đóng gói:", meta["estimate"])
if not VDATA:
    print("Không gắn dataset VLSP: train không có ảnh thật, không có điểm dev thật (không chọn được checkpoint theo công thức).")
"""
    helpers = """
from PIL import Image

def target_size(w, h):
    \"\"\"Cỡ cuối cùng: cạnh dài IMG_SIDE rồi đúng smart_resize của processor (như lần 2 và Test 3).\"\"\"
    s = IMG_SIDE / max(w, h)
    th, tw = hf_smart_resize(max(1, round(h * s)), max(1, round(w * s)),
                             factor=FACTOR, min_pixels=MIN_PIXELS, max_pixels=MAX_PIXELS)
    return tw, th

def load_image(rel):
    \"\"\"Hàm đổi cỡ DUY NHẤT, dùng chung cho train và chấm.\"\"\"
    img = Image.open(DATA / rel).convert("RGB")
    return img.resize(target_size(*img.size), Image.BICUBIC)

def to_train(row):
    user = [{"type": "image", "image": load_image(row["image"])} if c["type"] == "image" else c
            for c in row["messages"][0]["content"]]
    return {"messages": [{"role": "user", "content": user}, row["messages"][1]]}

def model_pixels(batch):
    key = next((k for k in batch if "grid_thw" in k), None)
    assert key, f"không thấy image_grid_thw trong {list(batch)}"
    return [(int(h) * PATCH, int(w) * PATCH) for _, h, w in batch[key].tolist()]

def size_summary(sizes):
    longs = [max(s) for s in sizes]
    return {"images": len(sizes), "distinct_sizes": len(set(sizes)), "long_side_min": min(longs),
            "long_side_max": max(longs), "examples": [f"{h}x{w}" for h, w in sizes[:5]]}

def user_messages(row):
    return [{"role": "user", "content": [{"type": "image"} if c["type"] == "image" else c
                                         for c in row["messages"][0]["content"]]}]

def prompt_text(row):
    return tokenizer.apply_chat_template(user_messages(row), add_generation_prompt=True, enable_thinking=False)

def schedule(n_train: int, epochs: float, checkpoints: int, batch: int = 8) -> tuple[int, int]:
    per_epoch = math.ceil(n_train / batch)
    save = math.ceil(math.ceil(per_epoch * epochs) / checkpoints)
    return save * checkpoints, save

assert schedule(2108, 2, 4) == (528, 132)
assert (schedule(meta["expected_train_samples"], EPOCHS, N_CHECKPOINTS, BATCH * GRAD_ACC)[0]
        == meta["estimate"]["steps"]), "số bước khác ước lượng khi đóng gói"

def records(rows, raws):
    out = []
    for r, raw in zip(rows, raws):
        reply = SC.parse_read(raw)
        out.append({"id": r["id"], "code": r["code"], "target": r["target"], "raw": raw, **SC.score_reply(reply, r["target"])})
    return out
"""
    probe = """
# Độ dài thật: câu hỏi (ảnh + prompt) và cả hội thoại có câu trả lời, trên vài mẫu dài nhất
probe = tokenizer(load_image(ALL_DEV[0]["image"]), prompt_text(ALL_DEV[0]), add_special_tokens=False, return_tensors="pt")
PROMPT_TOKENS = probe["input_ids"].shape[1]
longest = sorted(SIZE_ROWS, key=lambda r: -len(r["messages"][1]["content"][0]["text"]))[:5]
full_tokens = []
for r in longest:
    text = tokenizer.apply_chat_template(user_messages(r) + [r["messages"][1]], tokenize=False)
    full_tokens.append(tokenizer(load_image(r["image"]), text, add_special_tokens=False, return_tensors="pt")["input_ids"].shape[1])
target_tokens = max(len(tokenizer.tokenizer(r["messages"][1]["content"][0]["text"])["input_ids"]) for r in SIZE_ROWS)
print("Token câu hỏi (gồm ảnh):", PROMPT_TOKENS, "| hội thoại dài nhất:", max(full_tokens), "| câu trả lời dài nhất:", target_tokens)
assert max(full_tokens) + 16 < MAX_LEN, "tăng MAX_LEN"
assert target_tokens + 8 <= MAX_NEW_TOKENS, "MAX_NEW_TOKENS ngắn hơn câu trả lời dài nhất"
print(prompt_text(ALL_DEV[0])[-300:])
"""
    predict = """
@torch.inference_mode()
def predict(rows, label):
    FastVisionModel.for_inference(model)
    raws, t0 = [], time.perf_counter()
    for i, r in enumerate(rows):
        inputs = tokenizer(load_image(r["image"]), prompt_text(r), add_special_tokens=False, return_tensors="pt").to("cuda")
        out = model.generate(**inputs, max_new_tokens=MAX_NEW_TOKENS, do_sample=False, use_cache=True)
        raws.append(tokenizer.decode(out[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip())
        if (i + 1) % 50 == 0:
            print(f"{label}: {i + 1}/{len(rows)}")
    secs = (time.perf_counter() - t0) / max(1, len(rows))
    print(f"{label}: {secs:.2f} s/ảnh")
    return raws, secs
"""
    peft = peft_only + """

pool = random.Random(SEED).sample(train_rows, SMOKE_SAMPLES) if SMOKE_TEST else train_rows
print("train:", len(pool), Counter(r["set"] for r in pool))
train_data = [to_train(r) for r in pool]

full = tokenizer.apply_chat_template(user_messages(pool[0]) + [pool[0]["messages"][1]], tokenize=False)
ask = prompt_text(pool[0])
print("TRAIN:", repr(full[-200:]))
print("CHẤM :", repr(ask[-120:]))
if not full.startswith(ask):
    print("CẢNH BÁO: phần hỏi khi train khác phần hỏi khi chấm (thường do khối <think>). Xem hai dòng trên.")
"""
    train_run = """
losses = [h["loss"] for h in trainer.state.log_history if "loss" in h]
step_s = statistics.median(timer.times[1:] or timer.times) if timer.times else None
n_full = meta["expected_train_samples"]
full_steps = schedule(n_full, EPOCHS, N_CHECKPOINTS, BATCH * GRAD_ACC)[0]
full_dev = meta["dev_list"]["synth"] + meta["dev_list"]["real"]
eval_s = 3.0                         # giây mỗi câu trả lời, ước lượng; ô chấm in số thật
run = {
    "smoke_test": SMOKE_TEST, "samples": len(train_data), "steps": trainer.state.global_step,
    "peak_vram_gb": round(torch.cuda.max_memory_reserved() / 2**30, 2), "gpu_total_gb": round(GPU.total_memory / 2**30, 1),
    "seconds_per_step_median": round(step_s, 2) if step_s else None, "step_seconds": [round(t, 2) for t in timer.times],
    "losses": losses, "loss_finite": all(math.isfinite(l) for l in losses),
    "precision": {"training": "float32" if not (trainer.args.fp16 or trainer.args.bf16) else ("fp16" if trainer.args.fp16 else "bf16"),
                  "weight_dtype": WEIGHT_DTYPE, "unsloth_forced_float32": FORCED_FLOAT32},
    "image_sizes": IMAGE_SIZES, "prompt_tokens": int(PROMPT_TOKENS), "longest_conversation_tokens": max(full_tokens),
    "estimate_at_pack": meta["estimate"],
    "full_run": {"samples": n_full, "steps": full_steps, "effective_batch": BATCH * GRAD_ACC, "epochs": EPOCHS,
                 "train_hours_estimate": round(full_steps * step_s / 3600, 2) if step_s else None,
                 "dev_eval_minutes_per_checkpoint": round(eval_s * full_dev / 60, 1), "checkpoints": N_CHECKPOINTS,
                 "dev_replies": full_dev},
}
(RESULTS / "train_run.json").write_text(json.dumps(run, indent=1))
print(json.dumps({k: v for k, v in run.items() if k != "step_seconds"}, indent=1))
if not run["loss_finite"]:
    print("CẢNH BÁO: loss có NaN/inf: đừng train đầy đủ, báo lại kết quả này.")
if step_s:
    total_h = full_steps * step_s / 3600 + N_CHECKPOINTS * eval_s * full_dev / 3600 + 0.5
    print(f"Ước lượng train đầy đủ: {full_steps} bước × {step_s:.1f} s ≈ {full_steps * step_s / 3600:.1f} giờ; cộng chấm "
          f"{N_CHECKPOINTS} checkpoint và cài đặt ≈ {total_h:.1f} giờ (mục tiêu dưới 6 giờ; một phiên Kaggle tối đa 12 giờ).")
    if total_h > 6:
        print("CẢNH BÁO: ước lượng vượt 6 giờ: báo chủ dự án trước khi train đầy đủ.")
"""
    evaluate = """
from safetensors.torch import load_file
from peft import set_peft_model_state_dict

loss_at = {h["step"]: h["loss"] for h in trainer.state.log_history if "loss" in h}
CK_RESULTS = RESULTS / "checkpoints"          # điểm và mọi câu trả lời của TỪNG checkpoint, ghi ngay khi chấm xong
ADAPTERS = RESULTS / "adapters"               # adapter của cả 3 checkpoint, dù đạt hay không
DEV_SIZES = {k: len(v) for k, v in DEV.items()}

def load_adapter(ck):
    res = set_peft_model_state_dict(model, load_file(str(ck / "adapter_model.safetensors")))
    bad = list(getattr(res, "unexpected_keys", []) or [])
    assert not bad, f"{ck.name}: khóa lạ {bad[:3]}"

def saved_scores(name):
    here = CK_RESULTS / name / "scores.json"
    found = [here] if here.is_file() else sorted(Path("/kaggle/input").rglob(f"{RESULTS.name}/checkpoints/{name}/scores.json"))
    if not found:
        return None
    s = json.loads(found[0].read_text(encoding="utf-8"))
    ok = s.get("smoke_test") == SMOKE_TEST and s.get("dev_sizes") == DEV_SIZES and s.get("dev_list") == meta["dev_list"]
    return s if ok else None

table = []
for ck in checkpoints(OUT):
    step = int(ck.name.split("-")[1])
    s = saved_scores(ck.name)
    if s:
        print(f"{ck.name}: dùng lại điểm đã chấm")
        sets, recs = s["sets"], s["recs"]
    else:
        load_adapter(ck)
        sets, recs, secs = {}, {}, {}
        for name, rows in DEV.items():
            if not rows:
                continue
            raws, secs[name] = predict(rows, f"{ck.name}/{name}")
            recs[name] = records(rows, raws)
            sets[name] = SC.summarize_scores(recs[name])
    d = CK_RESULTS / ck.name
    d.mkdir(parents=True, exist_ok=True)
    (d / "scores.json").write_text(json.dumps({
        "checkpoint": ck.name, "step": step, "train_loss": loss_at.get(step), "sets": sets, "recs": recs,
        "smoke_test": SMOKE_TEST, "dev_sizes": DEV_SIZES, "dev_list": meta["dev_list"]}, ensure_ascii=False, indent=1),
        encoding="utf-8")
    a = ADAPTERS / ck.name
    a.mkdir(parents=True, exist_ok=True)
    for f in ("adapter_model.safetensors", "adapter_config.json"):
        shutil.copy2(ck / f, a / f)
    (a / "sha256.txt").write_text(sha256_file(a / "adapter_model.safetensors") + "  adapter_model.safetensors\\n")
    empty = {"n": 0, "json": None, "value": None, "plates": None, "invented": None}
    table.append({"name": ck.name, "step": step, "real": sets.get("real", empty), "synth": sets.get("synth", empty)})
    r, y = table[-1]["real"], table[-1]["synth"]
    print(f"{ck.name}: thật: số {r['value']} | biển phụ {r['plates']} | bịa {r['invented']} | JSON {r['json']} || "
          f"tổng hợp: số {y['value']} | biển phụ {y['plates']} | bịa {y['invented']} | JSON {y['json']} | đã lưu {d} và {a}")

assert table, "không có checkpoint nào trong " + str(OUT)
if not VDATA:
    print("Không có dev thật: công thức cần cả hai tập; không chọn checkpoint.")
pick_ = SC.choose(table)                   # công thức chốt trước, trong read_ft_scorer.py (sha256 đã kiểm)
NONE_ELIGIBLE = not pick_["eligible"] or not VDATA
best = None if NONE_ELIGIBLE else pick_["name"]
if NONE_ELIGIBLE:
    print("=" * 80)
    print(f"KHÔNG CHECKPOINT NÀO ĐẠT: cần bịa biển phụ trên biển thật dev <= {SC.INVENT_CAP:.0%} và JSON >= {SC.JSON_FLOOR:.0%} "
          "trên cả hai tập. Không nới điều kiện, không có best_adapter/. Điểm và adapter của cả 3 checkpoint ở", RESULTS)
    print("Checkpoint ít bịa nhất (chỉ để báo, không phải lựa chọn):", pick_["name"])
    print("=" * 80)
else:
    shutil.copytree(ADAPTERS / best, WORK / ("best_adapter_readft_smoke" if SMOKE_TEST else "best_adapter_readft"), dirs_exist_ok=True)
after = {
    "smoke_test": SMOKE_TEST, "verdict": "không checkpoint nào đạt" if NONE_ELIGIBLE else f"chọn {best}",
    "best_checkpoint": best, "least_inventing_if_none": None if best else pick_["name"],
    "best_adapter_sha256": sha256_file(ADAPTERS / best / "adapter_model.safetensors") if best else None,
    "formula": SC.FORMULA, "invent_cap": SC.INVENT_CAP, "json_floor": SC.JSON_FLOOR,
    "table": [{k: c[k] for k in ("name", "step", "score", "eligible", "real", "synth")} for c in table],
    "dev_sizes": DEV_SIZES, "vlsp_attached": bool(VDATA),
    "train": {"lora_r": LORA_R, "epochs": EPOCHS, "checkpoints": N_CHECKPOINTS, "batch": BATCH, "grad_acc": GRAD_ACC, "lr": LR,
              "samples": len(train_data), "real_train_repeat": REPEAT},
    "note": "dev chose the checkpoint; its dev scores are slightly optimistic. train_dev is used only by the Test 3 rerun",
}
(RESULTS / "after.json").write_text(json.dumps(after, ensure_ascii=False, indent=1), encoding="utf-8")
print(json.dumps(after["table"], ensure_ascii=False, indent=1))
print("Kết luận:", after["verdict"])
"""
    check = """
# ---------- Kiểm tra output: không có ảnh nào (nhất là ảnh VLSP) ----------
shutil.rmtree(WORK / "unsloth_compiled_cache", ignore_errors=True)
files = [p for p in WORK.rglob("*") if p.is_file()]
IMAGE_EXT = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".gif", ".tif", ".tiff"}
images = [str(p) for p in files if p.suffix.lower() in IMAGE_EXT]
vlsp_hashes = {sha256_file(p) for p in VDATA.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXT} if VDATA else set()
same_as_vlsp = [str(p) for p in files if p.stat().st_size < 50 * 2**20 and sha256_file(p) in vlsp_hashes]
check = {"files": len(files), "under_500": len(files) < 500, "image_files": images, "same_bytes_as_vlsp_image": same_as_vlsp,
         "by_folder": dict(Counter(p.relative_to(WORK).parts[0] for p in files).most_common()),
         "gb": round(sum(p.stat().st_size for p in files) / 2**30, 2)}
(RESULTS / "output_check.json").write_text(json.dumps(check, ensure_ascii=False, indent=1), encoding="utf-8")
print(json.dumps(check, ensure_ascii=False, indent=1))
if not check["under_500"] or images or same_as_vlsp:
    print("CẢNH BÁO: output không đạt (>= 500 file hoặc có ảnh). Xem output_check.json trước khi tải hay chia sẻ.")
else:
    print(f"Output đạt. Tải {RESULTS.name}/ (điểm, adapter của cả 3 checkpoint, train_run.json, after.json) về máy.")
"""
    cells = [_md(header), _code(config), _code(install), _code(data), _md("### Hàm dùng chung"), _code(helpers),
             _md("## Bước 0: so cỡ ảnh (chưa nạp model)"), _code(step0), _md("## Nạp model gốc (fp16, LoRA 16-bit)"),
             _code(load_model), _code(probe), _code(collator_check), _code(predict),
             _md("## Train LoRA mới (smoke test trước)"), _code(peft), _code(trainer), _code(train_run),
             _md("## Chấm từng checkpoint, chọn theo công thức chốt trước (không nới điều kiện)"), _code(evaluate),
             _md("### Kiểm tra output"), _code(check)]
    nb = json.loads(R2.read_text(encoding="utf-8"))
    return {"cells": cells, "metadata": nb.get("metadata", {}), "nbformat": 4, "nbformat_minor": nb.get("nbformat_minor", 5)}


def main() -> None:
    nb = build()
    NOTEBOOK.write_text(json.dumps(nb, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"{NOTEBOOK.relative_to(ROOT)}: {len(nb['cells'])} cells")


if __name__ == "__main__":
    main()
