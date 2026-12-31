"""Test 1 again, for round 2 of the Qwen sign-code model (owner, 2026-12-29): Qwen3.5-4B base and the
round-2 adapter (checkpoint-834), both with round 2's question (82 codes and OTHER), on exactly the 105
VLSP train_dev crops already in data/external/kaggle_vlsp_test1.zip. The owner allowed uploading that
zip again (Private, deleted after the run). The zip is not rebuilt: `check-zip` checks it is the one
round 1 ran on.

    python eval/vlsp_signcode_test1_r2.py check-zip     # zip unchanged, crops = local crops, no VLSP file
    python eval/vlsp_signcode_test1_r2.py notebook      # finetune/kaggle_vlsp_test1_r2.ipynb
    python eval/vlsp_signcode_test1_r2.py report --predictions <predictions.jsonl from Kaggle>

The report has three groups, by round 2's code list: the 46 boxes of the 55 codes (against round 1's
44/46), the boxes of the 27 new codes, and the rest (right answer OTHER), with R.306, R.420 and P.131c
box by box. Test 1 never chooses a checkpoint or changes data: the adapter is the one the fixed rule
chose on Roboflow dev, and nothing here feeds back into training.

The round-2 adapter's sha256 comes from models/qwen35_4b_signcode_v2_lora.yaml (finetune/qwen2_results.py
check --write); until that manifest exists the notebook is written with no sha256 and stops in its first
cell. No VLSP question is read.
"""

from __future__ import annotations

import argparse
import hashlib
import html
import json
import re
import sys
import zipfile
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from eval import vlsp_signcode_test1 as T1  # noqa: E402  round 1's Test 1, unchanged

ZIP = T1.ZIP
INDEX = T1.RUN / "index.json"         # the packed index, kept locally by round 1's pack
META2 = ROOT / "data/external/qwen2_data/meta.json"
MANIFEST2 = ROOT / "models/qwen35_4b_signcode_v2_lora.yaml"
ROUND1_SUMMARY = ROOT / "docs/finetune/stage1_signcode/vlsp_test1.json"
ROUND1_PREDICTIONS = T1.RUN / "kaggle" / "predictions.jsonl"   # round 1's stored Kaggle answers
RUN = ROOT / "eval/runs/vlsp_signcode_test1_r2"
SUMMARY = ROOT / "docs/finetune/stage1b_signcode_v2/vlsp_test1_r2.json"
NOTEBOOK = ROOT / "finetune/kaggle_vlsp_test1_r2.ipynb"
NOTEBOOK_R1 = ROOT / "finetune/kaggle_vlsp_test1.ipynb"
VARIANTS = ("base", "v2")
CHECKPOINT = "checkpoint-834"
N_BOXES = 105
ADAPTER_TENSORS = 688
OTHER = "OTHER"
WATCH = ("R.306", "R.420", "P.131c", "P.127")   # the owner asked for these box by box
GROUPS = ("r55", "new", "other")
GROUP_NAMES = {"r55": "thuộc 55 mã cũ", "new": "thuộc 27 mã mới", "other": "còn lại (đáp án đúng là OTHER)"}


# ------------------------------------------------------------------ round 2's labels
def load_meta2(path: Path = META2) -> dict:
    m = json.loads(path.read_text(encoding="utf-8"))
    assert m.get("round") == 2 and len(m["codes"]) == 82 and m["other_label"] == OTHER
    return m


def group(code: str, codes55: set[str], codes82: set[str]) -> str:
    """r55 | new | other: which round-2 group a box's true code falls in."""
    if code in codes55:
        return "r55"
    if code in codes82:
        return "new"
    return "other"


def target(code: str, codes82: set[str]) -> str:
    """The right round-2 answer: the code itself if listed, else OTHER."""
    return code if code in codes82 else OTHER


def make_parser(codes: list[str]):
    """Round 2's parse() (kaggle_qwen2_signcode.ipynb): the first listed label in the reply, a code or
    OTHER (outside <think>), or None."""
    code_re = re.compile(r"(?i)(?<![A-Za-z])(DP|[PRWIS])\s*\.?\s*(\d{3})([a-z]?)(?![A-Za-z0-9])")
    other_re = re.compile(r"(?i)(?<![A-Za-z])OTHER(?![A-Za-z])")
    by_lower = {c.lower(): c for c in codes}

    def parse(text: str):
        text = re.sub(r"(?s)<think>.*?</think>", "", text).split("</think>")[-1]
        hits = []
        for m in code_re.finditer(text):
            c = f"{m.group(1)}.{m.group(2)}{m.group(3)}".lower()
            if c in by_lower:
                hits.append((m.start(), by_lower[c]))
                break
        m = other_re.search(text)
        if m:
            hits.append((m.start(), OTHER))
        return min(hits)[1] if hits else None
    return parse


# ------------------------------------------------------------------ the zip
def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def check_zip(zip_path: Path = ZIP, index_path: Path = INDEX, vlsp: set[str] | None = None) -> dict:
    """The zip holds the packed index (byte for byte the local copy's content) and its 105 crops, each
    equal to the local crop; round 1's own check (no other member, no VLSP file) passes again."""
    local = json.loads(index_path.read_text(encoding="utf-8"))
    with zipfile.ZipFile(zip_path) as z:
        packed = json.loads(z.read("index.json"))
        members = set(z.namelist())
    problems = []
    if packed != local:
        problems.append("index.json in the zip differs from eval/runs/vlsp_signcode_test1/index.json")
    if len(packed["boxes"]) != N_BOXES:
        problems.append(f"{len(packed['boxes'])} boxes, expected {N_BOXES}")
    if members != {"index.json", *(b["crop"] for b in packed["boxes"])}:
        problems.append("the zip holds other members than index.json and its crops")
    if problems:
        raise SystemExit("zip check failed: " + "; ".join(problems))
    out = {"zip": str(zip_path.relative_to(ROOT)), "sha256": sha256_file(zip_path),
           "size_bytes": zip_path.stat().st_size, "boxes": len(packed["boxes"]),
           "labels_sha256": packed["labels"]["sha256"], "packed": packed["packed"]}
    if vlsp is not None:
        out["round1_check"] = T1.check_pack(zip_path, T1.RUN / "crops", vlsp)
    return out


def groups_of_index(index: dict, meta2: dict) -> dict:
    c55, c82 = set(meta2["codes_55"]), set(meta2["codes"])
    g = Counter(group(b["code"], c55, c82) for b in index["boxes"])
    new = Counter(b["code"] for b in index["boxes"] if group(b["code"], c55, c82) == "new")
    dropped = [b["id"] for b in index["boxes"] if b["code"] in meta2["dropped"]]
    return {"counts": dict(g), "new_codes": dict(new.most_common()), "dropped_code_boxes": dropped}


def cmd_check_zip(args) -> dict:
    from finetune.build_crop_sft import vlsp_hashes
    out = check_zip(vlsp=vlsp_hashes() if args.vlsp else None)
    index = json.loads(INDEX.read_text(encoding="utf-8"))
    out["groups"] = groups_of_index(index, load_meta2())
    now = T1.labels_fingerprint()
    out["labels_now_same_as_packed"] = now["sha256"] == index["labels"]["sha256"]
    out["label_changes"] = T1.label_changes(index, set(load_meta2()["codes_55"]))
    print(json.dumps(out, ensure_ascii=False, indent=1))
    return out


# ------------------------------------------------------------------ the notebook
def adapter_sha_from_manifest(path: Path = MANIFEST2) -> str | None:
    if not path.is_file():
        return None
    m = re.search(r"adapter_model\.safetensors: \{sha256: ([0-9a-f]{64})", path.read_text(encoding="utf-8"))
    return m.group(1) if m else None


def _md(src: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": src.strip("\n").splitlines(keepends=True)}


def _code(src: str) -> dict:
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
            "source": src.strip("\n").splitlines(keepends=True)}


def notebook(meta2: dict, adapter_sha: str | None, r1_notebook: dict) -> dict:
    """Round 1's Test 1 notebook with round 2's question, parse and adapter. Install, model loading
    and the size check are round 1's cells, unchanged."""
    r1 = ["".join(c["source"]) for c in r1_notebook["cells"]]
    install, load_model, size_check, attach = r1[2], r1[5], r1[6], r1[8]
    assert "PINS = [" in install and "FastVisionModel.from_pretrained" in load_model
    assert "lệch:" in size_check and "set_peft_model_state_dict" in attach
    attach = attach.replace("nạp trọng số best_adapter", "nạp trọng số adapter lần 2")
    q_sha = hashlib.sha256(meta2["question"].encode("utf-8")).hexdigest()
    header = f"""
# Test 1 lần 2: mã biển trên khung VLSP train_dev (Qwen gốc và adapter lần 2)

Chạy Qwen3.5-4B gốc (`unsloth/Qwen3.5-4B`, revision đã ghim) và adapter lần 2 ({CHECKPOINT}, chọn trên dev Roboflow theo quy tắc
chốt trước) trên đúng 105 ảnh cắt của `kaggle_vlsp_test1.zip`, **cả hai với câu hỏi lần 2** (82 mã và OTHER). Đổi cỡ ảnh,
greedy, tắt thinking, `max_new_tokens` 12 như lần 1; `parse()` của lần 2 (một mã hoặc OTHER).

**Input (2 cái, xem `finetune/KAGGLE_VLSP_TEST1.md`, mục "Lần 2"):**
1. dataset private chứa `kaggle_vlsp_test1.zip`: `index.json` + `crops/` (chỉ ảnh cắt; xoá sau khi chạy);
2. adapter lần 2: output của notebook train lần 2 (thư mục `best_adapter/` hoặc `outputs2/{CHECKPOINT}/`), hoặc một dataset
   private chứa `models/qwen35_4b_signcode_v2_lora/`. Notebook tự tìm file adapter có đúng sha256 trong manifest.

Câu hỏi lần 2 nằm sẵn trong notebook (sha256 `{q_sha[:12]}…`), nên không cần gắn dataset train.

**Output:** `results_r2/predictions.jsonl` (id khung, khóa khung, bản, câu trả lời thô, nhãn parse được) và `results_r2/run.json`.
Notebook không in ảnh hay đường dẫn ảnh, và không ghi ảnh nào ra output. Kết quả Test 1 không dùng để chọn checkpoint hay sửa dữ liệu.
"""
    config = f"""
# ---------- Cấu hình ----------
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
os.environ["UNSLOTH_RETURN_LOGITS"] = "0"
from pathlib import Path
import json

MODEL_ID = "unsloth/Qwen3.5-4B"
MODEL_REVISION = "3764fa359b9082ea5a1e4a5e3ac3aaf6e9671636"
IMG_SIDE = 256          # như notebook train
MAX_NEW_TOKENS = 12
LORA_R = 16             # như notebook train lần 2 (r = alpha = 16, dropout 0)
ADAPTER_SHA256 = {json.dumps(adapter_sha or "")}   # models/qwen35_4b_signcode_v2_lora.yaml ({CHECKPOINT})
ADAPTER_TENSORS = {ADAPTER_TENSORS}   # 496 language + 192 vision
N_BOXES = {N_BOXES}
QUESTION_SHA256 = "{q_sha}"
assert ADAPTER_SHA256, "Chưa có sha256 của adapter lần 2: trên máy chạy finetune/qwen2_results.py check --write, rồi eval/vlsp_signcode_test1_r2.py notebook"

# Câu hỏi và danh sách mã của lần 2 (data/external/qwen2_data/meta.json)
QUESTION = {json.dumps(meta2["question"], ensure_ascii=False)}
CODES = {json.dumps(meta2["codes"], ensure_ascii=False)}
OTHER = "{OTHER}"

WORK = Path("/kaggle/working")
RESULTS = WORK / "results_r2"
RESULTS.mkdir(parents=True, exist_ok=True)
PRED = RESULTS / "predictions.jsonl"
"""
    inputs = """
# ---------- Input: ảnh cắt + chỉ mục, adapter lần 2 ----------
import re, time, hashlib
from collections import Counter

def one(paths, what):
    paths = sorted(set(paths))
    assert len(paths) == 1, f"cần đúng một {what}, thấy {len(paths)}"
    return paths[0]

def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()

INP = Path("/kaggle/input")
DATA = one([p.parent for p in INP.rglob("index.json") if (p.parent / "crops").is_dir()], "dataset ảnh cắt VLSP (index.json + crops/)")
# mọi file adapter đã gắn; lấy một file có đúng sha256 (các bản sao giống hệt nhau đều được)
candidates = sorted(INP.rglob("adapter_model.safetensors"))
matching = [p for p in candidates if sha256_file(p) == ADAPTER_SHA256]
assert matching, f"không file adapter nào trong {len(candidates)} file có sha256 {ADAPTER_SHA256[:12]}… (xem manifest lần 2)"
ADAPTER = matching[0].parent

index = json.loads((DATA / "index.json").read_text(encoding="utf-8"))
BOXES = index["boxes"]
assert hashlib.sha256(QUESTION.encode("utf-8")).hexdigest() == QUESTION_SHA256, "câu hỏi lần 2 bị sửa"
assert len(CODES) == 82 and OTHER not in CODES
assert len(BOXES) == N_BOXES and len({b["key"] for b in BOXES}) == N_BOXES
assert all((DATA / b["crop"]).is_file() for b in BOXES), "thiếu ảnh cắt"
print("khung:", index["counts"], "| nhãn sha256:", index["labels"]["sha256"][:12], "| mã:", len(CODES), "+ OTHER",
      f"| adapter khớp sha256 ({len(matching)}/{len(candidates)} file)")
"""
    helpers = """
# ---------- Đổi cỡ ảnh, câu hỏi, parse: y như notebook train lần 2 ----------
from PIL import Image

def target_size(w, h):
    s = IMG_SIDE / max(w, h)
    th, tw = hf_smart_resize(max(1, round(h * s)), max(1, round(w * s)),
                             factor=FACTOR, min_pixels=MIN_PIXELS, max_pixels=MAX_PIXELS)
    return tw, th

def load_image(rel):
    \"\"\"Hàm đổi cỡ DUY NHẤT (như notebook train).\"\"\"
    img = Image.open(DATA / rel).convert("RGB")
    return img.resize(target_size(*img.size), Image.BICUBIC)

def model_pixels(batch):
    key = next((k for k in batch if "grid_thw" in k), None)
    assert key, f"không thấy image_grid_thw trong {list(batch)}"
    return [(int(h) * PATCH, int(w) * PATCH) for _, h, w in batch[key].tolist()]

def user_messages():
    \"\"\"Lượt hỏi như các dòng jsonl lúc train: [ảnh, câu hỏi], ảnh thay bằng chỗ giữ chỗ.\"\"\"
    return [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": QUESTION}]}]

def prompt_text():
    return tokenizer.apply_chat_template(user_messages(), add_generation_prompt=True, enable_thinking=False)

CODE_RE = re.compile(r"(?i)(?<![A-Za-z])(DP|[PRWIS])\\s*\\.?\\s*(\\d{3})([a-z]?)(?![A-Za-z0-9])")
OTHER_RE = re.compile(r"(?i)(?<![A-Za-z])OTHER(?![A-Za-z])")
BY_LOWER = {c.lower(): c for c in CODES}

def parse(text):
    \"\"\"Nhãn đầu tiên trong danh sách (một mã hoặc OTHER) xuất hiện trong câu trả lời (bỏ phần <think>), hoặc None.\"\"\"
    text = re.sub(r"(?s)<think>.*?</think>", "", text).split("</think>")[-1]
    hits = []
    for m in CODE_RE.finditer(text):
        c = f"{m.group(1)}.{m.group(2)}{m.group(3)}".lower()
        if c in BY_LOWER:
            hits.append((m.start(), BY_LOWER[c]))
            break
    m = OTHER_RE.search(text)
    if m:
        hits.append((m.start(), OTHER))
    return min(hits)[1] if hits else None

assert parse("P.103a") == "P.103a" and parse("<think>x</think>\\nMã: w207c.") == "W.207c"
assert parse("OTHER") == OTHER and parse("other, không phải P.102") == OTHER and parse("P.102 (không phải OTHER)") == "P.102"
assert parse("không rõ") is None and parse("P.999") is None and parse("BROTHER") is None
"""
    run_cell = """
# ---------- Chạy và ghi predictions.jsonl (ghi từng dòng; chạy lại thì bỏ qua khung đã có) ----------
def done(variant):
    if not PRED.exists():
        return set()
    out = set()
    for line in PRED.read_text(encoding="utf-8").splitlines():
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue
        if r["variant"] == variant:
            out.add(r["key"])
    return out

@torch.inference_mode()
def predict(variant):
    FastVisionModel.for_inference(model)
    skip, secs = done(variant), []
    with PRED.open("a", encoding="utf-8") as f:
        for i, b in enumerate(BOXES):
            if b["key"] in skip:
                continue
            t0 = time.perf_counter()
            inputs = tokenizer(load_image(b["crop"]), PROMPT, add_special_tokens=False, return_tensors="pt").to("cuda")
            out = model.generate(**inputs, max_new_tokens=MAX_NEW_TOKENS, do_sample=False, use_cache=True)
            raw = tokenizer.decode(out[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()
            secs.append(time.perf_counter() - t0)
            f.write(json.dumps({"id": b["id"], "key": b["key"], "variant": variant, "raw": raw, "pred": parse(raw)},
                               ensure_ascii=False) + "\\n")
            f.flush()
            if (i + 1) % 25 == 0:
                print(f"{variant}: {i + 1}/{len(BOXES)}")
    print(f"{variant}: xong {len(BOXES)} khung, chạy mới {len(secs)}, "
          f"{(sum(secs) / max(1, len(secs))):.2f} s/khung")
    return secs

def score(variant):
    \"\"\"Chỉ đếm, để biết notebook chạy đúng; báo cáo đầy đủ làm trên máy.\"\"\"
    preds = {}
    for line in PRED.read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        if r["variant"] == variant:
            preds[r["key"]] = r["pred"]
    want = lambda b: b["code"] if b["code"] in BY_LOWER.values() else OTHER
    right = sum(preds[b["key"]] == want(b) for b in BOXES)
    unparsed = sum(preds[b["key"]] is None for b in BOXES)
    print(f"{variant}: đúng {right}/{len(BOXES)} (theo danh sách lần 2) | không parse được {unparsed}")
    return {"right": right, "boxes": len(BOXES), "unparsed": unparsed}

torch.cuda.reset_peak_memory_stats()
base_secs = predict("base")
base_score = score("base")
"""
    finish = f"""
v2_secs = predict("v2")
v2_score = score("v2")

import importlib.metadata as md
run = {{"model": MODEL_ID, "revision": MODEL_REVISION, "adapter": "{CHECKPOINT}", "adapter_sha256": ADAPTER_SHA256,
       "weight_dtype": WEIGHT_DTYPE, "img_side": IMG_SIDE, "max_new_tokens": MAX_NEW_TOKENS, "decoding": "greedy",
       "enable_thinking": False, "padding_side": tokenizer.tokenizer.padding_side, "prompt_tokens": int(PROMPT_TOKENS),
       "labels_sha256": index["labels"]["sha256"], "question_sha256": QUESTION_SHA256, "question": "round 2 (82 codes + OTHER)",
       "boxes": len(BOXES), "gpu": GPU.name, "peak_vram_gb": round(torch.cuda.max_memory_reserved() / 2**30, 2),
       "seconds_per_box": {{"base": round(sum(base_secs) / max(1, len(base_secs)), 3),
                           "v2": round(sum(v2_secs) / max(1, len(v2_secs)), 3)}},
       "quick_score": {{"base": base_score, "v2": v2_score}},
       "versions": {{p: md.version(p) for p in ["torch", "transformers", "unsloth", "unsloth_zoo", "peft", "accelerate"]}}}}
(RESULTS / "run.json").write_text(json.dumps(run, indent=1), encoding="utf-8")
n = sum(1 for _ in PRED.read_text(encoding="utf-8").splitlines())
assert n == 2 * N_BOXES, f"predictions.jsonl có {{n}} dòng, cần {{2 * N_BOXES}}"

# output: không có ảnh nào
import shutil
shutil.rmtree(WORK / "unsloth_compiled_cache", ignore_errors=True)
files = [p for p in WORK.rglob("*") if p.is_file()]
images = [p for p in files if p.suffix.lower() in {{".jpg", ".jpeg", ".png", ".webp", ".bmp", ".gif", ".tif", ".tiff"}}]
print("output:", len(files), "file, ảnh:", len(images))
assert not images, "output có file ảnh: xoá trước khi tải về"
print("Xong. Tải results_r2/predictions.jsonl và results_r2/run.json về máy (tab Output).")
"""
    cells = [_md(header), _code(config), _code(install), _code(inputs), _code(helpers), _code(load_model),
             _code(size_check), _code(run_cell), _code(attach), _code(finish)]
    return {"cells": cells, "metadata": r1_notebook.get("metadata", {}), "nbformat": 4,
            "nbformat_minor": r1_notebook.get("nbformat_minor", 5)}


def cmd_notebook(args) -> Path:
    sha = adapter_sha_from_manifest()
    nb = notebook(load_meta2(), sha, json.loads(NOTEBOOK_R1.read_text(encoding="utf-8")))
    NOTEBOOK.write_text(json.dumps(nb, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"{NOTEBOOK.relative_to(ROOT)}: {len(nb['cells'])} cells; adapter sha256 "
          + (f"{sha[:12]}… from {MANIFEST2.name}" if sha else f"NOT SET ({MANIFEST2.name} missing): the notebook stops in its first cell"))
    return NOTEBOOK


# ------------------------------------------------------------------ report
def read_predictions(path: Path) -> dict[str, dict[str, dict]]:
    out = {v: {} for v in VARIANTS}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            if r["variant"] not in out:
                raise SystemExit(f"unknown variant {r['variant']!r}")
            if r["key"] in out[r["variant"]]:
                raise SystemExit(f"{r['variant']} {r['id']}: two predictions")
            out[r["variant"]][r["key"]] = r
    return out


def check_predictions(index: dict, preds: dict, meta2: dict) -> dict:
    """Exactly one prediction per box and variant (read_predictions already refuses a key twice), no
    unknown key, and Kaggle's parse equals the local one. Returns the counts."""
    parse = make_parser(meta2["codes"])
    keys = {b["key"] for b in index["boxes"]}
    for v in VARIANTS:
        missing = [b["id"] for b in index["boxes"] if b["key"] not in preds[v]]
        extra = set(preds[v]) - keys
        if missing or extra:
            raise SystemExit(f"{v}: {len(missing)} boxes without a prediction, {len(extra)} unknown keys")
        for b in index["boxes"]:
            r = preds[v][b["key"]]
            if r["id"] != b["id"]:
                raise SystemExit(f"{v} {b['key']}: id {r['id']!r}, expected {b['id']!r}")
            if parse(r["raw"]) != r["pred"]:
                raise SystemExit(f"{v} {b['id']}: Kaggle parsed {r['pred']!r}, here {parse(r['raw'])!r}")
    return {"lines": sum(len(preds[v]) for v in VARIANTS), **{v: len(preds[v]) for v in VARIANTS},
            "duplicates": 0, "missing": 0, "unknown_keys": 0}


def round1_predictions(path: Path, index: dict, codes55: list[str], round1_summary: dict | None) -> dict[str, str | None]:
    """Round 1's fine-tune answers (checkpoint-528, the 55-code question), parsed again from the stored raw
    replies with round 1's parse(), and checked against the stored pred and round 1's summary."""
    preds = T1.read_predictions(path)["finetune"]
    parse = T1.make_parser(codes55)
    out = {}
    for b in index["boxes"]:
        if b["key"] not in preds:
            raise SystemExit(f"round 1: no prediction for {b['id']}")
        r = preds[b["key"]]
        if parse(r["raw"]) != r["pred"]:
            raise SystemExit(f"round 1 {b['id']}: stored {r['pred']!r}, parsed again {parse(r['raw'])!r}")
        out[b["key"]] = r["pred"]
    if round1_summary:
        rec = {x["id"]: x["finetune"] for x in round1_summary["records"]}
        bad = [b["id"] for b in index["boxes"] if rec.get(b["id"]) != out[b["key"]]]
        if bad:
            raise SystemExit(f"round 1 predictions differ from vlsp_test1.json on {bad[:3]}")
    return out


COLS = ("base", "r1", "v2")
COL_NAMES = {"base": "Qwen gốc", "r1": "lần 1", "v2": "lần 2"}


def danger(code: str, pred, codes82: set[str]) -> str | None:
    """Why a wrong round-2 answer is dangerous, or None: a sign read as ANOTHER code (not OTHER, not
    unparsed) makes the system apply that code's rule."""
    want = target(code, codes82)
    if pred == want or pred is None or pred == OTHER:
        return None
    return "biển lạ đọc thành mã" if want == OTHER else "đọc nhầm mã"


def summarize(index: dict, preds: dict, meta2: dict, r1: dict[str, str | None] | None) -> dict:
    """preds: base and v2 from Kaggle; r1: round 1's answers by key (another question: 55 codes, no OTHER)."""
    codes, c55, c82 = meta2["codes"], set(meta2["codes_55"]), set(meta2["codes"])
    check_predictions(index, preds, meta2)
    boxes = index["boxes"]
    cols = [c for c in COLS if c != "r1" or r1 is not None]

    def p(c, b):
        return r1[b["key"]] if c == "r1" else preds[c][b["key"]]["pred"]

    out = {}
    for g in GROUPS:
        bs = [b for b in boxes if group(b["code"], c55, c82) == g]
        part = {"n": len(bs), "small": sum(b["small"] for b in bs)}
        for c in cols:
            right = [p(c, b) == target(b["code"], c82) for b in bs]
            part[c] = {"right": T1.acc(right),
                       "right_without_small": T1.acc(ok for ok, b in zip(right, bs) if not b["small"]),
                       "called_other": sum(p(c, b) == OTHER for b in bs),
                       "unparsed": sum(p(c, b) is None for b in bs),
                       "read_as_another_code": sum(p(c, b) not in (None, OTHER, target(b["code"], c82)) for b in bs),
                       "wrong": dict(Counter(f"{b['code']} -> {p(c, b)}" for b in bs
                                             if p(c, b) != target(b["code"], c82)).most_common())}
            if g != "other":
                part[c]["family"] = T1.acc(T1.family(p(c, b)) == T1.family(b["code"]) for b in bs)
        if g in ("r55", "new"):
            part["per_code"] = {code: {"n": sum(b["code"] == code for b in bs),
                                       **{c: sum(p(c, b) == code for b in bs if b["code"] == code) for c in cols}}
                                for code in sorted({b["code"] for b in bs}, key=codes.index)}
        if g == "other":
            part["by_kind"] = {k: {"n": sum(T1.kind(b["code"]) == k for b in bs),
                                   **{c: sum(p(c, b) == OTHER for b in bs if T1.kind(b["code"]) == k) for c in cols}}
                               for k in ("guide", "lane", "other")}
        out[g] = part
    watch = {code: [{"id": b["id"], "code": b["code"], "small": b["small"], **{c: p(c, b) for c in cols}}
                    for b in boxes if b["code"] == code] for code in WATCH}
    wrong_v2 = [{"id": b["id"], "code": b["code"], "target": target(b["code"], c82), "group": group(b["code"], c55, c82),
                 "small": b["small"], **{c: p(c, b) for c in cols}, "danger": danger(b["code"], p("v2", b), c82)}
                for b in boxes if p("v2", b) != target(b["code"], c82)]
    return {"columns": cols, "groups": out, "watch": watch, "wrong_v2": wrong_v2,
            "records": [{"id": b["id"], "code": b["code"], "group": group(b["code"], c55, c82), "small": b["small"],
                         "target": target(b["code"], c82), **{c: p(c, b) for c in cols}} for b in boxes]}


def markdown(s: dict, run: dict, checked: dict | None = None) -> str:
    g, cols = s["groups"], s["columns"]
    head = "| | " + " | ".join(COL_NAMES[c] for c in cols) + " |"
    rule = "|---|" + "---|" * len(cols)
    out = ["# Test 1 lần 2: mã biển trên khung VLSP train_dev (105 khung)", "",
           f"- **Qwen gốc** và **lần 2** ({CHECKPOINT}) trả lời câu hỏi lần 2 (82 mã và OTHER), chạy trên Kaggle 2026-12-29.",
           "- **Lần 1** (checkpoint-528) tính lại từ dự đoán đã lưu của Test 1 lần 1 (2026-12-23). Lần 1 dùng **câu hỏi khác: "
           "chỉ 55 mã, không có OTHER**, nên không thể trả đúng mã mới hay OTHER; cột này chỉ để so, chấm theo đáp án lần 2.",
           "- Không dùng kết quả này để chọn checkpoint hay sửa dữ liệu.", ""]
    if checked:
        out += [f"Dự đoán: {checked['lines']} dòng ({checked['base']} gốc, {checked['v2']} lần 2), không thiếu, không trùng, "
                "không khóa lạ; parse trên Kaggle khớp parse trên máy.", ""]
    total = {c: sum(g[k][c]["right"]["correct"] for k in GROUPS) for c in cols}
    out += ["## Tổng (theo đáp án lần 2)", "", head, rule,
            "| đúng / 105 | " + " | ".join(str(total[c]) for c in cols) + " |",
            "| đọc thành một mã khác | " + " | ".join(str(sum(g[k][c]["read_as_another_code"] for k in GROUPS)) for c in cols) + " |", ""]
    for k in GROUPS:
        part = g[k]
        out += [f"## {part['n']} khung {GROUP_NAMES[k]} ({part['small']} khung nhỏ < 32 px)", "", head, rule,
                "| đúng | " + " | ".join(T1.pct(part[c]["right"]) for c in cols) + " |",
                "| đúng, bỏ khung nhỏ | " + " | ".join(T1.pct(part[c]["right_without_small"]) for c in cols) + " |"]
        if "family" in part[cols[-1]]:
            out.append("| cùng họ mã | " + " | ".join(T1.pct(part[c]["family"]) for c in cols) + " |")
        out += ["| trả OTHER | " + " | ".join(str(part[c]["called_other"]) for c in cols) + " |",
                "| không ra mã nào trong danh sách | " + " | ".join(str(part[c]["unparsed"]) for c in cols) + " |",
                "| đọc thành một mã khác | " + " | ".join(str(part[c]["read_as_another_code"]) for c in cols) + " |"]
        if "per_code" in part:
            out += ["", "| mã | khung | " + " | ".join(COL_NAMES[c] + " đúng" for c in cols) + " |", "|---|---|" + "---|" * len(cols)]
            out += [f"| {code} | {v['n']} | " + " | ".join(str(v[c]) for c in cols) + " |" for code, v in part["per_code"].items()]
        if "by_kind" in part:
            out += ["", "| loại | khung | " + " | ".join(COL_NAMES[c] + " trả OTHER" for c in cols) + " |", "|---|---|" + "---|" * len(cols)]
            out += [f"| {kk} | {v['n']} | " + " | ".join(str(v[c]) for c in cols) + " |" for kk, v in part["by_kind"].items()]
        out.append("")
    out += ["## Từng khung: " + ", ".join(WATCH), "",
            "| mã đúng | khung | nhỏ | " + " | ".join(COL_NAMES[c] for c in cols) + " |", "|---|---|---|" + "---|" * len(cols)]
    for code, rows in s["watch"].items():
        out += [f"| {code} | {r['id']} | {'có' if r['small'] else ''} | " + " | ".join(str(r[c]) for c in cols) + " |" for r in rows]
    wv = s["wrong_v2"]
    out += ["", f"## {len(wv)} khung lần 2 sai ({sum(bool(w['danger']) for w in wv)} nguy hiểm)", "",
            "Nguy hiểm: lần 2 đọc thành một mã khác (biển lạ không thành OTHER, hoặc mã bị đọc nhầm), nên hệ thống sẽ áp luật "
            "của mã sai. Trả OTHER cho một mã có trong danh sách thì không nguy hiểm: biển bị bỏ qua.", "",
            "| khung | mã đúng | đáp án lần 2 | nhóm | nhỏ | " + " | ".join(COL_NAMES[c] for c in cols) + " | nguy hiểm |",
            "|---|---|---|---|---|" + "---|" * len(cols) + "---|"]
    out += [f"| {w['id']} | {w['code']} | {w['target']} | {w['group']} | {'có' if w['small'] else ''} | "
            + " | ".join(str(w[c]) for c in cols) + f" | {'**' + w['danger'] + '**' if w['danger'] else ''} |" for w in wv]
    out += ["", f"Chạy: {run.get('gpu')}, {run.get('seconds_per_box')} s/khung, VRAM cao nhất {run.get('peak_vram_gb')} GB, "
            f"{run.get('prompt_tokens')} token câu hỏi."]
    return "\n".join(out) + "\n"


def write_page(index: dict, preds: dict, meta2: dict) -> None:
    """eval/runs/vlsp_signcode_test1_r2/boxes.html: every crop with its label and both replies (local only;
    the crops are round 1's local copies)."""
    c55, c82 = set(meta2["codes_55"]), set(meta2["codes"])
    cells = []
    for g in GROUPS:
        cells.append(f"<h2>{html.escape(GROUP_NAMES[g])}</h2><div>")
        for b in index["boxes"]:
            if group(b["code"], c55, c82) != g:
                continue
            want = target(b["code"], c82)
            spans = []
            for v in VARIANTS:
                r = preds[v][b["key"]]
                spans.append(f'<span class="{"ok" if r["pred"] == want else "bad"}">{v}: {html.escape(str(r["pred"]))} '
                             f'<small>{html.escape(r["raw"])}</small></span>')
            src = (T1.RUN / b["crop"]).relative_to(RUN.parent).as_posix()
            cells.append(f'<figure><img src="../{html.escape(src)}"><figcaption><b>{html.escape(b["id"])}</b> '
                         f'{html.escape(b["code"])} → {html.escape(want)}{" · nhỏ" if b["small"] else ""}<br>'
                         + "<br>".join(spans) + "</figcaption></figure>")
        cells.append("</div>")
    css = ("body{font:14px system-ui;margin:20px}div{display:flex;flex-wrap:wrap;gap:10px}"
           "figure{margin:0;border:1px solid #ccc;padding:6px;width:220px}img{max-width:208px;max-height:160px}"
           ".ok{color:#1a7f37}.bad{color:#b42318}small{color:#666}")
    (RUN / "boxes.html").write_text(f"<!doctype html><meta charset=utf-8><style>{css}</style>"
                                    f"<h1>Test 1 lần 2: {len(index['boxes'])} khung</h1>{''.join(cells)}", encoding="utf-8")


def kaggle_run(path: Path, index: dict, meta2: dict, adapter_sha: str | None) -> dict:
    r = json.loads(path.read_text(encoding="utf-8"))
    checks = {"labels_sha256": index["labels"]["sha256"],
              "question_sha256": hashlib.sha256(meta2["question"].encode("utf-8")).hexdigest(),
              "model": T1.MODEL_ID, "revision": T1.MODEL_REVISION, "img_side": T1.IMG_SIDE,
              "max_new_tokens": T1.MAX_NEW_TOKENS, "decoding": "greedy", "enable_thinking": False,
              "boxes": len(index["boxes"]), "adapter": CHECKPOINT}
    if adapter_sha:
        checks["adapter_sha256"] = adapter_sha
    bad = {k: (r.get(k), v) for k, v in checks.items() if r.get(k) != v}
    if bad:
        raise SystemExit(f"run.json differs from the packed index / setup: {bad}")
    return r


def cmd_report(args) -> dict:
    meta2 = load_meta2()
    index = json.loads(INDEX.read_text(encoding="utf-8"))
    preds = read_predictions(Path(args.predictions))
    run = kaggle_run(Path(args.run_json) if args.run_json else Path(args.predictions).with_name("run.json"),
                     index, meta2, adapter_sha_from_manifest())
    round1 = json.loads(ROUND1_SUMMARY.read_text(encoding="utf-8")) if ROUND1_SUMMARY.is_file() else None
    checked = check_predictions(index, preds, meta2)
    print("predictions:", checked)
    r1 = round1_predictions(Path(args.round1_predictions), index, meta2["codes_55"], round1) \
        if Path(args.round1_predictions).is_file() else None
    s = summarize(index, preds, meta2, r1)
    changes = T1.label_changes(index, set(meta2["codes_55"]))
    now = T1.labels_fingerprint()
    summary = {
        "what": "Test 1, round 2: Qwen3.5-4B base vs the round-2 adapter, both with round 2's question, on the "
                "105 VLSP train_dev crops of Test 1 (Kaggle, one T4). Ids and codes only. Never used to choose a "
                "checkpoint or change data.",
        "setup": {"model": T1.MODEL_ID, "revision": T1.MODEL_REVISION, "adapter": CHECKPOINT,
                  "adapter_sha256": run.get("adapter_sha256"), "question_sha256": run.get("question_sha256"),
                  "img_side": T1.IMG_SIDE, "max_new_tokens": T1.MAX_NEW_TOKENS, "decoding": "greedy",
                  "enable_thinking": False, "notebook": "finetune/kaggle_vlsp_test1_r2.ipynb"},
        "kaggle_run": {k: run[k] for k in T1.RUN_FIELDS if k in run},
        "labels": index["labels"],
        "labels_now": {**now, "same_as_packed": now["sha256"] == index["labels"]["sha256"], **changes},
        "predictions_check": checked,
        "round1_column": "checkpoint-528 with round 1's question (55 codes, no OTHER), from its stored predictions; "
                         "scored against round 2's answers" if r1 else None,
        "groups_counts": {g: s["groups"][g]["n"] for g in GROUPS},
        **s,
    }
    RUN.mkdir(parents=True, exist_ok=True)
    SUMMARY.parent.mkdir(parents=True, exist_ok=True)
    SUMMARY.write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    md = markdown(s, run, checked)
    if not summary["labels_now"]["same_as_packed"]:
        md += f"\nNhãn đã đổi sau khi đóng gói: {changes}. Bảng trên dùng nhãn lúc đóng gói.\n"
    (RUN / "report.md").write_text(md, encoding="utf-8")
    write_page(index, preds, meta2)
    print(md)
    return summary


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("check-zip")
    c.add_argument("--no-vlsp", dest="vlsp", action="store_false", help="skip hashing every VLSP file")
    sub.add_parser("notebook")
    rp = sub.add_parser("report")
    rp.add_argument("--predictions", default=str(RUN / "predictions.jsonl"))
    rp.add_argument("--run-json", default=None)
    rp.add_argument("--round1-predictions", default=str(ROUND1_PREDICTIONS))
    args = ap.parse_args(argv)
    {"check-zip": cmd_check_zip, "notebook": cmd_notebook, "report": cmd_report}[args.cmd](args)


if __name__ == "__main__":
    main()
