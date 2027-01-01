"""Test 3 (direction B, the whole perception; owner, 2026-12-31): YOLO v2 finds the signs on the 60 VLSP
train_dev images at a FIXED confidence of 0.25. Every box gets two crops: the code crop, cut exactly as the
Qwen training crops were cut, and a wider reading crop reaching below the sign (its plates). One Kaggle run
loads Qwen3.5-4B once: the base model (adapter off) reads each reading crop into the JSON of
prompts/direction_b/read_v1 (value, plates, lane rows, guide board, look); then the round-2 sign-code
adapter is attached and names each code crop (82 codes or OTHER). vqa/perception/direction_b.py assembles
the scene of each image from both replies.

    python eval/vlsp_test3.py detect        # WSL, CPU (ultralytics): YOLO v2 on the 60 images -> detections.json
    python eval/vlsp_test3.py pack          # crops + index -> data/external/kaggle_vlsp_test3.zip (checked)
    python eval/vlsp_test3.py notebook      # finetune/kaggle_vlsp_test3.ipynb, from kaggle_vlsp_test1_r2.ipynb
    python eval/vlsp_test3.py report --predictions <predictions.jsonl from Kaggle>

The zip holds the crops and index.json only: per box an opaque id, the image id, the box's pixels and
the two crops' names. No label, no code, no answer, no source image, no question, no law_db file; `pack`
checks that, and that no member equals a VLSP file. The owner allowed uploading it to a Private Kaggle
dataset, deleted after the run (2026-12-31).

The labels (data/annotations/vlsp_boxes_v1/boxes.jsonl, annotator An) are read only by `report`, on this
machine, with Test 2's ground truth and matching (eval/score_detection.py: 109 signs, IoU >= 0.5, greedy by
score; local notices and plate boxes ignored). A sign is right when it is found AND its crop's answer is
the right round-2 answer: its code if the code is one of the 82, OTHER otherwise (an unreadable box or a
box with no code: OTHER). Each content field (value, plates, lane rows, guide board lines, look, kind) is
compared with the labels of the signs found. Nothing here tunes the threshold, the crop or a checkpoint. No VLSP question is read.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import re
import sys
import zipfile
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "eval"))
sys.path.insert(0, str(ROOT / "tools" / "annotate_boxes"))

from eval import vlsp_signcode_test1 as T1      # noqa: E402  the crop rule (prepare_crops.crop_box, JPEG q95)
from eval import vlsp_signcode_test1_r2 as T1R2  # noqa: E402  round 2's question, parse and notebook cells

WEIGHTS = ROOT / "models/yolo/yolo26m_roboflow_sign_v2_best.pt"
WEIGHTS_SHA256 = "c210078a87beae5b09fce0c688ed8a764008b44309ca66e22e28b58ccac6f376"   # models/yolo26m_roboflow_sign_v2.yaml
CONF = 0.25                    # fixed before Test 3 (Test 2's main threshold); never tuned on these results
IMGSZ = 640
RUN = ROOT / "eval/runs/vlsp_test3"
DETECTIONS = RUN / "detections.json"
ZIP = ROOT / "data/external/kaggle_vlsp_test3.zip"
NOTEBOOK = ROOT / "finetune/kaggle_vlsp_test3.ipynb"
NOTEBOOK_R2 = T1R2.NOTEBOOK
SUMMARY = ROOT / "docs/finetune/test3_yolo_qwen/vlsp_test3.json"
VARIANT = "v2"
OTHER = T1R2.OTHER
INDEX_FIELDS = {"what", "detector", "packed", "count", "boxes"}
BOX_FIELDS = ("id", "image_id", "box", "small", "crop", "read_crop")
READ_SIDE_MARGIN = 0.15        # reading crop: the box plus 15% of its width each side,
READ_UP = 0.10                 # 10% of its height above,
READ_DOWN = 1.2                # and 120% of its height below (the plates under it); clipped to the image
READ_IMG_SIDE = 768            # long side the reading crop is resized to on Kaggle (one resize, then smart_resize)
READ_MAX_NEW_TOKENS = 384
SCENES = RUN / "scenes"        # the assembled scenes, model outputs only (local)
# the rerun with the reading adapter (owner, 2026-12-31): same zip and codes, only the reading step changes
SCENES_FT = RUN / "scenes_readft"
SUMMARY_FT = ROOT / "docs/finetune/test3_yolo_qwen/vlsp_test3_readft.json"
NOTEBOOK_FT = ROOT / "finetune/kaggle_vlsp_test3_readft.ipynb"
# perception profile b2 (owner, 2026-12-31): the same stored codes and readings, boxes with a short side under
# 18 px dropped before the code step, guide-board family kept on OTHER boards (direction_b.PROFILES)
SCENES_B2 = RUN / "scenes_b2"
SUMMARY_B2 = ROOT / "docs/finetune/test3_yolo_qwen/vlsp_test3_b2.json"
PREDICTIONS = RUN / "kaggle/predictions.jsonl"
READ_FT_ADAPTER_SHA256 = ""     # fill in after training: after.json's best_adapter_sha256 (models/ manifest)
ADVISORY = {"conduct"}         # catalog effect keys that only advise (W. rows' "reduce speed, observe")


def sha256_file(path: Path) -> str:
    return T1R2.sha256_file(path)


# ------------------------------------------------------------------ 1. detect (WSL)
def cmd_detect(args) -> dict:
    import score_detection as SD
    import server
    if sha256_file(WEIGHTS) != WEIGHTS_SHA256:
        raise SystemExit(f"{WEIGHTS.name}: sha256 differs from the manifest")
    images = sorted(server.dev_images())
    if len(images) != 60:
        raise SystemExit(f"train_dev has {len(images)} images, not 60")
    allowed = set(images)
    paths = {i: server.image_file(i, allowed) for i in images}
    preds = SD.predict(WEIGHTS, paths, IMGSZ)          # conf 0.05, class-agnostic dedupe, as Test 2
    kept = {i: [p for p in preds[i] if p["score"] >= CONF] for i in images}
    out = {"weights": str(WEIGHTS.relative_to(ROOT)), "weights_sha256": WEIGHTS_SHA256, "imgsz": IMGSZ,
           "conf": CONF, "predicted_at": SD.LOW_CONF, "dedupe_iou": SD.DEDUPE_IOU,
           "made": dt.datetime.now().isoformat(timespec="seconds"), "images": images,
           "detections": {i: [{"box": [round(v, 2) for v in p["box"]], "score": round(p["score"], 4)}
                              for p in kept[i]] for i in images}}
    RUN.mkdir(parents=True, exist_ok=True)
    DETECTIONS.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    n = sum(len(v) for v in out["detections"].values())
    print(f"{n} boxes at conf >= {CONF} on {len(images)} images -> {DETECTIONS.relative_to(ROOT)}")
    return out


# ------------------------------------------------------------------ 2. crops and the zip
def rows_of(det: dict) -> list[dict]:
    """One row per detection, image then score order; ids are opaque (d001, d002, ...)."""
    rows = []
    for image_id in det["images"]:
        for p in det["detections"][image_id]:
            x0, y0, x1, y1 = p["box"]
            rows.append({"id": f"d{len(rows) + 1:03d}", "image_id": image_id, "box": [x0, y0, x1, y1],
                         "score": p["score"], "small": min(x1 - x0, y1 - y0) < T1.MIN_SIDE})
    return rows


def crop_name(row: dict) -> str:
    return f"{row['id']}.jpg"


def read_area(box, w: int, h: int) -> tuple[int, int, int, int]:
    x0, y0, x1, y1 = box
    bw, bh = x1 - x0, y1 - y0
    import math
    return (max(0, math.floor(x0 - READ_SIDE_MARGIN * bw)), max(0, math.floor(y0 - READ_UP * bh)),
            min(w, math.ceil(x1 + READ_SIDE_MARGIN * bw)), min(h, math.ceil(y1 + READ_DOWN * bh)))


def cut_crops(rows: list[dict], crops: Path, reads: Path) -> None:
    """The code crop: Test 1's (the box plus 10% each side, prepare_crops.crop_box), clipped, JPEG q95.
    The reading crop: read_area, JPEG q95."""
    from PIL import Image
    import server
    allowed = set(server.dev_images())
    for d in (crops, reads):
        d.mkdir(parents=True, exist_ok=True)
        for old in d.glob("*.jpg"):
            old.unlink()
    by_image: dict[str, list[dict]] = {}
    for r in rows:
        by_image.setdefault(r["image_id"], []).append(r)
    for image_id, rs in by_image.items():
        with Image.open(server.image_file(image_id, allowed)) as im:
            im = im.convert("RGB")
            for r in rs:
                im.crop(T1.crop_area(r["box"], *im.size)).save(crops / crop_name(r), quality=T1.JPEG_QUALITY)
                im.crop(read_area(r["box"], *im.size)).save(reads / crop_name(r), quality=T1.JPEG_QUALITY)


def make_index(rows: list[dict], det: dict) -> dict:
    return {
        "what": "YOLO v2 boxes on VLSP train_dev: code crops cut as the Qwen training crops, and wider reading "
                "crops (Test 3); no label or answer; private Kaggle dataset, deleted after the run",
        "detector": {"weights_sha256": det["weights_sha256"], "conf": det["conf"], "imgsz": det["imgsz"]},
        "packed": dt.date.today().isoformat(),
        "count": len(rows),
        "boxes": [{"id": r["id"], "image_id": r["image_id"], "box": r["box"], "small": r["small"],
                   "crop": f"crops/{crop_name(r)}", "read_crop": f"reads/{crop_name(r)}"} for r in rows],
    }


def check_index(index: dict) -> list[str]:
    """Only the allowed fields, no code or label anywhere."""
    problems = []
    if set(index) != INDEX_FIELDS:
        problems.append(f"index top-level fields: {sorted(index)}")
    if any(set(b) != set(BOX_FIELDS) for b in index["boxes"]):
        problems.append("an index box has other fields")
    if len({b["id"] for b in index["boxes"]}) != len(index["boxes"]) or index["count"] != len(index["boxes"]):
        problems.append("box ids not unique or count wrong")
    text = json.dumps(index)
    if re.search(r"(?<![A-Za-z])(DP|IE|[PRWIS])\.\d{3}", text) or OTHER in text or re.search(r'"code', text):
        problems.append("the index names a sign code")
    return problems


def write_zip(path: Path, index: dict, crops: Path, reads: Path) -> None:
    tmp = path.with_suffix(".zip.tmp")
    with zipfile.ZipFile(tmp, "w") as z:
        info = zipfile.ZipInfo("index.json", T1.ZIP_TIME)
        info.compress_type = zipfile.ZIP_DEFLATED
        z.writestr(info, json.dumps(index, ensure_ascii=False, indent=1))
        for b in index["boxes"]:
            for key, d in (("crop", crops), ("read_crop", reads)):
                info = zipfile.ZipInfo(b[key], T1.ZIP_TIME)
                info.compress_type = zipfile.ZIP_STORED
                z.writestr(info, (d / b[key].split("/", 1)[1]).read_bytes())
    tmp.replace(path)


def check_pack(path: Path, crops: Path, reads: Path, vlsp: set[str] | None) -> dict:
    from PIL import Image
    with zipfile.ZipFile(path) as z:
        index = json.loads(z.read("index.json"))
        names = set(z.namelist())
        problems = check_index(index)
        want = {"index.json", *(b["crop"] for b in index["boxes"]), *(b["read_crop"] for b in index["boxes"])}
        if names != want:
            problems.append("the zip holds other members than index.json and its crops")
        for b in index["boxes"]:
            for key, d, pat in (("crop", crops, r"crops/d\d{3}\.jpg"), ("read_crop", reads, r"reads/d\d{3}\.jpg")):
                n = b[key]
                if not re.fullmatch(pat, n):
                    problems.append(f"odd crop name {n!r}")
                elif z.read(n) != (d / n.split("/", 1)[1]).read_bytes():
                    problems.append(f"{n} differs from the local crop")
                else:
                    with Image.open(d / n.split("/", 1)[1]) as im:
                        if im.format != "JPEG":
                            problems.append(f"{n} is not a JPEG")
    if problems:
        raise SystemExit("pack check failed: " + "; ".join(problems[:5]))
    out = {"members": len(names), "code_crops": len(index["boxes"]), "read_crops": len(index["boxes"])}
    if vlsp is not None:
        from finetune.build_crop_sft import check_zip
        out.update(check_zip(path, want, vlsp))
    return out


def cmd_pack(args) -> dict:
    from finetune.build_crop_sft import vlsp_hashes
    det = json.loads(DETECTIONS.read_text(encoding="utf-8"))
    if det["weights_sha256"] != WEIGHTS_SHA256 or det["conf"] != CONF:
        raise SystemExit("detections.json is not YOLO v2 at the fixed threshold")
    rows = rows_of(det)
    cut_crops(rows, RUN / "crops", RUN / "reads")
    index = make_index(rows, det)
    write_zip(ZIP, index, RUN / "crops", RUN / "reads")
    report = check_pack(ZIP, RUN / "crops", RUN / "reads", vlsp_hashes())
    (RUN / "index.json").write_text(json.dumps(index, ensure_ascii=False, indent=1), encoding="utf-8")
    (RUN / "rows.json").write_text(json.dumps(rows, indent=1), encoding="utf-8")   # with scores (local only)
    out = {"zip": str(ZIP.relative_to(ROOT)), "sha256": sha256_file(ZIP), "size_mb": round(ZIP.stat().st_size / 2**20, 2),
           "boxes": len(rows), "small": sum(r["small"] for r in rows), **report}
    print(json.dumps(out, ensure_ascii=False, indent=1))
    return out


# ------------------------------------------------------------------ 3. the notebook
def notebook(meta2: dict, adapter_sha: str, r2_notebook: dict, n_boxes: int,
             read_prompt: str | None = None) -> dict:
    """kaggle_vlsp_test1_r2.ipynb with the Test 3 crops. Its install, helpers (resize, question, parse),
    model loading, size check and adapter cells are unchanged. The model is loaded once: first the base
    model (no adapter yet: adapter off) reads every reading crop; then the round-2 adapter is attached
    and names every code crop. The index carries no answer, so the notebook only counts."""
    from vqa.perception import direction_b as DB
    read_prompt = read_prompt if read_prompt is not None else DB.read_prompt()
    src = ["".join(c["source"]) for c in r2_notebook["cells"]]
    install, helpers, load_model, size_check, attach = src[2], src[4], src[5], src[6], src[8]
    assert "PINS = [" in install and "def parse(text)" in helpers and "FastVisionModel.from_pretrained" in load_model
    assert "lệch:" in size_check and "set_peft_model_state_dict" in attach
    size_check = size_check.replace("trên cả 105 ảnh", "trên mọi ảnh cắt mã")
    q_sha = hashlib.sha256(meta2["question"].encode("utf-8")).hexdigest()
    r_sha = hashlib.sha256(read_prompt.encode("utf-8")).hexdigest()
    header = f"""
# Test 3: YOLO v2 rồi Qwen (đọc nội dung + nhận mã), trên ảnh cắt từ VLSP train_dev

YOLO v2 (`yolo26m_roboflow_sign_v2`, ngưỡng cố định {CONF}) đã chạy trên máy với 60 ảnh train_dev. Mỗi khung có 2 ảnh cắt:
- `crops/`: cắt đúng cách cắt ảnh train của Qwen (khung + 10% mỗi bên, JPEG q95), để nhận mã;
- `reads/`: rộng hơn (thêm {READ_SIDE_MARGIN:.0%} mỗi bên, {READ_UP:.0%} phía trên, {READ_DOWN:.0%} chiều cao phía dưới), để đọc biển phụ bên dưới.

Notebook nạp Qwen3.5-4B **một lần**:
1. **Đọc nội dung, adapter tắt** (chưa gắn adapter: đúng trọng số gốc): prompt `prompts/direction_b/{DB.VERSION}` (chỉ có ví dụ định dạng tự đặt,
   không lấy từ ảnh nào), trả JSON (value, biển phụ, làn, bảng chỉ dẫn, hình dạng/màu). Greedy, tắt thinking, tối đa {READ_MAX_NEW_TOKENS} token.
2. **Nhận mã, adapter lần 2 bật** ({T1R2.CHECKPOINT}): câu hỏi lần 2 (82 mã và OTHER), y như `kaggle_vlsp_test1_r2.ipynb`.

**Input (2 cái, xem `finetune/KAGGLE_VLSP_TEST1.md`, mục "Test 3"):**
1. dataset private chứa `kaggle_vlsp_test3.zip`: `index.json` (id, ảnh, toạ độ khung) + `crops/` + `reads/`. **Không có đáp án.**
   Xoá dataset sau khi chạy;
2. adapter lần 2 (như Test 1 lần 2): notebook tự tìm file adapter có đúng sha256 trong manifest.

**Output:** `results_test3/reads.jsonl` (id khung, câu trả lời thô của bước đọc), `results_test3/predictions.jsonl` (id khung, câu trả
lời thô, mã parse được) và `results_test3/run.json`. Không có ảnh trong output. Chấm điểm làm trên máy (`eval/vlsp_test3.py report`);
kết quả không dùng để chỉnh ngưỡng, prompt hay chọn checkpoint.
"""
    config = f"""
# ---------- Cấu hình ----------
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
os.environ["UNSLOTH_RETURN_LOGITS"] = "0"
from pathlib import Path
import json

MODEL_ID = "{T1.MODEL_ID}"
MODEL_REVISION = "{T1.MODEL_REVISION}"
IMG_SIDE = {T1.IMG_SIDE}          # ảnh cắt mã: như notebook train
MAX_NEW_TOKENS = {T1.MAX_NEW_TOKENS}
READ_IMG_SIDE = {READ_IMG_SIDE}     # ảnh cắt đọc: cạnh dài trước smart_resize
READ_MAX_NEW_TOKENS = {READ_MAX_NEW_TOKENS}
LORA_R = 16             # như notebook train lần 2 (r = alpha = 16, dropout 0)
ADAPTER_SHA256 = "{adapter_sha}"   # models/qwen35_4b_signcode_v2_lora.yaml ({T1R2.CHECKPOINT})
ADAPTER_TENSORS = {T1R2.ADAPTER_TENSORS}   # 496 language + 192 vision
N_BOXES = {n_boxes}            # khung YOLO v2 ở ngưỡng {CONF}
QUESTION_SHA256 = "{q_sha}"
READ_PROMPT_SHA256 = "{r_sha}"   # prompts/direction_b/{DB.VERSION}

# Câu hỏi và danh sách mã của lần 2 (data/external/qwen2_data/meta.json)
QUESTION = {json.dumps(meta2["question"], ensure_ascii=False)}
CODES = {json.dumps(meta2["codes"], ensure_ascii=False)}
OTHER = "{OTHER}"
# Câu hỏi đọc nội dung (vqa/perception/direction_b.read_prompt())
READ_PROMPT = {json.dumps(read_prompt, ensure_ascii=False)}

WORK = Path("/kaggle/working")
RESULTS = WORK / "results_test3"
RESULTS.mkdir(parents=True, exist_ok=True)
PRED = RESULTS / "predictions.jsonl"
READS = RESULTS / "reads.jsonl"
"""
    inputs = """
# ---------- Input: ảnh cắt + chỉ mục (không đáp án), adapter lần 2 ----------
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
DATA = one([p.parent for p in INP.rglob("index.json") if (p.parent / "crops").is_dir() and (p.parent / "reads").is_dir()
            and "detector" in json.loads(p.read_text(encoding="utf-8"))], "dataset ảnh cắt Test 3 (index.json + crops/ + reads/)")
candidates = sorted(INP.rglob("adapter_model.safetensors"))
matching = [p for p in candidates if sha256_file(p) == ADAPTER_SHA256]
assert matching, f"không file adapter nào trong {len(candidates)} file có sha256 {ADAPTER_SHA256[:12]}… (xem manifest lần 2)"
ADAPTER = matching[0].parent

index = json.loads((DATA / "index.json").read_text(encoding="utf-8"))
BOXES = [{**b, "key": b["id"]} for b in index["boxes"]]
assert hashlib.sha256(QUESTION.encode("utf-8")).hexdigest() == QUESTION_SHA256, "câu hỏi lần 2 bị sửa"
assert hashlib.sha256(READ_PROMPT.encode("utf-8")).hexdigest() == READ_PROMPT_SHA256, "câu hỏi đọc bị sửa"
assert len(CODES) == 82 and OTHER not in CODES
assert len(BOXES) == N_BOXES == index["count"] and len({b["id"] for b in BOXES}) == N_BOXES
assert all(set(b) == {"id", "image_id", "box", "small", "crop", "read_crop", "key"} for b in BOXES), "chỉ mục có trường lạ"
assert all((DATA / b["crop"]).is_file() and (DATA / b["read_crop"]).is_file() for b in BOXES), "thiếu ảnh cắt"
print("khung:", len(BOXES), "| nhỏ (< 32 px):", sum(b["small"] for b in BOXES), "| YOLO:", index["detector"],
      f"| adapter khớp sha256 ({len(matching)}/{len(candidates)} file)")
"""
    read_cell = """
# ---------- 1. Đọc nội dung bằng model GỐC (chưa gắn adapter), ghi reads.jsonl (ghi từng dòng; chạy lại thì bỏ qua) ----------
assert not any(".lora_" in n for n, _ in model.named_parameters()), "adapter đã gắn: chạy lại từ ô nạp model"

def read_target_size(w, h):
    s = READ_IMG_SIDE / max(w, h)
    th, tw = hf_smart_resize(max(1, round(h * s)), max(1, round(w * s)),
                             factor=FACTOR, min_pixels=MIN_PIXELS, max_pixels=MAX_PIXELS)
    return tw, th

def load_read_image(rel):
    img = Image.open(DATA / rel).convert("RGB")
    return img.resize(read_target_size(*img.size), Image.BICUBIC)

READ_TEXT = tokenizer.apply_chat_template(
    [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": READ_PROMPT}]}],
    add_generation_prompt=True, enable_thinking=False)

def done_ids(path):
    if not path.exists():
        return set()
    out = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            out.add(json.loads(line)["id"])
        except (json.JSONDecodeError, KeyError):
            continue
    return out

def json_ok(text):
    t = re.sub(r"(?s)<think>.*?</think>", "", text).split("</think>")[-1]
    t = re.sub(r"```(?:json)?", "", t)
    i = t.find("{")
    if i < 0:
        return False
    try:
        return isinstance(json.JSONDecoder().raw_decode(t[i:])[0], dict)
    except json.JSONDecodeError:
        return False

@torch.inference_mode()
def read_all():
    FastVisionModel.for_inference(model)
    skip, secs = done_ids(READS), []
    with READS.open("a", encoding="utf-8") as f:
        for i, b in enumerate(BOXES):
            if b["id"] in skip:
                continue
            t0 = time.perf_counter()
            inputs = tokenizer(load_read_image(b["read_crop"]), READ_TEXT, add_special_tokens=False, return_tensors="pt").to("cuda")
            out = model.generate(**inputs, max_new_tokens=READ_MAX_NEW_TOKENS, do_sample=False, use_cache=True)
            new = out[0, inputs["input_ids"].shape[1]:]
            raw = tokenizer.decode(new, skip_special_tokens=True).strip()
            secs.append(time.perf_counter() - t0)
            f.write(json.dumps({"id": b["id"], "raw": raw, "tokens": int(new.shape[0]),
                                "hit_max": int(new.shape[0]) >= READ_MAX_NEW_TOKENS}, ensure_ascii=False) + "\\n")
            f.flush()
            if (i + 1) % 25 == 0:
                print(f"đọc {i + 1}/{len(BOXES)}")
    print(f"đọc xong {len(BOXES)} khung, chạy mới {len(secs)}, {(sum(secs) / max(1, len(secs))):.2f} s/khung")
    return secs

torch.cuda.reset_peak_memory_stats()
read_secs = read_all()
reads = [json.loads(l) for l in READS.read_text(encoding="utf-8").splitlines() if l.strip()]
read_counts = {"json_ok": sum(json_ok(r["raw"]) for r in reads), "replies": len(reads), "hit_max": sum(r["hit_max"] for r in reads)}
print("bước đọc:", read_counts)
"""
    run_cell = """
# ---------- 2. Nhận mã bằng adapter lần 2 (đã gắn ở ô trên), ghi predictions.jsonl ----------
VARIANT = "v2"

@torch.inference_mode()
def predict():
    FastVisionModel.for_inference(model)
    skip, secs = done_ids(PRED), []
    with PRED.open("a", encoding="utf-8") as f:
        for i, b in enumerate(BOXES):
            if b["id"] in skip:
                continue
            t0 = time.perf_counter()
            inputs = tokenizer(load_image(b["crop"]), PROMPT, add_special_tokens=False, return_tensors="pt").to("cuda")
            out = model.generate(**inputs, max_new_tokens=MAX_NEW_TOKENS, do_sample=False, use_cache=True)
            raw = tokenizer.decode(out[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()
            secs.append(time.perf_counter() - t0)
            f.write(json.dumps({"id": b["id"], "variant": VARIANT, "raw": raw, "pred": parse(raw)}, ensure_ascii=False) + "\\n")
            f.flush()
            if (i + 1) % 25 == 0:
                print(f"mã {i + 1}/{len(BOXES)}")
    print(f"mã xong {len(BOXES)} khung, chạy mới {len(secs)}, {(sum(secs) / max(1, len(secs))):.2f} s/khung")
    return secs

v2_secs = predict()
preds = [json.loads(l) for l in PRED.read_text(encoding="utf-8").splitlines() if l.strip()]
# chỉ đếm (không có đáp án ở đây): bao nhiêu khung ra mã, bao nhiêu OTHER, bao nhiêu không parse được
counts = Counter("OTHER" if p["pred"] == OTHER else ("không parse" if p["pred"] is None else "mã") for p in preds)
print("câu trả lời mã:", dict(counts))
"""
    finish = f"""
import importlib.metadata as md
run = {{"model": MODEL_ID, "revision": MODEL_REVISION, "adapter": "{T1R2.CHECKPOINT}", "adapter_sha256": ADAPTER_SHA256,
       "weight_dtype": WEIGHT_DTYPE, "img_side": IMG_SIDE, "max_new_tokens": MAX_NEW_TOKENS, "decoding": "greedy",
       "enable_thinking": False, "padding_side": tokenizer.tokenizer.padding_side, "prompt_tokens": int(PROMPT_TOKENS),
       "read_img_side": READ_IMG_SIDE, "read_max_new_tokens": READ_MAX_NEW_TOKENS, "read_prompt_sha256": READ_PROMPT_SHA256,
       "read_counts": read_counts, "read_adapter": "none (read before the adapter was attached)",
       "detector": index["detector"], "question_sha256": QUESTION_SHA256, "question": "round 2 (82 codes + OTHER)",
       "boxes": len(BOXES), "gpu": GPU.name, "peak_vram_gb": round(torch.cuda.max_memory_reserved() / 2**30, 2),
       "seconds_per_box": {{"read": round(sum(read_secs) / max(1, len(read_secs)), 3),
                           "code": round(sum(v2_secs) / max(1, len(v2_secs)), 3)}}, "answers": dict(counts),
       "versions": {{p: md.version(p) for p in ["torch", "transformers", "unsloth", "unsloth_zoo", "peft", "accelerate"]}}}}
(RESULTS / "run.json").write_text(json.dumps(run, indent=1), encoding="utf-8")
for name, rows in (("predictions.jsonl", preds), ("reads.jsonl", reads)):
    ids = [p["id"] for p in rows]
    assert len(ids) == len(set(ids)) == N_BOXES, f"{{name}} có {{len(ids)}} dòng ({{len(set(ids))}} id), cần {{N_BOXES}}"

# output: không có ảnh nào
import shutil
shutil.rmtree(WORK / "unsloth_compiled_cache", ignore_errors=True)
files = [p for p in WORK.rglob("*") if p.is_file()]
images = [p for p in files if p.suffix.lower() in {{".jpg", ".jpeg", ".png", ".webp", ".bmp", ".gif", ".tif", ".tiff"}}]
print("output:", len(files), "file, ảnh:", len(images))
assert not images, "output có file ảnh: xoá trước khi tải về"
print("Xong. Tải results_test3/reads.jsonl, results_test3/predictions.jsonl và results_test3/run.json về máy (tab Output).")
"""
    cells = [T1R2._md(header), T1R2._code(config), T1R2._code(install), T1R2._code(inputs), T1R2._code(helpers),
             T1R2._code(load_model), T1R2._code(size_check), T1R2._code(read_cell), T1R2._code(attach),
             T1R2._code(run_cell), T1R2._code(finish)]
    return {"cells": cells, "metadata": r2_notebook.get("metadata", {}), "nbformat": 4,
            "nbformat_minor": r2_notebook.get("nbformat_minor", 5)}


def cmd_notebook(args) -> Path:
    sha = T1R2.adapter_sha_from_manifest()
    if not sha:
        raise SystemExit(f"no adapter sha256 in {T1R2.MANIFEST2.name}")
    index = json.loads((RUN / "index.json").read_text(encoding="utf-8"))
    nb = notebook(T1R2.load_meta2(), sha, json.loads(NOTEBOOK_R2.read_text(encoding="utf-8")), index["count"])
    NOTEBOOK.write_text(json.dumps(nb, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"{NOTEBOOK.relative_to(ROOT)}: {len(nb['cells'])} cells; {index['count']} boxes; adapter {sha[:12]}…")
    return NOTEBOOK


JOBS_NAME = "readft_jobs.json"
JOBS_FILE = RUN / JOBS_NAME


def jobs_sha256(jobs: list[dict]) -> str:
    return hashlib.sha256(json.dumps(jobs, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def notebook_readft(adapter_sha: str, r2_notebook: dict, jobs: list[dict], n_boxes: int, zip_sha: str) -> dict:
    """The Test 3 rerun: the same zip (kaggle_vlsp_test3.zip), only the reading step changes. The round-2
    codes are the stored answers (embedded, model outputs only); the boxes the pipeline routes to the reading
    adapter are read again by Qwen3.5-4B + the read_ft_v1 LoRA with that code's prompt. OTHER and board
    boxes keep the stored base readings. Install, model loading and the adapter attach are Test 1 round 2's.
    The jobs (box ids, stored codes, prompts) are not embedded: the notebook reads them from the input file
    JOBS_NAME (written by cmd_notebook_readft, local only) and checks their count and sha256."""
    sys.path.insert(0, str(ROOT / "finetune"))
    import read_ft_data as RF
    src = ["".join(c["source"]) for c in r2_notebook["cells"]]
    install, load_model, attach = src[2], src[5], src[8]
    assert "PINS = [" in install and "FastVisionModel.from_pretrained" in load_model and "set_peft_model_state_dict" in attach
    attach = attach.replace("nạp trọng số adapter lần 2", "nạp trọng số adapter đọc read_ft_v1")
    t = RF.TRAINING
    header = f"""
# Test 3, chạy lại CHỈ bước đọc: adapter đọc số và biển phụ (read_ft_v1)

Dùng **đúng** `kaggle_vlsp_test3.zip` của Test 3 (sha256 `{zip_sha[:16]}…`): cùng khung YOLO v2, cùng ảnh cắt đọc `reads/`.
Mã biển là câu trả lời đã lưu của adapter mã lần 2 ({T1R2.CHECKPOINT}), trong file đầu vào `{JOBS_NAME}` (không chạy lại;
không nhúng trong notebook, notebook kiểm tra số khung và sha256 của file).
Chỉ {len(jobs)} trên {n_boxes} khung được đọc lại: khung có mã trong danh mục, không phải bảng chỉ dẫn (I., IE.) hay mã làn
(`vqa/perception/direction_b.uses_read_ft`). OTHER và các bảng giữ câu đọc của model gốc đã lưu.

Model: Qwen3.5-4B gốc + LoRA `read_ft_v1` (notebook tự tìm file adapter có đúng sha256). Prompt: `prompts/direction_b/read_ft_v1`
với mã và tên biển của khung. Greedy, tắt thinking, tối đa {t['max_new_tokens']} token, ảnh cạnh dài {t['img_side']} như lúc train.

**Input:** dataset Test 3 (`kaggle_vlsp_test3.zip`, Private, xoá sau khi chạy), file `{JOBS_NAME}` (tạo cùng notebook, tải lên
cùng dataset Private, xoá sau khi chạy) và adapter read_ft_v1 được chọn.
**Output:** `results_test3_readft/reads_ft.jsonl` và `run.json`. Chấm trên máy:
`python eval/vlsp_test3.py report --predictions … --reads … --reads-ft reads_ft.jsonl` (kết quả không dùng để chỉnh gì).
"""
    config = f"""
# ---------- Cấu hình ----------
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
os.environ["UNSLOTH_RETURN_LOGITS"] = "0"
from pathlib import Path
import json, hashlib

MODEL_ID = "{T1.MODEL_ID}"
MODEL_REVISION = "{T1.MODEL_REVISION}"
READ_IMG_SIDE = {t['img_side']}       # như notebook train read_ft (IMG_SIDE) và Test 3 (READ_IMG_SIDE)
MAX_NEW_TOKENS = {t['max_new_tokens']}
LORA_R = {t['lora_r']}
ADAPTER_SHA256 = "{adapter_sha}"   # after.json của lần train read_ft: best_adapter_sha256
ADAPTER_TENSORS = {T1R2.ADAPTER_TENSORS}   # cùng cấu hình LoRA với lần 2: 496 language + 192 vision
N_BOXES = {n_boxes}
assert len(ADAPTER_SHA256) == 64, "chưa điền ADAPTER_SHA256 (sau khi train read_ft và chọn checkpoint)"

# khung đọc lại (id, mã đã lưu của adapter mã lần 2, câu hỏi của mã đó): đọc từ file đầu vào {JOBS_NAME},
# không nhúng trong notebook; ô Input kiểm tra số khung và sha256 của danh sách
N_JOBS = {len(jobs)}
JOBS_SHA256 = "{jobs_sha256(jobs)}"

JOBS_NAME = "{JOBS_NAME}"
WORK = Path("/kaggle/working")
RESULTS = WORK / "results_test3_readft"
RESULTS.mkdir(parents=True, exist_ok=True)
READS_FT = RESULTS / "reads_ft.jsonl"
"""
    inputs = """
# ---------- Input: ảnh cắt Test 3 (không đáp án) và adapter read_ft ----------
import re, time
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
DATA = one([p.parent for p in INP.rglob("index.json") if (p.parent / "reads").is_dir()
            and "detector" in json.loads(p.read_text(encoding="utf-8"))], "dataset ảnh cắt Test 3 (index.json + reads/)")
candidates = sorted(INP.rglob("adapter_model.safetensors"))
matching = [p for p in candidates if sha256_file(p) == ADAPTER_SHA256]
assert matching, f"không file adapter nào trong {len(candidates)} file có sha256 {ADAPTER_SHA256[:12]}…"
ADAPTER = matching[0].parent

JOBS = json.loads(one(INP.rglob(JOBS_NAME), JOBS_NAME).read_text(encoding="utf-8"))
assert len(JOBS) == N_JOBS, f"{JOBS_NAME}: {len(JOBS)} khung, cần {N_JOBS}"
assert hashlib.sha256(json.dumps(JOBS, ensure_ascii=False, sort_keys=True).encode()).hexdigest() == JOBS_SHA256, \
    f"{JOBS_NAME} khác danh sách khung của notebook (sha256)"

index = json.loads((DATA / "index.json").read_text(encoding="utf-8"))
by_id = {b["id"]: b for b in index["boxes"]}
assert index["count"] == N_BOXES == len(by_id), "chỉ mục khác Test 3"
assert {j["id"] for j in JOBS} <= set(by_id) and len({j["id"] for j in JOBS}) == len(JOBS)
assert all((DATA / by_id[j["id"]]["read_crop"]).is_file() for j in JOBS), "thiếu ảnh cắt đọc"
print("khung Test 3:", N_BOXES, "| đọc lại bằng adapter:", len(JOBS), "| mã:", Counter(j["code"] for j in JOBS).most_common(8),
      f"| adapter khớp sha256 ({len(matching)}/{len(candidates)} file)")
"""
    read_cell = """
# ---------- Đọc lại bằng adapter read_ft (đã gắn ở ô trên), ghi reads_ft.jsonl (ghi từng dòng; chạy lại thì bỏ qua) ----------
from PIL import Image
assert any(".lora_" in n for n, _ in model.named_parameters()), "chưa gắn adapter"

def read_target_size(w, h):
    s = READ_IMG_SIDE / max(w, h)
    th, tw = hf_smart_resize(max(1, round(h * s)), max(1, round(w * s)),
                             factor=FACTOR, min_pixels=MIN_PIXELS, max_pixels=MAX_PIXELS)
    return tw, th

def load_read_image(rel):
    img = Image.open(DATA / rel).convert("RGB")
    return img.resize(read_target_size(*img.size), Image.BICUBIC)

def prompt_text(prompt):
    return tokenizer.apply_chat_template([{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}],
                                         add_generation_prompt=True, enable_thinking=False)

def done_ids(path):
    out = set()
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                out.add(json.loads(line)["id"])
            except (json.JSONDecodeError, KeyError):
                continue
    return out

def json_ok(text):
    t = re.sub(r"(?s)<think>.*?</think>", "", text).split("</think>")[-1]
    t = re.sub(r"```(?:json)?", "", t)
    i = t.find("{")
    if i < 0:
        return False
    try:
        return isinstance(json.JSONDecoder().raw_decode(t[i:])[0], dict)
    except json.JSONDecodeError:
        return False

@torch.inference_mode()
def read_all():
    FastVisionModel.for_inference(model)
    skip, secs = done_ids(READS_FT), []
    with READS_FT.open("a", encoding="utf-8") as f:
        for i, j in enumerate(JOBS):
            if j["id"] in skip:
                continue
            t0 = time.perf_counter()
            img = load_read_image(by_id[j["id"]]["read_crop"])
            inputs = tokenizer(img, prompt_text(j["prompt"]), add_special_tokens=False, return_tensors="pt").to("cuda")
            out = model.generate(**inputs, max_new_tokens=MAX_NEW_TOKENS, do_sample=False, use_cache=True)
            new = out[0, inputs["input_ids"].shape[1]:]
            raw = tokenizer.decode(new, skip_special_tokens=True).strip()
            secs.append(time.perf_counter() - t0)
            f.write(json.dumps({"id": j["id"], "code": j["code"], "raw": raw, "tokens": int(new.shape[0]),
                                "hit_max": int(new.shape[0]) >= MAX_NEW_TOKENS}, ensure_ascii=False) + "\\n")
            f.flush()
            if (i + 1) % 25 == 0:
                print(f"đọc {i + 1}/{len(JOBS)}")
    print(f"đọc xong {len(JOBS)} khung, chạy mới {len(secs)}, {(sum(secs) / max(1, len(secs))):.2f} s/khung")
    return secs

torch.cuda.reset_peak_memory_stats()
secs = read_all()
reads = [json.loads(l) for l in READS_FT.read_text(encoding="utf-8").splitlines() if l.strip()]
counts = {"json_ok": sum(json_ok(r["raw"]) for r in reads), "replies": len(reads), "hit_max": sum(r["hit_max"] for r in reads)}
print("bước đọc (adapter):", counts)
"""
    finish = f"""
import importlib.metadata as md, shutil
ids = [r["id"] for r in reads]
assert len(ids) == len(set(ids)) == len(JOBS), f"reads_ft.jsonl có {{len(ids)}} dòng, cần {{len(JOBS)}}"
run = {{"model": MODEL_ID, "revision": MODEL_REVISION, "adapter": "read_ft_v1", "adapter_sha256": ADAPTER_SHA256,
       "weight_dtype": WEIGHT_DTYPE, "read_img_side": READ_IMG_SIDE, "max_new_tokens": MAX_NEW_TOKENS, "decoding": "greedy",
       "enable_thinking": False, "jobs": len(JOBS), "jobs_sha256": JOBS_SHA256, "boxes": N_BOXES, "counts": counts,
       "codes_from": "stored Test 3 predictions ({T1R2.CHECKPOINT})", "detector": index["detector"], "gpu": GPU.name,
       "peak_vram_gb": round(torch.cuda.max_memory_reserved() / 2**30, 2),
       "seconds_per_box": round(sum(secs) / max(1, len(secs)), 3),
       "versions": {{p: md.version(p) for p in ["torch", "transformers", "unsloth", "unsloth_zoo", "peft", "accelerate"]}}}}
(RESULTS / "run.json").write_text(json.dumps(run, indent=1), encoding="utf-8")
shutil.rmtree(WORK / "unsloth_compiled_cache", ignore_errors=True)
files = [p for p in WORK.rglob("*") if p.is_file()]
images = [p for p in files if p.suffix.lower() in {{".jpg", ".jpeg", ".png", ".webp", ".bmp", ".gif", ".tif", ".tiff"}}]
print("output:", len(files), "file, ảnh:", len(images))
assert not images, "output có file ảnh: xoá trước khi tải về"
print("Xong. Tải results_test3_readft/reads_ft.jsonl và run.json về máy (tab Output).")
"""
    cells = [T1R2._md(header), T1R2._code(config), T1R2._code(install), T1R2._code(inputs), T1R2._code(load_model),
             T1R2._code(attach), T1R2._code(read_cell), T1R2._code(finish)]
    return {"cells": cells, "metadata": r2_notebook.get("metadata", {}), "nbformat": 4,
            "nbformat_minor": r2_notebook.get("nbformat_minor", 5)}


def load_predictions(path: Path = PREDICTIONS) -> dict[str, dict]:
    out = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            out[r["id"]] = r
    return out


def cmd_notebook_readft(args) -> Path:
    from vqa.kb import load_catalog
    preds = load_predictions()
    index = json.loads((RUN / "index.json").read_text(encoding="utf-8"))
    if set(preds) != {b["id"] for b in index["boxes"]}:
        raise SystemExit("the stored predictions do not cover exactly Test 3's boxes")
    jobs = read_ft_jobs(preds, load_catalog())
    nb = notebook_readft(args.adapter_sha256, json.loads(NOTEBOOK_R2.read_text(encoding="utf-8")), jobs,
                         index["count"], sha256_file(ZIP) if ZIP.exists() else "")
    NOTEBOOK_FT.write_text(json.dumps(nb, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    JOBS_FILE.write_text(json.dumps(jobs, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"{JOBS_FILE.relative_to(ROOT)}: {len(jobs)} jobs; upload it with the Test 3 dataset (local only, never committed)")
    print(f"{NOTEBOOK_FT.relative_to(ROOT)}: {len(nb['cells'])} cells; {len(jobs)} of {index['count']} boxes read again; "
          f"adapter sha256 {'set' if len(args.adapter_sha256) == 64 else 'NOT SET (fill in after training)'}")
    return NOTEBOOK_FT


# ------------------------------------------------------------------ 4. report (local; reads labels)
def right_answer(sign: dict, codes82: set[str]) -> str:
    code = sign.get("code") or ""
    if sign.get("unreadable") or not code:
        return OTHER
    return code if code in codes82 else OTHER


def severity(true: str | None, pred: str | None, catalog) -> str:
    """For a wrong answer. 'nguy hiểm': the answer is a code whose catalog effect the engine applies to a
    verdict (prohibits, permits, value, speeds, lanes, directions, ends, placement, yield...: any effect key
    but the advisory `conduct`); 'nhẹ': a code with no such effect (warning `conduct` only, meaning only,
    effect not modelled, not in the catalog); 'mất mã': OTHER or nothing for a listed sign (the system then
    treats it as unreadable, so closed-world answers become unknown)."""
    if pred in (None, OTHER):
        return "mất mã"
    try:
        row = catalog.get(pred)
    except Exception:
        return "nhẹ"
    rules = set(row.effect.model_dump(exclude_defaults=True)) - ADVISORY
    return "nguy hiểm" if rules and not (row.meaning_only or row.effect_unmodelled) else "nhẹ"


def evaluate(det: dict, rows: list[dict], preds: dict[str, dict], gts: dict[str, dict], codes82: set[str],
             catalog) -> dict:
    import score_detection as SD
    by_image: dict[str, list[dict]] = {}
    for r in rows:
        by_image.setdefault(r["image_id"], []).append(r)
    signs, extras, on_ignored = [], [], []
    for image_id in det["images"]:
        gt = gts[image_id]
        dets = by_image.get(image_id, [])
        # Test 2's greedy match, keeping which detection found which sign
        taken = [None] * len(gt["signs"])
        for d in sorted(dets, key=lambda d: -d["score"]):
            best, best_iou = None, SD.IOU
            for k, s in enumerate(gt["signs"]):
                if taken[k] is None:
                    v = SD.iou(d["box"], s["box"])
                    if v >= best_iou:
                        best, best_iou = k, v
            if best is not None:
                taken[best] = d
            elif any(SD.iou(d["box"], g) >= SD.IOU for g in gt["ignore"]):
                on_ignored.append({"id": d["id"], "image": image_id, "pred": preds[d["id"]]["pred"]})
            else:
                extras.append({"id": d["id"], "image": image_id, "score": d["score"], "pred": preds[d["id"]]["pred"],
                               "w": round(d["box"][2] - d["box"][0]), "h": round(d["box"][3] - d["box"][1])})
        for k, s in enumerate(gt["signs"]):
            want = right_answer(s, codes82)
            d = taken[k]
            pred = preds[d["id"]]["pred"] if d else None
            b = s["box"]
            rec = {"image": image_id, "n": k + 1, "code": s.get("code") or "", "unreadable": s["unreadable"],
                   "kind": s.get("kind"), "want": want, "found": d is not None, "det": d["id"] if d else None,
                   "pred": pred, "px": round(max(b[2] - b[0], b[3] - b[1]))}
            if d is None:
                rec["lost_at"] = "yolo"
            elif pred != want:
                rec["lost_at"] = "qwen"
                rec["severity"] = severity(want, pred, catalog)
            signs.append(rec)
    n = len(signs)
    right = sum(s["found"] and "lost_at" not in s for s in signs)
    groups = {}
    for name, f in (("in82", lambda s: s["want"] != OTHER), ("other", lambda s: s["want"] == OTHER and s["code"]
                    and not s["unreadable"] and s["code"] != T1.NOT_IN_CATALOG),
                    ("unreadable_or_no_code", lambda s: s["unreadable"] or not s["code"] or s["code"] == T1.NOT_IN_CATALOG)):
        g = [s for s in signs if f(s)]
        groups[name] = {"signs": len(g), "found": sum(s["found"] for s in g),
                        "right": sum(s["found"] and "lost_at" not in s for s in g)}
    by_kind = {}
    for s in signs:
        c = by_kind.setdefault(s["kind"], {"signs": 0, "found": 0, "right": 0})
        c["signs"] += 1
        c["found"] += s["found"]
        c["right"] += s["found"] and "lost_at" not in s
    extra_answers = Counter("OTHER" if e["pred"] == OTHER else ("không parse" if e["pred"] is None else "mã") for e in extras)
    for e in extras:
        if e["pred"] not in (None, OTHER):
            e["severity"] = severity(None, e["pred"], catalog)
    dangerous = ([{"what": "biển thật, sai mã", **s} for s in signs if s.get("severity") == "nguy hiểm"]
                 + [{"what": "khung thừa, gán mã", **e} for e in extras if e.get("severity") == "nguy hiểm"])
    return {
        "signs": n, "found": sum(s["found"] for s in signs), "right": right,
        "lost_at_yolo": sum(s.get("lost_at") == "yolo" for s in signs),
        "lost_at_qwen": sum(s.get("lost_at") == "qwen" for s in signs),
        "qwen_wrong_by_severity": dict(Counter(s["severity"] for s in signs if s.get("lost_at") == "qwen")),
        "groups": groups, "by_kind": by_kind,
        "extra": {"boxes": len(extras), "answers": dict(extra_answers),
                  "coded_by_severity": dict(Counter(e["severity"] for e in extras if "severity" in e))},
        "on_ignored_boxes": {"boxes": len(on_ignored),
                             "answers": dict(Counter("OTHER" if e["pred"] == OTHER else ("không parse" if e["pred"] is None else "mã")
                                                     for e in on_ignored))},
        "watch": {c: [s for s in signs if s["code"] == c] for c in T1R2.WATCH},
        "dangerous": dangerous,
        "per_sign": signs, "extras": extras, "on_ignored": on_ignored,
    }


# ------------------------------------------------------------------ 4b. content (local; reads labels)
CRITERIA = {"value_share": 0.90, "plates_right": 5, "plates_of": 7, "json_share": 0.95}   # docs/status.md, fixed before the run
DANGEROUS_PLATE_KINDS = {"time", "vehicle", "exception", "lane", "local"}


def norm_text(t: Any, accents: bool = True) -> str:
    import unicodedata
    t = unicodedata.normalize("NFC", str(t or "")).upper()
    if not accents:
        t = "".join(c for c in unicodedata.normalize("NFD", t) if unicodedata.category(c) != "Mn").replace("Đ", "D")
    return re.sub(r"[\s.,:;\-–_/()]+", "", t)


def read_plates(read: dict | None) -> list:
    """The reading's plates that validate as Plate (vehicles as bare names allowed); others dropped."""
    from pydantic import ValidationError
    from vqa.perception import wire
    from vqa.schemas import Plate
    out = []
    for p in (read or {}).get("plates") or []:
        if not isinstance(p, dict):
            continue
        try:
            out.append(Plate.model_validate({**p, "vehicles": wire._vehicles(p.get("vehicles", [])),
                                             "rules": wire._groups(p.get("rules", []))}))
        except ValidationError:
            continue
    return out


def plate_key(kind: str, p: dict) -> Any:
    """The field that says what a plate of this kind means (labels and readings alike, as dicts)."""
    from vqa.perception.direction_b import _number
    if kind == "distance":
        return _number(p.get("distance_m"))
    if kind == "time":
        return sorted((w.get("start"), w.get("end")) for w in p.get("time_windows") or [] if isinstance(w, dict))
    if kind in ("vehicle", "exception"):
        return sorted({(v.get("class") if isinstance(v, dict) else v) for v in p.get("vehicles") or []} - {None})
    if kind == "lane":
        return sorted(int(x) for x in p.get("lanes") or [] if str(x).isdigit())
    return norm_text(p.get("text"))


def plates_right(label: list[dict], read: list) -> bool:
    lab = [(p.get("kind"), plate_key(p.get("kind"), p)) for p in label]
    got = [(p.kind.value, plate_key(p.kind.value, p.model_dump(mode="json", by_alias=True))) for p in read]
    if sorted(k for k, _ in lab) != sorted(k for k, _ in got):
        return False
    for kind in {k for k, _ in lab}:
        a = [v for k, v in lab if k == kind]
        b = [v for k, v in got if k == kind]
        if sorted(map(json.dumps, a)) != sorted(map(json.dumps, b)):
            return False
    return True


def visual_of(code: str, catalog) -> dict | None:
    if not code or not catalog.has(code):
        return None
    v = catalog.get(code).visual
    return {"shape": v.shape, "border": v.border, "background": v.background}


def evaluate_content(per_sign: list[dict], extras: list[dict], labels: dict[str, list[dict]],
                     reads: dict[str, str], rows: list[dict], preds: dict[str, dict], catalog,
                     sizes: dict[str, tuple[int, int]], reads_ft: dict[str, str] | None = None,
                     profile: str = "b1", plates_source: str = "all") -> dict:
    """labels: image -> its labelled sign boxes, in the order of score_detection.ground_truth's signs.
    reads_ft: the reading adapter's replies (Test 3 rerun); a box whose predicted code the pipeline routes to
    the adapter (direction_b.uses_read_ft) takes its value, unit and plates from it, as the pipeline does;
    every other field, and every other box, keeps the base reading."""
    from vqa.perception import direction_b as DB
    parsed = {i: DB.parse_read(t) for i, t in reads.items()}
    routed = {i for i in (reads_ft or {}) if DB.uses_read_ft(preds[i]["pred"], catalog)}
    parsed_vp = dict(parsed)                     # where value and plates come from
    for i in routed:
        got = DB.parse_read(reads_ft[i])
        parsed_vp[i] = {k: got[k] for k in DB.READ_FT_FIELDS if k in got} if got is not None else None
    for i, p in parsed_vp.items():                # the plates the scene keeps (direction_b.PLATES_SOURCES)
        if p is not None and (plates_source == "none" or (plates_source == "adapter" and i not in routed)):
            parsed_vp[i] = {k: v for k, v in p.items() if k != "plates"}
    # the pipeline's scenes: one per image, every YOLO box in row order
    scenes, sign_of = {}, {}
    by_image: dict[str, list[dict]] = {}
    for r in rows:
        by_image.setdefault(r["image_id"], []).append(r)
    for image_id, rs in by_image.items():
        items = [{"id": r["id"], "box": r["box"], "code": preds[r["id"]]["pred"], "read": reads.get(r["id"]),
                  **({"read_ft": reads_ft[r["id"]]} if r["id"] in routed else {})} for r in rs]
        a = DB.assemble(image_id, items, sizes[image_id], catalog, profile=profile, plates_source=plates_source)
        scenes[image_id] = a
        if a.scene is not None:
            for k, r in enumerate(rs, 1):
                sign_of[r["id"]] = next((s for s in a.scene.signs if s.id == f"s{k}"), None)
    out: dict[str, Any] = {}
    ok = sum(p is not None for p in parsed_vp.values())
    out["json"] = {"valid": ok, "replies": len(parsed_vp), "share": round(ok / len(parsed_vp), 4) if parsed_vp else None}
    if reads_ft is not None:
        ok_ft = sum(parsed_vp[i] is not None for i in routed)
        out["json"]["counted_on"] = "per box, the reply its value and plates come from (adapter for routed boxes)"
        out["read_ft"] = {"replies": len(reads_ft), "routed_boxes": len(routed), "json_valid": ok_ft,
                          "base_reading_boxes": len(parsed) - len(routed)}
    # value
    vrows = []
    for s in per_sign:
        lab = labels[s["image"]][s["n"] - 1]
        if lab.get("value") in (None, ""):
            continue
        want = DB._number(lab["value"])
        rec = {"image": s["image"], "n": s["n"], "code": s["code"], "label": want, "det": s["det"]}
        if not s["found"]:
            rec["result"] = "missed_by_yolo"
        else:
            got = DB._number((parsed_vp.get(s["det"]) or {}).get("value"))
            rec["read"] = got
            rec["result"] = "empty" if got is None else ("right" if abs(got - want) < 1e-6 else "WRONG")
            sg = sign_of.get(s["det"])
            rec["pipeline"] = sg.value if sg is not None else None
            rec["pred_code"] = s["pred"]
        vrows.append(rec)
    vc = Counter(r["result"] for r in vrows)
    out["value"] = {"labelled": len(vrows), "right": vc["right"], "WRONG": vc["WRONG"], "empty": vc["empty"],
                    "missed_by_yolo": vc["missed_by_yolo"],
                    "pipeline_right": sum(r.get("pipeline") is not None and abs(r["pipeline"] - r["label"]) < 1e-6 for r in vrows),
                    "rows": vrows}
    # plates
    prow = []
    for s in per_sign:
        lab = labels[s["image"]][s["n"] - 1]
        if not lab.get("plates"):
            continue
        rec = {"image": s["image"], "n": s["n"], "code": s["code"], "label_kinds": [p.get("kind") for p in lab["plates"]]}
        if not s["found"]:
            rec["result"] = "missed_by_yolo"
        else:
            got = read_plates(parsed_vp.get(s["det"]))
            rec["read_kinds"] = [p.kind.value for p in got]
            rec["result"] = "right" if plates_right(lab["plates"], got) else "wrong"
        prow.append(rec)
    invented = []
    for s in per_sign:
        lab = labels[s["image"]][s["n"] - 1]
        if s["found"] and not lab.get("plates") and not lab.get("aux_plate"):
            got = read_plates(parsed_vp.get(s["det"]))
            if got:
                invented.append({"image": s["image"], "n": s["n"], "code": s["code"], "det": s["det"],
                                 "kinds": [p.kind.value for p in got]})
    for e in extras:
        got = read_plates(parsed_vp.get(e["id"]))
        if got:
            invented.append({"image": e["image"], "det": e["id"], "extra_box": True, "kinds": [p.kind.value for p in got]})
    out["plates"] = {"labelled_signs": len(prow), "right": sum(r["result"] == "right" for r in prow),
                     "missed_by_yolo": sum(r["result"] == "missed_by_yolo" for r in prow), "rows": prow,
                     "invented_on_signs_without_plates": invented,
                     "invented_kinds": dict(Counter(k for x in invented for k in x["kinds"]))}
    # lane rows (lane boards only)
    lrows = []
    for s in per_sign:
        lab = labels[s["image"]][s["n"] - 1]
        if not (s["kind"] == "lane" and lab.get("lanes")):
            continue
        got = {}
        for r in ((parsed.get(s["det"]) or {}).get("lanes") or []) if s["found"] else []:
            if isinstance(r, dict) and str(r.get("lane", "")).isdigit():
                got[int(r["lane"])] = r
        for r in lab["lanes"]:
            ln = int(r["lane"])
            g = got.get(ln, {})
            def same(k, f=lambda x: x):
                """None when the label leaves the field empty (not counted); else whether the reading equals it."""
                a, b = r.get(k), g.get(k)
                if a in (None, [], ""):
                    return None
                return b not in (None, [], "") and f(a) == f(b)
            num = lambda x: DB._number(x)
            vset = lambda xs: sorted({(v.get("class") if isinstance(v, dict) else v) for v in xs})
            lrows.append({"image": s["image"], "n": s["n"], "code": s["code"], "lane": ln, "found": s["found"],
                          "max_speed": same("max_speed", num), "min_speed": same("min_speed", num),
                          "vehicles": same("vehicles", vset), "directions": same("directions", sorted)})
    taken = {b["id"]: b for a in scenes.values() for b in a.boards}
    lane_signs = [s for s in per_sign if s["kind"] == "lane"]
    guide_signs = [s for s in per_sign if s["kind"] == "guide" or labels[s["image"]][s["n"] - 1].get("guide_board")]
    out["boards_kept_in_scene"] = {
        "lane_boards": {"labelled": len(lane_signs), "found": sum(s["found"] for s in lane_signs),
                        "kept": sum(bool(s["found"] and sign_of.get(s["det"]) is not None and sign_of[s["det"]].lanes)
                                    for s in lane_signs)},
        "guide_boards": {"labelled": len(guide_signs), "found": sum(s["found"] for s in guide_signs),
                         "kept_from_other": sum(bool(s["found"] and taken.get(s["det"], {}).get("as") == "guide_board")
                                                for s in guide_signs)},
        "extra_boxes_taken_as_boards": sum(e["id"] in taken for e in extras),
        "taken": sorted(taken.values(), key=lambda b: b["id"]),
    }
    out["lanes"] = {"rows": len(lrows), **{k: {"right": sum(r[k] is True for r in lrows), "labelled": sum(r[k] is not None for r in lrows)}
                                           for k in ("max_speed", "min_speed", "vehicles", "directions")},
                    "detail": lrows}
    # guide boards
    grows, tot = [], Counter()
    for s in per_sign:
        lab = labels[s["image"]][s["n"] - 1]
        gb = lab.get("guide_board")
        if not gb or not gb.get("entries"):
            continue
        board = (parsed.get(s["det"]) or {}).get("board") if s["found"] else None
        got = [e for e in (board or {}).get("entries") or [] if isinstance(e, dict) and e.get("text")]
        want = gb["entries"]
        m_ex = m_noacc = dir_ok = 0
        used = set()
        for w in want:
            j = next((j for j, g in enumerate(got) if j not in used and norm_text(g["text"], False) == norm_text(w["text"], False)), None)
            if j is None:
                continue
            used.add(j)
            m_noacc += 1
            m_ex += norm_text(got[j]["text"]) == norm_text(w["text"])
            dir_ok += (got[j].get("direction") or "none") == (w.get("direction") or "none")
        tot.update(label_entries=len(want), read_entries=len(got), matched=m_noacc, matched_with_accents=m_ex,
                   direction_right=dir_ok, boards=1, boards_found=int(s["found"]))
        grows.append({"image": s["image"], "n": s["n"], "code": s["code"], "found": s["found"], "label_entries": len(want),
                      "read_entries": len(got), "matched": m_noacc, "matched_with_accents": m_ex, "direction_right": dir_ok})
    out["guide_boards"] = {**dict(tot), "detail": grows}
    # look of signs with a catalog code
    look = Counter()
    for s in per_sign:
        v = visual_of(s["code"], catalog)
        rd = parsed.get(s["det"]) if s["found"] else None
        if v is None or rd is None:
            continue
        look["signs"] += 1
        for k in ("shape", "border", "background"):
            look[k] += rd.get(k) == v[k]
    out["look"] = dict(look)
    # kind
    kinds = Counter()
    for s in per_sign:
        rd = parsed.get(s["det"]) if s["found"] else None
        if rd is None:
            continue
        lab = labels[s["image"]][s["n"] - 1]
        if s["kind"] == "guide" or lab.get("guide_board"):
            kinds["guide_boards"] += 1
            kinds["guide_boards_read_as_guide_board"] += rd.get("kind") == "guide_board"
        elif s["kind"] == "lane":
            kinds["lane_boards"] += 1
            kinds["lane_boards_read_as_lane_board"] += rd.get("kind") == "lane_board"
        else:
            kinds["other_signs"] += 1
            kinds["other_signs_read_as_sign"] += rd.get("kind") == "sign"
    for e in extras:
        rd = parsed.get(e["id"])
        kinds["extra_boxes"] += 1
        kinds["extra_read_as_none"] += bool(rd) and rd.get("kind") == "none"
    out["kind"] = dict(kinds)
    # dangerous content errors: what the pipeline keeps and the engine would apply
    danger = [{"what": "số sai được giữ trong scene", **r} for r in vrows
              if r.get("pipeline") is not None and abs(r["pipeline"] - r["label"]) > 1e-6]
    for x in invented:
        sg = sign_of.get(x["det"])
        kept = [p.kind.value for p in (sg.plates if sg is not None else []) if p.kind.value in DANGEROUS_PLATE_KINDS]
        if kept:
            danger.append({"what": "biển phụ không có thật được giữ trong scene", **x, "kept_kinds": kept})
    out["dangerous"] = danger
    # criteria (fixed before the run)
    # judged on the signs YOLO found (owner, 2026-12-31, changed before any result); all signs reported beside
    v_found = out["value"]["labelled"] - out["value"]["missed_by_yolo"]
    p_found = out["plates"]["labelled_signs"] - out["plates"]["missed_by_yolo"]
    vshare = out["value"]["right"] / v_found if v_found else None
    pshare = out["plates"]["right"] / p_found if p_found else None
    p_need = CRITERIA["plates_right"] / CRITERIA["plates_of"]
    out["criteria"] = {
        "counted_on": "signs YOLO found (changed before any result, owner 2026-12-31); all signs reported beside",
        "value": {"right": out["value"]["right"], "of_found": v_found, "share": round(vshare, 4) if vshare is not None else None,
                  "threshold": CRITERIA["value_share"], "pass": vshare is not None and vshare >= CRITERIA["value_share"],
                  "WRONG": out["value"]["WRONG"], "empty": out["value"]["empty"],
                  "all_signs": {"right": out["value"]["right"], "of": out["value"]["labelled"],
                                "missed_by_yolo": out["value"]["missed_by_yolo"]}},
        "plates": {"right": out["plates"]["right"], "of_found": p_found, "share": round(pshare, 4) if pshare is not None else None,
                   "threshold": f"{CRITERIA['plates_right']}/{CRITERIA['plates_of']} ({p_need:.1%})",
                   "pass": pshare is not None and pshare >= p_need - 1e-9,
                   "all_signs": {"right": out["plates"]["right"], "of": out["plates"]["labelled_signs"],
                                 "missed_by_yolo": out["plates"]["missed_by_yolo"]}},
        "json": {**out["json"], "threshold": CRITERIA["json_share"],
                 "pass": out["json"]["share"] is not None and out["json"]["share"] >= CRITERIA["json_share"]},
    }
    out["_scenes"] = scenes
    return out


def cmd_report(args) -> dict:
    import score_detection as SD
    import server
    from vqa.kb import load_catalog
    det = json.loads(DETECTIONS.read_text(encoding="utf-8"))
    rows = json.loads((RUN / "rows.json").read_text(encoding="utf-8"))
    preds = {}
    for line in Path(args.predictions).read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            if r["id"] in preds:
                raise SystemExit(f"{r['id']}: two predictions")
            preds[r["id"]] = r
    if set(preds) != {r["id"] for r in rows}:
        raise SystemExit("predictions do not cover exactly the packed boxes")
    meta2 = T1R2.load_meta2()
    codes55 = set(meta2["codes_55"])
    allowed = set(server.dev_images())
    records = SD.choose_records(server.latest(T1.BOXES), allowed, T1.ANNOTATOR)
    if len(records) != 60:
        raise SystemExit(f"{len(records)} labelled train_dev images, not 60")
    gts = {i: SD.ground_truth(r, codes55) for i, r in records.items()}
    catalog = load_catalog()
    from vqa.perception import direction_b as DB
    profile = getattr(args, "profile", None) or "b1"
    all_ids = {r["id"] for r in rows}
    if profile != "b1":
        # the profile's box rule runs before the code step: the dropped boxes are gone for detection and content alike
        rows = [r for r in rows if DB.keep_box(list(map(float, r["box"])), profile)]
    kept = {r["id"] for r in rows}
    res = evaluate(det, rows, preds, gts, set(meta2["codes"]), catalog)
    reads = {}
    for line in Path(args.reads).read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            if r["id"] in reads:
                raise SystemExit(f"{r['id']}: two readings")
            reads[r["id"]] = r["raw"]
    if set(reads) != all_ids:
        raise SystemExit("readings do not cover exactly the packed boxes")
    reads = {i: t for i, t in reads.items() if i in kept}
    import content as C
    raw_labels = {i: [b for b in (r.get("boxes") or []) if not C.is_notice(b)] if not r.get("no_signs") else []
                  for i, r in records.items()}
    sizes = {i: tuple(g["size"]) for i, g in gts.items()}
    reads_ft = None
    if getattr(args, "reads_ft", None):
        reads_ft = {i: t for i, t in load_reads_ft(Path(args.reads_ft), preds, catalog).items() if i in kept}
    preds_kept = {i: p for i, p in preds.items() if i in kept}
    plates_source = getattr(args, "plates_source", None) or "all"
    cres = evaluate_content(res["per_sign"], res["extras"], raw_labels, reads, rows, preds_kept, catalog, sizes,
                            reads_ft, profile=profile, plates_source=plates_source)
    scenes = cres.pop("_scenes")
    scenes_dir, summary_path = output_paths(profile, reads_ft is not None, plates_source)
    scenes_dir.mkdir(parents=True, exist_ok=True)
    for image_id in det["images"]:
        a = scenes.get(image_id)
        doc = {"scene": a.scene.model_dump(mode="json", by_alias=True, exclude_defaults=True) if a and a.scene else
               {"scene_id": image_id}, "dropped": a.dropped if a else [], "unread": a.unread if a else [],
               "issues": a.issues if a else [], "raw_codes": a.raw_codes if a else {}}
        (scenes_dir / f"{image_id}.json").write_text(json.dumps(doc, ensure_ascii=False, indent=1), encoding="utf-8")
    labels = T1.labels_fingerprint()
    summary = {"test": "Test 3: YOLO v2 (conf 0.25, fixed) -> Qwen round 2 (checkpoint-834), VLSP train_dev",
               "detector": {k: det[k] for k in ("weights", "weights_sha256", "conf", "imgsz")},
               "zip_sha256": sha256_file(ZIP) if ZIP.exists() else None, "labels": labels,
               "predictions_sha256": sha256_file(Path(args.predictions)), "reads_sha256": sha256_file(Path(args.reads)),
               "rule": "right = found (IoU >= 0.5, Test 2 matching) and the round-2 answer: the code if one of the 82, "
                       "else OTHER (unreadable or no code: OTHER). Not used to tune anything.", **res,
               "content": cres}
    if reads_ft is not None:
        summary["test"] = ("Test 3 rerun, reading step only (owner, 2026-12-31): the same zip, YOLO boxes and round-2 codes; "
                           "coded non-board boxes read by the read_ft_v1 adapter, OTHER and boards by the base model")
        summary["reads_ft_sha256"] = sha256_file(Path(args.reads_ft))
    if plates_source != "all":
        summary["test"] += f"; plates from {plates_source} only" if plates_source == "adapter" else "; no plates"
        summary["plates_source"] = plates_source
    if profile != "b1":
        summary["test"] += f"; perception profile {profile}"
        summary["profile"] = {"name": profile, **DB.PROFILES[profile], "boxes_dropped": len(all_ids) - len(kept),
                              "boxes_kept": len(kept)}
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k not in ("per_sign", "extras", "on_ignored", "watch", "dangerous", "content")},
                     ensure_ascii=False, indent=1))
    print(json.dumps({"criteria": cres["criteria"], **{k: cres[k] for k in ("look", "kind")},
                      "lanes": {k: v for k, v in cres["lanes"].items() if k != "detail"},
                      "guide_boards": {k: v for k, v in cres["guide_boards"].items() if k != "detail"},
                      "invented_plate_kinds": cres["plates"]["invented_kinds"], "dangerous_content": len(cres["dangerous"])},
                     ensure_ascii=False, indent=1))
    print(f"-> {summary_path.relative_to(ROOT)}")
    return summary


def output_paths(profile: str, read_ft: bool, plates_source: str = "all") -> tuple[Path, Path]:
    """Where a report writes: each profile, reading step and plates source has its own scenes folder and
    summary, so a b2 run never overwrites the b1 (Test 3) outputs."""
    if profile == "b1" and plates_source == "all":
        return (SCENES_FT, SUMMARY_FT) if read_ft else (SCENES, SUMMARY)
    name = profile + ("_readft" if read_ft else "") + ("" if plates_source == "all" else f"_plates_{plates_source}")
    return RUN / f"scenes_{name}", SUMMARY.with_name(f"vlsp_test3_{name}.json")


def read_ft_jobs(preds: dict[str, dict], catalog) -> list[dict]:
    """The boxes the pipeline reads with the reading adapter: a predicted catalog code, not a board or lane code
    (direction_b.uses_read_ft), with that code's prompt. Codes are the round-2 model's own answers."""
    from vqa.perception import direction_b as DB
    out = []
    for i in sorted(preds):
        code = preds[i]["pred"]
        if DB.uses_read_ft(code, catalog):
            known = DB.known_code(code, catalog)
            out.append({"id": i, "code": known, "prompt": DB.read_ft_prompt(known, catalog)})
    return out


def load_reads_ft(path: Path, preds: dict[str, dict], catalog) -> dict[str, str]:
    out = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            if r["id"] in out:
                raise SystemExit(f"{r['id']}: two adapter readings")
            out[r["id"]] = r["raw"]
    want = {j["id"] for j in read_ft_jobs(preds, catalog)}
    if set(out) != want:
        raise SystemExit(f"adapter readings cover {len(out)} boxes, the routed boxes are {len(want)}")
    return out


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("detect")
    sub.add_parser("pack")
    sub.add_parser("notebook")
    r = sub.add_parser("report")
    r.add_argument("--predictions", required=True)
    r.add_argument("--reads", required=True)
    r.add_argument("--profile", choices=("b1", "b2"), default="b1",
                   help="perception profile (direction_b.PROFILES); b2 writes scenes_b2 and vlsp_test3_b2.json")
    r.add_argument("--reads-ft", help="reads_ft.jsonl of the rerun (reading adapter); writes the _readft outputs")
    r.add_argument("--plates-source", choices=("all", "adapter", "none"), default="all",
                   help="direction_b.PLATES_SOURCES: adapter keeps only the reading adapter's plates (_plates_adapter outputs)")
    n = sub.add_parser("notebook-readft")
    n.add_argument("--adapter-sha256", default=READ_FT_ADAPTER_SHA256,
                   help="sha256 of the chosen read_ft adapter (after.json); empty: the notebook refuses to run")
    args = ap.parse_args(argv)
    sys.stdout.reconfigure(encoding="utf-8")
    {"detect": cmd_detect, "pack": cmd_pack, "notebook": cmd_notebook, "report": cmd_report,
     "notebook-readft": cmd_notebook_readft}[args.cmd](args)


if __name__ == "__main__":
    main()
