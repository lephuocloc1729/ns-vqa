"""Make finetune/kaggle_yolo_signs_v2.ipynb from round 1's notebook (kept unchanged).

    .venv/Scripts/python.exe finetune/make_nb_v2.py          # repo root by default
"""
import json
import sys
from pathlib import Path

ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[1]
src = json.loads((ROOT / "finetune/kaggle_yolo_signs.ipynb").read_text(encoding="utf-8"))
cells = src["cells"]


def code(s):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.strip("\n").splitlines(True)}


def md(s):
    return {"cell_type": "markdown", "metadata": {}, "source": s.strip("\n").splitlines(True)}


def text(c):
    return "".join(c["source"])


C0 = md('''
# Tìm biển báo (một lớp "sign"), lần 2 (YOLO v2): YOLO26m trên 1 GPU T4

Hướng B, bước 1, train lại với nhãn đã duyệt (`finetune/rebuild_yolo_extra.py`) và hai nguồn thêm (`finetune/yolo_v2_data.py`).

Dữ liệu (Kaggle Dataset **private**):
- **Bắt buộc:** `kaggle_yolo_signs_v2.zip`, gồm khung hình và ảnh cận cảnh Roboflow v2 (thêm các bảng và biển ở xa đã duyệt; khung train còn bảng chưa duyệt bị bỏ), `images/train_synth` (biển law_db dán lên khung TRAIN, tối đa 15% số ảnh train) và dev v2 cố định. Trong zip không có ảnh VLSP nào.
- **Tuỳ chọn:** `kaggle_yolo_v2_vlsp.zip`, 70 ảnh `vlsp_train_clean`, mọi biển là "sign". Chỉ gắn khi chủ dự án đã cho phép upload. Không gắn thì notebook vẫn chạy (`USE_VLSP = None`: tự nhận).

Cấu hình giống lần 1: từ `yolo26m.pt` chính thức, imgsz 640, batch 12, 60 epoch, patience 20, seed 20261222, cùng augmentation, checkpoint theo **mAP50 dev**.
- Chạy thử trước (`SMOKE_TEST = True`): 2 epoch trên 10% dữ liệu.
- Trong lúc train, sau mỗi epoch, `results.csv`, `fitness_log.jsonl`, `last.pt`, `best.pt` được chép vào `/kaggle/working/output/`. Phiên bị ngắt vẫn còn lại kết quả tới epoch gần nhất.
- Output dưới 500 file (kiểm tra sau mỗi epoch và ở cuối).
- Khi dùng VLSP: không vẽ ảnh batch train (`train_batch*.jpg` có thể chứa ảnh VLSP), và output được kiểm tra là không có ảnh nào ngoài biểu đồ.

Giấy phép: Ultralytics (code và `yolo26m.pt`) là AGPL-3.0; dữ liệu Roboflow "Vietnam-Traffic-Sign-Detection" v1 là Public Domain; hình law_db và ảnh VLSP chỉ dùng để train trong luận văn.
''')

C1 = code(text(cells[1]).replace(
    'SMOKE_TEST = True          # True: chạy thử ngắn. Đổi thành False để train đầy đủ.\n',
    'SMOKE_TEST = True          # True: chạy thử ngắn. Đổi thành False để train đầy đủ.\n'
    'USE_SYNTH = True           # ảnh tổng hợp images/train_synth (trong zip chính)\n'
    'USE_VLSP = None            # None: dùng nếu có gắn kaggle_yolo_v2_vlsp.zip; True: bắt buộc có; False: bỏ qua dù có gắn\n'
).replace('RUN = "smoke" if SMOKE_TEST else "full"\n',
          'RUN = "v2_smoke" if SMOKE_TEST else "v2_full"\nVLSP_DIR = "/tmp/vlsp"     # phần VLSP, cũng ngoài /kaggle/working\nMAX_OUTPUT_FILES = 500\n'
).replace('# Augmentation (lý do: finetune/KAGGLE_YOLO.md). Cùng với các ảnh cận cảnh đã có sẵn trong dữ liệu.',
          '# Augmentation như lần 1 (lý do: finetune/KAGGLE_YOLO.md). Cùng với các ảnh cận cảnh đã có sẵn trong dữ liệu.'))
assert "USE_VLSP" in text(C1) and "v2_full" in text(C1)

C3 = code(r'''
# ---------- Dữ liệu: chép sang DATA_DIR / VLSP_DIR (input chỉ đọc; Ultralytics ghi file cache cạnh nhãn) ----------
# Cả hai nằm ngoài /kaggle/working, để output không có hàng nghìn ảnh (Kaggle chỉ giữ 500 file output).
import json, shutil, glob, hashlib, re
from pathlib import Path

# Output của một version trước (gắn làm input để chạy tiếp hoặc EVAL_ONLY) cũng có stats.json: bỏ qua bản đó.
PREV_ROOTS = sorted({p.parents[3] for p in Path(INPUT).glob("**/yolo_signs/*/weights/last.pt")})
not_prev = lambda p: not any(r in Path(p).parents for r in PREV_ROOTS)
found = [Path(p).parent for p in glob.glob(f"{INPUT}/**/stats.json", recursive=True)
         if (Path(p).parent / "data.yaml").exists() and (Path(p).parent / "images" / "dev").is_dir() and not_prev(p)]
assert len(found) == 1, f"cần đúng một bộ dữ liệu YOLO v2 trong {INPUT}, thấy: {found}"
SRC = found[0]
vlsp_found = [Path(p).parent.parent for p in glob.glob(f"{INPUT}/**/images/train_vlsp", recursive=True) if not_prev(p)]
assert len(vlsp_found) <= 1, f"nhiều hơn một phần VLSP: {vlsp_found}"
if USE_VLSP is None:
    USE_VLSP = bool(vlsp_found)
if USE_VLSP:
    assert vlsp_found, "USE_VLSP = True nhưng không gắn kaggle_yolo_v2_vlsp.zip"
print("dữ liệu:", SRC, "| VLSP:", vlsp_found[0] if USE_VLSP else "không dùng", "| ảnh tổng hợp:", USE_SYNTH)

DATA = Path(DATA_DIR)
for d in (DATA, Path(VLSP_DIR)):
    assert Path(WORK) not in d.parents and d != Path(WORK), f"{d} phải nằm ngoài WORK"
if not (DATA / "stats.json").exists():
    shutil.copytree(SRC, DATA)
stats = json.loads((DATA / "stats.json").read_text(encoding="utf-8"))
STATS_SHA = hashlib.sha256((DATA / "stats.json").read_bytes()).hexdigest()
# zip chính: không có file VLSP nào
bad = [p for p in DATA.rglob("*") if "VLSP" in str(p) or "vlsp" in p.name.lower() or re.match(r"train_\d+_\d+", p.name)]
assert not bad, f"có file VLSP trong dữ liệu chính: {bad[:3]}"
assert stats["dev_files_sha256"] == "31fa3e3e5cb25671289dd8e2c5026b41256887a50d54a20e203cac1fd9bf70cb", "dev v2 khác bản đã cố định"
SYNTH_STATS = json.loads((DATA / "synth_stats.json").read_text(encoding="utf-8")) if (DATA / "synth_stats.json").exists() else None
if USE_SYNTH:
    assert SYNTH_STATS and (DATA / "images" / "train_synth").is_dir(), "USE_SYNTH = True nhưng zip không có images/train_synth"

VLSP = Path(VLSP_DIR)
VLSP_STATS = VLSP_SHA = None
if USE_VLSP:
    if not (VLSP / "stats.json").exists():
        shutil.copytree(vlsp_found[0], VLSP)
    names = sorted(p.relative_to(VLSP).as_posix() for p in VLSP.rglob("*") if p.is_file())
    odd = [n for n in names if not re.fullmatch(r"(images/train_vlsp/vlsp_train_\d+_\d+\.jpg|labels/train_vlsp/vlsp_train_\d+_\d+\.(txt|cache)|"
                                                  r"labels/train_vlsp\.cache|index\.jsonl|stats\.json)", n)]
    assert not odd, f"phần VLSP có file lạ: {odd[:3]}"
    VLSP_STATS = json.loads((VLSP / "stats.json").read_text(encoding="utf-8"))
    VLSP_SHA = hashlib.sha256((VLSP / "stats.json").read_bytes()).hexdigest()

SOURCES = {"roboflow_v2": "images/train", "synth": USE_SYNTH, "vlsp": USE_VLSP,
           "stats_sha256": STATS_SHA, "vlsp_stats_sha256": VLSP_SHA}
for r in PREV_ROOTS:              # version trước phải train trên đúng bộ dữ liệu và đúng các nguồn này
    for cand in [*r.glob("yolo_signs/*/sources.json"), r / "output" / "sources.json"]:
        if cand.exists():
            prev = json.loads(cand.read_text())
            assert prev == SOURCES, f"output gắn làm input train trên dữ liệu khác: {prev} / {SOURCES}"

TRAIN_DIRS = [str(DATA / "images" / "train")] + ([str(DATA / "images" / "train_synth")] if USE_SYNTH else []) \
             + ([str(VLSP / "images" / "train_vlsp")] if USE_VLSP else [])
(DATA / "data.yaml").write_text(f"path: {DATA}\ntrain: {json.dumps(TRAIN_DIRS)}\nval: images/dev\nnames:\n  0: sign\n")
print((DATA / "data.yaml").read_text())
for s in ("train", "dev"):     # danh sách ảnh tách riêng khung hình gốc / ảnh cận cảnh, để chấm riêng
    for kind in ("frame", "zoom"):
        files = sorted(str(p) for p in (DATA / "images" / s).glob(f"*__{kind}*.jpg"))
        (DATA / f"{s}_{kind}.txt").write_text("\n".join(files) + "\n")
        print(s, kind, len(files), "ảnh")
for k in ("dev_frame", "dev_zoom"):
    (DATA / f"{k}.yaml").write_text(f"path: {DATA}\ntrain: {k}.txt\nval: {k}.txt\nnames:\n  0: sign\n")
print(json.dumps(stats["extra_boxes"]["frames_dropped"], ensure_ascii=False), "khung train bị bỏ (còn bảng chưa duyệt)")
''')

C5 = code(r'''
n_img = n_box = 0
COUNTS = {}
for d in [*TRAIN_DIRS, str(DATA / "images" / "dev")]:
    d = Path(d)
    ni = nb = 0
    for img in d.glob("*.jpg"):
        lab = d.parent.parent / "labels" / d.name / (img.stem + ".txt")
        lines = lab.read_text().split("\n") if lab.exists() else []
        lines = [l for l in lines if l.strip()]
        assert lines, f"thiếu nhãn: {lab}"
        for l in lines:
            c, x, y, w, h = l.split()
            x, y, w, h = map(float, (x, y, w, h))
            assert c == "0" and 0 < w <= 1 and 0 < h <= 1 and x - w / 2 > -1e-4 and x + w / 2 < 1 + 1e-4, (lab, l)
        ni += 1
        nb += len(lines)
    COUNTS[d.name] = {"images": ni, "boxes": nb}
    print(f"{d.name:12} {ni} ảnh, {nb} khung")
    n_img += ni; n_box += nb
train_imgs = sum(v["images"] for k, v in COUNTS.items() if k != "dev")
if USE_SYNTH:
    share = COUNTS["train_synth"]["images"] / train_imgs
    print(f"ảnh tổng hợp: {share:.1%} số ảnh train")
    assert share <= 0.15 + 1e-9, share
print(f"{n_img} ảnh, {n_box} khung: nhãn hợp lệ")
''')

c7 = text(cells[7])
c7 = c7.replace('''shutil.copy2(DATA / "stats.json", run_dir / "stats.json")   # cạnh results.csv: còn lại kể cả khi ô sau lỗi
''', '''shutil.copy2(DATA / "stats.json", run_dir / "stats.json")   # cạnh results.csv: còn lại kể cả khi ô sau lỗi
(run_dir / "sources.json").write_text(json.dumps(SOURCES))

# Lưu ngay trong lúc train: sau mỗi epoch chép results.csv, log và trọng số vào output/ (phiên bị ngắt vẫn còn),
# và kiểm tra /kaggle/working dưới MAX_OUTPUT_FILES file.
OUT = Path(WORK) / "output"
OUT.mkdir(exist_ok=True)
for f_ in ("stats.json", "sources.json"):
    shutil.copy2(run_dir / f_, OUT / f_)

def n_work_files():
    return sum(1 for p in Path(WORK).rglob("*") if p.is_file())

def save_live(trainer):
    for f_ in ("results.csv", "fitness_log.jsonl"):
        if (run_dir / f_).exists():
            shutil.copy2(run_dir / f_, OUT / f_)
    for w in ("last.pt", "best.pt"):
        if (run_dir / "weights" / w).exists():
            shutil.copy2(run_dir / "weights" / w, OUT / w)
    if USE_VLSP:                  # ảnh batch train có thể chứa ảnh VLSP: không bao giờ để trong output
        for p in Path(WORK).rglob("train_batch*"):
            p.unlink()
    n = n_work_files()
    (OUT / "progress.json").write_text(json.dumps({"epoch": trainer.epoch + 1, "files_in_working": n}))
    assert n < MAX_OUTPUT_FILES, f"/kaggle/working có {n} file (Kaggle giữ tối đa {MAX_OUTPUT_FILES})"
''')
c7 = c7.replace('    model.add_callback("on_fit_epoch_end", log_epoch)\n',
                '    model.add_callback("on_fit_epoch_end", log_epoch)\n    model.add_callback("on_fit_epoch_end", save_live)   # sau log_epoch: last.pt, best.pt và log của epoch đã ghi\n')
c7 = c7.replace("                plots=True, **AUG)", "                plots=not USE_VLSP, **AUG)   # không vẽ ảnh batch train khi có ảnh VLSP")
assert c7.count('add_callback("on_fit_epoch_end", save_live)') == 2 and "plots=not USE_VLSP" in c7
c7 = c7.replace('shutil.copy2(run_dir / "weights" / w, OUT / w)',
                'shutil.copy2(run_dir / "weights" / w, OUT / w)')
C7 = code(c7)

c13 = text(cells[13])
c13 = c13.replace('''out = Path(WORK) / "output"
out.mkdir(exist_ok=True)
''', '''out = OUT
''')
c13 = c13.replace('''    "data": {"stats_sha256": STATS_SHA, "units": stats["units"], "splits": {k: {kk: v[kk] for kk in ("images", "boxes")}
             for k, v in stats["splits"].items()}, "licence": "Roboflow Vietnam-Traffic-Sign-Detection v1: Public Domain"},''',
'''    "data": {"stats_sha256": STATS_SHA, "sources": SOURCES, "counts": COUNTS,
             "splits": {k: {kk: v[kk] for kk in ("images", "boxes")} for k, v in stats["splits"].items()},
             "train_frames_dropped": stats["extra_boxes"]["frames_dropped"],
             "synth": {k: SYNTH_STATS[k] for k in ("images", "boxes", "pasted_by_group", "seed")} if USE_SYNTH else None,
             "vlsp": {k: VLSP_STATS[k] for k in ("images", "boxes")} if USE_VLSP else None,
             "licence": "Roboflow Vietnam-Traffic-Sign-Detection v1: Public Domain; law_db figures and VLSP images for training only"},''')
c13 = c13.replace('''shutil.copy2(DATA / "stats.json", out / "stats.json")   # dữ liệu nào đã train: chỉ stats.json, không chép ảnh
n_files = sum(1 for p in Path(WORK).rglob("*") if p.is_file())
print(f"/kaggle/working có {n_files} file (Kaggle giữ tối đa 500)")
if n_files > 500:
    print("CẢNH BÁO: quá 500 file, Kaggle sẽ bỏ bớt output. Tải output/ về ngay trong phiên này.")
''', '''shutil.copy2(DATA / "stats.json", out / "stats.json")   # dữ liệu nào đã train: chỉ stats.json, không chép ảnh
if USE_VLSP:                  # không ảnh nào có thể là ảnh VLSP: chỉ biểu đồ của Ultralytics và ảnh dev Roboflow
    for p in Path(WORK).rglob("train_batch*"):
        p.unlink()
    imgs = [p for p in Path(WORK).rglob("*") if p.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp")]
    bad = [p for p in imgs if "vlsp" in p.name.lower() or p.name.startswith("train_batch")]
    assert not bad, f"output có ảnh có thể là VLSP: {bad[:3]}"
n_files = sum(1 for p in Path(WORK).rglob("*") if p.is_file())
print(f"/kaggle/working có {n_files} file (Kaggle giữ tối đa {MAX_OUTPUT_FILES})")
assert n_files < MAX_OUTPUT_FILES, "quá 500 file: Kaggle sẽ bỏ bớt output. Tải output/ về ngay trong phiên này."
''')
assert '"sources": SOURCES' in c13 and "assert n_files < MAX_OUTPUT_FILES" in c13
C13 = code(c13)

new = [C0, C1, cells[2], md('''
## Dữ liệu

Zip chính (bắt buộc) và phần VLSP (tuỳ chọn). `data.yaml` liệt kê các thư mục train theo `USE_SYNTH` / `USE_VLSP`; dev luôn là dev v2 cố định (sha256 các file dev được kiểm tra).
'''), C3, cells[4], C5, cells[6], C7, cells[8], cells[9], cells[10], cells[11], cells[12], C13]
for c in new:
    if c["cell_type"] == "code":
        c["outputs"], c["execution_count"] = [], None
nb = {**src, "cells": new}
(ROOT / "finetune/kaggle_yolo_signs_v2.ipynb").write_text(json.dumps(nb, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
print("cells", len(new))
