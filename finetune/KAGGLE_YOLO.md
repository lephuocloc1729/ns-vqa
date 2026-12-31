# Train YOLO26m tìm biển (một lớp) trên Kaggle: `kaggle_yolo_signs.ipynb`

Hướng B, bước 1: YOLO chỉ khoanh biển, Qwen3.5-4B (giai đoạn 1) đọc mã. Cần tài khoản Kaggle **đã xác minh số điện thoại**.

## 1. Tạo dữ liệu trên máy

```
.venv\Scripts\python.exe finetune\prepare_yolo.py
```

- Tạo `data/external/roboflow59_yolo/` và `data/external/kaggle_yolo_signs.zip` (khoảng 750 MB), mất khoảng 5 phút.
- Lệnh dừng nếu `roboflow59_crops/summary.json` chưa cho phép train, hoặc nếu có ảnh không xếp được vào train/dev.
- Zip được kiểm tra không có file VLSP nào. Thống kê nằm trong `stats.json` (cũng có trong zip).

## 2. Tạo Kaggle Dataset PRIVATE

1. kaggle.com → **Datasets** → **+ New Dataset** → kéo `kaggle_yolo_signs.zip` vào. Kaggle tự giải nén; phải thấy `data.yaml`, `stats.json`, `images/`, `labels/`.
2. Đặt tên, ví dụ `vn-sign-yolo`. **Visibility: Private** → **Create**. Không chia sẻ, không đổi sang Public.

## 3. Notebook, GPU, Internet

1. **Code** → **+ New Notebook** → **File** → **Import Notebook** → chọn `finetune/kaggle_yolo_signs.ipynb`.
2. **Add Input** → **Your Work / Datasets** → `vn-sign-yolo`. Notebook tự tìm `stats.json` dưới `/kaggle/input/`.
3. **Session options:** Accelerator **GPU T4 x2** (notebook dùng 1 GPU), **Internet On** (cài `ultralytics==8.4.253`, tải `yolo26m.pt` chính thức), Persistence **Files only** nếu có.

## 4. Chạy

1. **Chạy thử:** để `SMOKE_TEST = True` → **Run All**. Train 2 epoch trên 10% dữ liệu (khoảng 10–15 phút kể cả cài đặt).
   Xem: VRAM cao nhất, phút mỗi epoch, ước lượng giờ cho bản đầy đủ. `BATCH` mặc định là 12 (smoke test 22/12 với batch 16 dùng 13,4/14,6 GB, vì `multi_scale` lên 768); nếu vẫn hết bộ nhớ, đặt `BATCH = 8`.
2. **Bản đầy đủ:** `SMOKE_TEST = False` → **Save Version** → **Save & Run All (Commit)**. Tối đa 60 epoch, dừng sớm nếu 20 epoch liền mAP50 dev không tốt hơn.
3. **Bị ngắt giữa chừng:** **Add Input** → **Notebook Output Files** → chọn version vừa chạy, rồi chạy lại. Notebook chép `yolo_signs/full/` về và chạy tiếp từ `last.pt` (checkpoint mỗi 5 epoch và mỗi epoch cuối).
4. **Kết quả** trong tab Output, thư mục `output/`:
   - `best.pt`: epoch có **mAP50** cao nhất trên dev Roboflow (chủ dự án, 22/12/2026; Test 2 chấm ở IoU 0.5). Notebook đổi hàm `fitness` của Ultralytics (mặc định mAP50-95) sang mAP50, nên dừng sớm cũng theo mAP50.
     Ultralytics xoá `best_fitness` khỏi `best.pt` khi train xong, nên notebook không đọc nó: một callback ghi mỗi epoch (fitness, best_fitness, mAP50) vào `fitness_log.jsonl`, rồi ô sau kiểm tra:
     (1) fitness = mAP50 ở mọi epoch, tức tiêu chí mới có hiệu lực; (2) `best.pt` là epoch có mAP50 cao nhất (hoà thì epoch sau, như Ultralytics); (3) `train_metrics` còn lại trong `best.pt` là của epoch đó; (4) mAP50 khi Ultralytics validate lại `best.pt` cuối run lệch dưới 0,01. Sai thì dừng;
   - `train_run.json`: phiên bản thư viện, GPU, sha256 trọng số khởi tạo và `best.pt`, epoch được chọn, mAP50 / mAP50-95 / precision / recall trên dev (toàn bộ, chỉ khung hình gốc, chỉ ảnh cận cảnh), precision và recall ở các ngưỡng 0.1 / 0.25 / 0.4 / 0.5 (IoU ≥ 0.5, như Test 2), từng epoch, thời gian, VRAM;
   - `results.csv`: log từng epoch của Ultralytics;
   - `fitness_log.jsonl`: fitness, best_fitness, mAP50 mỗi epoch và lần validate lại `best.pt`.

Tải `output/` về, chép `best.pt` vào `models/yolo/yolo26m_roboflow_sign_best.pt`, rồi điền các ô "after training" trong `models/yolo26m_roboflow_sign.yaml`.

### 4b. Train xong nhưng phần chấm bị lỗi: chạy `EVAL_ONLY` (không train lại)

Version full đầu tiên (23/12/2026) train xong khoảng 9700 s, nhưng ô precision/recall ở 4 ngưỡng báo
"CUDA out of memory. Tried to allocate 31.23 GiB". Nguyên nhân:
- Ultralytics 8.4.253 coi một **list đường dẫn** là ảnh trong bộ nhớ (`LoadPilAndNumpy`): cả list thành **một batch**
  (`bs = len(list)`, tham số `batch` bị bỏ qua), và `warmup` chạy trên chính batch đó, ở đây là 1279 ảnh dev.
- Thêm vào đó, trainer của lượt train (model, EMA, optimizer) vẫn giữ 7,4 GB VRAM.

Đã sửa trong notebook:
- predict theo lô `PRED_BATCH = 16` ảnh, có kiểm tra cỡ lô và số ảnh dự đoán;
- giải phóng `model` của lượt train (`del`, `gc.collect()`, `torch.cuda.empty_cache()`) trước khi chấm, và lần nữa sau `val`.

**Output của version đó cũng không gắn lại được:** version kết thúc bằng lỗi, và Kaggle chỉ giữ 500 file output.
Bản sao dữ liệu (`/kaggle/working/data/`, khoảng 11 nghìn file) chiếm hết 500 file đó, nên `results.csv`,
`fitness_log.jsonl` và `last.pt` bị mất. `best.pt` đã được tải về trong phiên và chấm trên máy (mục 4c). Notebook đã sửa:
- bản sao dữ liệu nằm ở `DATA_DIR = "/tmp/data"`, ngoài `/kaggle/working`, nên không bao giờ thành output;
- `stats.json` được chép vào `yolo_signs/<RUN>/` ngay trước khi train, và vào `output/` ở ô cuối;
- ô cuối đếm số file trong `/kaggle/working` và cảnh báo nếu quá 500.

Khi version đã train xong mà không ra `output/` (và output còn đủ `yolo_signs/full/`), không cần train lại:

1. Mở notebook → **Add Input** → **Notebook Output Files** → chọn **đúng version đã train** (version có
   `yolo_signs/full/` với `weights/best.pt`, `weights/last.pt`, `results.csv`, `fitness_log.jsonl`). Vẫn giữ dataset `vn-sign-yolo`.
   Kaggle chỉ cho gắn output của version đã **Save & Run All (Commit)**, không gắn được output của phiên tương tác.
2. Ở ô cấu hình: `SMOKE_TEST = False`, **`EVAL_ONLY = True`**. Các giá trị khác (`IMGSZ`, `BATCH`, `THRESHOLDS`…) giữ như lúc train.
3. GPU T4, Internet On (cài ultralytics, tải lại `yolo26m.pt` để ghi sha256) → **Save Version** → **Save & Run All (Commit)**,
   hoặc **Run All** trong phiên tương tác rồi tải `output/` trước khi tắt phiên. Mất khoảng 10–15 phút.
4. Notebook **không train**:
   - chép `yolo_signs/full/` từ input;
   - dừng nếu không có đúng một output chứa `yolo_signs/full/`, nếu `last.pt` chưa phải lượt đã train xong, hoặc nếu thiếu `results.csv`, `fitness_log.jsonl`, `best.pt`;
   - dừng nếu output đó train trên dữ liệu khác (so sha256 của `stats.json`);
   - chạy lại 4 kiểm tra chọn checkpoint từ `results.csv` và `fitness_log.jsonl`;
   - validate `best.pt`, tính precision/recall ở 4 ngưỡng, ghi `output/` như mục 4.
5. Trong `train_run.json`:
   - `eval_only: true`, `trained_in` là tên output đã gắn;
   - `train_minutes` lấy từ `results.csv` của version đã train;
   - `peak_vram_gb` (VRAM lúc train) là `null`, vì version này không đo; con số thật nằm trong log của version đã train;
   - `eval_peak_vram_gb` là VRAM cao nhất lúc chấm.

Thử trên máy (CPU, WSL, 23/12/2026) với một `best.pt` nhỏ (`yolo26n.pt`, 3 epoch, 42 ảnh): lượt train rồi lượt `EVAL_ONLY`
trên output của nó cho cùng `best.pt`, cùng điểm dev và cùng precision/recall ở 4 ngưỡng; gắn thêm một output smoke vẫn chọn đúng output full.

### 4c. Chấm `best.pt` trên máy (CPU), khi output Kaggle bị mất

`finetune/eval_yolo_local.py` chấm đúng như các ô chấm của notebook:
- dev của `kaggle_yolo_signs.zip`: toàn bộ, chỉ khung hình gốc, chỉ ảnh cận cảnh;
- validate ở imgsz 640, batch 12;
- predict ở conf 0.05 theo lô 16, rồi precision/recall ở 0.1/0.25/0.4/0.5 với IoU ≥ 0.5.

Kiểm tra chọn checkpoint chỉ dựa trên `best.pt`. Ultralytics giữ trong đó `train_metrics` (epoch được chọn) và
`train_results` (nội dung `results.csv` của mọi epoch). Notebook kiểm tra được:
- `fitness = mAP50` ở epoch được chọn;
- epoch đó là epoch có mAP50 cao nhất.

Riêng "fitness = mAP50 ở mọi epoch" thì cần `fitness_log.jsonl`, nên không kiểm tra lại được.

Kết quả ghi vào `docs/finetune/yolo_stage1/train_run.json`, đánh dấu `eval_local_cpu`. Lượt chạy lưu tiến độ trong `--work`
(dữ liệu dev đã giải nén, kết quả validate, từng lô predict), nên bị ngắt thì chạy lại cùng lệnh để chạy tiếp.

```
# trong WSL, venv có ultralytics==8.4.253 (torch CPU)
~/venvs/yolo_eval/bin/python finetune/eval_yolo_local.py --weights models/yolo/yolo26m_roboflow_sign_best.pt --work ~/yolo_eval_run
```

## 5. Chấm Test 2 (trên máy có nhãn, sau khi gán xong lượt 1)

```
pip install -e .[yolo]
python eval/score_detection.py --model roboflow=models/yolo/yolo26m_roboflow_sign_best.pt --model vtsdb100=models/yolo/yolo26m_vtsdb100_best.pt
```

So khung YOLO với khung trong `data/annotations/vlsp_boxes_v1/boxes.jsonl` (IoU ≥ 0.5), bỏ qua bảng thông báo địa phương và khung biển phụ.
In recall, số khung thừa, số ảnh không tìm thấy biển nào và recall theo cỡ biển, ở các ngưỡng 0.1 / 0.25 / 0.4 / 0.5.
Kết quả vào `eval/runs/test2_detection/` (không commit).

## Vì sao augmentation như vậy

yolo26m_vtsdb100 không tìm thấy biển trên 23/40 ảnh train_dev. Các ảnh đó nhỏ (cạnh dài 200–800 px) và chụp cận, biển chiếm phần lớn ảnh.
Khi chạy ở `imgsz 640`, ảnh được phóng lên 640, nên biển thành rất to (thường trên 40% cạnh ảnh) và bị nhoè vì phóng từ ảnh nhỏ.
Dữ liệu train (VTSDB100, và cả Roboflow) gần như toàn khung hình camera hành trình 1920×1080, biển xa và nhỏ: trong khung hình Roboflow chỉ 26/4622 khung chiếm trên 40% cạnh ảnh.
Model chưa bao giờ thấy biển cỡ đó nên bỏ sót. Cách sửa là cho model thấy đúng loại ảnh này:

1. **Ảnh cận cảnh có sẵn trong dữ liệu (offline, `prepare_yolo.zoom_crop`):** mỗi khung hình có thêm một ảnh cắt quanh một biển, sao cho biển chiếm 25–85% cạnh dài ảnh cắt, tỉ lệ khung ngẫu nhiên 3:4 đến 3:2.
   Ảnh cắt được thu về cạnh dài 200–800 px (ngẫu nhiên, như ảnh VLSP), JPEG chất lượng 60–92. Ảnh cắt nhỏ hơn 200 px thì phóng lên 200, giống ảnh độ phân giải thấp.
   Biển nào bị mép ảnh cắt xén mất hơn 40% thì chọn lại cửa sổ: một biển bị cắt mà không có khung sẽ dạy model bỏ qua biển.
   Ảnh cận cảnh có ở cả dev, nên điểm dev (và việc chọn checkpoint) tính cả loại ảnh này; notebook chấm riêng phần khung hình gốc và phần cận cảnh.
2. **`scale=0.7`** (mặc định 0.5): mỗi ảnh được phóng/thu ngẫu nhiên ×0.3–×1.7 khi train, thêm nhiều cỡ biển ở giữa hai loại trên.
3. **`multi_scale=0.2`:** cỡ ảnh đầu vào đổi theo batch trong khoảng 512–768, để model không quen một cỡ cố định.
4. **`close_mosaic=15`:** mosaic ghép 4 ảnh vào một nên làm biển nhỏ đi; tắt nó ở 15 epoch cuối để model học trên ảnh nguyên, gần với ảnh lúc chạy thật.
5. **`fliplr=0.5`:** chỉ có một lớp "sign", nên lật ngang không làm sai nhãn (với model nhận mã thì không được lật).
6. Không xoay, không mixup: biển trong ảnh VLSP gần như thẳng đứng.

Chưa làm: ảnh nền không có biển. 766 ảnh Roboflow không có khung đã bị bỏ, vì chưa ai xác nhận chúng thật sự không có biển; một biển không được khoanh trong ảnh "nền" sẽ dạy model bỏ sót.

---

# Lần 2 (YOLO v2): `kaggle_yolo_signs_v2.ipynb`

Notebook lần 1 (`kaggle_yolo_signs.ipynb`) giữ nguyên. Lần 2 dùng cùng cấu hình (từ `yolo26m.pt` gốc, imgsz 640, batch 12, 60 epoch, patience 20, seed 20261222, cùng augmentation, checkpoint theo mAP50 dev). Chỉ dữ liệu khác.

## 1. Dữ liệu trên máy (đã chạy 2026-12-29)

```bash
python finetune/rebuild_yolo_extra.py --build     # data/external/roboflow59_yolo_v2/ (nhãn đã duyệt; dev v2 cố định)
python finetune/yolo_v2_data.py synth --build     # data/external/yolo_v2_synth/ (624 ảnh, sau khi chủ dự án duyệt preview)
python finetune/yolo_v2_data.py pack              # kaggle_yolo_signs_v2.zip: Roboflow v2 + ảnh tổng hợp, không có file VLSP
python finetune/yolo_v2_data.py vlsp --build      # kaggle_yolo_v2_vlsp.zip: 70 ảnh vlsp_train_clean, zip riêng
python finetune/yolo_v2_data.py check-vlsp       # zip chỉ có 70 ảnh đó và nhãn khớp boxes.jsonl hiện tại
python finetune/make_nb_v2.py                     # tạo lại kaggle_yolo_signs_v2.ipynb từ notebook lần 1
```

## 2. Kaggle Dataset PRIVATE

- `kaggle_yolo_signs_v2.zip`: bắt buộc.
- `kaggle_yolo_v2_vlsp.zip`: chủ dự án đã cho phép (2026-12-30), **Private**, xoá sau khi train (ghi tên dataset và ngày vào `docs/status.md`). Chạy `check-vlsp` ngay trước khi upload; nếu nhãn đã sửa thì `vlsp --build` lại trước. Không gắn thì notebook train không có VLSP.

## 3. Chạy

1. Gắn dataset (một hoặc hai), GPU T4, Internet bật.
2. `SMOKE_TEST = True` (mặc định): 2 epoch trên 10% dữ liệu, in thời gian và ước lượng bản đầy đủ. Xem `data.yaml` in ra: các thư mục train đúng như mong muốn.
3. Đổi `SMOKE_TEST = False`, "Save Version" (Run All).
- `USE_VLSP = None`: dùng phần VLSP nếu có gắn; `True` bắt buộc có; `False` bỏ qua. `USE_SYNTH = True/False`: ảnh tổng hợp.
- **Trong lúc train**, sau mỗi epoch: `output/results.csv`, `output/fitness_log.jsonl`, `output/last.pt`, `output/best.pt`, `output/progress.json` (epoch, số file trong `/kaggle/working`). Phiên bị ngắt vẫn còn kết quả tới epoch gần nhất; chạy tiếp như lần 1 (gắn output làm input).
- **Dưới 500 file:** dữ liệu chép vào `/tmp/data` và `/tmp/vlsp`, ngoài output; số file được kiểm tra sau mỗi epoch và ở cuối (chạy thử trên máy: 16 file có VLSP, 33 file không VLSP).
- **Có VLSP:** không vẽ `train_batch*.jpg` (ảnh ghép batch train có thể chứa ảnh VLSP); cuối notebook kiểm tra output không có ảnh nào có thể là VLSP.
- Dev v2 được kiểm tra bằng sha256 các file dev (`31fa3e3e…`), cùng bộ đã dùng để chấm lại model lần 1 (`docs/finetune/yolo_stage1/dev_v2_labels.json`), để so trước/sau trên cùng nhãn.
