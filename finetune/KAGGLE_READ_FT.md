# Kaggle: fine-tune đọc số và biển phụ (read_ft_v1)

Notebook `finetune/kaggle_read_ft.ipynb` (sinh bằng `python finetune/make_nb_read_ft.py`). Dữ liệu: `python finetune/read_ft_data.py pack`.
Chủ dự án cho phép upload ảnh cắt vlsp_train_clean và ảnh tổng hợp từ law_db cho lần này (2026-12-31): **Private, xoá sau khi train**.

## 1. Trên máy, trước khi upload

- `data/external/kaggle_read_ft.zip` (17,1 MB, sha256 `cbf5435a…`): 2.000 ảnh train + 200 ảnh dev tổng hợp, `meta.json`,
  `read_ft_scorer.py`, `schemas.py`. Không có file VLSP (đã so tên và nội dung với 1.945 file VLSP).
- `data/external/kaggle_read_ft_vlsp.zip` (2,6 MB, sha256 `8c4e7703…`): 122 ảnh cắt vlsp_train_clean (50 train, 72 dev).
- So sha256 với `data/external/read_ft/pack.json` trước khi upload.

## 2. Upload và gắn input

1. Tạo 2 dataset **Private**: một cho mỗi zip (Kaggle tự giải nén).
2. Notebook mới, import `kaggle_read_ft.ipynb`, Accelerator **GPU T4** (một GPU), Internet bật (tải model và thư viện).
3. Add Input: cả 2 dataset.

## 3. Smoke test (trưa 1/1)

- Để nguyên `SMOKE_TEST = True`, Run All. Chạy vài mẫu, 6 bước, 3 checkpoint, chấm 12 + 12 ảnh dev.
- Xem ô "train_run.json": `seconds_per_step_median`, `loss_finite`, `full_run.train_hours_estimate` và dòng "Ước lượng train đầy đủ".
  Nếu vượt 6 giờ, báo chủ dự án trước khi train.
- Smoke test thường ra "không checkpoint nào đạt" (mới train vài bước): bình thường, không đổi gì.
- Tải `results_readft_smoke/` về, xoá output.

## 4. Train đầy đủ (tối 1/1)

- Đặt `SMOKE_TEST = False`, Save Version → Save & Run All (chạy nền). 2 epoch, 3 checkpoint cách đều.
- Sau mỗi checkpoint: `results_readft/checkpoints/<checkpoint>/scores.json` và `results_readft/adapters/<checkpoint>/` được ghi ngay.
  Nếu phiên bị ngắt: gắn output của lần chạy trước làm input rồi chạy lại; notebook chạy tiếp từ checkpoint cuối và dùng lại điểm đã chấm.
- Kết quả: `results_readft/after.json`. Có checkpoint đạt: `best_adapter_readft/` và `best_adapter_sha256`.
  **Không checkpoint nào đạt:** ghi "không checkpoint nào đạt", không có best adapter, **không nới điều kiện**; điểm và adapter của cả 3 vẫn có.
- Tải `results_readft/` (và `best_adapter_readft/` nếu có) về máy.

## 5. Chạy lại Test 3, chỉ thay bước đọc

1. Trên máy: `python eval/vlsp_test3.py notebook-readft --adapter-sha256 <best_adapter_sha256 trong after.json>`
   → `finetune/kaggle_vlsp_test3_readft.ipynb` (79 trên 148 khung được đọc lại; mã lấy từ câu trả lời đã lưu của Test 3)
   và `eval/runs/vlsp_test3/readft_jobs.json` (danh sách khung; chỉ ở máy, không commit). Notebook không nhúng danh sách này:
   nó đọc file từ input và kiểm tra số khung và sha256.
2. Kaggle: gắn dataset Test 3 cũ (`kaggle_vlsp_test3.zip`, đúng bản đã chạy) kèm `readft_jobs.json` (cùng dataset Private)
   và adapter vừa chọn (dataset Private), GPU T4, Run All.
3. Tải `results_test3_readft/reads_ft.jsonl` về `eval/runs/vlsp_test3/kaggle/`, rồi:
   `python eval/vlsp_test3.py report --predictions eval/runs/vlsp_test3/kaggle/predictions.jsonl --reads eval/runs/vlsp_test3/kaggle/reads.jsonl --reads-ft eval/runs/vlsp_test3/kaggle/reads_ft.jsonl`
   → `docs/finetune/test3_yolo_qwen/vlsp_test3_readft.json` và `eval/runs/vlsp_test3/scenes_readft/`. Không chỉnh gì theo kết quả.

## 6. Xoá sau khi xong

Xoá 2 dataset read_ft (và dataset Test 3 sau lần chạy lại), ghi ngày xoá vào `docs/status.md`.
