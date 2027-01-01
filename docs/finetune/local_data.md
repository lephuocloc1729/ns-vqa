# Dữ liệu perception không có trong repo (2026-12-31)

Repo này public. Vì vậy nhánh `perception-finetune-gr2` **chỉ có code**: code `.py`, notebook không có
output, test, cấu hình, manifest model `.yaml`, tài liệu và số liệu tổng (`*_summary.json`). Các thứ sau
không có trong repo:
- nhãn mới;
- kết quả theo từng ảnh hay từng câu;
- ghi chú bàn giao.

Tất cả nằm trong `perception_gr2_data.zip`, gửi riêng cho nhóm. Giải nén zip **ở thư mục gốc của repo**, vì
zip giữ nguyên cấu trúc thư mục. Các đường dẫn này đều đã có trong `.gitignore`, nên không bị commit nhầm.

Bộ dữ liệu VLSP (`VLSP2025-MLQA-Natural/`, hoặc `$VQA_DATASET_DIR`) và `data/external/` (Roboflow, các zip
Kaggle, ảnh tổng hợp) vẫn lấy như cũ, xem `CLAUDE.md` và `finetune/KAGGLE*.md`. Trọng số đặt trong `models/`,
kiểm bằng sha256 trong manifest `models/*.yaml`.

## File nào, đặt ở đâu, code nào đọc

| Đường dẫn | Là gì | Code đọc |
|---|---|---|
| `data/annotations/vlsp_boxes_v1/{boxes.jsonl, assignment.json}` | nhãn khung, mã và nội dung của 60 ảnh train_dev (chỉ đọc) | `tools/annotate_boxes/`, `eval/score_detection.py`, `eval/vlsp_signcode_test1*.py`, `eval/vlsp_test3.py`, `finetune/read_ft_data.py` |
| `data/annotations/vlsp_train_boxes_v1/{boxes.jsonl, assignment.json}` | nhãn của VLSP train sạch (vlsp_train_clean) | `tools/annotate_boxes/`, `finetune/build_qwen2_data.py`, `finetune/read_ft_data.py`, `finetune/yolo_v2_data.py` |
| `data/annotations/roboflow_board_audit_v1.jsonl` | rà bảng chỉ dẫn trên khung Roboflow | `finetune/board_audit.py`, `finetune/extra_boxes.py` |
| `data/annotations/roboflow_extra_boxes_v1.jsonl` | khung bổ sung trên khung Roboflow (máy đề xuất, người duyệt) | `finetune/extra_boxes.py`, `finetune/rebuild_yolo_extra.py`, `finetune/build_qwen2_data.py` |
| `data/annotations/qwen2_rejected_review_v1.jsonl`, `qwen2_synth_other_review_v1.jsonl` | duyệt ảnh tổng hợp của Qwen lần 2 | `finetune/build_qwen2_data.py` |
| `docs/finetune/stage1_signcode/vlsp_test1.json` | Test 1, chi tiết theo từng biển | `eval/vlsp_signcode_test1.py` ghi ra |
| `docs/finetune/stage1b_signcode_v2/vlsp_test1_r2.json` | Test 1 lần 2, theo từng biển | `eval/vlsp_signcode_test1_r2.py` |
| `docs/finetune/stage1b_signcode_v2/after_wrong_*.jsonl`, `checkpoints/*/{scores.json, wrong_*.jsonl}` | điểm và câu sai theo từng ảnh cắt, mỗi checkpoint | `finetune/qwen2_results.py` ghi ra |
| `docs/finetune/test3_yolo_qwen/vlsp_test3*.json` | Test 3, chi tiết theo từng biển và từng khung | `eval/vlsp_test3.py report` ghi ra |
| `docs/finetune/yolo_stage1/vlsp_test2.json`, `yolo_stage2/vlsp_test2_r2.json` | Test 2, theo từng ảnh | `eval/score_detection.py` ghi ra |
| `docs/finetune/yolo_stage2/{stats.json, fitness_log.jsonl, results.csv}` | thống kê bộ YOLO v2 (có danh sách khung bị bỏ) và log từng epoch | `finetune/yolo_v2_data.py`, `finetune/eval_yolo_local.py` |
| `docs/finetune/stage2_read_ft/checkpoints/checkpoint-{184,368,552}/scores.json` | fine-tune bước đọc: câu trả lời và điểm theo từng ảnh dev (200 tổng hợp + 72 biển thật), mỗi checkpoint. **Chưa có trong zip** (2027-01-01): sẽ thêm khi đóng gói lại, sau Test 3 và lần chấm model gốc | `kaggle_read_ft.ipynb` ghi ra (`finetune/make_nb_read_ft.py`); số tổng ở `after.json` cùng thư mục |
| `eval/runs/vlsp_test3/readft_jobs.json` | danh sách 79 khung chạy lại Test 3 bằng adapter đọc (id khung, mã dự đoán đã lưu, câu hỏi); input của `finetune/kaggle_vlsp_test3_readft.ipynb`, notebook không nhúng nó (2027-01-01) | `python eval/vlsp_test3.py notebook-readft` tạo lại |
| `HANDOFF.md` | ghi chú bàn giao | không |

Repo chỉ giữ số tổng, ở các file `*_summary.json` cạnh file gốc. Chúng không có id ảnh, id khung hay chữ
đọc được.

## Chạy lại khi thiếu file

Test cần nhãn hoặc dữ liệu thì tự skip và ghi lý do (ví dụ "labels not on this machine"). Để chạy đủ:
1. Giải nén `perception_gr2_data.zip` ở gốc repo.
2. Đặt bộ VLSP và `data/external/` như trong `CLAUDE.md`.
3. Chạy `pytest` (engine chạy trong WSL: `.venv-linux/bin/python -m pytest`).

Không train trên train_dev (`docs/finetune/parser_errors.md`, `CLAUDE.md`).
