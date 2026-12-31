# Chạy `kaggle_qwen2_signcode.ipynb` (Qwen lần 2: 82 mã và OTHER) trên Kaggle

**Chưa train, chưa upload.** Trước khi train đầy đủ, cần:

1. **OTHER đủ 15%.** `meta.json` phải có `ready_for_full_run: true`. Nếu chưa đủ, notebook tự dừng khi `SMOKE_TEST = False`.
   - Phần thật gồm bảng và ứng viên bị loại chủ dự án đã duyệt trên frame TRAIN (tối đa 3 ảnh mỗi vết), cộng OTHER của VLSP.
   - Phần tổng hợp là mã ngoài danh sách đã duyệt: tối đa 5 ảnh mỗi mã, không quá một nửa OTHER.
2. **Giờ chạy đã duyệt** (chủ dự án, 2026-12-27): 1,5 epoch, 3 checkpoint, dev gọn 1.010 ảnh. Ước lượng khoảng 9,8 giờ, xem mục 6 của `docs/finetune/qwen_stage1_v2_plan.md`.
3. **Được phép upload** (chủ dự án, 2026-12-26): `kaggle_qwen2_vlsp.zip` và ảnh tổng hợp từ hình law_db được đưa lên Kaggle, chỉ dưới dạng dataset **Private**, và xoá sau khi train. Ghi tên dataset, ngày upload và ngày xoá vào bảng trong `docs/status.md`.

## 1. Tạo dữ liệu trên máy

```bash
python finetune/build_qwen2_data.py vlsp                 # ảnh cắt VLSP: phía train, và 36 khung thật phía dev
python finetune/build_qwen2_data.py synth                # 60 ảnh/mã trên frame TRAIN; dev tổng hợp 20 ảnh/mã trên frame DEV
python finetune/build_qwen2_data.py synth-other          # 5 ảnh/mã cho 77 mã ngoài danh sách, trên frame TRAIN
python finetune/build_qwen2_data.py review-synth-other   # trang duyệt từng mã ngoài danh sách (http://127.0.0.1:8772)
python finetune/build_qwen2_data.py review-rejected      # trang xem lại ứng viên bị loại (http://127.0.0.1:8771)
python finetune/build_qwen2_data.py other                # ảnh OTHER từ kết quả duyệt Roboflow, tối đa 3 ảnh mỗi vết
python finetune/build_qwen2_data.py progress             # tiến độ duyệt Roboflow: dev và train, bảng và biển
python finetune/build_qwen2_data.py pack                 # 2 zip + meta.json; in số lượng, phần OTHER còn thiếu, giờ ước lượng
```

- Duyệt thêm khung Roboflow hoặc xem lại ứng viên bị loại xong thì chạy lại `other`, rồi `pack`.
- Duyệt mã ngoài danh sách xong thì chỉ cần chạy lại `pack`.
- Duyệt thêm khung trên frame TRAIN thì nên chạy lại cả `synth` và `synth-other`, để ảnh dán không che khung mới. Lệnh dùng cùng seed. Một mã đã duyệt vẫn giữ kết quả duyệt nếu hình cắt không đổi.
- Danh sách dev gọn (seed 20261227) được chốt trong `meta.json` và `qwen2_data/dev_list.json`, kèm sha256. Notebook không chạy với một `dev.jsonl` khác.

Hai file zip:
- `data/external/kaggle_qwen2_signs.zip`, khoảng 80 MB, đã kiểm tra là không chứa file VLSP nào, cả theo tên lẫn theo nội dung.
- `data/external/kaggle_qwen2_vlsp.zip`, khoảng 2 MB, chỉ chứa ảnh cắt VLSP train.

## 2. Dataset, notebook, GPU

Làm như `finetune/KAGGLE.md`, mục 1 đến 3:
- Tạo hai dataset **Private**, mỗi zip một dataset, ví dụ `vn-sign-qwen2` và `vn-sign-qwen2-vlsp`. Ghi tên và ngày upload vào `docs/status.md`.
- Import `finetune/kaggle_qwen2_signcode.ipynb`.
- Add Input: cả hai dataset.
- Chọn GPU T4 và bật Internet.

## 3. Chạy

1. **Smoke test:** để nguyên `SMOKE_TEST = True` rồi bấm **Run All**.
   - Smoke test train 24 mẫu, 6 bước, rồi chấm 12 ảnh mỗi tập dev.
   - Xem ô cuối phần B: VRAM, số giây mỗi bước, giờ ước lượng cho lần train đầy đủ, và loss có NaN không.
   - Tải `results2_smoke/` về.
2. **Train đầy đủ:** chỉ làm khi đủ các điều kiện ở đầu trang.
   - Đặt `SMOKE_TEST = False`, rồi bấm **Save Version** → **Save & Run All**.
   - `EPOCHS = 1.5` và `N_CHECKPOINTS = 3` phải khớp `meta.json`, nếu không notebook dừng.
   - Một phiên Kaggle tối đa 12 giờ. Nếu bị dừng giữa chừng, gắn output của version đó làm input rồi chạy lại: notebook chạy tiếp từ checkpoint cuối, như lần 1.

## 4. Kết quả (`/kaggle/working/results2/`)

Ghi ngay trong lúc chạy, không đợi đến ô cuối:
- `outputs2/checkpoint-*/`: adapter của từng checkpoint, do Trainer lưu ngay khi tới checkpoint.
- `train_run.json`: ghi lại sau mỗi lần lưu checkpoint (`"partial": true`). Ô cuối phần B ghi bản đầy đủ.
- `checkpoints/<checkpoint>/`: `scores.json` (điểm, các tập, mọi câu trả lời) và `wrong_<tập>.jsonl`. Hai file này được ghi ngay khi chấm xong checkpoint đó, trước khi chấm checkpoint sau.
  - Nếu phải chạy lại phiên thứ hai, gắn output phiên trước làm input. Checkpoint nào đã chấm thì notebook dùng lại điểm, không chấm lại.

Nếu **không checkpoint nào đạt** điều kiện:
- notebook vẫn chạy hết, in "KHÔNG CHECKPOINT NÀO ĐẠT";
- `after.json` ghi `"verdict": "không checkpoint nào đạt"` và `best_checkpoint: null`;
- không có `best_adapter/`, `after_wrong_*` hay `confusions.json`;
- điểm và câu sai của cả 3 checkpoint vẫn nằm trong `checkpoints/`.

Ô cuối kiểm tra output:
- xoá `unsloth_compiled_cache`;
- đếm file, phải dưới 500 (ước chừng khoảng 100);
- báo nếu có file ảnh, hoặc file nào trùng byte với ảnh VLSP;
- ghi kết quả vào `output_check.json`.

Ở ô cuối:
- `after.json`:
  - bảng chọn checkpoint: điểm, điều kiện đạt hay không, lý do loại;
  - các số đo của từng checkpoint;
  - điểm theo từng tập dev của checkpoint được chọn;
  - `r55_full`: điểm trên đủ 504 ảnh dev Roboflow, để so với 97,0% của lần 1;
  - `real_new_exact_reported_only`: điểm 36 khung thật, **chỉ báo**, không dùng để chọn.
- `after_wrong_<tập>.jsonl` và `confusions.json`: các ảnh sai và bảng nhầm lẫn.
- `train_run.json` và `versions.json`: như lần 1.
- `best_adapter/`: chỉ có khi một checkpoint đạt cả hai điều kiện.

**Ngay sau khi chạy xong:**
- Xoá hai dataset.
- Xoá các version notebook đã gắn dataset VLSP, làm như `KAGGLE_VLSP_TEST1.md`.
- Ghi ngày xoá vào `docs/status.md`.
