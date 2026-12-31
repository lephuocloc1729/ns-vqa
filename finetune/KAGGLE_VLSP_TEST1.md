# Chạy Test 1 (mã biển trên khung VLSP) trên Kaggle: `kaggle_vlsp_test1.ipynb`

Notebook chạy Qwen3.5-4B gốc và bản gắn LoRA mã biển trên 105 ảnh cắt từ VLSP train_dev, rồi ghi
`predictions.jsonl`. **Dataset chứa ảnh cắt VLSP: để Private và xoá ngay sau khi chạy** (chủ dự án cho phép ngày
2026-12-23 với đúng điều kiện này). Cần tài khoản Kaggle đã xác minh số điện thoại để dùng GPU và Internet.

## 1. Đóng gói và upload

1. Trên máy: `python eval/vlsp_signcode_test1.py pack`. Lệnh tạo `data/external/kaggle_vlsp_test1.zip` (khoảng 1,8 MB),
   gồm `index.json` và `crops/` (105 ảnh). Lệnh tự kiểm tra zip không có file nào khác và không file nào trùng một file VLSP.
   Nếu An đã sửa nhãn sau lần đóng gói trước, hãy chạy lại lệnh này trước khi upload.
2. kaggle.com → **Datasets** → **+ New Dataset** → kéo zip vào. Sau khi Kaggle giải nén, phải thấy `index.json` và `crops/`.
3. Đặt tên, ví dụ `vlsp-test1-crops`. **Visibility: Private.** Bấm **Create**. Không chia sẻ dataset, không thêm cộng tác viên.
4. Ghi tên dataset và ngày upload vào `docs/status.md`, mục "Stage 1 on VLSP (Test 1)".

## 2. Tạo notebook và gắn 3 input

1. **Code** → **+ New Notebook** → **File** → **Import Notebook** → chọn `finetune/kaggle_vlsp_test1.ipynb`.
2. Ở cột phải, dùng **Add Input** để gắn đủ 3 input:
   - **Datasets** → `vlsp-test1-crops` (vừa tạo);
   - **Datasets** → `vn-sign-crops` (dataset train đã có; notebook chỉ lấy `meta.json`, là câu hỏi 55 mã);
   - **Notebook Output Files** → notebook perception đã train, đúng version có thư mục `best_adapter/`.

   Notebook tự tìm cả 3 dưới `/kaggle/input/`. Nó dừng nếu:
   - thiếu một input hoặc có hai bản của cùng một input;
   - sha256 của `adapter_model.safetensors` khác giá trị ghi trong `models/qwen35_4b_signcode_lora.yaml`;
   - câu hỏi khác câu hỏi lúc đóng gói.
3. **Session options:** Accelerator **GPU T4 x2** (notebook chỉ dùng 1 GPU), Internet **On**.
   **Persistence: tắt (No persistence)**, để ảnh không ở lại trong phiên.

## 3. Chạy

- **Run All** trong phiên tương tác là đủ: khoảng 15–25 phút, phần lớn là cài thư viện và tải model; 210 lượt chạy
  (105 khung × 2 bản) mất vài phút. Không cần **Save Version**, và không tạo version thì sau này ít thứ phải xoá hơn.
- Notebook không in ảnh hay đường dẫn ảnh, chỉ in số đếm. Ô cuối kiểm tra `predictions.jsonl` có đủ 210 dòng.
- Nếu phiên bị ngắt giữa chừng: chạy lại từ đầu trong cùng phiên. Các khung đã có trong `predictions.jsonl` được bỏ qua.

## 4. Tải kết quả về máy

1. Cột phải → **Output** (hoặc cây thư mục `/kaggle/working/results/`): tải `predictions.jsonl` và `run.json` về
   `eval/runs/vlsp_signcode_test1/`.
2. Trên máy: `python eval/vlsp_signcode_test1.py report --predictions eval/runs/vlsp_signcode_test1/predictions.jsonl`.
   Lệnh này ghi:
   - `eval/runs/vlsp_signcode_test1/report.md` (bảng);
   - `boxes.html` (từng khung kèm ảnh cắt; chỉ ở máy này);
   - `docs/finetune/stage1_signcode/vlsp_test1.json` (chỉ id và mã).

   Nếu nhãn đã đổi sau lần đóng gói, báo cáo ghi rõ các khung bị đổi; số liệu vẫn tính theo nhãn lúc đóng gói.

## 5. XOÁ sau khi xong (làm ngay khi đã có báo cáo)

1. **Dataset:** mở trang dataset `vlsp-test1-crops` → **Settings** (hoặc menu **⋮**) → **Delete Dataset** → xác nhận.
2. **Notebook và mọi version của nó:**
   - Nếu chỉ chạy tương tác (không Save Version): **Stop Session** trước, rồi xoá notebook. Vào trang notebook → menu
     **⋮** → **Delete**. Nếu không có mục đó: **Your Work** → **Code** → menu **⋮** của notebook → **Delete**.
   - Nếu đã Save Version: mở **Version history**, với từng version chọn **⋮** → **Delete version**. Sau đó xoá luôn
     notebook như trên. Xoá notebook sẽ xoá output của mọi version.
3. **Kiểm tra lại:** vào **Your Work** → **Datasets** và **Code**, xác nhận không còn `vlsp-test1-crops` và notebook
   Test 1. Mở **Your Work** → **Datasets** → lọc **Private** để chắc chắn.
4. Điền ngày xoá vào `docs/status.md`, mục "**Deleted:** …".
5. Zip trên máy (`data/external/kaggle_vlsp_test1.zip`, đã gitignore) có thể giữ để chạy lại, hoặc xoá; ghi lựa chọn vào cùng mục.

Tên các nút ở trên theo giao diện Kaggle cuối năm 2026. Nếu Kaggle đổi chỗ, hãy tìm mục "Delete" trong menu **⋮** của
dataset hoặc notebook.

---

# Lần 2: Qwen gốc và adapter lần 2, câu hỏi lần 2: `kaggle_vlsp_test1_r2.ipynb`

Chạy lại đúng 105 khung của `kaggle_vlsp_test1.zip` (không đóng gói lại), cả Qwen gốc và adapter lần 2 (checkpoint-834) đều với câu
hỏi lần 2 (82 mã và OTHER). **Chủ dự án cho phép upload lại zip này ngày 2026-12-29: Private, xoá sau khi chạy.** Kết quả không
dùng để chọn checkpoint hay sửa dữ liệu.

## 1. Trên máy, trước khi upload

1. Chép adapter lần 2 vào `models/qwen35_4b_signcode_v2_lora/` và kết quả vào `docs/finetune/stage1b_signcode_v2/`, rồi:
   `python finetune/qwen2_results.py check --write` (ghi manifest `models/qwen35_4b_signcode_v2_lora.yaml`).
2. `python eval/vlsp_signcode_test1_r2.py check-zip`: zip vẫn là bản lần 1 đã chạy (sha256
   `aad9ff909efc8fbf58447e881b55a633f7c2ddb44bf48c2155d87892fbcfa430`, 105 khung, không file nào trùng file VLSP).
3. `python eval/vlsp_signcode_test1_r2.py notebook`: ghi `finetune/kaggle_vlsp_test1_r2.ipynb` với sha256 của adapter lấy từ
   manifest. Nếu chưa có manifest, notebook dừng ngay ô đầu.

## 2. Upload và gắn input (2 cái)

1. **Dataset ảnh cắt:** upload `data/external/kaggle_vlsp_test1.zip` như lần 1 (mục 1 ở trên), **Private**. Ghi tên và ngày vào
   `docs/status.md`, mục Test 1 lần 2.
2. **Adapter lần 2:** gắn output của notebook train lần 2 (**Add Input** → **Notebook Output Files**; chủ dự án giữ notebook
   này đến sau Test 1, 2026-12-29). Không upload adapter riêng. Notebook tìm mọi `adapter_model.safetensors` dưới `/kaggle/input/`
   và chỉ dùng file có đúng sha256 trong manifest (`8a8b214d…`, của checkpoint-834; các checkpoint 278 và 556 bị bỏ qua).
3. Không cần gắn dataset train: câu hỏi lần 2 nằm sẵn trong notebook và được kiểm sha256.
4. **Session options:** GPU T4, Internet On, Persistence tắt.

## 3. Chạy, tải về, báo cáo

1. **Run All** (khoảng 20–30 phút; 210 lượt chạy). Ô cuối kiểm tra `results_r2/predictions.jsonl` có 210 dòng và output không
   có file ảnh nào.
2. Tải `results_r2/predictions.jsonl` và `results_r2/run.json` về `eval/runs/vlsp_signcode_test1_r2/`.
3. `python eval/vlsp_signcode_test1_r2.py report --predictions eval/runs/vlsp_signcode_test1_r2/predictions.jsonl` ghi:
   - `eval/runs/vlsp_signcode_test1_r2/report.md` và `boxes.html` (chỉ ở máy này);
   - `docs/finetune/stage1b_signcode_v2/vlsp_test1_r2.json` (chỉ id và mã).

   Báo cáo có 3 nhóm: 46 khung thuộc 55 mã (so với lần 1: 44/46), 19 khung thuộc 27 mã mới, 40 khung còn lại (đáp án đúng là
   OTHER), và từng khung R.306, R.420, P.131c.

## 4. Xoá sau khi xong

Như mục 5 ở trên: xoá dataset ảnh cắt, notebook Test 1 lần 2 và mọi version của nó, rồi **cả notebook train lần 2** (nó từng gắn
dataset VLSP; adapter đã có bản trên máy và trên Google Drive); kiểm tra lại trong
**Your Work**; điền ngày xoá vào `docs/status.md`.

# Test 3: YOLO v2 rồi Qwen (đọc nội dung + nhận mã), một lần chạy: `kaggle_vlsp_test3.ipynb`

YOLO v2 (`models/yolo26m_roboflow_sign_v2.yaml`) chạy **trên máy** với 60 ảnh train_dev, ngưỡng cố định 0,25. Mỗi khung có 2 ảnh
cắt: `crops/` (đúng cách cắt của Qwen, để nhận mã) và `reads/` (rộng hơn, xuống dưới biển, để đọc biển phụ). Notebook nạp
Qwen3.5-4B một lần: model gốc (chưa gắn adapter) đọc nội dung ra JSON theo `prompts/direction_b/read_v1`, rồi gắn adapter lần 2
(checkpoint-834) để nhận mã. **Chủ dự án cho phép upload zip này ngày 2026-12-31: Private, xoá sau khi chạy.** Tiêu chí của bước
đọc ghi sẵn trong `docs/status.md` trước khi chạy. Kết quả không dùng để chỉnh ngưỡng, prompt, cách cắt hay chọn checkpoint.

## 1. Trên máy, trước khi upload

1. `python eval/vlsp_test3.py detect` (trong WSL, cần ultralytics): `eval/runs/vlsp_test3/detections.json`.
2. `python eval/vlsp_test3.py pack`: cắt 2 loại ảnh và ghi `data/external/kaggle_vlsp_test3.zip`. Zip chỉ có `index.json` (id khung
   `d001`…, mã ảnh, toạ độ, cờ "nhỏ", tên 2 ảnh cắt), `crops/` và `reads/`. **Không có nhãn hay đáp án.** Lệnh kiểm tra zip không có
   file nào khác và không file nào trùng file VLSP.
3. `python eval/vlsp_test3.py notebook`: ghi `finetune/kaggle_vlsp_test3.ipynb` (số khung, sha256 adapter, câu hỏi đọc và sha256 của nó).

## 2. Upload và gắn input (2 cái)

1. **Dataset ảnh cắt:** upload `data/external/kaggle_vlsp_test3.zip`, **Private**. Ghi tên và ngày vào `docs/status.md`, mục Test 3.
2. **Adapter lần 2:** như Test 1 lần 2 (output của notebook train lần 2, hoặc dataset private chứa adapter). Notebook chỉ dùng file
   có đúng sha256 `8a8b214d…`.
3. **Session options:** GPU T4, Internet On, Persistence tắt.

## 3. Chạy, tải về, báo cáo

1. **Run All** (ước khoảng 30–50 phút: 148 lượt đọc, mỗi lượt vài giây đến khoảng 30 giây, và 148 lượt nhận mã). Ô cuối kiểm tra
   `reads.jsonl` và `predictions.jsonl` đủ 148 id, và output không có ảnh.
2. Tải `results_test3/reads.jsonl`, `results_test3/predictions.jsonl` và `results_test3/run.json` về `eval/runs/vlsp_test3/`.
3. `python eval/vlsp_test3.py report --predictions eval/runs/vlsp_test3/predictions.jsonl --reads eval/runs/vlsp_test3/reads.jsonl`
   ghi `docs/finetune/test3_yolo_qwen/vlsp_test3.json` (chỉ id, mã và số liệu) và scene ghép của từng ảnh vào `eval/runs/vlsp_test3/scenes/`.

## 4. Xoá sau khi xong

Xoá dataset ảnh cắt, notebook Test 3 và mọi version của nó; kiểm tra lại trong **Your Work**; điền ngày xoá vào `docs/status.md`.
