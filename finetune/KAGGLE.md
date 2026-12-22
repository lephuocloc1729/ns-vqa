# Chạy `kaggle_perception_crops.ipynb` trên Kaggle

Cần tài khoản Kaggle **đã xác minh số điện thoại**; chưa xác minh thì không bật được GPU và Internet.

## 1. Tạo Kaggle Dataset PRIVATE từ zip

1. Trên máy: `python finetune/build_crop_sft.py`. Lệnh này tạo `data/external/kaggle_crops.zip` (khoảng 58 MB) và tự kiểm tra
   zip không chứa file nào của VLSP. Nếu `summary.json` chưa cho phép train, lệnh sẽ dừng.
2. Vào kaggle.com → **Datasets** → **+ New Dataset**.
3. Kéo `kaggle_crops.zip` vào. Kaggle tự giải nén; sau khi tải lên phải thấy `train.jsonl`, `dev.jsonl`, `meta.json` và thư mục `crops/`.
4. Đặt tên, ví dụ `vn-sign-crops`. **Visibility: Private.** Bấm **Create**.
5. Đừng chia sẻ dataset hay đổi nó sang Public.

## 2. Tạo notebook và gắn dataset

1. **Code** → **+ New Notebook** → **File** → **Import Notebook**, rồi chọn `finetune/kaggle_perception_crops.ipynb`.
2. Ở cột phải, bấm **Add Input** → **Your Work / Datasets** → chọn `vn-sign-crops` → **Add**.
   Notebook tự tìm `train.jsonl` dưới `/kaggle/input/`, nên không cần sửa đường dẫn.

## 3. Bật GPU T4 và Internet

Ở cột phải, mục **Session options** (hoặc menu **Settings**):

- **Accelerator:** chọn **GPU T4 x2**. Notebook chỉ dùng 1 GPU. Notebook được viết cho T4, không chọn P100.
- **Internet:** bật **On**, để cài thư viện và tải model từ Hugging Face.
- **Persistence** (nếu có): chọn **Files only**, để giữ checkpoint trong `/kaggle/working` khi phiên khởi động lại.

## 4. Chạy

1. **Smoke test:** để nguyên `SMOKE_TEST = True` rồi bấm **Run All**. Tốn khoảng 20–40 phút, phần lớn là cài thư viện, tải model và chạy baseline trên 504 ảnh dev.
   - Xem ô cuối phần B: VRAM cao nhất, số giây mỗi bước, ước lượng giờ train đầy đủ, và loss có NaN không.
   - Tải `results_smoke/` về (cột phải → Output).
2. **Train đầy đủ:** chỉ làm khi smoke test ổn. Đặt `SMOKE_TEST = False` → **Save Version** → **Save & Run All (Commit)**.
   Notebook chạy nền tối đa 12 giờ, kể cả khi đóng trình duyệt.
3. **Chạy tiếp nếu bị dừng giữa chừng:** mở notebook → **Add Input** → **Notebook Output Files**, chọn version vừa chạy.
   Chạy lại sẽ chép `outputs/checkpoint-*` về và train tiếp từ checkpoint cuối.
4. **Kết quả** (thư mục `/kaggle/working/`, tab Output):
   - `results/baseline.json` và `baseline_wrong.jsonl`: điểm trước khi train và các ảnh sai;
   - `results/after.json` và `after_wrong.jsonl`: điểm sau khi train, checkpoint được chọn, so với baseline trên cùng ảnh;
   - `results/train_run.json`: VRAM, thời gian, loss;
   - `results/versions.json`: phiên bản thư viện thực tế;
   - `best_adapter/`: LoRA của checkpoint có điểm dev cao nhất.

Hạn mức GPU miễn phí của Kaggle khoảng 30 giờ mỗi tuần. Xem số giờ còn lại ở trang cá nhân → **Settings**.
