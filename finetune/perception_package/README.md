# Perception SignCite (hướng B, profile b2): chạy trên máy GPU của nhóm

Gói này biến **một thư mục ảnh** thành **một file scene cho mỗi ảnh**. Các bước giống hệt Test 3 của nhóm perception:

1. **YOLO v2** tìm khung biển (ngưỡng 0,25, imgsz 640; chạy trên CPU như Test 3). Profile **b2** bỏ các khung có cạnh ngắn dưới 18 px.
2. **Qwen3.5-4B gốc** (không adapter) đọc vùng quanh mỗi khung: hình dạng, màu, số, biển phụ, bảng chỉ dẫn, bảng làn.
3. **Adapter mã biển** (checkpoint-834) gọi tên mã của mỗi khung (82 mã hoặc OTHER).
4. **Adapter đọc** (read_ft_v1, checkpoint-368) đọc lại số, đơn vị và biển phụ của các khung có mã trong danh mục, trừ bảng chỉ dẫn và bảng làn.
5. Code (không phải model) ghép scene (`vqa.perception.direction_b.assemble`).

**Cấu hình đã chốt** (nhóm perception, 1/1/2027, 12:10) là mặc định của script, không cần truyền tham số:
- `--reader readft --plates-source adapter`;
- **biển phụ chỉ lấy từ adapter đọc**;
- khung OTHER, bảng chỉ dẫn và bảng làn vẫn do model gốc đọc chữ, hướng và làn, nhưng **bỏ biển phụ model gốc đọc**.

Gói không gọi API và không cần Kaggle. Log chỉ ghi số đếm và thời gian, không in câu trả lời, chữ đọc được hay nội dung ảnh.

## Cần gì

- Linux và **một GPU NVIDIA có từ 12 GB VRAM trở lên**. Lúc chạy Test 3 trên T4 16 GB, VRAM cao nhất là 9,4 GB. Driver phải ≥ 580 vì dùng bánh xe CUDA 13.0.
- Python 3.11 đến 3.13, khoảng 25 GB đĩa: model gốc khoảng 9 GB, tải một lần từ Hugging Face.
- Internet ở lần đầu để tải `unsloth/Qwen3.5-4B`, revision `3764fa359b9082ea5a1e4a5e3ac3aaf6e9671636`. Cũng có thể đưa sẵn thư mục snapshot vào bằng `--base-dir`.

## Cài đặt

Một lệnh, trên máy Linux trống (Ubuntu/Debian, đã có driver NVIDIA):

```bash
unzip perception_gr2_package.zip && cd perception_gr2_package
bash install.sh
. .venv/bin/activate
```

`install.sh` **kiểm trước khi cài, sai là dừng**:
1. có GPU NVIDIA, VRAM ≥ 12 GB, driver ≥ 580;
2. đĩa còn ≥ 25 GB;
3. sha256 của mọi file model (`models/SHA256SUMS`).

Sau đó nó cài Python 3.11–3.13 kèm venv (qua apt nếu thiếu), tạo `.venv`, cài thư viện đã ghim trong `requirements.txt` (giống lúc chạy Test 3). Cuối cùng nó chạy `python run_perception.py verify --download`, lệnh này kiểm lại:
- GPU, VRAM, driver;
- sha256 model;
- sha256 của câu hỏi mã, prompt đọc và mẫu prompt adapter đọc;
- phiên bản thư viện so với bản ghim;
- torch có thấy CUDA;
- tải model gốc đúng revision.

Lúc chạy, `run` còn kiểm lại sha256, prompt, GPU, VRAM, driver và revision trước khi nạp model. Sai là dừng, không chạy gì.

## Bước 1, bắt buộc: chạy thử 60 ảnh train_dev và so với kết quả mẫu

60 ảnh lấy từ bộ VLSP của nhóm (`VLSP2025-MLQA-Natural/dataset/train data/train_images`). Danh sách id nằm ở `sample/ids.txt`. Gói không có ảnh nào.

```bash
python run_perception.py run --images "/đường/dẫn/VLSP2025-MLQA-Natural/dataset/train data/train_images" \
    --ids sample/ids.txt --out out_sample
python run_perception.py check --out out_sample
```

- Kết quả mẫu **chỉ có cấu hình đã chốt**. `check` từ chối thư mục chạy bằng `--reader` hay `--plates-source` khác.
- `check` so từng bước với kết quả Test 3 của nhóm perception:
  - khung YOLO;
  - sha256 của ảnh cắt;
  - câu trả lời thô của ba bước model;
  - scene cuối.

**Tiêu chí, chốt trước khi chạy** (nhóm perception, 1/1/2027; cũng ghi trong `config.json`, mục `check`):

| | Cần |
|---|---|
| Khung YOLO | khớp **60/60** ảnh |
| Ảnh cắt (sha256 ảnh cắt mã và ảnh cắt đọc) | khớp **60/60** ảnh |
| Scene cuối | khớp **từ 57/60 ảnh trở lên** |

- **In "ĐẠT" mới được chạy ảnh khác.**
- Danh sách ảnh lệch (id ảnh, tab, tên bước lệch) luôn được ghi ra `out_sample/check_differ.txt`; chi tiết ở `out_sample/check.json`. Trong đó chỉ có id ảnh và số đếm, không có nội dung.
- Câu trả lời thô của model có thể lệch ở vài khung vì GPU khác, lúc đó số lệch được báo trong `check.json`. Chỉ ba dòng trong bảng trên quyết định ĐẠT hay DỪNG.
- Nếu in **"DỪNG"**: không chạy ảnh khác; gửi `check.json`, `check_differ.txt` và `run.json` cho nhóm perception. Không sửa code, ngưỡng hay cấu hình để cho đạt.
- Scene mẫu **chính là kết quả Test 3 của cấu hình này** (`scenes_b2_readft_plates_adapter` của nhóm perception). Lúc đóng gói đã kiểm khớp từng file; điểm khác duy nhất là tên khung trong `unread`: `d001` đổi thành `<ảnh>/001`.

## Bước 2: chạy ảnh khác

```bash
python run_perception.py run --images /thư/mục/ảnh --out out_x
```

- **Bị ngắt thì chạy lại đúng lệnh đó** với cùng `--out`. Mỗi bước ghi từng dòng vào `out_x/*.jsonl`, nên các khung đã xong sẽ được bỏ qua.
- `--reader` và `--yolo-device` không đổi được giữa chừng. Muốn đổi thì dùng `--out` mới.
- `--plates-source` và `--schema` đổi được: chạy lại chỉ ghép lại scene, không chạy model.
- Id của scene là tên file ảnh, bỏ phần đuôi.

Tuỳ chọn:

| Tuỳ chọn | Giá trị | Nghĩa |
|---|---|---|
| `--plates-source` | `adapter` (**mặc định, đã chốt**), `all`, `none` | `adapter`: chỉ giữ biển phụ do adapter đọc. `all`: giữ cả biển phụ model gốc đọc. `none`: bỏ mọi biển phụ. Chỉ dùng giá trị khác `adapter` khi nhóm perception yêu cầu; kết quả mẫu không có các giá trị đó |
| `--reader` | `readft` (**mặc định, đã chốt**), `base` | `base`: không chạy bước 4 (số lấy từ model gốc). Chỉ dùng khi nhóm perception yêu cầu |
| `--schema` | `theirs` (mặc định), `ours` | `theirs`: bỏ trường `Sign.board_family`, vì `Sign` của nhánh `feat/finetune-perception` không có trường này và từ chối trường lạ. `ours`: giữ nguyên |
| `--ids` | file | chỉ chạy các id trong file, mỗi dòng một id |
| `--yolo-device` | `cpu` (mặc định), `0`… | Test 3 chạy YOLO trên CPU. Chạy trên GPU nhanh hơn nhưng khung có thể lệch chút ít |
| `--base-dir` | thư mục | snapshot model gốc có sẵn ở máy; tên thư mục phải là revision |

## Sau khi chạy xong trên máy thuê: tải về rồi xoá

1. **Tải kết quả về máy mình trước.** Cần tải các thư mục `out_*` (gồm `scenes/`, các file `*.jsonl`, `run.json`, `check.json`, `check_differ.txt`), rồi kiểm xem đã đủ file chưa.
2. **Rồi xoá khỏi máy thuê**: ảnh VLSP, gói, model, kết quả và cache. Ví dụ:

   ```bash
   rm -rf "/đường/dẫn/VLSP2025-MLQA-Natural"          # ảnh VLSP (và mọi bản chép khác)
   rm -rf ~/perception_gr2_package ~/perception_gr2_package.zip   # gói: script, model, .venv, out_*
   rm -rf ~/.cache/huggingface ~/.cache/pip                        # model gốc đã tải, cache pip
   ```

3. Xong thì huỷ máy thuê. Không để ảnh VLSP hay kết quả lại trên máy, ổ đĩa hay snapshot của nhà cung cấp.

## Đầu ra

- `out_x/scenes/<id>.json`: `{"scene": …, "dropped": […], "unread": […], "issues": […], "raw_codes": {…}}`, định dạng như thư mục `eval/runs/vlsp_test3/scenes_*` của Test 3.
  - `scene` là một `vqa.schemas.SceneGraph` (schema 1.2, thêm bảng chỉ dẫn của 1.3). Trên nhánh của nhóm, đọc bằng `SceneGraph.model_validate(json.load(f)["scene"])`.
  - Ảnh không ghép được scene thì có `{"scene": {"scene_id": id}}`: không có biển nào.
- `out_x/boxes.jsonl`, `reads_base.jsonl`, `codes.jsonl`, `reads_ft.jsonl`: câu trả lời thô từng khung. Đây là đầu ra của model, không phải nhãn.
- `out_x/run.json`: tuỳ chọn, sha256 model, GPU, VRAM cao nhất, số giây mỗi khung, phiên bản thư viện.

**Đầu ra có chữ đọc được trên ảnh.** Không đưa lên chỗ public: không đưa lên repo public, không đưa lên Kaggle public.

## Thời gian ước tính

Số đo trên T4 ở Test 3: đọc bằng model gốc 6,1 s/khung, mã 1,7 s/khung, adapter đọc 3,4 s/khung. Khoảng 54% số khung đi qua adapter đọc. Trung bình mỗi ảnh có 2,2 khung sau b2.

| | T4 (đã đo) | GPU 24–32 GB đời mới (ước, chưa đo) |
|---|---|---|
| Nạp model lần đầu (chưa tính tải) | 2–4 phút | 1–2 phút |
| Mỗi ảnh | khoảng 21 s | khoảng 6–8 s |
| 60 ảnh mẫu | khoảng 25 phút | khoảng 8–10 phút |
| 100 ảnh | khoảng 35 phút | khoảng 12 phút |

YOLO trên CPU mất thêm khoảng 0,5–1 s mỗi ảnh. Khung nào có câu trả lời dài (chạm 384 token ở bước 2) thì chậm hơn.

## Trong gói có gì

- `install.sh`: cài một lệnh. `run_perception.py`: script. `config.json`: mọi hằng số của Test 3, sha256 model, tiêu chí `check`, yêu cầu GPU.
- `models/`: YOLO v2 (`yolo26m_roboflow_sign_v2_best.pt`), 2 adapter LoRA (chỉ `adapter_config.json` và `adapter_model.safetensors`), kèm 3 manifest `.yaml`.
- `src/`: phần code của repo SignCite mà bước ghép cần: `vqa/`, danh mục biển `kb/*.yaml`, `prompts/direction_b/`.
- `sample/`:
  - `ids.txt`: 60 id ảnh train_dev;
  - `reference/*.jsonl`: khung, sha256 ảnh cắt và câu trả lời của Test 3;
  - `scenes/`: scene của cấu hình đã chốt;
  - `sample.json`: số đếm.

  Tất cả là đầu ra của model trên train_dev. Không có ảnh, câu hỏi, đáp án hay nhãn.
- `package_check.json`: kết quả kiểm lúc đóng gói: không có file ảnh; không file nào trùng byte với ảnh train; không có câu hỏi hay đáp án train_dev trong các file chữ.
