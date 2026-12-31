# Lỗi của parser fine-tune: các LOẠI lỗi (2026-12-31)

Cho người làm parser (đầu ra theo `vqa/parsing/wire.py`). Tài liệu này chỉ mô tả **loại** lỗi và số lượng.
Không có câu hỏi, đáp án hay mã câu hỏi nào của train_dev.

> **Không được train trên train_dev.** train_dev (87 câu) là tập dev để đo. Không đưa câu nào của nó, kể cả
> viết lại hay đổi từ, vào dữ liệu train, few-shot hay quy tắc. Cũng không sửa riêng cho từng câu. Muốn có
> dữ liệu cho một loại lỗi dưới đây thì tự soạn câu mới, hoặc lấy từ train (trừ train_dev và
> train_validation).

## Cách đo

- 87 câu train_dev được chạy qua engine, dùng scene đã lưu và chương trình parser_ft đã lưu
  (`eval/dev_scene_answers.py`, profile phase54, tắt fallback, không gọi API).
- Mỗi câu mất điểm được quy cho một nguyên nhân: YOLO, khung thừa, mã, OTHER, đọc nội dung, parser hay luật.
- Trên scene của Test 3, parser là nguyên nhân của **13 câu, mất 12,5 điểm**. Đây là nguyên nhân lớn thứ hai,
  sau luật (16 điểm).
- Trạng thái chương trình của parser_ft trên 87 câu:
  - 84 hợp lệ;
  - 2 `out_of_scope`;
  - 1 không đọc được (`null`, không phải object).

## Các loại lỗi

| # | Loại | Số câu | Hệ quả |
|---|---|---|---|
| 1 | Chọn biển bằng màu, hình dạng hoặc nhóm ("biển nền xanh", "biển tam giác", "biển phụ"…) | 4 | `program_cannot_run` hoặc chọn sai biển |
| 2 | Chép sai thuộc tính có trong câu (câu nói một màu, chương trình ghi màu khác) | 1 | chọn sai biển |
| 3 | Chọn sai intent | 2 | trả lời một câu hỏi khác |
| 4 | Lật ngược câu hỏi (`expect: false` cho câu hỏi "có được … không") | 1 | đáp án ngược |
| 5 | Gán `out_of_scope` cho câu hệ thống trả lời được | 2 | không trả lời |
| 6 | Tự đặt `missing_slots` không có trong schema | 1 | `missing_slot`, không trả lời |
| 7 | Không trả về chương trình (`null`) | 1 | `parse_failed` |
| 8 | Câu ghép đã tách thành nhiều phần nhưng vẫn mất điểm (chưa rõ do parser hay do đọc bảng) | 1 | một phần sai |

Chi tiết từng loại:

1. **Selector theo hình thức.**
   - Câu hỏi gọi biển bằng màu nền, hình dạng hay "biển phụ". Parser chuyển nguyên văn thành
     `sign: {background: …}`, `{shape: …}` hay `{category: "auxiliary"}`.
   - Engine thường không giải được các selector này, vì scene không phải lúc nào cũng ghi màu và hình. Biển phụ
     lại là plate của biển chính, không phải một biển riêng.
   - Nên làm: khi trong ảnh chỉ có một biển hợp với mô tả, dùng `{only: true}`. Chỉ dùng màu hoặc hình khi câu
     hỏi thật sự cần phân biệt giữa nhiều biển.
   - Câu hỏi về biển phụ nên hỏi theo biển chính và plate của nó.
2. **Sai thuộc tính đã nói rõ.** Câu hỏi nêu một màu, chương trình ghi màu khác. Thuộc tính có trong câu hỏi
   phải được chép đúng.
3. **Sai intent.**
   - Hỏi phạm vi hiệu lực của một biển cấm ("từ đâu đến đâu") bị chuyển thành câu hỏi về khung giờ cấm
     (`ban_times`).
   - Hỏi nghĩa của một ký hiệu hay số hiệu trên biển bị chuyển thành câu hỏi chung "biển này là biển gì".
4. **Lật cực tính.**
   - Câu hỏi dạng "có được … không" (đáp án là được) bị chuyển thành `verify(…, expect: false)`.
   - Chỉ dùng `expect: false` khi câu hỏi khẳng định điều bị cấm ("bị cấm … phải không"). Câu hỏi "được … không"
     dùng `expect: true`.
   - Câu hỏi về cấm thì dùng `Forbidden` (xem `vqa/parsing/dsl.py`), không tự lật.
5. **`out_of_scope` quá tay.**
   - Một câu trắc nghiệm về tốc độ, với các phương án có số cụ thể, nằm trong phạm vi: so từng phương án với biển
     tốc độ, dùng `multi` hoặc `speed_ok` cho từng phương án.
   - Một câu hỏi về công dụng của chỗ cạnh một biển trả lời được bằng nghĩa của chính biển đó.
6. **`missing_slots` tự chế.** Chương trình đầy đủ nhưng kèm `missing_slots` có tên không có trong schema. Chỉ
   ghi `missing_slots` khi câu hỏi thật sự thiếu một thông tin mà schema có slot cho nó.
7. **Không có chương trình.** Đầu ra rỗng hoặc `null`. Parser phải luôn trả về một chương trình hợp lệ hoặc
   `{"out_of_scope": true}`.
8. **Câu ghép.** Tách câu thành nhiều phần là đúng. Phần mất điểm có thể do cách ghi điểm đến không khớp với chữ
   trên bảng, nhưng chưa tách được khỏi lỗi đọc bảng.

Lỗi của parser cũ (để so sánh): nó thêm trường không có trong schema (ví dụ `sign` trong `speed_limit`), nên bị
validator bỏ. parser_ft không còn lỗi này.

## Kiểm tra trước khi giao bản mới

- `python eval/dev_scene_answers.py check-programs <file>` kiểm tra id, `wire.py` và validator. Nó không sửa gì.
- Chạy lại `eval/dev_scene_answers.py run` với chương trình mới để lấy số tổng. Dùng kết quả để đo, không dùng
  để chọn hay sửa theo từng câu.
