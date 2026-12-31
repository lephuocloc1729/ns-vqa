# Hướng dẫn khoanh khung biển báo, VLSP train_dev (vlsp_boxes_v1)

**Mục đích:** có khung và mã chuẩn của từng biển trên 60 ảnh train_dev, để đo bộ tìm biển (YOLO) và bộ nhận mã (Qwen3.5-4B) trên ảnh VLSP thật. Chỉ dùng ảnh train_dev; không đụng tới ảnh public hay private.

**Mở trang:** chạy `.venv\Scripts\python.exe tools\annotate_boxes\server.py` (cần môi trường của project: server kiểm tra nhãn bằng các model trong `vqa/schemas.py`), rồi mở http://127.0.0.1:8765. Gán tập train sạch (70 ảnh của `data/splits/vlsp_finetune.json`, nhãn lưu ở `data/annotations/vlsp_train_boxes_v1/`) thì thêm `--set vlsp_train_clean`; cùng form, cùng quy ước như train_dev. Nhập tên, chọn phần được giao. Mỗi phần có 6 ảnh chung, cả 4 người cùng gán để đo độ đồng thuận, nên hãy gán độc lập, đừng hỏi nhau trên các ảnh này.
- **Một người gán cả 60 ảnh:** chọn **"Tất cả 60 ảnh (một người gán hết)"**. 6 ảnh chung chỉ xuất hiện một lần. Muốn đo độ đồng thuận với chính mình, sau vài ngày mở lại các ảnh chung **dưới một tên khác** (ví dụ "An-lan2") và gán lại từ đầu, không nhìn bản cũ: trang soát đo đồng thuận trên mọi ảnh có từ hai tên đã xong lượt 1. Trang tự lưu sau mỗi thay đổi; mở lại sẽ làm tiếp từ ảnh chưa xong.

## Khoanh gì
- **Mọi biển báo giao thông nhìn thấy mặt trước**, kể cả biển nhỏ ở xa, nếu còn nhận ra đó là một biển.
- **Khung sát mặt biển:** gồm viền đỏ, viền đen của biển, nhưng không gồm cột, giá đỡ hay khoảng trời xung quanh.
- **Mỗi biển một khung,** kể cả khi hai biển giống hệt nhau đứng cạnh nhau, hoặc gắn trên cùng một cột.
- **Biển bị che một phần:** khoanh phần nhìn thấy. Nếu vẫn đọc được mã thì chọn mã; nếu không thì tích "không rõ".

## Bỏ qua (không khoanh)
- Mặt sau của biển (tấm tôn trơn, chỉ thấy khung sắt).
- Biển quảng cáo, biển tên cửa hàng, bảng hiệu, băng rôn, tên đường.
- Vạch sơn trên mặt đường, đèn tín hiệu, cọc tiêu.
- Biển phụ: **không vẽ thành khung biển chính**. Tích "có biển phụ bên dưới" ở khung của biển chính ngay phía trên nó; khung biển phụ (nếu điền giai đoạn 2) được vẽ riêng bằng nút "+ Vẽ khung biển phụ" và luôn gắn với biển chính đó. Khung biển chính vẫn chỉ ôm biển chính.

## Chọn mã
- Gõ mã (`P.127`, `p127`, `w207`) hoặc vài chữ đầu của tên tiếng Việt, có dấu hay không dấu đều được (`toc do`, `cam re trai`), rồi chọn trong danh sách. Mỗi dòng có hình biển lấy từ QCVN (law_db); dòng ghi "hình cả nhóm" là hình vẽ chung mọi biến thể, nên nhìn đúng biến thể trong hình.
- Không nhớ tên? Bấm vào khung, rồi bấm **Xem bảng biển** (phím `B`): bảng hình + mã + tên, lọc theo nhóm Cấm / Hiệu lệnh / Nguy hiểm / Chỉ dẫn / Phụ. Bấm vào một biển để gán mã đó cho khung đang chọn.
- Chọn đúng **biến thể**, ví dụ W.207a/b/c, P.103a/b/c. Nếu chắc là biển đó nhưng không phân biệt được biến thể, vẫn chọn biến thể giống nhất và ghi chú khi soát.
- Biển rõ nhưng không có trong danh mục (ví dụ biển thông báo tự làm của địa phương): chọn **"NOT_IN_CATALOG – Biển không có trong danh mục"**.
- Mã gợi ý sẵn (nếu có) chỉ để tham khảo; luôn kiểm tra lại bằng mắt.

## Khi nào tích "không rõ"
- Biển quá nhỏ hoặc quá mờ, nên không đọc được hình hay chữ trên biển, chỉ biết đó là một biển (tròn đỏ, tam giác vàng…).
- Biển bị che hoặc bị lóa đến mức không chắc mã.
- Nếu đoán được mã nhưng không chắc, cứ chọn mã **và** tích "không rõ".

## Ảnh không có biển
Nếu cả ảnh không có biển nào cần khoanh, tích "Ảnh không có biển báo". Ô này xóa các khung đã vẽ trên ảnh đó.

## Hai lượt gán
- **Lượt 1, "Xong ảnh này"** (Ctrl+Enter): chỉ cần khung và mã. Nút bấm được khi mỗi khung đã có mã hoặc đã tích "không rõ", hoặc ảnh đã tích "không có biển". Phần nội dung còn dở hay còn lỗi không chặn lượt 1. Ảnh xong lượt 1 có dấu ✓ trong danh sách.
- **Lượt 2, "Xong nội dung"** (Ctrl+Shift+Enter): sau lượt 1, khi đã điền biển phụ, số trên biển, bảng chỉ dẫn và form **Cả ảnh**, và không còn dòng đỏ nào (kể cả ở form Cả ảnh). Ảnh xong lượt 2 có dấu ✓✓.
- **Sửa gì sau khi xong cũng mở lại lượt 2** (mất ✓✓, bấm lại khi sửa xong). Sửa làm một khung mất mã thì mở lại cả lượt 1.
- Thanh tiến độ ghi số ảnh xong từng lượt. Có thể làm lượt 1 cho cả phần trước, rồi quay lại làm lượt 2.

## Ví dụ
- **Một cột có P.127 "50" và biển phụ "6h–22h" bên dưới:** một khung quanh mặt biển tròn, mã P.127, tích "có biển phụ bên dưới".
- **Hai biển W.224 giống nhau ở hai bên đường:** hai khung, cùng mã W.224.
- **Biển tròn đỏ rất nhỏ ở xa, không đọc được hình:** một khung, không chọn mã, tích "không rõ".
- **Mặt sau một biển tam giác, nhìn từ phía bên kia đường:** không khoanh.

## Giai đoạn 2: nội dung biển
Bấm vào một khung: bên phải hiện form **Nội dung biển**. Form sinh thẳng từ các model `Sign`/`Plate` trong `vqa/schemas.py`; mỗi ô có một dòng giải thích và một ví dụ, nút **?** mở bảng ví dụ đầy đủ theo từng kind. Quy ước theo `docs/gold_signs_guide.md`. Không có gì được điền sẵn: mọi nội dung do người gán nhập.

- **Biển chính:** `value` + `unit` khi biển có số (km/h, t, m, seats), ví dụ P.127 "50" → 50 km/h. Không đọc được số: tích "không đọc được số", để trống value. Biển làn (P.127b/c, R.412, R.415…) ghi tốc độ ở **Bảng làn** (`lanes`, mỗi làn hoặc mỗi làn và nhóm xe một dòng, làn 1 = trái cùng), không ghi ở value.
- **Bảng nhiều cặp (xe, giờ)** (`rules`): khi biển phụ ghi nhiều nhóm xe, mỗi nhóm một khung giờ. Mỗi nhóm một dòng. Khi đã dùng rules thì biển phụ đó chọn kind `text`, không chọn `time`/`vehicle`.
- **Biển phụ:** tích "có biển phụ bên dưới", bấm "+ Vẽ khung biển phụ" (phím `P`) rồi kéo sát biển phụ; mỗi biển phụ một khung (có thể nhiều). Rồi điền: **kind** trước (time, vehicle, exception, lane, distance, text, local), **code** nếu nhận ra (bấm hình S.5xx), **text** nguyên văn; form chỉ hiện các trường của kind đã chọn (time → giờ, ngày chẵn/lẻ; vehicle, exception → xe; lane → làn; distance → mét; local → xe, hành vi, giờ, ngày, nhóm).
- **Giờ** dạng HH:MM, 24 giờ: "6h-22h" → 06:00–22:00 (gõ "6h" sẽ tự đổi thành 06:00). Qua nửa đêm: 22:00–06:00.
- **Xe:** chọn theo tên tiếng Việt; "xe khách" = coach, "xe ba bánh"/"xe lam" = motor_tricycle, "các loại xe" = every_vehicle. Điều kiện số như "xe tải trên 1,5 tấn" → xe ô tô tải, trọng tải toàn bộ > 1.5.
- **"Trừ xe buýt"** → kind exception, vehicles: xe buýt. **Biển đỏ tự làm** ("CẤM DỪNG XE 7H-9H") → kind local, text nguyên văn, actions: đỗ xe, giờ 06:00–18:00.
- **Biển phụ không đọc được:** vẫn vẽ khung, tích "không đọc được biển phụ này", và chọn **kind** nếu nhận ra loại biển (ví dụ thấy là biển giờ nhưng không đọc được giờ → kind time). Biển phụ này không nằm trong `plates` của biển; nó được xuất riêng trong `unreadable_plates` (biển chính, kind, khung).
- **Khung NOT_IN_CATALOG:**
  - **Bảng thông báo địa phương đứng riêng** (bảng chữ tự làm, không có trong danh mục): giữ khung, ghi chữ trên bảng, nguyên văn, vào ô **local_notice**, ví dụ "KHU VỰC CẤM DỪNG XE TẢI". Theo `prompts/scene/v6/spec.md`, bảng này **không phải biển**: khi xuất, nó **không nằm trong `signs`** của SceneGraph, chỉ nằm trong `local_notices` (id `n1`, `n2`…, chữ và khung), và khung của nó được liệt kê trong `ignore_in_scoring` để lúc chấm Test 2 bỏ qua (không tính đúng, không tính sai). Bảng này không mang biển phụ. **Chỗ này khác `docs/gold_signs_guide.md`**, nơi bảng như vậy là một biển mã UNKNOWN (quyết định của chủ dự án, 22/12/2026).
  - **Biển lạ không có chữ** (biển có hình nhưng không có trong danh mục): để trống local_notice; khung vẫn là một biển mã UNKNOWN trong `signs` (danh sách `not_in_catalog`).
- **Bảng chỉ dẫn** (khung có mã I.* hoặc IE.*): form hiện thêm mục **Bảng chỉ dẫn** (`guide_board`, model `GuideBoard`; quy ước như `prompts/scene/v5-guide/spec.md`):
  - `entries`: mỗi dòng địa danh / số hiệu đường một dòng, từ trên xuống: `text` đúng như in (giữ dấu, chữ hoa, không kèm khoảng cách), `distance_m` (gõ số và chọn km hoặc m, tự đổi ra mét), `direction` (bấm hình mũi tên; "không có mũi tên" khi dòng không có mũi tên). Ví dụ: **"VSIP 4Km" → text "VSIP", distance_m 4000**, mũi tên lên → đi thẳng.
  - `speeds`: **chỉ đĩa tốc độ in trên bảng**: max (viền đỏ) hay min (nền xanh) và con số. **Đĩa tốc độ gắn riêng** (một biển tròn thật, gắn cạnh hoặc dưới bảng) thì vẽ khung riêng với mã P.127 hoặc R.306 và **không** ghi vào `speeds` của bảng, để một đĩa không bị ghi hai lần. `route`: số hiệu đường, ví dụ "QL1A", "CT.01". `other`: các dòng chữ khác, mỗi dòng một hàng ("EXPRESSWAY", "LỐI RA").
  - **Số km trên bảng chỉ đường là distance_m, không phải value.** Ô value/unit của bảng chỉ dẫn được gấp lại; nếu điền value cho mã I./IE., trang hiện cảnh báo vàng (không chặn "Xong").
- Lỗi hiện **đỏ, bằng tiếng Việt, ngay dưới ô sai**; cảnh báo hiện **vàng**. Ô "Xem trước" cuối form cho thấy biển đúng như một phần tử `signs` của scene graph, và với bảng chỉ dẫn, phần tử `guide_boards` tương ứng.

## Form "Cả ảnh" (lượt 2)
Mục **"Cả ảnh: đường, vạch, đèn, xe"** dưới form biển là một form cho cả ảnh, không cần khung. Form sinh từ các model `Road`, `RoadMarking`, `TrafficSignal`, `SceneVehicle` của `vqa/schemas.py`; quy ước theo `prompts/scene/v6/spec.md`. **Chỉ điền điều thấy rõ**; ô nào không thấy rõ để **"không thấy rõ"** (lưu là trống, `null`). Không có gì được điền sẵn.
- **Đường** (`road`):
  - `type`: **urban** = trong khu dân cư (nhà, cửa hàng liền nhau hai bên); **rural** = ngoài khu dân cư; **expressway** = đường cao tốc (biển IE, rào hộ lan); không rõ → "không thấy rõ" (lưu là `unknown`).
  - `lanes`: **chỉ đếm làn theo chiều xe của camera**.
  - `intersection_ahead`: có nút giao ngay phía trước.
  - `divided`: **có** khi giữa hai chiều có dải phân cách cứng (bê tông, rào, dải cây); **chỉ có vạch sơn → không**.
- **Vạch sơn** (`road.markings`), mỗi vạch thấy rõ một dòng: `kind` (center giữa hai chiều, lane_line giữa hai làn cùng chiều, edge mép đường, hatched vùng kẻ sọc, stop_line vạch dừng), `pattern` (nét liền, nét đứt, hai vạch liền, liền-đứt, đứt-liền, nhìn dọc theo đường), `colour`, `between` (chỉ với lane_line: hai làn, làn 1 = trái cùng). Ví dụ: vạch vàng liền giữa đường → center, solid, yellow.
- **Đèn** (`signals`): mỗi đèn đang sáng, hướng về đường của camera, một dòng: `kind` (cho xe / người đi bộ), `colour`, `arrow` (không có mũi tên với đèn tròn), `flashing` (mặc định **không**; ảnh tĩnh thường không cho thấy nhấp nháy), `countdown`. Ví dụ: đèn đỏ tròn đếm ngược 25 → vehicle, red, không mũi tên, 25.
- **Xe** (`vehicles`): **chỉ xe đang rõ ràng làm việc mà biển có thể quy định** (rẽ, dừng, đỗ, vượt, đi trong làn có biển làn); không thì để trống. `class`, `lane`, `action`, `target` (chỉ khi vượt). **"Ô tô con" = passenger_car; car chỉ khi không rõ loại ô tô.** Ví dụ: ô tô con đỗ dưới biển cấm đỗ → passenger_car, park.
- `confidence` để mặc định; mã xe (v1, v2…) tự đánh khi xuất; tốc độ xe (`speed_kmh`) không hỏi.
- Lỗi hiện đỏ dưới ô sai. Ô "Xem trước" cuối form cho thấy **cả SceneGraph của ảnh** (biển, bảng chỉ dẫn, đường, đèn, xe), đúng như khi xuất.

## Quy ước đã chốt (chủ dự án, 22/12/2026)
- "Trừ xe buýt" → biển phụ kind exception, vehicles: xe buýt (`city_bus`).
- Biển phụ ghi nhiều cặp (xe, giờ) → bảng `rules` của biển chính, biển phụ đó kind `text`.
- "NGÀY LẺ" → kind time, days odd (ngày chẵn → days even).
- Biển phụ không đọc được → giữ khung và kind, xuất trong `unreadable_plates`, không vào `plates`.
- Mã I./IE.: số km trên bảng là `distance_m`, không phải value.
- Đĩa tốc độ in trên bảng → `speeds`; đĩa gắn riêng → khung P.127 hoặc R.306, không ghi `speeds`.
- Bảng thông báo địa phương đứng riêng → chỉ `local_notices` và `ignore_in_scoring`, không vào `signs` (khác `docs/gold_signs_guide.md`).
- `road.type`, `road.lanes`, `divided`, `flashing`, xe cần ghi, passenger_car/car, `speed_kmh`: như mục "Cả ảnh" ở trên.
- Không điền sẵn từ bất kỳ kết quả máy hay AI nào; không lấy gợi ý từ public hay private.

## Phím tắt
←/→ (hoặc A/D): ảnh trước/sau · Del: xóa khung đang chọn · Esc: bỏ chọn · +/−/0: phóng to/thu nhỏ/vừa khung · Ctrl + lăn chuột: zoom · giữ Space + kéo, hoặc kéo bằng chuột giữa: di chuyển ảnh · kéo trong khung: di chuyển khung · kéo góc: đổi cỡ · B: bảng biển · P: vẽ khung biển phụ cho khung đang chọn (Esc để hủy) · Del trên khung biển phụ: xóa khung phụ · Ctrl+Enter: xong lượt 1 · Ctrl+Shift+Enter: xong nội dung (lượt 2).

Nhãn được lưu vào `data/annotations/vlsp_boxes_v1/boxes.jsonl`. File chỉ chứa mã ảnh và nhãn, không chứa ảnh. Sau khi cả nhóm xong, người điều phối chạy `python tools/annotate_boxes/review_page.py` để soát (có mục riêng cho biển phụ), và `python tools/annotate_boxes/export_signs.py` để xuất mỗi ảnh thành một SceneGraph đầy đủ (trừ context; biển đi qua `vqa/perception/wire.py`) cùng các danh sách phụ, cho việc chấm giai đoạn 2. Thêm `--content-done` để chỉ lấy ảnh đã xong lượt 2. Trang soát báo số ảnh xong lượt 1 và lượt 2 của từng người.
