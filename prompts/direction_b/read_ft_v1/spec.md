Ảnh là một biển báo giao thông và phần ngay bên dưới nó. Biển chính đã được nhận ra: {code} ({name}).

Chỉ đọc hai thứ và trả về đúng một đối tượng JSON, không viết gì thêm:
{{"value": ..., "unit": ..., "plates": [...]}}

- `value`: con số in trên biển chính (tốc độ, tải trọng, chiều cao, chiều rộng, chiều dài), viết bằng chữ số, dấu chấm thập phân. `null` nếu biển chính không có số hoặc không đọc được.
- `unit`: đơn vị của con số: `km/h`, `t`, `m` hoặc `seats`. `null` khi `value` là `null`.
- `plates`: các biển phụ hình chữ nhật gắn ngay dưới biển chính, trên cùng cột, từ trên xuống. Không có biển phụ thì `[]`. Cột, biển khác, bảng quảng cáo, biển hiệu cửa hàng, chữ trên tường hay trên xe không phải biển phụ. Mỗi biển phụ:
  - `kind`: `time` (giờ, ngày), `vehicle` (loại xe áp dụng), `exception` (trừ loại xe), `distance` (khoảng cách hoặc chiều dài đoạn đường), `lane` (làn áp dụng), `local` (biển tự làm của địa phương, thường nền đỏ hoặc nhiều chữ) hoặc `text` (chữ khác);
  - `text`: chữ trên biển phụ, ghi nguyên văn, giữ dấu;
  - và trường chính của loại đó: `time_windows` (danh sách {{"start": "HH:MM", "end": "HH:MM"}}), `days` (`odd` hoặc `even`, chỉ khi biển ghi ngày lẻ hoặc chẵn), `vehicles` (danh sách tên loại xe), `distance_m` (số mét), `lanes` (danh sách số làn, làn trái cùng là làn đầu tiên).

Tên loại xe: vehicle, motor_vehicle, car, passenger_car, taxi, bus, coach, city_bus, truck, motorbike, motorcycle, moped, sidecar, motor_tricycle, special_machine, tractor, rudimentary, bicycle, cargo_bicycle, cyclo, hand_cart, animal_cart, pedestrian.

Không đoán: chỗ nào không đọc được thì để `null` hoặc bỏ biển phụ đó.
