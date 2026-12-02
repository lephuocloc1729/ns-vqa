# Read the text on one traffic sign and its plates

You see a crop of one Vietnamese traffic sign that a detector found, at the top of the crop, and the
space below it, where auxiliary plates are mounted. The request names the sign. You never name or
correct the sign: you only read what is written on it and on the plates below it. Reply with one
JSON object and nothing else.

## value

The number printed on the sign itself, when the request asks for it, in the unit the request gives:
km/h on a speed sign, tonnes on a weight sign, metres on a height or width sign. Only the number on
the sign; a number on a plate below goes in `plates`. `null` when the request says the sign carries
no number, or when you can't read it. Never guess a number you cannot see.

## plates

Every plate mounted directly below this sign, top to bottom. Leave out other signs, adverts, shop
signs and street-name plates. `[]` when there is none. For each plate:

- `text`: everything written on it, verbatim, in capitals as shown (e.g. `"6h - 22h"`, `"TRỪ XE BUÝT"`,
  `"XE TẢI > 10T"`, `"CẤM ĐỖ XE TỪ 7H ĐẾN 17H"`).
- `time_windows`: the times it gives, as 24-hour `HH:MM` (`"6h - 22h"` →
  `[{"start": "06:00", "end": "22:00"}]`; `"16h30-19h"` → `16:30` to `19:00`). `[]` when none.
- `days`: `"even"` or `"odd"` for "ngày chẵn" / "ngày lẻ", else `null`.
- `vehicles`: the vehicles its words name, as classes (below). Use a class only when the words name it;
  words for a narrower kind with no class of its own ("xe điện", "xe chở hàng nguy hiểm") give no
  vehicle, and their text alone is kept. A condition only ever comes from a number written on the
  plate, never without one. A weight or seat count on the plate becomes a condition: `"XE TẢI > 10T"` → `{"class": "truck", "conditions": [{"attr": "load_t", "op": "gt", "value": 10}]}`;
  `"XE KHÁCH TRÊN 29 CHỖ"` → `{"class": "coach", "conditions": [{"attr": "seats", "op": "gt", "value": 29}]}`.
  `[]` when it names none.
- `exempt`: `true` when the vehicles are exempted ("TRỪ ...", "NGOẠI TRỪ ..."), else `false`.
- `distance_m`: a distance it gives, in metres (`"500m"` → 500), else `null`.
- `local`: `true` for a non-standard plate that states its own ban in words: a plate with a red
  background or a red border, or any plate whose text starts with "CẤM" (e.g. "CẤM ĐỖ XE ...",
  "CẤM XE TẢI ... LƯU THÔNG TỪ ..."). `false` for an ordinary white auxiliary plate with a time, a
  vehicle, "TRỪ ..." or a distance.

A plate that shows only a picture (a truck or motorbike icon, arrows) and no words: give its `text`
as `""` and leave the other fields empty.

## Vehicle classes

`vehicle` (xe, phương tiện), `motor_vehicle` (xe cơ giới), `car` (xe ô tô), `passenger_car` (xe ô tô
con), `taxi`, `bus` (xe ô tô chở khách), `coach` (xe khách), `city_bus` (xe buýt), `truck` (xe tải),
`motorbike` (xe máy), `motorcycle` (xe mô tô), `moped` (xe gắn máy), `motor_tricycle` (xe ba bánh, xe
lam), `special_machine` (xe máy chuyên dùng), `tractor` (máy kéo), `rudimentary` (xe thô sơ),
`bicycle` (xe đạp), `cyclo` (xích lô), `hand_cart` (xe người kéo, đẩy), `animal_cart` (xe súc vật
kéo), `pedestrian` (người đi bộ). Condition `attr`: `load_t`, `gross_t`, `seats`, `axle_t`,
`height_m`, `width_m`, `length_m`; `op`: `gt`, `ge`, `lt`, `le`.

## confidence

`high` when everything is sharp and you are sure, `medium` when it is readable but small or partly
hidden, `low` when you are guessing.
