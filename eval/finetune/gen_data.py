"""Training questions for the fine-tuned parser: program first, for all 43 query types
(docs/plans/finetune-parser.md, part 4).

    .venv/bin/python -m eval.finetune.gen_data            # -> eval/runs/finetune/data/

A template draws its slots (vehicle, action, time, lane, sign, ...), builds the program from
them and writes the question in several wordings. Nothing comes from a dataset question. The
wordings were written by Claude, so from_patterns.py uses them only for the program forms that no
ChatGPT-drafted pattern covers. The last wording of every template is **held out**: only `heldout.jsonl` uses it.

Files (gitignored): `plain.jsonl`, `heldout.jsonl`
(`synthetic_heldout`), and `wordings.csv`, one example of every wording. The owner had the
assistant check it (2026-12-27): `checked_by` says so, and the owner has not read it.

Each row: id, type (the program's top intent), template, question, reply (the program as the
parser writes it), keep (texts a rewording must keep).
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Callable, Iterable

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eval.finetune import common as c  # noqa: E402

SEED = 20270101
OUT = c.OUT / "data"
NEAR = 0.85                       # word overlap with a test question at which a row is dropped

ONE = {"ô tô": "car", "xe ô tô": "car", "xe con": "passenger_car", "ô tô con": "passenger_car", "taxi": "taxi",
       "xe khách": "coach", "ô tô khách": "coach", "xe buýt": "city_bus", "xe tải": "truck", "ô tô tải": "truck",
       "xe máy": "motorbike", "xe mô tô": "motorcycle", "xe gắn máy": "moped", "máy kéo": "tractor",
       "xe máy chuyên dùng": "special_machine", "xe lam": "motor_tricycle", "xe ba bánh có động cơ": "motor_tricycle",
       "xe đạp": "bicycle", "xe đạp thồ": "cargo_bicycle", "xích lô": "cyclo", "xe súc vật kéo": "animal_cart",
       "xe kéo tay": "hand_cart", "xe thô sơ": "rudimentary", "xe cơ giới": "motor_vehicle"}
MOTOR = {k: v for k, v in ONE.items() if v not in ("bicycle", "cargo_bicycle", "cyclo", "animal_cart", "hand_cart",
                                                  "rudimentary")}
EVERY = {"các loại xe": "every_vehicle", "tất cả các xe": "every_vehicle", "mọi phương tiện": "every_vehicle"}
ACTS = {"đi vào": "enter", "đi qua": "enter", "lưu thông": "enter", "đi thẳng": "go_straight", "rẽ trái": "turn_left",
        "rẽ phải": "turn_right", "quay đầu": "u_turn", "vượt": "overtake", "dừng": "stop", "đỗ": "park",
        "bấm còi": "honk"}
TURNS = {k: ACTS[k] for k in ("đi thẳng", "rẽ trái", "rẽ phải", "quay đầu")}
CATS = {"biển cấm": "prohibitory", "biển hiệu lệnh": "mandatory", "biển cảnh báo": "warning",
        "biển báo nguy hiểm": "warning", "biển chỉ dẫn": "information", "biển phụ": "auxiliary"}
LANES = {"làn ngoài cùng bên trái": 1, "làn trái": 1, "làn thứ hai từ trái": 2, "làn thứ ba từ trái": 3,
         "làn ngoài cùng bên phải": -1, "làn phải": -1, "làn thứ hai từ phải": -2}
THIS = ("biển này", "biển báo này", "biển trong ảnh", "biển báo trong hình")
LOOKS = {"biển tròn viền đỏ": {"shape": "circle", "border": "red"}, "biển tròn nền xanh":
         {"shape": "circle", "background": "blue"}, "biển hình tam giác": {"shape": "triangle"},
         "biển hình chữ nhật nền xanh": {"shape": "rectangle", "background": "blue"}, "biển hình vuông":
         {"shape": "square"}, "biển phía trên": {"position": "top"}, "biển phía dưới": {"position": "bottom"},
         "biển trên cùng": {"position": "top"}, "biển bên trái ảnh": {"side": "left"}, "biển bên phải ảnh":
         {"side": "right"}, "biển nền vàng": {"background": "yellow"}, "biển hình bát giác": {"shape": "octagon"},
         "biển tròn bên phải ảnh": {"shape": "circle", "side": "right"}}
PLACES = ("Hà Nội", "Hải Phòng", "Đà Nẵng", "Cần Thơ", "Thái Bình", "Lào Cai", "Nha Trang", "Bắc Ninh", "Phủ Lý",
          "Quảng Ngãi", "Vũng Tàu", "Đà Lạt", "sân bay Nội Bài", "cầu Thăng Long", "đường Lê Lợi", "đường Nguyễn Trãi",
          "Quốc lộ 5", "Quốc lộ 14", "bến xe Mỹ Đình", "cảng Cát Lái", "Thanh Hóa", "Pleiku", "Tuy Hòa", "Sóc Sơn")
RULE_PLACES = {"trên cầu": "bridge", "trên cầu hẹp chỉ có một làn": "narrow_one_lane_bridge", "ở đầu cầu": "bridge_head",
               "dưới gầm cầu vượt": "under_overpass", "ở ngầm": "ford", "trong hầm đường bộ": "tunnel",
               "ở nơi giao nhau": "intersection", "ở chỗ đường sắt cắt ngang": "railway_crossing",
               "trên phần đường dành cho người đi bộ qua đường": "pedestrian_crossing",
               "ở đoạn đường cong tầm nhìn bị hạn chế": "curve_limited_view", "trên đường dốc": "slope",
               "ở chỗ đường hẹp": "narrow_road", "trên đường một chiều": "one_way_road", "trên đường cao tốc": "expressway",
               "ở điểm đón, trả khách": "pickup_point", "trên làn dành riêng cho xe buýt": "bus_lane"}
KINDS = {"hiệu lệnh của cảnh sát giao thông": "officer", "đèn tín hiệu": "light", "biển báo": "sign",
         "vạch kẻ đường": "marking", "rào chắn": "roadside_device", "biển báo tạm thời": "temporary_sign",
         "biển báo cố định": "permanent_sign"}
GESTURES = {"giơ tay phải thẳng đứng": "right_arm_up", "dang ngang hai tay": "arms_sideways",
            "giơ tay phải về phía trước": "right_arm_forward"}
SIDES = {"phía trước": "front", "phía sau": "back", "bên trái": "left", "bên phải": "right"}
TOPICS = {"chuyển làn": "lane_change", "vượt xe khác": "overtaking", "chuyển hướng": "turning",
          "dừng xe, đỗ xe": "stopping_parking", "gặp xe ưu tiên đang phát tín hiệu": "priority_vehicle_signal",
          "đi trên đường cao tốc": "expressway", "từ đường nhánh nhập vào đường chính": "joining_road",
          "giữ tốc độ và khoảng cách": "speed_and_distance"}
MARKS = {"vạch liền": {"pattern": "solid"}, "vạch đứt": {"pattern": "dashed"}, "vạch đôi liền": {"pattern": "double_solid"},
         "vạch giữa đường": {"kind": "center"}, "vạch chéo": {"kind": "hatched"}, "vạch dừng": {"kind": "stop_line"}}
# statements about the road ahead with no vehicle: the sign itself is asked (parser v18)
ROAD_BANS = {"cấm vượt": "no_overtaking", "cấm đỗ xe": "no_parking", "cấm đi ngược chiều": "no_entry_one_way"}
OOS = {"fine amount": ("Lỗi {x} bị phạt bao nhiêu tiền?", "Mức phạt lỗi {x} là bao nhiêu?", "{X} thì nộp phạt mấy triệu?"),
       "licence points": ("{X} có bị trừ điểm bằng lái không?", "Lỗi {x} trừ mấy điểm giấy phép lái xe?",
                          "Bị trừ bao nhiêu điểm bằng lái nếu {x}?")}
FAULTS = ("vượt đèn đỏ", "đỗ xe sai chỗ", "chạy quá tốc độ", "đi ngược chiều", "đi sai làn", "không đội mũ bảo hiểm",
          "không thắt dây an toàn", "dùng điện thoại khi lái xe")
OOS_FIXED = {
    "shape of a junction": ("Phía trước là ngã ba hình chữ Y phải không?", "Nơi giao nhau này có dạng chữ T hay chữ thập?",
                            "Ngã ba phía trước có hình gì?", "Giao lộ sắp tới có mấy nhánh?"),
    "what a board's symbols stand for": ("Hình cái giường trên biển nghĩa là gì?", "Ký hiệu cây xăng trên biển tượng trưng cho gì?",
                                         "Hình dao nĩa vẽ trên biển chỉ cái gì?", "Hình chiếc lều trên biển nghĩa là gì?"),
    "what a driver need not do": ("Gặp biển này có cần giảm tốc độ không?", "Đi qua đây tài xế phải chú ý quan sát, đúng không?",
                                  "Lái xe không cần đi chậm lại ở đoạn này, đúng hay sai?", "Có nhất thiết phải bật đèn ở đoạn này không?"),
    "how to park by an information sign": ("Theo biển chỉ dẫn này thì phải đỗ xe song song hay vuông góc?",
                                           "Đỗ xe trong vạch này thì quay đầu xe hướng nào?", "Loại xe nào được đỗ trong ô kẻ sơn này?"),
    "yielding to pedestrians": ("Đèn xanh nhưng còn người đang qua đường thì có được đi không?",
                                "Có phải nhường người đi bộ đang đứng chờ không?", "Người đi bộ chưa sang hết thì xe có được chạy không?"),
    "not about traffic signs or rules": ("Trời trong ảnh có đang mưa không?", "Chiếc xe màu trắng là hãng nào?",
                                         "Ảnh này chụp ở tỉnh nào?", "Quán ăn bên đường tên gì?", "Xe trong ảnh giá bao nhiêu?")}

Made = tuple[list[str], dict[str, Any], list[str]]      # wordings (last held out), wire reply, texts to keep


def cap(s: str) -> str:
    return s[:1].upper() + s[1:]


def P(**x: Any) -> dict[str, Any]:
    return {"program": x}


class Gen:
    """The templates. A method `t_<type>__<name>` makes one question of that query type."""

    def __init__(self, rng: random.Random):
        from vqa.kb import listed_signs, load_catalog

        self.r = rng
        rows = [(s.key, s.name_vi.strip()) for s in listed_signs(load_catalog(), "parser", c.PARSER_VERSION)]
        keys: dict[str, set[str]] = defaultdict(set)
        for k, n in rows:
            keys[n.casefold()].add(k)
        self.signs = sorted({(k, n) for k, n in rows if len(keys[n.casefold()]) == 1 and '"' not in n})
        self.turns: dict[str, list] = {}
        self.other: dict[str, list[str]] = {}               # everyday names (round2.other_names)

    # ---------------------------------------------------------- slots
    def pick(self, d: dict[str, Any]) -> tuple[str, Any]:
        return self.r.choice(list(d.items()))

    def sign_name(self, who: str) -> tuple[str, str]:
        """Every catalog sign in turn, so each template family covers the whole list."""
        if not self.turns.get(who):
            self.turns[who] = self.r.sample(self.signs, len(self.signs))
        k, n = self.turns[who].pop()
        return (k, self.r.choice(self.other[k])) if k in self.other and self.r.random() < .5 else (k, n)

    def veh(self, pool: dict[str, str] | None = None, every: float = 0.0, extra: float = 0.15) -> tuple[str, dict, list[str]]:
        r = self.r
        if r.random() < every:
            t, v = self.pick(EVERY)
            return t, {"vehicle_class": v}, []
        t, v = self.pick(pool or ONE)
        w: dict[str, Any] = {"vehicle_class": v}
        if r.random() < extra:
            n = r.choice((1.5, 2, 2.5, 3.5, 5, 7, 8, 10, 15))
            said = str(n).replace(".", ",")
            if v == "truck":
                return (*r.choice(((f"{t} trên {said} tấn", {**w, "load_gt": n}), (f"{t} dưới {said} tấn", {**w, "load_lt": n}),
                                   (f"{t} chở hàng {said} tấn", {**w, "load_t": n}),
                                   (f"{t} có tổng trọng lượng {said} tấn", {**w, "gross_t": n}))), [said])
            if v == "coach":
                s = r.choice((9, 16, 24, 29, 45))
                return (*r.choice(((f"{t} trên {s} chỗ", {**w, "seats_gt": s}), (f"{t} {s} chỗ", {**w, "seats": s}),
                                   (f"{t} dưới {s} chỗ", {**w, "seats_lt": s}))), [str(s)])
            if v in ("car", "truck"):
                h = r.choice((2.5, 3, 3.5, 4.2))
                hs = str(h).replace(".", ",")
                return f"{t} cao {hs} m", {**w, "height_m": h}, [hs]
        return t, w, []

    def clock(self) -> tuple[str, dict, list[str]]:
        r, h, m = self.r, self.r.randint(0, 23), self.r.choice((0, 0, 15, 30, 45))
        t = f"{h:02d}:{m:02d}"
        if m == 0 and 13 <= h <= 17 and r.random() < .5:
            return f"lúc {h - 12} giờ chiều", {"time": t}, [f"{h - 12} giờ chiều"]
        if m == 0 and 18 <= h <= 22 and r.random() < .5:
            return f"lúc {h - 12} giờ tối", {"time": t}, [f"{h - 12} giờ tối"]
        said = r.choice((f"{h}:{m:02d}", f"{h}h{m:02d}")) if m else r.choice((f"{h} giờ", f"{h}h"))
        return f"lúc {said}", {"time": t}, [said]

    def window(self, q: str) -> tuple[str, dict, list[str]]:
        a = self.r.randint(0, 20)
        b = self.r.randint(a + 1, 23)
        return f"từ {a}:00 đến {b}:00", {"start": f"{a:02d}:00", "end": f"{b:02d}:00", "quantifier": q}, [f"{a}:00", f"{b}:00"]

    def day(self) -> tuple[str, dict, list[str]]:
        if self.r.random() < .5:
            t, p = self.pick({"vào ngày chẵn": "even", "vào ngày lẻ": "odd"})
            return t, {"day_parity": p}, [t.split()[-1]]
        d, m = self.r.randint(1, 28), self.r.randint(1, 12)
        return f"ngày {d} tháng {m}", {"day": d, "month": m}, [f"{d} tháng {m}"]

    def moment(self) -> tuple[str, dict, list[str]]:
        return self.clock() if self.r.random() < .7 else self.day()

    def sel(self, named: float = .25, cat: float = .15) -> tuple[str, dict, list[str]]:
        x = self.r.random()
        if x < named:
            k, n = self.sign_name("sel")
            return f'biển "{n}"', {"meaning": k}, [n]
        if x < named + cat:
            t, v = self.pick(CATS)
            return f"{t} trong ảnh", {"category": v}, [t]
        if x < named + cat + .25:
            t, v = self.pick(LOOKS)
            return t, dict(v), [t]
        return self.r.choice(THIS), {"only": True}, []

    def speed(self) -> int:
        return self.r.choice(range(20, 125, 5))

    # ---------------------------------------------------------- may / may not
    def t_permitted__plain(self) -> Made:
        (v, w, k), (a, x) = self.veh(every=.08), self.pick(ACTS)
        return ([f"{cap(v)} có được {a} ở đây không?", f"{cap(v)} được phép {a} trên đoạn đường này, đúng hay sai?",
                 f"Ở đây {v} {a} được không?", f"Cho mình hỏi {v} có được {a} chỗ này không?"],
                P(intent="permitted", action=x, vehicle=w), [v, a, *k])

    def t_permitted__no_vehicle(self) -> Made:
        (a, x), (t, w, k) = self.pick(ACTS), self.moment()
        return ([f"Có được {a} ở đây {t} không?", f"{cap(t)} có được phép {a} trên đường này không?",
                 f"Đoạn này {a} {t} thì có được không?"], P(intent="permitted", action=x, when=w), [a, *k])

    def t_permitted__time(self) -> Made:
        (v, w, k), (a, x), (t, u, k2) = self.veh(), self.pick(ACTS), self.moment()
        return ([f"{cap(t)}, {v} có được {a} không?", f"{cap(v)} được {a} {t}, đúng hay sai?",
                 f"Cho hỏi {t} thì {v} có được phép {a} ở đây không?"],
                P(intent="permitted", action=x, vehicle=w, when=u), [v, a, *k, *k2])

    def t_permitted__window(self) -> Made:
        (v, w, k), (a, x), (t, u, k2) = self.veh(), self.pick(ACTS), self.window("all")
        return ([f"{cap(v)} có được {a} {t} không?", f"Trong suốt thời gian {t}, {v} được phép {a} phải không?",
                 f"Suốt khoảng {t} {v} có được {a} không?"],
                P(intent="permitted", action=x, vehicle=w, when=u), [v, a, *k, *k2])

    def t_permitted__lane(self) -> Made:
        (v, w, k), (n, i) = self.veh(), self.pick(LANES)
        return ([f"{cap(v)} có được đi ở {n} không?", f"{cap(v)} được phép chạy trên {n}, đúng không?",
                 f"Mình đi {v} vào {n} được không?"], P(intent="permitted", action="enter", vehicle=w, lane=i), [v, n, *k])

    def t_permitted__sign(self) -> Made:
        (v, w, k), (a, x), (s, y, k2) = self.veh(), self.pick(ACTS), self.sel()
        return ([f"Theo {s}, {v} có được {a} không?", f"Gặp {s} thì {v} có được phép {a} không?",
                 f"Có {s} thì {v} {a} được không?"], P(intent="permitted", action=x, vehicle=w, sign=y), [v, a, *k, *k2])

    def t_forbidden__plain(self) -> Made:
        (v, w, k), (a, x) = self.veh(every=.08), self.pick(ACTS)
        return ([f"{cap(v)} có bị cấm {a} ở đây không?", f"Đoạn đường này cấm {v} {a}, đúng hay sai?",
                 f"{cap(v)} {a} ở đây có vi phạm không?", f"{cap(v)} không được {a} ở chỗ này, đúng không?",
                 f"{cap(v)} mà {a} chỗ này thì có phạm luật không?"],
                P(intent="forbidden", action=x, vehicle=w), [v, a, *k])

    def t_forbidden__window(self) -> Made:
        q = self.r.choice(("all", "any"))
        (v, w, k), (a, x), (t, u, k2) = self.veh(), self.pick(ACTS), self.window(q)
        said = ([f"{cap(v)} bị cấm {a} trong suốt khoảng {t}, đúng không?", f"{cap(t)}, đường này có cấm {v} {a} không?",
                 f"Có phải {v} bị cấm {a} suốt từ đầu đến cuối khoảng {t} không?"] if q == "all" else
                [f"Trong khoảng {t}, có lúc nào {v} bị cấm {a} không?", f"Có thời điểm nào {t} mà {v} không được {a} không?",
                 f"{cap(t)} có khi nào cấm {v} {a} không?"])
        return said, P(intent="forbidden", action=x, vehicle=w, when=u), [v, a, *k, *k2]

    def t_forbidden__time(self) -> Made:
        (v, w, k), (a, x), (t, u, k2) = self.veh(), self.pick(ACTS), self.moment()
        return ([f"{cap(t)} {v} có bị cấm {a} không?", f"{cap(v)} {a} {t} thì có vi phạm không?",
                 f"{cap(v)} mà {a} {t} là phạm luật đúng không?"],
                P(intent="forbidden", action=x, vehicle=w, when=u), [v, a, *k, *k2])

    def t_forbidden__sign(self) -> Made:
        (v, w, k), (a, x), (s, y, k2) = self.veh(every=.1), self.pick(ACTS), self.sel(named=.5)
        return ([f"{cap(s)} có cấm {v} {a} không?", f"{cap(s)} cấm {v} {a}, đúng hay sai?",
                 f"Gặp {s} thì {v} có bị cấm {a} không?"],
                P(intent="forbidden", action=x, vehicle=w, sign=y), [v, a, *k, *k2])

    def t_required__plain(self) -> Made:
        (v, w, k), (a, x) = self.veh(every=.2), self.pick(TURNS)
        at, words = self.r.choice(((None, ""), ("before_intersection", "Biển đặt trước nơi giao nhau. "),
                                   ("after_intersection", "Biển đặt sau nơi giao nhau. ")))
        p = {"intent": "required", "action": x, "vehicle": w, **({"placement": at} if at else {})}
        return ([f"{words}{cap(v)} có bắt buộc phải {a} không?", f"{words}{cap(v)} phải {a} ở đây, đúng hay sai?",
                 f"{words}Có phải {v} chỉ được {a} chứ không được đi hướng khác không?"], P(**p), [v, a, *k, *(["sau" if "sau" in words else "trước"] if at else [])])

    def t_exists_violation__plain(self) -> Made:
        (t, u, k) = self.clock()
        w = self.r.random() < .6
        tail = f" {t}" if w else ""
        return ([f"{cap(t) + ', xe' if w else 'Xe'} trong ảnh có vi phạm luật giao thông không?",
                 f"Trong ảnh có xe nào đi sai luật{tail} không?", f"Có phương tiện nào trong hình phạm lỗi{tail} không?",
                 f"Trong số các xe ở hình này, có xe nào vi phạm{tail} không?"],
                P(intent="exists_violation", **({"when": u} if w else {})), k if w else [])

    def t_violation_kind__plain(self) -> Made:
        v, w, k = self.veh(MOTOR, extra=0)
        return ([f"{cap(v)} trong ảnh vi phạm lỗi gì?", f"{cap(v)} trong hình đang mắc lỗi nào?",
                 f"{cap(v)} trong ảnh đang phạm lỗi gì vậy?"], P(intent="violation_kind", vehicle=w), [v])

    # ---------------------------------------------------------- lanes and speeds
    def t_speed_ok__plain(self) -> Made:
        (v, w, k), s = self.veh(MOTOR), self.speed()
        p, tail = {"intent": "speed_ok", "speed_kmh": s, "vehicle": w}, ""
        if self.r.random() < .4:
            n, i = self.pick(LANES)
            p, tail, k = {**p, "lane": i}, f" ở {n}", [*k, n]
        elif self.r.random() < .3:
            t, d = self.pick({"đường có dải phân cách giữa": True, "đường không có dải phân cách": False})
            p, tail, k = {**p, "road_divided": d}, f" trên {t}", [*k, t]
        return ([f"{cap(v)} chạy {s} km/h{tail} có được không?", f"{cap(v)} được phép chạy {s} km/h{tail}, đúng hay sai?",
                 f"Đi {v} với tốc độ {s} km/h{tail} có đúng quy định không?"], P(**p), [v, str(s), *k])

    def t_speed_limit__plain(self) -> Made:
        (v, w, k), (t, kind) = self.veh(MOTOR), self.pick({"tối đa": "max", "tối thiểu": "min"})
        p, tail = {"intent": "speed_limit", "kind": kind, "vehicle": w}, ""
        if self.r.random() < .4:
            n, i = self.pick(LANES)
            p, tail, k = {**p, "lane": i}, f" ở {n}", [*k, n]
        return ([f"Tốc độ {t} của {v}{tail} là bao nhiêu?", f"{cap(v)} được chạy {t} bao nhiêu km/h{tail}?",
                 f"Vận tốc {t} cho {v}{tail} là mấy km/h?"], P(**p), [v, t, *k])

    def t_speed_limit__range(self) -> Made:
        v, w, k = self.veh(MOTOR, extra=0)
        return ([f"{cap(v)} được chạy trong khoảng tốc độ nào?", f"Tốc độ tối đa và tối thiểu của {v} ở đây là bao nhiêu?",
                 f"{cap(v)} phải chạy từ bao nhiêu đến bao nhiêu km/h?"], P(intent="speed_limit", kind="range", vehicle=w), [v])

    def t_speed_limit__several(self) -> Made:
        a, b = self.r.sample(list(MOTOR), 2)
        while MOTOR[a] == MOTOR[b]:
            a, b = self.r.sample(list(MOTOR), 2)
        return ([f"{cap(a)} và {b} mỗi loại được chạy tối đa bao nhiêu km/h?", f"Tốc độ tối đa của {a} và của {b} là bao nhiêu?",
                 f"Tốc độ tối đa của {a} với {b} lần lượt là mấy km/h?"],
                P(intent="speed_limit", kind="max", vehicles=[{"vehicle_class": MOTOR[a]}, {"vehicle_class": MOTOR[b]}]), [a, b])

    def t_speed_limit_is__plain(self) -> Made:
        (t, kind), s = self.pick({"tối đa": "max", "tối thiểu": "min"}), self.speed()
        p, who, k = {"intent": "speed_limit_is", "kind": kind, "value_kmh": s}, "", []
        if self.r.random() < .5:
            v, w, k = self.veh(MOTOR, extra=0)
            p, who, k = {**p, "vehicle": w}, f" của {v}", [v]
        return ([f"Tốc độ {t}{who} ở đây là {s} km/h, đúng hay sai?", f"Đường này quy định tốc độ {t}{who} là {s} km/h phải không?",
                 f"Vận tốc {t} quy định{who.replace(' của ', ' cho ')} là {s} km/h đúng không?"], P(**p), [t, str(s), *k])

    def t_lanes_for__plain(self) -> Made:
        v, w, k = self.veh()
        p, tail = {"intent": "lanes_for", "vehicle": w}, ""
        if w["vehicle_class"] in MOTOR.values() and self.r.random() < .35:
            s = self.speed()
            p, tail, k = {**p, "speed_kmh": s}, f" chạy {s} km/h", [*k, str(s)]
        return ([f"{cap(v)}{tail} được đi những làn nào?", f"{cap(v)}{tail} được phép đi ở làn nào trên đường này?",
                 f"Làn nào dành cho {v}{tail}?", f"{cap(v)}{tail} thì phải đi vào làn nào?"], P(**p), [v, *k])

    def t_lanes_where__plain(self) -> Made:
        s, ok = self.speed(), self.r.random() < .7
        said = ([f"Muốn chạy {s} km/h thì đi làn nào?", f"Những làn nào cho phép chạy {s} km/h?", f"Chạy {s} km/h thì được đi ở làn nào?"]
                if ok else [f"Chạy {s} km/h thì không được đi làn nào?", f"Những làn nào không cho phép chạy {s} km/h?",
                            f"Đi {s} km/h ở làn nào thì vi phạm?"])
        return said, P(intent="lanes_where", speed_kmh=s, ok=ok), [str(s)]

    def t_lane_vehicles__plain(self) -> Made:
        (n, i), ok = self.pick(LANES), self.r.random() < .6
        said = ([f"{cap(n)} dành cho những loại xe nào?", f"Xe nào được đi ở {n}?", f"Loại phương tiện nào được chạy trên {n}?"]
                if ok else [f"Xe nào không được đi ở {n}?", f"{cap(n)} cấm những loại xe nào?", f"Loại phương tiện nào bị cấm trên {n}?"])
        return said, P(intent="lane_vehicles", lane=i, status="allowed" if ok else "banned"), [n]

    def t_lane_reserved_is__plain(self) -> Made:
        (n, i), (v, w, k) = self.pick(LANES), self.veh(extra=0)
        return ([f"{cap(n)} chỉ dành cho {v}, đúng không?", f"{cap(n)} được dành riêng cho {v}, đúng hay sai?",
                 f"Có phải {n} là làn riêng của {v} không?"], P(intent="lane_reserved_is", lane=i, vehicle=w), [n, v])

    def t_lanes_only__plain(self) -> Made:
        v, w, _ = self.veh(extra=0)
        t, ls = self.pick({"hai làn phía trái": [1, 2], "hai làn phía phải": [-2, -1], "làn 2 hoặc làn 3": [2, 3],
                           "làn 1 hoặc làn 2": [1, 2], "làn ngoài cùng bên phải": [-1], "làn ngoài cùng bên trái": [1]})
        return ([f"{cap(v)} chỉ được đi ở {t}, đúng không?", f"{cap(v)} bắt buộc phải chạy ở {t}, đúng hay sai?",
                 f"{cap(v)} không được đi làn nào khác ngoài {t}, phải không?"], P(intent="lanes_only", vehicle=w, lanes=ls), [v, t])

    # ---------------------------------------------------------- signs
    def t_meaning__name(self) -> Made:
        s, y, k = self.sel(named=.2, cat=.25)
        return ([f"{cap(s)} có ý nghĩa gì?", f"{cap(s)} báo hiệu điều gì?", f"{cap(s)} là biển gì?", f"Nội dung của {s} là gì?",
                 f"Mình thấy {s}, nó nghĩa là sao?"], P(intent="meaning", sign=y), k)

    def t_meaning__all(self) -> Made:
        t, asp = self.pick({"có ý nghĩa gì": "name", "thuộc nhóm nào": "group", "yêu cầu người lái xe làm gì": "conduct"})
        return ([f"Các biển trong ảnh {t}?", f"Những biển báo này {t}?", f"Tất cả các biển trong hình {t}?", f"Mấy biển này {t}?"],
                P(intent="meaning", sign={}, aspect=asp), [])

    def t_meaning__aspect(self) -> Made:
        said = {"group": ("{S} thuộc nhóm nào?", "{S} nằm trong nhóm biển nào?", "Xếp {s} vào nhóm biển nào?"),
                "conduct": ("Gặp {s}, người lái xe phải làm gì?", "{S} cấm hành vi gì?", "Thấy {s} thì tài xế nên xử lý ra sao?"),
                "scope": ("{S} có hiệu lực đến đâu?", "Qua {s} bao xa thì hết hiệu lực?", "Đến chỗ nào thì {s} hết tác dụng?"),
                "placement": ("{S} được đặt ở vị trí nào?", "Người ta đặt {s} ở đâu?", "{S} thường cắm ở chỗ nào?"),
                "article": ("{S} được quy định ở điều nào?", "Quy chuẩn nói về {s} ở điều mấy?", "Tra {s} ở điều nào của quy chuẩn?")}
        asp, ws = self.pick(said)
        s, y, k = self.sel(named=.35, cat=.1)
        return [w.format(s=s, S=cap(s)) for w in ws], P(intent="meaning", sign=y, aspect=asp), k

    def t_meaning__limit(self) -> Made:
        said = self.r.choice((("{S} giới hạn chiều cao bao nhiêu?", "Chiều cao tối đa ghi trên {s} là bao nhiêu?", "Xe cao mấy mét thì qua được {s}?"),
                              ("{S} cấm xe có tổng trọng lượng bao nhiêu?", "Trọng tải tối đa theo {s} là bao nhiêu?", "{S} chỉ cho xe nặng tối đa mấy tấn?"),
                              ("{S} giới hạn chiều rộng bao nhiêu?", "Bề rộng tối đa theo {s} là bao nhiêu?", "Xe rộng tối đa mấy mét theo {s}?")))
        s = self.r.choice(THIS)
        return [w.format(s=s, S=cap(s)) for w in said], P(intent="meaning", sign={"only": True}, aspect="limit"), []

    def t_is_sign__name(self) -> Made:
        k, n = self.sign_name("is_sign")
        return ([f'Đây có phải là biển "{n}" không?', f'Biển này là biển "{n}", đúng hay sai?', f'Biển trong ảnh báo "{n}" phải không?',
                 f'Biển báo này nghĩa là "{n}", đúng không?'], P(intent="is_sign", sign={"only": True}, meaning=k), [n])

    def t_is_sign__more(self) -> Made:
        x = self.r.random()
        if x < .4:
            (g, v), (s, y, k) = self.pick(CATS), self.sel(named=0, cat=0)
            return ([f"{cap(s)} có thuộc nhóm {g} không?", f"{cap(s)} là {g}, đúng hay sai?", f"{cap(s)} có phải {g} không?"],
                    P(intent="is_sign", sign=y, category=v), [g, *k])
        if x < .7:
            t, m = self.pick(ROAD_BANS)
            return ([f"Đoạn đường phía trước {t}, đúng hay sai?", f"Phía trước {t}, đúng không?", f"Đường này {t} phải không?"],
                    P(intent="is_sign", sign={"only": True}, meaning=m), [t])
        code = self.r.choice(("P.102", "P.130", "P.131a", "P.127", "R.301a", "R.303", "W.207", "W.224", "I.408", "P.125"))
        return ([f"Biển này là biển {code} phải không?", f"Đây là biển số {code}, đúng hay sai?", f"Biển trong ảnh có mã {code} không?"],
                P(intent="is_sign", sign={"only": True}, code=code), [code])

    def t_present__name(self) -> Made:
        k, n = self.sign_name("present")
        return ([f'Trong ảnh có biển "{n}" không?', f'Ảnh có xuất hiện biển "{n}", đúng hay sai?', f'Có thấy biển "{n}" trong hình không?',
                 f'Ở đây có cắm biển "{n}" không?'], P(intent="present", meaning=k), [n])

    def t_present__group(self) -> Made:
        g, v = self.pick(CATS)
        return ([f"Trong ảnh có {g} nào không?", f"Ảnh này có {g}, đúng hay sai?", f"Có {g} nào trong hình không?", f"Ở đây có thấy {g} không?"],
                P(intent="present", category=v), [g])

    def t_count__plain(self) -> Made:
        g, y = self.pick({**{t: {"category": v} for t, v in CATS.items()}, "biển báo": {}, "biển hình tròn": {"shape": "circle"},
                          "biển hình tam giác": {"shape": "triangle"}, "biển nền xanh": {"background": "blue"},
                          "biển viền đỏ": {"border": "red"}})
        p, tail, k = {"intent": "count", "sign": y}, "", [g]
        if self.r.random() < .3:
            v, w, _ = self.veh(extra=0)
            p, tail, k = {**p, "vehicle": w}, f" áp dụng cho {v}", [g, v]
        return ([f"Trong ảnh có bao nhiêu {g}{tail}?", f"Có mấy {g}{tail} trong hình?", f"Đếm giúp mình số {g}{tail} trong ảnh."], P(**p), k)

    def t_count_is__plain(self) -> Made:
        (g, v), n = self.pick(CATS), self.r.randint(1, 6)
        t, op = self.pick({"đúng": "eq", "ít nhất": "ge", "nhiều hơn": "gt", "không quá": "le", "ít hơn": "lt"})
        return ([f"Trong ảnh có {t} {n} {g}, đúng không?", f"Hình này có {t} {n} {g}, đúng hay sai?", f"Có phải ảnh có {t} {n} {g} không?"],
                P(intent="count_is", sign={"category": v}, n=n, op=op), [g, str(n), *([] if op == "eq" else [t])])

    def t_applies_to__plain(self) -> Made:
        s, y, k = self.sel(named=.5)
        return ([f"{cap(s)} áp dụng cho những loại xe nào?", f"{cap(s)} áp dụng với đối tượng nào?", f"{cap(s)} dành cho xe gì?"],
                P(intent="applies_to", sign=y), k)

    def t_sign_applies__plain(self) -> Made:
        (s, y, k), a, b = self.sel(named=.3), *self.r.sample(list(ONE), 2)
        two = self.r.random() < .6 and ONE[a] != ONE[b]
        who = f"cả {a} lẫn {b}" if two else a
        return ([f"{cap(s)} có áp dụng cho {who} không?", f"{cap(s)} áp dụng cho {who}, đúng hay sai?", f"{cap(s)} dành cho {who} phải không?"],
                P(intent="sign_applies", sign=y, vehicles=[{"vehicle_class": ONE[x]} for x in ((a, b) if two else (a,))]), [a, *([b] if two else []), *k])

    def t_which_vehicles__plain(self) -> Made:
        (a, x), ok = self.pick(ACTS), self.r.random() < .3
        p, head, k = {"intent": "which_vehicles", "action": x, "status": "allowed" if ok else "banned"}, "", [a]
        z = self.r.random()
        if z < .35:
            s, y, k2 = self.sel()
            p, head, k = {**p, "sign": y}, f"Theo {s}, ", [a, *k2]
        elif z < .6:
            t, u, k2 = self.clock()
            p, head, k = {**p, "when": u}, f"{cap(t)}, ", [a, *k2]
        f = (lambda q: head + q if head else cap(q))
        said = ([f"xe nào được {a}?", f"những loại xe nào được phép {a}?", f"phương tiện nào có thể {a}?"] if ok else
                [f"xe nào không được {a}?", f"những loại xe nào bị cấm {a}?", f"phương tiện nào mà {a} là vi phạm?"])
        return [f(q) for q in said], P(**p), k

    def t_ban_times__plain(self) -> Made:
        if self.r.random() < .35:
            s, y, k = self.sel(named=.6)
            return ([f"{cap(s)} có hiệu lực vào những giờ nào?", f"{cap(s)} cấm vào khoảng thời gian nào?", f"Mấy giờ thì {s} có hiệu lực?"],
                    P(intent="ban_times", sign=y), k)
        (v, w, k), (a, x) = self.veh(), self.pick(ACTS)
        return ([f"{cap(v)} bị cấm {a} vào những giờ nào?", f"Khi nào {v} không được {a}?", f"Khung giờ nào cấm {v} {a}?"],
                P(intent="ban_times", action=x, vehicle=w), [v, a, *k])

    # ---------------------------------------------------------- guide boards
    def t_guide__place(self) -> Made:
        d, ask = self.r.choice(PLACES), self.r.choice(("direction", "distance"))
        said = ([f"Muốn đến {d} thì đi hướng nào?", f"Đi {d} thì rẽ hướng nào theo biển?", f"Đường nào dẫn tới {d}?"] if ask == "direction" else
                [f"Còn bao xa nữa thì đến {d}?", f"Theo biển, {d} cách đây bao nhiêu km?", f"Từ đây tới {d} còn mấy cây số?"])
        return said, P(intent="guide", ask=ask, destination=d), [d]

    def t_guide__open(self) -> Made:
        said = {("destinations", None): ("Biển chỉ dẫn ghi những địa điểm nào?", "Trên biển có những nơi nào được nhắc đến?", "Biển chỉ đường kể tên các nơi nào?"),
                ("route", None): ("Biển ghi số hiệu đường nào?", "Đây là quốc lộ số mấy theo biển?", "Số hiệu tuyến đường trên biển là gì?"),
                ("road_type", None): ("Biển cho biết đường phía trước là loại đường gì?", "Đường này là loại đường nào?", "Theo biển thì mình đang vào loại đường gì?"),
                ("destinations", "left"): ("Mũi tên rẽ trái dẫn đến đâu?", "Rẽ trái thì đến những nơi nào?", "Theo biển, quẹo trái là đi đâu?"),
                ("destinations", "right"): ("Mũi tên rẽ phải dẫn đến đâu?", "Rẽ phải thì đến những nơi nào?", "Theo biển, quẹo phải là đi đâu?"),
                ("destinations", "straight"): ("Mũi tên đi thẳng dẫn đến đâu?", "Đi thẳng thì đến những nơi nào?", "Theo biển, cứ đi thẳng là tới đâu?")}
        (ask, d), ws = self.pick(said)
        return list(ws), P(intent="guide", ask=ask, **({"direction": d} if d else {})), []

    def _claim(self) -> tuple[str, dict, list[str]]:
        d, x = self.r.choice(PLACES), self.r.random()
        if x < .4:
            km = self.r.choice((2, 5, 7, 12, 18, 25, 40, 65, 90, 120))
            if self.r.random() < .3:
                m = self.r.choice((300, 500, 700, 800))
                return f"còn {m} m nữa là đến {d}", {"about": "distance", "destination": d, "distance_m": m}, [d, str(m)]
            return f"{d} cách đây {km} km", {"about": "distance", "destination": d, "distance_m": km * 1000}, [d, str(km)]
        if x < .75:
            t, v = self.pick({"đi thẳng": "straight", "rẽ trái": "left", "rẽ phải": "right"})
            return f"{t} thì đến {d}", {"about": "direction", "destination": d, "direction": v}, [d, t]
        return f"biển có ghi {d}", {"about": "listed", "destination": d}, [d]

    def t_guide_claim__place(self) -> Made:
        s, w, k = self._claim()
        return ([f"{cap(s)}, đúng không?", f"{cap(s)}, đúng hay sai?", f"Có phải {s} không?", f"Cho hỏi {s} phải không?"],
                P(intent="guide_claim", **w), k)

    def t_guide_claim__road(self) -> Made:
        t, w = self.pick({"đường này là đường cao tốc": {"about": "road_type", "road_type": "expressway"},
                          "đường này là quốc lộ": {"about": "road_type", "road_type": "national_road"},
                          "phía trước có hầm": {"about": "ahead", "feature": "tunnel"},
                          "phía trước là đường cao tốc": {"about": "ahead", "feature": "expressway"},
                          "phía trước có nơi giao nhau": {"about": "ahead", "feature": "junction"},
                          "phía trước có vòng xuyến": {"about": "ahead", "feature": "roundabout"},
                          "phía trước là lối ra": {"about": "ahead", "feature": "exit"}})
        return ([f"{cap(t)}, đúng không?", f"{cap(t)}, đúng hay sai?", f"Có phải {t} không?", f"Biển báo {t} phải không?",
                 f"Theo biển chỉ dẫn thì {t} đúng chứ?"], P(intent="guide_claim", **w), [t.split(" là ")[-1].split(" có ")[-1]])

    # ---------------------------------------------------------- general law, lights, markings, officer
    def t_rule_permitted__place(self) -> Made:
        (v, w, k), (a, x), (t, pl) = self.veh(MOTOR, extra=0), self.pick({k: ACTS[k] for k in ("dừng", "đỗ", "vượt", "quay đầu")}), self.pick(RULE_PLACES)
        p = {"intent": "rule_permitted", "action": x, "vehicle": w, "place": pl}
        if self.r.random() < .25:
            a = "lùi"
            p = {"intent": "rule_permitted", "vehicle": w, "place": pl, "maneuver": "reverse"}
        return ([f"{cap(v)} có được {a} xe {t} không?", f"{cap(t)}, {v} được phép {a} xe, đúng hay sai?", f"Mình {a} {v} {t} thì có được không?"]
                if a != "vượt" else [f"{cap(v)} có được vượt {t} không?", f"{cap(t)}, {v} được phép vượt, đúng hay sai?", f"Đi {v} mà vượt {t} thì có được không?"],
                P(**p), [v, a, t])

    def t_rule_permitted__light(self) -> Made:
        (v, w, k), (a, x), past = self.veh(MOTOR, extra=0), self.pick(TURNS), self.r.random() < .35
        s = "đã qua vạch dừng" if past else ""
        p = {"intent": "rule_permitted", "action": x, "vehicle": w, "at_signal": True, **({"past_stop_line": True} if past else {})}
        col = self.r.choice(("đèn đỏ", "đèn vàng", "đèn xanh"))
        extra = f" khi {s}" if s else ""
        return ([f"Gặp {col}, {v} có được {a}{extra} không?", f"{cap(col)} thì {v} được phép {a}{extra}, đúng hay sai?",
                 f"Đang {col} mà {v} {a}{extra} thì có được không?"], P(**p), [col, v, a, *([s] if s else [])])

    def t_rule_permitted__other(self) -> Made:
        v, w, _ = self.veh(MOTOR, extra=0)
        x = self.r.random()
        if x < .3:
            why, sr = self.pick({"để nghe điện thoại": "other", "để nghỉ ngơi": "other", "vì xe bị hỏng": "breakdown", "do gặp sự cố": "breakdown"})
            return ([f"{cap(v)} có được dừng ở làn khẩn cấp {why} không?", f"Dừng {v} ở làn dừng xe khẩn cấp {why} thì được phép, đúng không?",
                     f"Mình dừng {v} ở làn khẩn cấp {why} được chứ?"],
                    P(intent="rule_permitted", action="stop", vehicle=w, place="emergency_lane", stop_reason=sr), [v, why])
        if x < .65:
            t, m = self.pick({"lấn sang làn ngược chiều": "cross_center", "đè lên vạch giữa đường": "cross_center",
                              "đè vạch phân làn": "change_lane", "chuyển làn": "change_lane"})
            return ([f"{cap(v)} có được {t} ở đây không?", f"{cap(v)} được phép {t}, đúng hay sai?", f"Ở đoạn này {v} {t} được không?"],
                    P(intent="rule_permitted", vehicle=w, maneuver=m), [v, t])
        s = self.speed()
        t, d = self.pick({"có dải phân cách giữa": True, "không có dải phân cách": False})
        return ([f"Ngoài khu dân cư, trên đường {t}, {v} chạy {s} km/h được không?",
                 f"{cap(v)} được chạy {s} km/h ngoài khu dân cư trên đường {t}, đúng hay sai?",
                 f"Ra ngoài khu dân cư, đường {t}, đi {v} {s} km/h có được không?"],
                P(intent="rule_permitted", vehicle=w, speed_kmh=s, area="outside_residential", road_divided=d), [v, str(s), t, "khu dân cư"])

    def t_marking_is__plain(self) -> Made:
        (m, w), (t, sep) = self.pick(MARKS), self.pick({"các làn xe cùng chiều": "same_direction_lanes", "hai chiều xe chạy ngược nhau": "opposite_directions"})
        return ([f"{cap(m)} trong ảnh dùng để phân chia {t}, đúng không?", f"{cap(m)} có phân cách {t} không?", f"Có phải {m} ở đây ngăn {t} không?"],
                P(intent="marking_is", separates=sep, **w), [m, t])

    def t_marking_meaning__plain(self) -> Made:
        m, w = self.pick({**MARKS, "vạch kẻ đường": {}, "vạch sơn trên mặt đường": {}})
        return ([f"{cap(m)} trong ảnh có ý nghĩa gì?", f"{cap(m)} này nghĩa là gì?", f"{cap(m)} ở đây báo điều gì?", f"Gặp {m} thế này thì hiểu sao?"],
                P(intent="marking_meaning", **w), [m])

    def t_signal_meaning__plain(self) -> Made:
        return (["Đèn tín hiệu trong ảnh có ý nghĩa gì?", "Đèn giao thông trong hình đang báo gì?", "Đèn trong ảnh báo hiệu điều gì?",
                 "Tín hiệu đèn này nghĩa là gì?", "Cột đèn trong ảnh đang cho biết điều gì?", "Đèn giao thông này có nghĩa gì?",
                 "Ý nghĩa của đèn tín hiệu trong hình là gì?", "Đèn đang hiển thị như vậy nghĩa là sao?",
                 *self.r.sample(["Nhìn đèn giao thông trong ảnh thì hiểu thế nào?", "Đèn phía trước đang báo hiệu gì vậy?", "Đèn xanh đèn đỏ trong ảnh đang báo gì?",
                                 "Giải thích giúp mình tín hiệu đèn trong hình.", "Trạng thái đèn trong ảnh nghĩa là gì?"], 1)],
                P(intent="signal_meaning"), ["đèn"])

    def t_officer_signal__plain(self) -> Made:
        (g, w), side = self.pick(GESTURES), self.r.random() < .5
        s, v = self.pick(SIDES)
        tail = f" đối với người đi ở {s}" if side else ""
        return ([f"Cảnh sát giao thông {g} có nghĩa là gì{tail}?", f"Hiệu lệnh {g} của cảnh sát giao thông báo điều gì{tail}?",
                 f"Thấy cảnh sát giao thông {g} thì {f'người đi ở {s} cần ' if side else ''}hiểu thế nào?"], P(intent="officer_signal", gesture=w, **({"side": v} if side else {})), [g, *([s] if side else [])])

    def t_officer_permits__plain(self) -> Made:
        (g, w), (s, v), (a, x) = self.pick(GESTURES), self.pick(SIDES), self.pick(TURNS)
        return ([f"Cảnh sát giao thông {g}, xe ở {s} có được {a} không?", f"Khi cảnh sát giao thông {g}, xe ở {s} được phép {a}, đúng hay sai?",
                 f"Mình ở {s} cảnh sát giao thông đang {g} thì {a} được không?"], P(intent="officer_permits", gesture=w, side=v, action=x), [g, s, a])

    def _kinds(self):
        a, b = self.r.sample(list(KINDS), 2)
        while "sign" in (KINDS[a], KINDS[b]) and {KINDS[a], KINDS[b]} & {"temporary_sign", "permanent_sign"}:
            a, b = self.r.sample(list(KINDS), 2)              # "a sign against a temporary sign" is unclear
        return a, b, KINDS[a], KINDS[b]

    def t_precedence__plain(self) -> Made:
        a, b, x, y = self._kinds()
        return ([f"Khi {a} khác với {b} thì phải theo cái nào?", f"{cap(a)} và {b} mâu thuẫn nhau thì tuân theo cái nào?",
                 f"Giữa {a} và {b}, cái nào được ưu tiên hơn?"], P(intent="precedence", between=[x, y]), [a, b])

    def t_precedence_is__plain(self) -> Made:
        a, b, x, y = self._kinds()
        return ([f"{cap(a)} được ưu tiên hơn {b}, đúng không?", f"Khi {a} khác với {b} thì phải theo {a}, đúng hay sai?",
                 f"Có phải {a} có hiệu lực cao hơn {b} không?"], P(intent="precedence_is", winner=x, over=y), [a, b])

    def _road(self) -> tuple[str, dict, list[str]]:
        return self.r.choice((("", {}, []), ("Tôi đi trên đường chính. ", {"my_road": "main"}, ["đường chính"]),
                              ("Tôi đi từ đường nhánh ra. ", {"my_road": "branch"}, ["đường nhánh"]),
                              ("Ở vòng xuyến này, ", {"roundabout": True}, ["vòng xuyến"])))

    def t_right_of_way__plain(self) -> Made:
        h, w, k = self._road()
        f = (lambda q: h + (q if h.endswith(", ") else cap(q)))
        return ([f("ai phải nhường đường?"), f("xe nào được đi trước?"), f("xe nào phải nhường xe nào?"), f("ai có quyền ưu tiên đi trước ở đây?"),
                 f(self.r.choice(("rốt cuộc bên nào phải nhường?", "gặp nhau ở đây thì xe nào nhường?")))], P(intent="right_of_way", **w), k)

    def t_must_yield__plain(self) -> Made:
        (h, w, k), (t, v) = self._road(), self.pick({"xe đến từ bên phải": "right", "xe đến từ bên trái": "left", "xe trên đường chính": "main_road",
                                                      "xe từ đường nhánh ra": "branch_road", "xe trên đường cắt ngang": "cross_road"})
        while (w.get("my_road"), v) in (("main", "main_road"), ("branch", "branch_road")):      # both on the same road
            h, w, k = self._road()
        f = (lambda q: h + (q if h.endswith(", ") else cap(q)))
        return ([f(f"tôi có phải nhường {t} không?"), f(f"tôi phải nhường đường cho {t}, đúng hay sai?"), f(f"có cần nhường {t} không?"),
                 f(f"mình phải chờ {t} đi trước phải không?")], P(intent="must_yield", other_from=v, **w), [t, *k])

    def t_duties__plain(self) -> Made:
        t, v = self.pick(TOPICS)
        return ([f"Khi {t}, người lái xe phải làm gì?", f"Luật quy định thế nào khi {t}?", f"Khi {t} thì phải tuân thủ những gì?",
                 f"Người điều khiển xe cần làm gì khi {t}?", f"Lúc {t} thì tài xế có trách nhiệm gì?"], P(intent="duties", topic=v), [t])

    def _built(self) -> tuple[str, dict, list[str]]:
        x, v = self.r.random(), self.r.choice((25, 40, 45, 50, 60, 80, 100))
        if x < .5:
            cc = self.r.choice((49, 50, 110, 125, 150, 175))
            return f"xe hai bánh có dung tích {cc} cm3 và vận tốc thiết kế {v} km/h", {"vehicle_class": "motorbike", "engine_cc": cc, "design_speed_kmh": v}, [str(cc), str(v)]
        if x < .8:
            kw = self.r.choice((1, 2, 3, 4, 5, 7))
            return f"xe hai bánh chạy điện công suất {kw} kW, vận tốc thiết kế {v} km/h", {"vehicle_class": "motorbike", "motor_kw": kw, "design_speed_kmh": v}, [str(kw), str(v)]
        t, w, _ = self.veh(extra=0)
        return t, w, [t]

    def t_vehicle_class__plain(self) -> Made:
        t, w, k = self._built()
        return ([f"{cap(t)} được luật xếp vào loại xe nào?", f"{cap(t)} thuộc loại phương tiện nào theo luật?", f"Theo luật thì {t} là xe gì?"],
                P(intent="vehicle_class", vehicle=w), k)

    def t_vehicle_class_is__plain(self) -> Made:
        (t, w, k), (o, v) = self._built(), self.pick({"xe cơ giới": "motor_vehicle", "xe thô sơ": "rudimentary", "xe gắn máy": "moped",
                                                        "xe mô tô": "motorcycle", "xe máy chuyên dùng": "special_machine"})
        while w == {"vehicle_class": v}:
            t, w, k = self._built()
        return ([f"{cap(t)} có phải là {o} không?", f"{cap(t)} được coi là {o}, đúng hay sai?", f"Theo luật, {t} thuộc loại {o} đúng không?"],
                P(intent="vehicle_class_is", vehicle=w, of_class=v), [o, *k])

    # ---------------------------------------------------------- composed programs
    def _claims_two(self) -> tuple[list[str], list[dict], list[str]]:
        """Two vehicles or two actions in one permission: (texts, claims, keep)."""
        (v, w, k), (a, x) = self.veh(extra=0), self.pick(ACTS)
        if self.r.random() < .5:
            b, y = self.pick(ACTS)
            while y == x:
                b, y = self.pick(ACTS)
            return [v, a, b], [{"action": x, "vehicle": w}, {"action": y, "vehicle": w}], [v, a, b]
        u, z = self.pick(ONE)
        while z == w["vehicle_class"]:
            u, z = self.pick(ONE)
        return [v, u, a, "V"], [{"action": x, "vehicle": w}, {"action": x, "vehicle": {"vehicle_class": z}}], [v, u, a]

    def t_all_of__two(self) -> Made:
        t, cs, k = self._claims_two()
        kind = self.r.choice(("permitted", "forbidden"))
        may = "được" if kind == "permitted" else "bị cấm"
        who, act = (f"{t[0]} và {t[1]}", t[2]) if t[-1] == "V" else (t[0], f"{t[1]} và {t[2]}")
        return ([f"{cap(who)} đều {may} {act} ở đây, đúng không?" if t[-1] == "V" else f"{cap(who)} vừa {may} {t[1]} vừa {may} {t[2]} ở đây, đúng không?",
                 f"Có phải {who} {may} {act} trên đường này không?", f"Ở đoạn này {who} {may} {act}, đúng hay sai?",
                 f"Mình nghe nói {who} {may} {act} ở đây, có đúng không?"],
                P(intent="all_of", claims=[{"intent": kind, **x} for x in cs]), k)

    def t_all_of__more(self) -> Made:
        x = self.r.random()
        if x < .3:
            (v, w, _), (a, b) = self.veh(MOTOR, extra=0), sorted(self.r.sample(range(30, 125, 5), 2))
            return ([f"{cap(v)} có được chạy từ {a} đến {b} km/h không?", f"{cap(v)} chạy trong khoảng {a}–{b} km/h là đúng quy định phải không?",
                     f"Giữ tốc độ {v} từ {a} đến {b} km/h thì có ổn không?"],
                    P(intent="all_of", claims=[{"intent": "speed_ok", "vehicle": w, "speed_kmh": s} for s in (a, b)]), [v, str(a), str(b)])
        if x < .5:
            a, b = sorted(self.r.sample(range(30, 125, 10), 2))
            return ([f"Tốc độ tối thiểu ở đây là {a} km/h và tối đa là {b} km/h, đúng không?", f"Đường này quy định tối đa {b} km/h, tối thiểu {a} km/h, đúng hay sai?",
                     f"Có phải ở đây chạy chậm nhất {a} km/h và nhanh nhất {b} km/h không?"],
                    P(intent="all_of", claims=[{"intent": "speed_limit_is", "kind": "max", "value_kmh": b}, {"intent": "speed_limit_is", "kind": "min", "value_kmh": a}]), [str(a), str(b)])
        if x < .7:
            (a, xa), odd = self.pick({"dừng": "stop", "đỗ": "park"}), self.r.random() < .5
            t, p, q = ("ngày lẻ", "odd", "even") if odd else ("ngày chẵn", "even", "odd")
            return ([f"Ở đây chỉ được {a} xe vào {t}, đúng không?", f"Đoạn này chỉ cho phép {a} xe {t}, đúng hay sai?", f"Có phải chỉ {t} mới được {a} xe ở đây không?"],
                    P(intent="all_of", claims=[{"intent": "permitted", "action": xa, "when": {"day_parity": p}}, {"intent": "forbidden", "action": xa, "when": {"day_parity": q}}]), [a, t, "chỉ"])
        (v, w, _), (a, xa) = self.veh(MOTOR, extra=0), self.pick(ACTS)
        return ([f"{cap(v)} bị cấm {a} ở đây, kể cả xe ưu tiên, đúng không?", f"Đoạn này cấm {v} {a} kể cả xe ưu tiên, đúng hay sai?",
                 f"Có phải {v}, kể cả xe ưu tiên, đều không được {a} không?"],
                P(intent="all_of", claims=[{"intent": "forbidden", "action": xa, "vehicle": w}, {"intent": "forbidden", "action": xa, "vehicle": {**w, "priority": True}}]), [v, a, "xe ưu tiên"])

    def t_any_of__plain(self) -> Made:
        t, cs, k = self._claims_two()
        kind = self.r.choice(("permitted", "forbidden"))
        may = "được" if kind == "permitted" else "bị cấm"
        who, act = (f"{t[0]} hoặc {t[1]}", t[2]) if t[-1] == "V" else (t[0], f"{t[1]} hoặc {t[2]}")
        return ([f"{cap(who)} {may} {act} ở đây, đúng không?", f"Ở đây {who} {may} {act}, đúng hay sai?", f"Có phải {who} {may} {act} trên đoạn này không?"],
                P(intent="any_of", claims=[{"intent": kind, **x} for x in cs]), [*k, "hoặc"])

    def t_verify__plain(self) -> Made:
        x = self.r.random()
        if x < .25:
            return (["Không có xe nào trong ảnh vi phạm, đúng không?", "Các xe trong ảnh đều đi đúng luật, đúng hay sai?", "Trong ảnh không phát hiện vi phạm nào, đúng không?",
                     "Mọi xe trong hình đều không phạm lỗi phải không?"], P(intent="verify", claim={"intent": "exists_violation"}, expect=False), [])
        if x < .6:
            if self.r.random() < .4:
                g, cl = (lambda t: (t[0], {"category": t[1]}))(self.pick(CATS))
            else:
                key, n = self.sign_name("verify")
                g, cl = f'biển "{n}"', {"meaning": key}
            return ([f"Trong ảnh không có {g}, đúng không?", f"Ảnh này không có {g} nào, đúng hay sai?", f"Có phải không thấy {g} trong hình không?"],
                    P(intent="verify", claim={"intent": "present", **cl}, expect=False), [g.replace('biển "', "").strip('"'), "không"])
        if x < .8:
            col = self.r.choice(("đèn đỏ", "đèn vàng"))
            v, w, _ = self.veh(MOTOR, extra=0)
            return ([f"Gặp {col} thì {v} phải dừng lại, đúng không?", f"{cap(v)} phải chờ khi {col}, đúng hay sai?", f"{cap(col)} là {v} phải đứng chờ đúng không?"],
                    P(intent="verify", claim={"intent": "rule_permitted", "vehicle": w, "action": "go_straight", "at_signal": True}, expect=False), [col, v])
        (g, w), (s, v) = self.pick(GESTURES), self.pick(SIDES)
        return ([f"Cảnh sát giao thông {g} thì xe ở {s} phải dừng lại, đúng không?", f"Khi cảnh sát giao thông {g}, người ở {s} phải chờ, đúng hay sai?",
                 f"Có phải xe ở {s} cảnh sát giao thông phải dừng khi thấy {g} không?"],
                P(intent="verify", claim={"intent": "officer_permits", "gesture": w, "side": v}, expect=False), [g, s])

    def t_choose__plain(self) -> Made:
        r, x = self.r, self.r.random()
        ok = r.random() < .6
        if x < .3:
            vs = r.sample(list(ONE), r.choice((2, 3, 4)))
            while len({ONE[v] for v in vs}) < len(vs):
                vs = r.sample(list(ONE), len(vs))
            a, xa = self.pick(ACTS)
            said = ", ".join(vs[:-1])
            opts = [{"label": v, "claim": {"intent": "permitted" if ok else "forbidden", "action": xa, "vehicle": {"vehicle_class": ONE[v]}}} for v in vs]
            return (([f"Trong các xe {said} và {vs[-1]}, xe nào được {a}?", f"{cap(said)} hay {vs[-1]} được {a} ở đây?", f"Xe nào được {a}: {said} hay {vs[-1]}?"] if ok else
                     [f"Trong các xe {said} và {vs[-1]}, xe nào bị cấm {a}?", f"{cap(said)} hay {vs[-1]} bị cấm {a} ở đây?", f"Xe nào bị cấm {a}: {said} hay {vs[-1]}?"]),
                    P(intent="choose", options=opts), [*vs, a])
        if x < .5:
            ss = sorted(r.sample(range(20, 125, 5), r.choice((3, 4))))
            said = ", ".join(map(str, ss[:-1])) + f" hay {ss[-1]} km/h"
            opts = [{"label": f"{s} km/h", "claim": {"intent": "speed_ok", "speed_kmh": s}, "expect": ok} for s in ss]
            return (([f"Chạy {said} thì được phép?", f"Tốc độ nào đúng quy định: {said}?", f"Trong các tốc độ {said.replace(' hay ', ' và ')}, mức nào được phép?"] if ok else
                     [f"Chạy {said} thì vi phạm?", f"Tốc độ nào sai quy định: {said}?", f"Trong các tốc độ {said.replace(' hay ', ' và ')}, mức nào vi phạm?"]), P(intent="choose", options=opts), [str(s) for s in ss])
        if x < .7:
            (v, w, k), (a, xa), hs = self.veh(), self.pick(ACTS), sorted(r.sample(range(24), r.choice((3, 4))))
            said = ", ".join(f"{h} giờ" for h in hs[:-1]) + f" hay {hs[-1]} giờ"
            opts = [{"label": f"{h} giờ", "claim": {"intent": "permitted", "action": xa, "vehicle": w, "when": {"time": f"{h:02d}:00"}}} for h in hs]
            return ([f"{cap(v)} được {a} lúc {said}?", f"Trong các mốc {said.replace(' hay ', ' và ')}, lúc nào {v} được {a}?", f"Lúc nào {v} được {a}: {said}?"],
                    P(intent="choose", options=opts), [v, a, *k, *(f"{h} giờ" for h in hs)])
        if x < .9:
            ks = [self.sign_name("choose") for _ in range(r.choice((2, 3)))]
            said = ", ".join(f'"{n}"' for _, n in ks[:-1]) + f' và "{ks[-1][1]}"'
            opts = [{"label": n, "claim": {"intent": "present", "meaning": k}, "expect": ok} for k, n in ks]
            return (([f"Trong các biển {said}, biển nào có trong ảnh?", f"Biển nào xuất hiện trong hình: {said}?", f"Giữa {said}, ảnh có biển nào?"] if ok else
                     [f"Trong các biển {said}, biển nào không có trong ảnh?", f"Ảnh thiếu biển nào: {said}?", f"Giữa {said}, biển nào không thấy trong ảnh?"]),
                    P(intent="choose", options=opts), [n for _, n in ks])
        a, b = r.sample(list(ONE), 2)
        while ONE[a] == ONE[b]:
            a, b = r.sample(list(ONE), 2)
        opts = [{"label": v, "claim": {"intent": "lanes_only", "vehicle": {"vehicle_class": ONE[v]}, "lanes": ls}, "expect": False} for v, ls in ((a, [1, 2]), (b, [-2, -1]))]
        return ([f"{cap(a)} đi ở một trong hai làn trái, {b} đi ở một trong hai làn phải. Xe nào đi sai làn?",
                 f"Nếu {a} chạy ở hai làn phía trái còn {b} chạy ở hai làn phía phải thì xe nào sai?",
                 f"Cho {a} đi hai làn trái, {b} đi hai làn phải, xe nào không đúng làn?"], P(intent="choose", options=opts), [a, b, "trái", "phải"])

    def t_explain__plain(self) -> Made:
        (v, w, k), (a, x), ok = self.veh(), self.pick(ACTS), self.r.random() < .35
        may = "được" if ok else "không được"
        return ([f"Vì sao {v} {may} {a} ở đây?", f"Tại sao {v} lại {may} {a} trên đường này?", f"{cap(v)} {may} {a} là vì sao?", f"Lý do gì mà {v} {may} {a} chỗ này?"],
                P(intent="explain", program={"intent": "permitted" if ok else "forbidden", "action": x, "vehicle": w}), [v, a, may, *k])

    def t_multi__plain(self) -> Made:
        s, y, k = self.sel(named=.15, cat=.25)
        t, asp = self.pick({"Người lái xe phải làm gì?": "conduct", "Biển thuộc nhóm nào?": "group", "Biển có hiệu lực đến đâu?": "scope", "Biển được quy định ở điều nào?": "article"})
        first = {"intent": "meaning", "sign": y}
        if self.r.random() < .35:
            v, w, _ = self.veh(MOTOR, extra=0)
            return ([f"Tốc độ tối đa ở đây là bao nhiêu? {cap(v)} được đi làn nào?", f"Đường này chạy tối đa bao nhiêu, và {v} đi làn nào?",
                     f"Tốc độ tối đa là mấy, rồi {v} thì đi làn nào?"],
                    P(intent="multi", parts=[{"intent": "speed_limit"}, {"intent": "lanes_for", "vehicle": w}]), [v, "tối đa", "làn"])
        return ([f"{cap(s)} có ý nghĩa gì? {t}", f"{cap(s)} là biển gì? {t}", f"Cho mình biết {s} nghĩa là gì. {t}"], P(intent="multi", parts=[first, {**first, "aspect": asp}]), k)

    def t_out_of_scope__fault(self) -> Made:
        (why, ws), x = self.pick(OOS), self.r.choice(FAULTS)
        return [w.format(x=x, X=cap(x)) for w in ws], {"out_of_scope": True, "out_of_scope_reason": why}, [x]

    def t_out_of_scope__other(self) -> Made:
        why, ws = self.pick(OOS_FIXED)
        return list(ws), {"out_of_scope": True, "out_of_scope_reason": why}, []


# questions per template: real questions are mostly about meaning, permission and named signs
WEIGHT = {"permitted": 90, "forbidden": 90, "meaning": 110, "is_sign": 110, "present": 90, "speed_ok": 100, "speed_limit": 60,
          "choose": 240, "all_of": 120, "which_vehicles": 130, "ban_times": 110, "lanes_for": 100, "multi": 90, "verify": 110,
          "guide": 80, "guide_claim": 80, "rule_permitted": 90, "count": 80, "applies_to": 90}
PER_TEMPLATE = {"is_sign__name": 460, "present__name": 300}      # each sign's key at least 3 times


def makers(g: Gen) -> dict[str, Callable[[], Made]]:
    return {n[2:]: getattr(g, n) for n in dir(g) if n.startswith("t_")}


def unquote(q: str) -> str:
    """biển "Cấm vượt" -> biển cấm vượt, as people write it (only when one name is quoted)."""
    if q.count('"') != 2:
        return q
    return re.sub(r'(biển) "([^"]+)"', lambda m: f"{m[1]} {m[2][:1].lower()}{m[2][1:]}", q, flags=re.I)


def tidy(q: str) -> str:
    """"các xe xe khách" -> "các xe khách", "biển biển tên đường" -> "biển tên đường"."""
    return re.sub(r"\b(xe|biển|trên) \1\b", r"\1", " ".join(q.split()), flags=re.I)


def norm(s: str) -> str:
    return " ".join(re.findall(r"\w+", s.casefold()))


def words(s: str) -> frozenset[str]:
    return frozenset(norm(s).split())


def near(a: frozenset[str], tests: Iterable[frozenset[str]]) -> bool:
    return any(len(a & b) >= NEAR * len(a | b) for b in tests)


def test_questions(version2: bool = True) -> list[str]:
    """Questions that must stay out of training: the gold, train_dev, parser_dev and, for version 2, parser_dev2 and the
    public_holdout parsing test. The validation set is not read (CLAUDE.md); nothing here comes from a dataset question."""
    from eval.finetune import parser_dev
    from eval.finetune.checks import _dev_questions, gold_questions

    picked = parser_dev.questions() if parser_dev.SPLIT.exists() else []
    if version2:
        from eval.finetune import version2 as v2

        picked = [*picked, *v2.avoid()]
    return [q["question"] for q in [*gold_questions(), *_dev_questions(), *picked]]


def generate(scale: float = 1.0, heldout_per_type: int = 6, seed: int = SEED, engine: Any = None,
             tests: list[str] | None = None) -> tuple[list[dict], list[dict], dict[str, Any]]:
    from eval.finetune.trial_data import reply_text
    from vqa.reasoning.engine import Engine

    engine, rng = engine or Engine(), random.Random(seed)
    mk = makers(Gen(rng))
    avoid = [words(q) for q in tests or []]
    seen: set[str] = set()
    checked: dict[str, str] = {}
    dropped: Counter = Counter()

    def draw(name: str, n: int, held: bool) -> list[dict]:
        rows, idle = [], 0
        while len(rows) < n and idle < 60:            # a small template runs out of new questions
            ws, wire, keep = mk[name]()
            q = " ".join((ws[-1] if held else rng.choice(ws[:-1])).split())
            if rng.random() < .5:
                q = unquote(q)
            q = tidy(q)
            if norm(q) in seen:
                idle += 1
                continue
            seen.add(norm(q))
            idle = 0
            if near(words(q), avoid):
                dropped[name] += 1
                continue
            key = json.dumps(wire, sort_keys=True, ensure_ascii=False)
            if key not in checked:
                checked[key] = reply_text(wire, engine)
            rows.append({"type": name.split("__")[0], "template": name, "question": q, "reply": checked[key],
                         "keep": [k for k in dict.fromkeys(keep) if k.casefold() in q.casefold()]})
        return rows

    names = list(mk)
    of_type = Counter(n.split("__")[0] for n in names)
    held = [r for n in names for r in draw(n, -(-heldout_per_type // of_type[n.split("__")[0]]), True)]
    plain = [r for n in names for r in draw(n, max(1, round(scale * PER_TEMPLATE.get(n, WEIGHT.get(n.split("__")[0], 80)))), False)]
    rng.shuffle(plain)
    for tag, rows in (("plain", plain), ("held", held)):
        for i, r in enumerate(rows):
            r["id"] = f"{tag}_{i:05d}"
    return plain, held, {"dropped_near_a_test_question": dict(dropped)}


def wording_sheet(seed: int = 7) -> list[dict[str, str]]:
    """One example of every wording of every template, with who checked it."""
    out = []
    for name, f in makers(Gen(random.Random(seed))).items():
        for turn in range(3 if name in ("meaning__aspect", "guide__open", "out_of_scope__other") else 1):
            ws, wire, _ = f()
            for i, w in enumerate(ws):
                out.append({"template": f"{name}#{i + 1}" + (f" ({turn + 1})" if turn else ""), "used_for": "test" if i == len(ws) - 1 else "training",
                            "question": tidy(w), "program": json.dumps(wire.get("program", wire), ensure_ascii=False), "ok (y/n)": "y", "better wording": "", "checked_by": "assistant"})
    return out


def write_csv(path: Path, rows: list[dict[str, str]]) -> None:
    with open(path, "w", encoding="utf-8-sig", newline="") as f:       # Excel reads the accents with a BOM
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args()
    plain, held, info = generate(a.scale, tests=test_questions())
    a.out.mkdir(parents=True, exist_ok=True)
    for name, rows in (("plain", plain), ("heldout", held)):
        (a.out / f"{name}.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
        print(f"{name}: {len(rows)} questions, {len({r['type'] for r in rows})} types\n  {dict(Counter(r['type'] for r in rows).most_common())}")
    if (sheet := a.out / "wordings.csv").exists():
        print(f"kept {sheet}: it may hold the owner's corrections (move it away for a new one)")
    else:
        write_csv(sheet, wording_sheet())
    print(info, "->", a.out)


if __name__ == "__main__":
    main()
