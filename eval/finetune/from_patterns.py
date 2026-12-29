"""Training questions from the question patterns (drafted by ChatGPT, checked by patterns.py):
draw the blanks, build the program from the same values, write the question.

    .venv/bin/python -m eval.finetune.from_patterns     # -> plain.jsonl, heldout.jsonl in eval/runs/finetune/data/
    .venv/bin/python -m eval.finetune.reword assemble   # -> train.jsonl, heldout_chat.jsonl
    .venv/bin/python -m eval.finetune.reword sample     # -> review_200.csv

Some patterns of every item are **held out**, the ones least like the others of their item: only
`heldout.jsonl` uses them. No wording here comes from Claude: the templates of gen_data.py are not used.
"""

from __future__ import annotations

import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Callable

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eval.finetune import gen_data as g  # noqa: E402
from eval.finetune import patterns as pt  # noqa: E402
from eval.finetune import round2 as r2  # noqa: E402
from eval.finetune import round3 as r3  # noqa: E402

DEFAULT = 50
ROWS = {"is_sign": 500, "present": 300, "verify": 90, "permitted": 120, "forbidden": 100, "permitted_time": 80, "permitted_sign": 80,
        "forbidden_sign": 80, "meaning": 260, "meaning_conduct": 120, "speed_ok": 80, "choose": 80, "count": 110, "guide": 60,
        "forbidden_time": 30, "permitted_when": 30}         # clock times, odd/even days and dates
MORE_ROWS = 14                   # per item of the third list (rarer program forms)
NEWER_ROWS = 40                  # per item of the fourth list
# second round: how often a blank gets a value of round2.py (2026-12-27, from the kinds run 1 got wrong on parser_dev)
SPEC, NO_KIND, PAIR, LOOK, PICTURE = .25, .07, .12, .4, .06
SINGLE = {"permitted", "forbidden", "permitted_time", "speed_ok", "speed_limit", "speed_limit_min", "lanes_for", "ban_times", "required"}
PAIRED = {"permitted", "forbidden", "permitted_time", "forbidden_window", "permitted_sign", "forbidden_sign", "forbidden_time"}
SIGN_ROWS = 10                   # every sign of the catalog is named at least this often in training (3 for version 1)
TWIN = .3                        # share of a may/may-not question that also appears with one detail changed (version 2)
HELD, HELD_TYPE = 4, 6            # held-out questions per item, and per query type at least
RIDE = {k: v for k, v in g.ONE.items() if v not in ("hand_cart", "animal_cart", "rudimentary", "motor_vehicle", "special_machine")}
FULL_SPEED = {k: v for k, v in g.MOTOR.items() if k in RIDE or v in ("motor_vehicle", "special_machine")}
RULE_ACTS = {k: g.ACTS[k] for k in ("dừng", "đỗ", "vượt", "quay đầu")}
TWO_LANES = {"hai làn phía trái": [1, 2], "hai làn phía phải": [-2, -1]}
SOME_LANES = {**TWO_LANES, "làn 2 hoặc làn 3": [2, 3], "làn 1 hoặc làn 2": [1, 2], "làn ngoài cùng bên phải": [-1], "làn ngoài cùng bên trái": [1]}
AHEAD = {"hầm": "tunnel", "vòng xuyến": "roundabout", "nơi giao nhau": "junction", "lối ra": "exit"}
MOVES = {"chuyển làn": "change_lane", "đè vạch phân làn": "change_lane", "đè lên vạch giữa đường": "cross_center", "lấn sang làn ngược chiều": "cross_center"}
WHY = {"để nghe điện thoại": "other", "để nghỉ ngơi": "other", "vì xe bị hỏng": "breakdown", "do gặp sự cố": "breakdown"}
WAYS = {"đi thẳng": "straight", "rẽ trái": "left", "rẽ phải": "right"}
OTHERS = {"xe đến từ bên phải": "right", "xe đến từ bên trái": "left", "xe trên đường chính": "main_road", "xe từ đường nhánh ra": "branch_road",
          "xe trên đường cắt ngang": "cross_road"}
CLASSES = {"xe cơ giới": "motor_vehicle", "xe thô sơ": "rudimentary", "xe gắn máy": "moped", "xe mô tô": "motorcycle", "xe máy chuyên dùng": "special_machine"}
GROUPS = {**{t: {"category": v} for t, v in g.CATS.items()}, "biển hình tròn": {"shape": "circle"}, "biển hình tam giác": {"shape": "triangle"},
          "biển nền xanh": {"background": "blue"}, "biển viền đỏ": {"border": "red"}}
ANY_PLACE = {k: v for k, v in g.LOOKS.items() if not {"position", "side"} & set(v)}      # not "the sign on the left of the photo"

# Style, set from the 297 train questions outside the gold, train_dev and validation sets (2026-12-27;
# the same without the 87 of them in train_dev2): 1% are chatty, 2% say "tôi" or "mình", 43% mention the photo. ChatGPT's patterns were 37% chatty.
CHATTY_SHARE = .1                # people typing in the app may still write this way
PHOTO_SHARE = .5                 # of the questions an opening fits
CHATTY = re.compile(r"^Không rõ\b|^Có phải biển \S.* đây không\?$|\b(ạ|hông|nhỉ|hả|vậy|vô|ủa|các bác|mọi người|em|mình|chú(?! ý)|khúc|thôi sao)\b|(?<!người )\bta\b|\b(mấy|nhiêu) cây\b(?! số)|\b(à|chứ|chứ gì)\?", re.I)
SOFT = re.compile(r"\s+(ạ|nhỉ|vậy ta|vậy|ta|các bác|mọi người)(?=\?$)")
PHOTO = re.compile(r"\b(ảnh|hình)\b")
# "Theo biển trong ảnh" before a named act means that one sign (parser v18), so acts get "các biển": the whole scene
ONE_SIGN = {"speed_ok", "speed_limit", "speed_limit_min", "speed_limit_range", "speed_limit_is", "speed_limit_min_is", "speed_ok_lane", "speed_limit_lane",
            "lanes_for", "lanes_for_speed", "lanes_where", "lanes_where_banned", "choose_speed", "guide", "guide_direction", "guide_claim",
            "guide_claim_direction", "guide_by_direction", "multi_speed_lane", "choose_speeds", "choose_speeds_wrong", "speed_limit_min_lane",
            "speed_limit_two", "speed_limit_is_vehicle", "speed_limit_min_is_vehicle", "all_of_range", "all_of_limits"}
ALL_SIGNS = {"permitted", "forbidden", "permitted_time", "forbidden_window", "forbidden_any", "permitted_lane", "which_vehicles", "which_vehicles_allowed",
             "ban_times", "lane_vehicles", "lane_vehicles_banned", "lane_reserved_is", "lanes_only", "all_of", "all_of_banned", "all_of_actions",
             "any_of", "any_of_banned", "choose", "choose_vehicles", "choose_vehicles_banned", "choose_times", "which_vehicles_time",
             "which_vehicles_allowed_time", "permitted_window", "permitted_when", "forbidden_time"}
HERE = re.compile(r"\b(ở|tại) đây\b|\b(chỗ|đoạn|khúc|nơi) này\b", re.I)      # says the place, so the photo isn't mentioned too
ROADS = {"đường có dải phân cách giữa": True, "đường không có dải phân cách": False}
MY_ROAD = {"đi trên đường chính": "main", "đi từ đường nhánh ra": "branch"}
AT_SIGN = {"đặt trước nơi giao nhau": "before_intersection", "đặt sau nơi giao nhau": "after_intersection"}
CODES = ("P.102", "P.130", "P.131a", "P.127", "R.301a", "R.303", "W.207", "W.224", "I.408", "P.125")
SYMBOLS = ("cái giường", "cây xăng", "dao và nĩa", "chiếc lều", "tách cà phê", "chiếc điện thoại", "vòi nước", "chữ thập đỏ")
OOS = {"oos_unrelated": "not about traffic signs or rules", "oos_parking": "how to park by an information sign", "oos_pedestrian": "yielding to pedestrians",
       "oos_symbol": "what a board's symbols stand for", "oos_need_not": "what a driver need not do"}
OOS_NEW = {"oos_road_side": "which side of the road or of the median a vehicle is on", "oos_behaviour": "driving behaviour the signs do not cover",
          "oos_why_rule": "why the rule exists", "oos_vehicle_state": "a fact about a vehicle in the photo", "oos_papers": "licences, papers and insurance",
          "oos_crash": "who is at fault in a crash"}
AT_END = {"count", "count_is", "count_is_min", "present", "present_group"}

# a class next to one of its own kind ("ô tô con hay ô tô") makes no real comparison
KIN = [{"car", "passenger_car", "taxi", "coach", "city_bus", "truck"}, {"motorbike", "motorcycle", "moped"},
       {"rudimentary", "bicycle", "cargo_bicycle", "cyclo", "animal_cart", "hand_cart"}]


def overlap(a: str, b: str) -> bool:
    """Is one class the other, or a kind of it?"""
    if a == b or {a, b} == {"passenger_car", "taxi"}:
        return True
    if "motor_vehicle" in (a, b):
        return not {a, b} & KIN[2]
    return any({a, b} <= k and {a, b} & {"car", "motorbike", "rudimentary"} for k in KIN)


Made = tuple[dict[str, str], dict[str, Any]]            # blank -> text, wire reply


def formal(item: str, t: str) -> str:
    """The pattern without its chatty first and last words, where it stays a whole question."""
    u = re.sub(r"^(Cho (em|mình) hỏi) (?=\S)", "", t)
    while SOFT.search(u):
        u = SOFT.sub("", u)
    return t if pt.problems(item, u) else u[:1].upper() + u[1:]


def with_photo(item: str, t: str) -> str:
    """The pattern with the photo mentioned the way real questions do, or as it was."""
    if PHOTO.search(t) or re.match("(Ảnh|Hình|Bức ảnh) ", t) or CHATTY.search(t) or "?" in t[:-1]:
        return t
    if item in AT_END:
        return re.sub(r"(?<=_biển\})( nào)?( đúng không| phải không| không)?\?$", lambda m: f"{m[1] or ''} trong ảnh{m[2] or ''}?", t) if not HERE.search(t) and "đúng hay sai" not in t else t
    if item not in ONE_SIGN | ALL_SIGNS or re.match(r"(Theo|Trong|Với|Nếu|Từ|Quy định|Tính|Căn cứ|Đối chiếu|Xét|Để|Khi)\b", t) or re.search(r"\btheo\b", t):
        return t
    u = re.sub(r"^(Ở|Tại) (đây|chỗ này|đoạn này|đoạn đường này),? |^Trên đoạn đường này, | (ở|tại) đây\b", "", t)
    if HERE.search(u):
        return t
    return ("Theo biển trong ảnh, " if item in ONE_SIGN else "Theo các biển trong ảnh, ") + (u if u.startswith("{") else u[:1].lower() + u[1:])


class Fill:
    """One method per group of items: draws the blanks of pattern `t` and builds the program."""

    def __init__(self, rng: random.Random):
        from vqa.kb import load_catalog

        self.r, self.g = rng, g.Gen(rng)
        self.g.other = r2.other_names(g.OUT / "names.csv", self.g.signs)
        self.orders = {s.key for s in load_catalog().signs if s.code.startswith(("P.", "R."))}      # signs that ban or order
        warn = {s.key for s in load_catalog().signs if s.code.startswith("W.")}
        self.warnings = [(k, n) for k, n in self.g.signs if k in warn] + [(k, n) for k, ns in self.g.other.items() if k in warn for n in ns]

    def _orders(self, y: dict) -> bool:
        """Could the selected sign ban, allow or order anything? Not a warning or an information sign."""
        return y.get("meaning", next(iter(self.orders))) in self.orders and y.get("category") not in ("warning", "information") \
            and y.get("shape") not in ("triangle", "square") and y.get("background") != "yellow"

    def veh(self, t: str, blank: str = "xe", pool: dict[str, str] | None = None, extra: float = .12, every: float = 0) -> tuple[str, dict]:
        if re.search(rf"\b(đi|lái|chạy) (cả )?\{{{blank}\}}", t, re.I):
            pool, every = {k: v for k, v in (pool or g.ONE).items() if k in RIDE}, 0
        if f"người điều khiển {{{blank}}}" in t.lower():            # not "the driver of all vehicles"
            every = 0
        if extra and blank == "xe" and self.r.random() < SPEC and (got := r2.vehicle(self.r, pool or g.ONE)):
            return got
        return self.g.veh(pool, extra=extra, every=every)[:2]

    def two(self, t: str) -> tuple[tuple[str, dict], tuple[str, dict]]:
        a, b = self.veh(t, extra=0), self.veh(t, "xe2", extra=0)
        while overlap(a[1]["vehicle_class"], b[1]["vehicle_class"]):
            b = self.veh(t, "xe2", extra=0)
        return a, b

    def acts(self, pool: dict[str, str] = g.ACTS) -> tuple[tuple[str, str], tuple[str, str]]:
        a, b = self.g.pick(pool), self.g.pick(pool)
        while a[1] == b[1]:
            b = self.g.pick(pool)
        return a, b

    def sign(self, t: str, orders: bool = False, what: bool = False, **kw: float) -> tuple[str, dict]:
        """`what`: the question asks what the sign is, so a picture alone doesn't name it."""
        while True:
            x = self.r.random()
            s, y = r2.look(self.r) if x < LOOK else r2.picture(self.r, what) if x < LOOK + PICTURE else self.g.sel(**kw)[:2]
            if orders and not self._orders(y):
                continue
            if "meaning" in y and re.search(r"Tên gọi|là biển (gì|nào)", t):       # "tên gọi của biển cấm vượt là gì"
                continue
            if len(re.findall(r"(?<!có )\b(?:ảnh|hình)\b(?! (?:tam|chữ|vuông|bát|tròn))", t.replace("{biển}", s))) < 2:
                if not {"meaning", "category", "only"} & set(y) and not PHOTO.search(t.replace("{biển}", s)) and self.r.random() < PHOTO_SHARE:
                    s += " trong ảnh"
                return s, y

    def make(self, item: str, t: str) -> Made:
        values, wire = r3.make(self, item, t) if item in r3.ITEMS else self.newer(item, t) if item in pt.NEWER else self.more(item, t) if item in pt.MORE else self.first(item, t)
        p = wire.get("program") or {}
        if item in PAIRED and self.r.random() < PAIR:                            # "dừng, đỗ": one claim per act
            said, acts = self.g.pick(r2.PAIRS)
            return {**values, "hành_động": said}, g.P(intent="all_of", claims=[{**p, "action": a} for a in acts])
        if item in SINGLE and r2.NO_KIND.search(t) and self.r.random() < NO_KIND:   # "xe có được đỗ không": no vehicle named
            return {**values, "xe": "xe"}, g.P(**{k: v for k, v in p.items() if k != "vehicle"})
        return values, wire

    def first(self, item: str, t: str) -> Made:
        r, G, P, pick = self.r, self.g, g.P, self.g.pick
        if item in ("permitted", "forbidden", "required", "explain", "ban_times", "permitted_time", "forbidden_window", "forbidden_any",
                    "permitted_sign", "forbidden_sign", "rule_permitted", "rule_light"):
            pool = g.TURNS if item in ("required", "rule_light") else RULE_ACTS if item == "rule_permitted" else g.ACTS
            ride = g.MOTOR if item.startswith("rule") else None
            (v, w), (a, x) = self.veh(t, pool=ride, extra=0 if ride else .12, every=.06 if item in ("permitted", "forbidden") else 0), pick(pool)
            out, p = {"xe": v, "hành_động": a}, {"intent": item.split("_")[0], "action": x, "vehicle": w}
            if item == "explain":
                return out, P(intent="explain", program={**p, "intent": "forbidden"})
            if item == "ban_times":
                p["intent"] = "ban_times"
            elif item == "permitted_time":
                out["giờ"], p["when"], _ = G.moment()
            elif item in ("forbidden_window", "forbidden_any"):
                out["khoảng_giờ"], p["when"], _ = G.window("all" if item == "forbidden_window" else "any")
            elif item.endswith("_sign"):
                out["biển"], p["sign"] = self.sign(t, orders=True, named=.5)
            elif item == "rule_permitted":
                out["nơi"], p["place"] = pick(g.RULE_PLACES)
                p["intent"] = item
            elif item == "rule_light":
                out["màu_đèn"] = r.choice(("đèn đỏ", "đèn vàng", "đèn xanh"))
                p.update(intent="rule_permitted", at_signal=True)
            return out, P(**p)
        if item in ("speed_ok", "speed_ok_lane", "speed_limit", "speed_limit_min", "speed_limit_range", "speed_limit_lane", "lanes_for",
                    "lanes_for_speed", "permitted_lane", "lane_reserved_is", "lanes_only", "violation_kind", "rule_emergency_lane", "rule_maneuver",
                    "multi_speed_lane"):
            motor = item.startswith(("speed", "rule")) or item in ("lanes_for_speed", "violation_kind")
            v, w = self.veh(t, pool=g.MOTOR if motor else None, extra=.12 if item in ("speed_ok", "speed_limit", "lanes_for", "permitted_lane") else 0)
            out, p = {"xe": v}, {"intent": item, "vehicle": w}
            s = G.speed()
            if "{tốc_độ}" in t:
                out["tốc_độ"], p["speed_kmh"] = f"{s} km/h", s
            if "{làn}" in t:
                out["làn"], p["lane"] = pick(g.LANES)
            if item.startswith("speed_ok"):
                p["intent"] = "speed_ok"
            elif item.startswith("speed_limit"):
                p.update(intent="speed_limit", kind={"speed_limit_min": "min", "speed_limit_range": "range"}.get(item, "max"))
            elif item == "lanes_for_speed":
                p["intent"] = "lanes_for"
            elif item == "permitted_lane":
                p.update(intent="permitted", action="enter")
            elif item == "lanes_only":
                several = "trong {các_làn}" in t or "toàn bộ" in t
                out["các_làn"], p["lanes"] = pick(TWO_LANES if several else SOME_LANES)
            elif item == "rule_emergency_lane":
                out["lý_do"], why = pick({k: x for k, x in WHY.items() if not ("để dừng xe {" in t and k.startswith("để"))})
                p.update(intent="rule_permitted", action="stop", place="emergency_lane", stop_reason=why)
            elif item == "rule_maneuver":
                out["thao_tác"], p["maneuver"] = pick(MOVES)
                p["intent"] = "rule_permitted"
            elif item == "multi_speed_lane":
                speed = re.search("tối đa|nhất", t, re.I).start()          # a vehicle named first is the one whose speed is asked
                parts = [{"intent": "speed_limit", **({"vehicle": w} if t.index("{xe}") < speed else {})}, {"intent": "lanes_for", "vehicle": w}]
                return out, P(intent="multi", parts=parts[::-1] if re.search("làn (đường )?nào", t, re.I).start() < speed else parts)
            return out, P(**p)
        if item in ("speed_limit_is", "speed_limit_min_is"):
            s = G.speed()
            return {"tốc_độ": f"{s} km/h"}, P(intent="speed_limit_is", kind="min" if "min" in item else "max", value_kmh=s)
        if item in ("lanes_where", "lanes_where_banned"):
            s = G.speed()
            return {"tốc_độ": f"{s} km/h"}, P(intent="lanes_where", speed_kmh=s, ok=item == "lanes_where")
        if item.startswith("lane_vehicles"):
            n, i = pick(g.LANES)
            return {"làn": n}, P(intent="lane_vehicles", lane=i, status="banned" if "banned" in item else "allowed")
        if item == "meaning_all":
            return {}, P(intent="meaning", sign={}, aspect="name")
        if item == "meaning_limit":
            return ({"biển": r.choice(g.THIS), "giới_hạn": r.choice(("chiều cao", "chiều rộng", "tổng trọng lượng", "chiều dài"))},
                    P(intent="meaning", sign={"only": True}, aspect="limit"))
        if item == "meaning_placement":
            if r.random() < .5:
                k, n = G.sign_name("placement")
                return {"biển": f'biển "{n}"'}, P(intent="meaning", sign={"meaning": k}, aspect="placement")
            s, y = pick({**ANY_PLACE, "biển này": {"only": True}, "biển báo này": {"only": True}})
            return {"biển": s}, P(intent="meaning", sign=dict(y), aspect="placement")
        if item in ("meaning", "meaning_group", "meaning_conduct", "meaning_scope", "meaning_article", "applies_to", "ban_times_sign", "multi",
                    "sign_applies", "is_sign_group"):
            s, y = self.sign(t, orders=item in ("ban_times_sign", "sign_applies"), what=item in ("meaning", "meaning_group", "multi", "is_sign_group"), **({"named": .3, "cat": 0} if item in ("is_sign_group", "meaning_group") else {"named": .35, "cat": .12}))
            out, p = {"biển": s}, {"sign": y}
            if item == "multi":
                parts = [{"intent": "meaning", **p}, {"intent": "meaning", **p, "aspect": "group"}]
                rest = t.replace("{biển}", "")
                means = re.search(r"nghĩa|báo gì|báo điều|hiểu|muốn báo", rest).start()
                return out, P(intent="multi", parts=parts if means < re.search("nhóm", rest).start() else parts[::-1])
            if item == "sign_applies":
                out["xe"], w = self.veh(t, extra=0)
                p["vehicles"] = [w]
            elif item == "is_sign_group":
                out["nhóm_biển"], p["category"] = pick(g.CATS)
            elif item.startswith("meaning_"):
                p["aspect"] = item.removeprefix("meaning_")
            return out, P(intent={"ban_times_sign": "ban_times", "is_sign_group": "is_sign"}.get(item, item.split("_")[0] if item.startswith("meaning") else item), **p)
        if item in ("is_sign", "present", "verify"):
            k, n = G.sign_name(item)
            p = {"is_sign": {"intent": "is_sign", "sign": {"only": True}, "meaning": k}, "present": {"intent": "present", "meaning": k},
                 "verify": {"intent": "verify", "claim": {"intent": "present", "meaning": k}, "expect": False}}[item]
            return {"tên_biển": f'"{n}"'}, P(**p)
        if item == "present_group":
            s, v = pick(g.CATS)
            return {"nhóm_biển": s}, P(intent="present", category=v)
        if item in ("count", "count_is", "count_is_min"):
            s, y = r2.look(r, picture=0, where=0, group=.4) if r.random() < LOOK else pick(GROUPS)
            n = r.randint(1, 6)
            if item == "count":
                return {"nhóm_biển": s}, P(intent="count", sign=dict(y))
            return {"nhóm_biển": s, "số": str(n)}, P(intent="count_is", sign=dict(y), n=n, op="eq" if item == "count_is" else "ge")
        if item.startswith("which_vehicles"):
            a, x = pick(g.ACTS)
            return {"hành_động": a}, P(intent="which_vehicles", action=x, status="allowed" if "allowed" in item else "banned")
        if item in ("exists_violation", "exists_violation_time", "verify_no_violation"):
            if item == "verify_no_violation":
                return {}, P(intent="verify", claim={"intent": "exists_violation"}, expect=False)
            s, u, _ = G.clock()
            return ({"giờ": s}, P(intent="exists_violation", when=u)) if item.endswith("time") else ({}, P(intent="exists_violation"))
        if item.startswith("guide"):
            d = r.choice(g.PLACES)
            h, way = pick(WAYS)
            if item == "guide_claim":
                km, m = r.choice((2, 5, 7, 12, 18, 25, 40, 65, 90, 120)), r.choice((300, 500, 700, 800))
                far = r.random() < .8
                return ({"địa_danh": d, "km": f"{km} km" if far else f"{m} m"},
                        P(intent="guide_claim", about="distance", destination=d, distance_m=km * 1000 if far else m))
            if item == "guide_claim_direction":
                return {"địa_danh": d, "hướng": h}, P(intent="guide_claim", about="direction", destination=d, direction=way)
            if item == "guide_claim_ahead":
                s, v = pick(AHEAD)
                return {"phía_trước": s}, P(intent="guide_claim", about="ahead", feature=v)
            if item == "guide_by_direction":
                return {"hướng": h}, P(intent="guide", ask="destinations", direction=way)
            ask = {"guide": "distance", "guide_direction": "direction", "guide_places": "destinations", "guide_route": "route"}[item]
            return {"địa_danh": d}, P(intent="guide", ask=ask, **({"destination": d} if "{địa_danh}" in t else {}))
        if item == "marking_meaning":
            s, y = pick(g.MARKS)
            return {"vạch": s}, P(intent="marking_meaning", **y)
        if item.startswith("marking_is"):
            s, y = pick(g.MARKS)
            return {"vạch": s}, P(intent="marking_is", separates="opposite_directions" if "opposite" in item else "same_direction_lanes", **y)
        if item == "signal_meaning":
            return {}, P(intent="signal_meaning")
        if item.startswith("officer"):
            (h, ge), (s, side), (a, x) = pick(g.GESTURES), pick(g.SIDES), pick(g.TURNS)
            p = {"gesture": ge, **({"side": side} if "{phía}" in t else {}), **({"action": x} if "{hành_động}" in t else {})}
            return {"hiệu_lệnh": h, "phía": s, "hành_động": a}, P(intent="officer_permits" if item == "officer_permits" else "officer_signal", **p)
        if item.startswith("precedence"):
            a, b, x, y = G._kinds()
            while b == "biển báo" and re.search(r"\{nguồn2\} (chỉ dẫn|báo)", t):       # would read as "guide sign"
                a, b, x, y = G._kinds()
            return {"nguồn": a, "nguồn2": b}, P(intent=item, **({"between": [x, y]} if item == "precedence" else {"winner": x, "over": y}))
        if item == "right_of_way":
            return {}, P(intent="right_of_way")
        if item == "must_yield":
            s, v = pick(OTHERS)
            return {"xe_khác": s}, P(intent="must_yield", other_from=v)
        if item == "duties":
            s, v = pick(g.TOPICS)
            return {"việc": s}, P(intent="duties", topic=v)
        if item in ("vehicle_class", "vehicle_class_is"):
            s, w, _ = G._built()
            if item == "vehicle_class":
                return {"mô_tả_xe": s}, P(intent=item, vehicle=w)
            o, v = pick(CLASSES)
            while w == {"vehicle_class": v}:
                o, v = pick(CLASSES)
            return {"mô_tả_xe": s, "loại_xe_luật": o}, P(intent=item, vehicle=w, of_class=v)
        if item in ("all_of", "all_of_banned", "any_of_banned", "choose"):
            (v, w), (u, z) = self.two(t)
            a, x = pick(g.ACTS)
            cl = [{"intent": "forbidden" if "banned" in item else "permitted", "action": x, "vehicle": k} for k in (w, z)]
            out = {"xe": v, "xe2": u, "hành_động": a}
            if item == "choose":
                return out, P(intent="choose", options=[{"label": n, "claim": k} for n, k in zip((v, u), cl)])
            return out, P(intent=item[:6], claims=cl)
        if item in ("any_of", "all_of_actions"):
            (v, w), ((a, x), (b, y)) = self.veh(t, extra=0), self.acts()
            return ({"xe": v, "hành_động": a, "hành_động2": b},
                    P(intent=item[:6], claims=[{"intent": "permitted", "action": k, "vehicle": w} for k in (x, y)]))
        if item == "choose_speed":
            a, b = r.sample(range(20, 125, 5), 2)
            return ({"tốc_độ": f"{a} km/h", "tốc_độ2": f"{b} km/h"},
                    P(intent="choose", options=[{"label": f"{s} km/h", "claim": {"intent": "speed_ok", "speed_kmh": s}, "expect": True} for s in (a, b)]))
        if item.startswith("out_of_scope"):
            why = {"out_of_scope": "fine amount", "out_of_scope_points": "licence points", "out_of_scope_junction": "shape of a junction"}[item]
            return {"lỗi": r.choice(g.FAULTS)}, {"out_of_scope": True, "out_of_scope_reason": why}
        raise KeyError(item)

    def newer(self, item: str, t: str) -> Made:
        """The items of the fourth list (patterns.NEWER)."""
        r, G, P, pick = self.r, self.g, g.P, self.g.pick
        if item in OOS_NEW:
            return {}, {"out_of_scope": True, "out_of_scope_reason": OOS_NEW[item]}
        if "{các_xe}" in t:
            names = {**{k: v for k, v in g.ONE.items() if v not in ("motor_vehicle", "rudimentary")}}
            vs: list[tuple[str, dict]] = []
            want = r.choice((2, 3, 3, 4, 5))
            for n in r.sample(list(names), len(names)):
                if len(vs) < want and not any(overlap(names[n], w["vehicle_class"]) for _, w in vs):
                    vs.append((n, {"vehicle_class": names[n]}))
            if r.random() < .15:
                vs[0] = ("xe ưu tiên", {"vehicle_class": "motor_vehicle", "priority": True})
            a, x = pick({k: v for k, v in g.ACTS.items() if v != "honk"})
            out = {"các_xe": listed([n for n, _ in vs], t, "các_xe"), "hành_động": a}
            k: dict[str, Any] = {"intent": "forbidden" if item in ("choose_vehicles_banned_sign", "choose_violators", "explain_violators") else "permitted", "action": x}
            if "{biển}" in t:
                out["biển"], k["sign"] = self.sign(t, orders=True, named=.2, cat=.1)
            if item == "choose_vehicles_banned_sign":
                k["action"] = "enter"
            if "{giờ}" in t:
                out["giờ"], k["when"], _ = G.clock()
            if item in ("vehicles_each", "choose_violators", "explain_violators"):      # all of them do it: "và"
                out["các_xe"] = ", ".join(n for n, _ in vs[:-1]) + f" và {vs[-1][0]}"
            if item == "vehicles_each":                    # yes or no for the whole list
                return out, P(intent="all_of", claims=[{**k, "vehicle": w} for _, w in vs])
            p = {"intent": "choose", "options": [{"label": n, "claim": {**k, "vehicle": w}} for n, w in vs]}
            return out, P(intent="explain", program=p) if item == "explain_violators" else P(**p)
        if item == "times_each":
            (v, w), (a, x), hs = self.veh(t), pick(g.ACTS), sorted(r.sample(range(24), r.choice((2, 3, 4))))
            return ({"xe": v, "hành_động": a, "các_giờ": ", ".join(f"{h} giờ" for h in hs[:-1]) + f" và {hs[-1]} giờ"},
                    P(intent="choose", options=[{"label": f"{h} giờ", "claim": {"intent": "permitted", "action": x, "vehicle": w, "when": {"time": f"{h:02d}:00"}}} for h in hs]))
        if item == "choose_sign_missing_group":
            cats = {k: v for k, v in g.CATS.items() if k != "biển báo nguy hiểm"}
            ks = r.sample(list(cats), r.choice((2, 3)))
            return ({"các_nhóm_biển": listed(ks, t, "các_nhóm_biển")},
                    P(intent="choose", options=[{"label": n, "claim": {"intent": "present", "category": cats[n]}, "expect": False} for n in ks]))
        if item.startswith("speed_breaks"):
            s, out, k = G.speed(), {}, {}
            if "vehicle" in item:
                out["xe"], k["vehicle"] = self.veh(t, pool=g.MOTOR)
            return {**out, "tốc_độ": f"{s} km/h"}, P(intent="verify", claim={"intent": "speed_ok", "speed_kmh": s, **k}, expect=False)
        if item in ("act_breaks", "load_limit_time"):
            (v, w), (a, x) = self.veh(t), pick(g.ACTS)
            if item == "act_breaks":                       # a named act that breaks a rule = a banned act (parser v18)
                return {"xe": v, "hành_động": a}, P(intent="forbidden", action=x, vehicle=w)
            while not set(w) - {"vehicle_class"}:
                v, w = r2.vehicle(r, g.ONE) or (v, w)
            s, u, _ = G.clock()
            return {"xe": v, "hành_động": a, "giờ": s}, P(intent="permitted", action=x, vehicle=w, when=u)
        if item == "which_vehicles_banned_by":
            s, y = self.sign(t, orders=True, named=.2, cat=.1)
            return {"biển": s}, P(intent="which_vehicles", sign=y)
        if item == "limits_of_road":
            return {}, P(intent="speed_limit", kind="range")
        if item == "is_sign_says":
            k, n = r.choice(self.warnings)
            while re.search(r"^(đi chậm|chú ý|chiều cao|sắp|cảnh báo)|nguy hiểm khác|phía trước|\(", n, re.I):           # not "phía trước có ..."
                k, n = r.choice(self.warnings)
            n = n[:1].lower() + n[1:]
            return {"điều_báo": n if re.match("có |giao (nhau|với)|kết thúc|hết |ùn tắc|hay |là |bên (phải|trái) có |cấm |phải ", n) else f"có {n}"}, P(intent="is_sign", sign={"only": True}, meaning=k)
        blank = pt.ITEMS[item][0]
        of = {"meaning_warns": ({"biển cảnh báo trong ảnh": {"category": "warning"}, "biển tam giác nền vàng viền đỏ": {"shape": "triangle", "background": "yellow", "border": "red"},
                                 "biển hình tam giác": {"shape": "triangle"}, "biển nền vàng": {"background": "yellow"}}, None),
              "meaning_guides": ({"biển chỉ dẫn trong ảnh": {"category": "information"}, "biển chữ nhật nền xanh": {"shape": "rectangle", "background": "blue"},
                                  "biển hình vuông nền xanh": {"shape": "square", "background": "blue"}, "biển chữ nhật nền xanh, chữ trắng": {"shape": "rectangle", "background": "blue"}}, None),
              "meaning_way": ({"biển hiệu lệnh trong ảnh": {"category": "mandatory"}, "biển tròn nền xanh": {"shape": "circle", "background": "blue"}}, "conduct")}
        looks, aspect = of[item]
        s, y = pick(looks) if r.random() < .55 else (r.choice(("biển này", "biển báo này")), {"only": True})
        return {blank: s}, P(intent="meaning", sign=dict(y), **({"aspect": aspect} if aspect else {}))

    def more(self, item: str, t: str) -> Made:
        """The items of the third list (patterns.MORE)."""
        r, G, P, pick = self.r, self.g, g.P, self.g.pick
        only = lambda **k: {"intent": "meaning", "sign": sy, **k}
        if item in OOS:
            return {"hình": r.choice(SYMBOLS)}, {"out_of_scope": True, "out_of_scope_reason": OOS[item]}
        if item.startswith("choose_vehicles"):
            (a, x), want = pick(g.ACTS), r.choice((3, 3, 4))
            names = [k for k, v in g.ONE.items() if v not in ("motor_vehicle", "rudimentary")]     # these two take in all the others
            vs: list[str] = []
            for v in r.sample(names, len(names)):
                if len(vs) < want and not any(overlap(g.ONE[v], g.ONE[o]) for o in vs):
                    vs.append(v)
            does = "forbidden" if item.endswith("banned") else "permitted"
            return ({"các_xe": listed(vs, t, "các_xe"), "hành_động": a},
                    P(intent="choose", options=[{"label": v, "claim": {"intent": does, "action": x, "vehicle": {"vehicle_class": g.ONE[v]}}} for v in vs]))
        if item.startswith("choose_speeds"):
            ss = sorted(r.sample(range(20, 125, 5), r.choice((3, 4))))
            return ({"các_tốc_độ": listed([str(s) for s in ss], t, "các_tốc_độ", " km/h")},
                    P(intent="choose", options=[{"label": f"{s} km/h", "claim": {"intent": "speed_ok", "speed_kmh": s}, "expect": item == "choose_speeds"} for s in ss]))
        if item == "choose_times":
            (v, w), (a, x), hs = self.veh(t), pick(g.ACTS), sorted(r.sample(range(24), r.choice((3, 4))))
            return ({"các_giờ": listed([f"{h} giờ" for h in hs], t, "các_giờ"), "xe": v, "hành_động": a},
                    P(intent="choose", options=[{"label": f"{h} giờ", "claim": {"intent": "permitted", "action": x, "vehicle": w, "when": {"time": f"{h:02d}:00"}}} for h in hs]))
        if item == "choose_wrong_lane":
            (v, w), (u, z) = self.two(t)
            (a, i), (b, j) = r.sample(list(TWO_LANES.items()), 2)
            return ({"xe": v, "xe2": u, "các_làn": a, "các_làn2": b},
                    P(intent="choose", options=[{"label": n, "claim": {"intent": "lanes_only", "vehicle": k, "lanes": ls}, "expect": False} for n, k, ls in ((v, w, i), (u, z, j))[::1 if t.index("{xe}") < t.index("{xe2}") else -1]]))
        if item.startswith("choose_sign"):
            ks = [G.sign_name("choose") for _ in range(r.choice((2, 3)))]
            while len({k for k, _ in ks}) < len(ks):
                ks = [G.sign_name("choose") for _ in ks]
            return ({"các_biển": listed([f'"{n}"' for _, n in ks], t, "các_biển")},
                    P(intent="choose", options=[{"label": n, "claim": {"intent": "present", "meaning": k}, "expect": item == "choose_sign_present"} for k, n in ks]))
        if item.startswith("multi") or item in ("which_vehicles_sign", "which_vehicles_allowed_sign", "sign_applies_both"):
            s, sy = self.sign(t, orders=not item.startswith("multi"), what=item.startswith("multi"), named=.35, cat=.12)
            if item.startswith("multi"):
                return {"biển": s}, P(intent="multi", parts=[only(), only(aspect=item.removeprefix("multi_"))])
            if item == "sign_applies_both":
                (v, w), (u, z) = self.two(t)
                return {"biển": s, "xe": v, "xe2": u}, P(intent="sign_applies", sign=sy, vehicles=[w, z] if t.index("{xe}") < t.index("{xe2}") else [z, w])
            a, x = pick(g.ACTS)
            return {"biển": s, "hành_động": a}, P(intent="which_vehicles", action=x, sign=sy, status="allowed" if "allowed" in item else "banned")
        if item.startswith("which_vehicles"):
            (s, u, _), (a, x) = G.clock(), pick(g.ACTS)
            return {"giờ": s, "hành_động": a}, P(intent="which_vehicles", action=x, when=u, status="allowed" if "allowed" in item else "banned")
        if item.startswith("meaning_all"):
            return {}, P(intent="meaning", sign={}, aspect=item.removeprefix("meaning_all_"))
        if item == "marking_meaning_all":
            return {}, P(intent="marking_meaning")
        if item in ("verify_no_group", "count_less", "count_more", "count_max", "count_vehicle", "count_all", "count_all_vehicle"):
            if item == "verify_no_group":
                s, v = pick(g.CATS)
                return {"nhóm_biển": s}, P(intent="verify", claim={"intent": "present", "category": v}, expect=False)
            (s, y), n, (v, w) = pick(GROUPS), r.randint(2, 6), self.veh(t, extra=0)
            if item.endswith("vehicle"):
                return {"nhóm_biển": s, "xe": v}, P(intent="count", sign={} if "all" in item else dict(y), vehicle=w)
            if item == "count_all":
                return {}, P(intent="count", sign={})
            return {"nhóm_biển": s, "số": str(n)}, P(intent="count_is", sign=dict(y), n=n, op={"count_less": "lt", "count_more": "gt", "count_max": "le"}[item])
        if item == "verify_officer_stop":
            (h, ge), (s, side) = pick(g.GESTURES), pick(g.SIDES)
            return {"hiệu_lệnh": h, "phía": s}, P(intent="verify", claim={"intent": "officer_permits", "gesture": ge, "side": side}, expect=False)
        if item == "is_sign_code":
            k = r.choice(CODES)
            return {"mã_biển": k}, P(intent="is_sign", sign={"only": True}, code=k)
        if item == "road_ban_is":
            s, m = pick(g.ROAD_BANS)
            return {"lệnh_cấm": s}, P(intent="is_sign", sign={"only": True}, meaning=m)
        if item == "guide_listed":
            d = r.choice(g.PLACES)
            return {"địa_danh": d}, P(intent="guide_claim", about="listed", destination=d)
        if item == "guide_road_type":
            return {}, P(intent="guide", ask="road_type")
        if item == "guide_claim_road":
            s, v = pick({"đường cao tốc": "expressway", "quốc lộ": "national_road"})
            return {"tên_đường": s}, P(intent="guide_claim", about="road_type", road_type=v)
        if item.startswith(("must_yield", "right_of_way")):
            out, p = {}, {"intent": "must_yield" if "yield" in item else "right_of_way"}
            if "from" in item:
                out["đường_tôi"], p["my_road"] = pick(MY_ROAD)
            else:
                p["roundabout"] = True
            if "yield" in item:
                no = {"main": "main_road", "branch": "branch_road"}.get(p.get("my_road"))          # not the road I am on myself
                out["xe_khác"], p["other_from"] = pick({k: v for k, v in OTHERS.items() if v != no and not (p.get("roundabout") and v not in ("left", "right"))})
            return out, P(**p)
        if item == "all_of_limits":
            a, b = sorted(r.sample(range(30, 125, 10), 2))
            return ({"tốc_độ": f"{b} km/h", "tốc_độ2": f"{a} km/h"},
                    P(intent="all_of", claims=[{"intent": "speed_limit_is", "kind": "max", "value_kmh": b}, {"intent": "speed_limit_is", "kind": "min", "value_kmh": a}]))
        if item == "all_of_day":
            (a, x), (d, p) = pick({"dừng": "stop", "đỗ": "park"}), pick({"ngày chẵn": "even", "ngày lẻ": "odd"})
            return ({"hành_động": a, "ngày": d}, P(intent="all_of", claims=[
                {"intent": "permitted", "action": x, "when": {"day_parity": p}},
                {"intent": "forbidden", "action": x, "when": {"day_parity": "odd" if p == "even" else "even"}}]))
        if item == "permitted_when":
            (a, x), (s, u, _) = pick(g.ACTS), G.moment()
            return {"hành_động": a, "thời_điểm": s}, P(intent="permitted", action=x, when=u)
        # the rest is about one vehicle, or two
        motor = item.startswith(("speed", "rule", "all_of", "verify"))
        v, w = self.veh(t, pool=g.MOTOR if motor else None, extra=0)
        out, s = {"xe": v}, G.speed()
        if item == "speed_limit_two":
            u, z = self.veh(t, "xe2", pool=g.MOTOR, extra=0)
            while overlap(w["vehicle_class"], z["vehicle_class"]):
                (v, w), (u, z) = self.veh(t, pool=g.MOTOR, extra=0), self.veh(t, "xe2", pool=g.MOTOR, extra=0)
            return {"xe": v, "xe2": u}, P(intent="speed_limit", vehicles=[w, z] if t.index("{xe}") < t.index("{xe2}") else [z, w])
        if item == "all_of_range":
            a, b = sorted(r.sample(range(30, 125, 5), 2))
            return {**out, "khoảng_tốc_độ": f"từ {a} đến {b} km/h"}, P(intent="all_of", claims=[{"intent": "speed_ok", "vehicle": w, "speed_kmh": k} for k in (a, b)])
        if item == "speed_limit_min_lane":
            out["làn"], i = pick(g.LANES)
            return out, P(intent="speed_limit", kind="min", vehicle=w, lane=i)
        if item in ("speed_limit_is_vehicle", "speed_limit_min_is_vehicle"):
            return {**out, "tốc_độ": f"{s} km/h"}, P(intent="speed_limit_is", kind="min" if "min" in item else "max", value_kmh=s, vehicle=w)
        if item in ("speed_ok_road", "rule_speed_road"):
            out["loại_đường"], d = pick(ROADS)
            p = {"speed_kmh": s, "vehicle": w, "road_divided": d}
            return ({**out, "tốc_độ": f"{s} km/h"}, P(intent="speed_ok", **p) if item == "speed_ok_road" else
                    P(intent="rule_permitted", area="outside_residential", **p))
        if item == "rule_reverse":
            out["nơi"], pl = pick(g.RULE_PLACES)
            return out, P(intent="rule_permitted", vehicle=w, place=pl, maneuver="reverse")
        if item == "verify_light_stop":
            out["màu_đèn"] = r.choice(("đèn đỏ", "đèn vàng"))
            return out, P(intent="verify", claim={"intent": "rule_permitted", "vehicle": w, "action": "go_straight", "at_signal": True}, expect=False)
        out["hành_động"], x = pick(g.TURNS if item in ("rule_light_past", "required_placement") else g.ACTS)
        p = {"action": x, "vehicle": w}
        if item == "rule_light_past":
            out["màu_đèn"] = r.choice(("đèn đỏ", "đèn vàng", "đèn xanh"))
            return out, P(intent="rule_permitted", at_signal=True, past_stop_line=True, **p)
        if item == "all_of_priority":
            return out, P(intent="all_of", claims=[{"intent": "forbidden", **p}, {"intent": "forbidden", "action": x, "vehicle": {**w, "priority": True}}])
        if item == "permitted_window":
            out["khoảng_giờ"], u, _ = G.window("all")
            return out, P(intent="permitted", when=u, **p)
        if item == "forbidden_time":
            out["thời_điểm"], u, _ = G.moment()
            return out, P(intent="forbidden", when=u, **p)
        if item == "required_placement":
            out["vị_trí_biển"], at = pick(AT_SIGN)
            return out, P(intent="required", placement=at, **p)
        if item == "explain_allowed":
            return out, P(intent="explain", program={"intent": "permitted", **p})
        raise KeyError(item)


def listed(names: list[str], t: str, blank: str, unit: str = "") -> str:
    """'a, b và c' after "trong", "giữa", "gồm"...; 'a, b hay c' elsewhere."""
    before = t[:t.index("{" + blank + "}")]
    word = "và" if re.search(r"\b(trong|giữa|gồm|số|các|những|danh sách)\b[^,.:?]*$", before, re.I) else "hay"
    return ", ".join(names[:-1]) + f" {word} {names[-1]}{unit}"


def write(t: str, values: dict[str, str]) -> str:
    q = re.sub(r"\{([^{}]*)\}", lambda m: values[m[1]], t)
    return g.cap(re.sub(r"([.?!] )(\w)", lambda m: m[1] + m[2].upper(), g.tidy(q)))


NAMED = {"intent", "kind", "ask", "status", "op", "aspect", "quantifier", "about", "ok", "expect", "at_signal", "past_stop_line", "separates",
         "out_of_scope_reason", "maneuver", "priority", "code"}


def form(x: Any, key: str = "") -> Any:
    """The shape of a program: which fields it uses, not their values."""
    if key == "vehicle":
        return "priority" if x.get("priority") else "*"
    if key == "sign":
        return "*" if x else "all"
    if isinstance(x, dict):
        return tuple(sorted((k, form(v, k)) for k, v in x.items()))
    if isinstance(x, list):
        return tuple(sorted({form(v) for v in x}, key=repr)) + (("one",) if key == "vehicles" and len(x) == 1 else ())
    return str(x) if key in NAMED and key != "code" else "*"


def split(rows: list[dict[str, str]]) -> dict[str, tuple[list[str], list[str]]]:
    """item -> (training patterns, held-out patterns): the held-out ones share the fewest words with the rest."""
    of: dict[str, list[str]] = defaultdict(list)
    for r in rows:
        t = formal(r["ma_muc"], r["cau_hoi"])
        if g.norm(t) not in {g.norm(x) for x in of[r["ma_muc"]]}:
            of[r["ma_muc"]].append(t)
    out = {}
    for item, ts in of.items():
        def alike(t: str) -> float:
            a = g.words(t)
            return max(len(a & g.words(o)) / len(a | g.words(o)) for o in ts if o != t)
        plain = [t for t in ts if not CHATTY.search(t)] or ts
        few = len(plain) >= 10 and not any("{" in t for t in ts)          # without blanks, a pattern gives one question only
        held = sorted(plain, key=lambda t: (alike(t), t))[:4 if few else 2 if len(plain) >= 5 else 1]
        out[item] = ([t for t in ts if t not in held], held)
    return out


def generate(rows: list[dict[str, str]], seed: int = g.SEED, engine: Any = None, tests: list[str] | None = None) -> tuple[list[dict], list[dict], dict]:
    from eval.finetune.trial_data import reply_text
    from vqa.reasoning.engine import Engine

    engine, rng = engine or Engine(), random.Random(seed)
    fill, avoid, parts = Fill(rng), [g.words(q) for q in tests or []], split(rows)
    seen: set[str] = set()
    checked: dict[str, str] = {}
    near = 0

    def add(out: list[dict], item: str, q: str, wire: dict) -> None:
        nonlocal near
        if g.near(g.words(q), avoid):
            near += 1
            return
        key = json.dumps(wire, sort_keys=True, ensure_ascii=False)
        if key not in checked:
            checked[key] = reply_text(wire, engine)
        reply = checked[key]
        kind = json.loads(reply).get("program") or {"intent": "out_of_scope"}
        out.append({"type": kind["intent"], "template": item, "source": "chatgpt_pattern", "question": q, "reply": reply, "keep": []})

    def draw(item: str, ts: list[str], n: int, twins: bool = False) -> list[dict]:
        out, idle, k = [], 0, 0
        chat = [t for t in ts if CHATTY.search(t)]
        calm = [t for t in ts if t not in chat] or chat
        while len(out) < n and idle < 60:
            if chat and rng.random() < CHATTY_SHARE:
                t = rng.choice(chat)
            else:
                t = calm[k % len(calm)]                   # every pattern in turn
                k += 1
            if rng.random() < PHOTO_SHARE:
                t = with_photo(item, t)
            values, wire = fill.make(item, t)
            q = write(t, values)
            if rng.random() < .5:
                q = g.tidy(g.unquote(q))
            if g.norm(q) in seen or re.search(r"\b(vào|phải) \1\b", q):      # "được đi vào vào giờ nào"
                idle += 1
                continue
            seen.add(g.norm(q))
            idle = 0
            add(out, item, q, wire)
            if twins and len(out) < n and rng.random() < TWIN and (two := r3.twin(fill, item, t, values, wire)):
                q = write(two[0], two[1])
                if g.norm(q) not in seen:
                    seen.add(g.norm(q))
                    add(out, item, q, two[2])
        return out

    types = Counter(json.loads(reply_text(fill.make(i, ts[0])[1], engine)).get("program", {"intent": "out_of_scope"})["intent"] for i, (ts, _) in parts.items())
    held = []
    for item, (ts, hs) in parts.items():
        kind = json.loads(reply_text(fill.make(item, ts[0])[1], engine)).get("program", {"intent": "out_of_scope"})["intent"]
        held += draw(item, hs, max(HELD, -(-HELD_TYPE // types[kind])))
    plain = [r for item, (ts, _) in parts.items() for r in draw(item, ts, ROWS.get(item, NEWER_ROWS if item in pt.NEWER or item in r3.ITEMS else MORE_ROWS if item in pt.MORE else DEFAULT), twins=True)]
    for _ in range(30 if "present" in parts else 0):       # a sign whose question was dropped as too close to a test question
        named = Counter(m for r in plain for m in re.findall(r'"meaning":"(\w+)"', r["reply"]))
        short = [s for s in fill.g.signs for _ in range(SIGN_ROWS - named[s[0]])]
        if not short:
            break
        rng.shuffle(short)                                 # not the same question type for a sign every time
        for item, some in (("present", short[::2]), ("is_sign", short[1::2])) if "is_sign" in parts else (("present", short),):
            fill.g.turns[item] = some[:]
            plain += draw(item, rng.sample(parts[item][0], len(parts[item][0])), len(some))
    known = {form(json.loads(r["reply"])) for r in plain}
    lost = [r for r in held if form(json.loads(r["reply"])) not in known]       # a rare mix of blanks that training never drew
    held = [r for r in held if r not in lost]
    rng.shuffle(plain)
    for tag, rs in (("plain", plain), ("held", held)):
        for i, r in enumerate(rs):
            r["id"] = f"{tag}_{i:05d}"
    return plain, held, {"too_close_to_a_test_question": near, "held_out_dropped_as_never_trained": len(lost), "forms": len(known)}


def main() -> None:
    plain, held, info = generate(pt.load(), tests=g.test_questions())
    for name, rows in (("plain", plain), ("heldout", held)):
        (g.OUT / f"{name}.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
        print(f"{name}: {len(rows)} questions {dict(Counter(r['source'] for r in rows))}, {len({r['type'] for r in rows})} types\n"
              f"  {dict(Counter(r['type'] for r in rows).most_common())}")
    print(info)


if __name__ == "__main__":
    main()
