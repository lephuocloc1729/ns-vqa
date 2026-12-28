"""Second training round (2026-12-27): values for the blanks that the first round lacked. Run 1 got 59 of 60 made-up
questions right and 24 of 60 real ones, because real questions describe signs by look, give loads and sizes, join
"dừng, đỗ" and say plain "xe". These are values only; the sentences come from ChatGPT's patterns.
"""

from __future__ import annotations

import csv
import random
import re
from pathlib import Path
from typing import Any

# --- a sign by its look: (shape, selector); each combination exists on real signs
SHAPES = {"tròn": "circle", "hình tròn": "circle", "tam giác": "triangle", "hình tam giác": "triangle", "chữ nhật": "rectangle",
          "hình chữ nhật": "rectangle", "vuông": "square", "hình vuông": "square"}
COLOURS = {"trắng": "white", "đỏ": "red", "xanh": "blue", "vàng": "yellow"}
LOOK = {"circle": (("trắng", "đỏ"), ("xanh", "đỏ"), ("xanh", None), ("đỏ", None), ("trắng", None), (None, "đỏ")),
        "triangle": (("vàng", "đỏ"), ("vàng", None), (None, "đỏ")),
        "rectangle": (("xanh", None), ("trắng", None), ("vàng", None)),
        "square": (("xanh", None), ("trắng", None))}
WHERE = {"bên trái ảnh": {"side": "left"}, "bên phải ảnh": {"side": "right"}, "ở trên cùng": {"position": "top"}, "ở dưới cùng": {"position": "bottom"}}
# a picture alone names the sign; next to a shape or a colour it adds nothing the selector can hold
PICTURES = {"xe tải": "no_trucks", "xe máy": "no_motorbikes", "xe đạp": "no_bicycles", "máy kéo": "no_tractors", "người đi bộ": "no_pedestrians",
            "xe tải và xe khách": "no_buses_and_trucks", "ô tô và xe máy": "no_cars_and_motorbikes", "chiếc kèn": "no_horn", "xe đạp thồ": "no_cargo_bicycles",
            "xe khách": "no_buses_coaches"}

# --- a vehicle with a weight, a size or seats
WEIGHTS = (1.5, 2, 2.5, 3, 3.5, 5, 7, 8, 10, 12, 15)
SIZES = {"cao": ("height_m", (2.5, 3, 3.2, 3.5, 4.2, 4.5)), "rộng": ("width_m", (1.8, 2.2, 2.5, 3)), "dài": ("length_m", (6, 8, 10, 12, 16))}

# --- two acts asked together
PAIRS = {"dừng, đỗ": ("stop", "park"), "dừng và đỗ": ("stop", "park"), "dừng xe, đỗ xe": ("stop", "park"), "rẽ trái và quay đầu": ("turn_left", "u_turn"),
         "rẽ trái, rẽ phải": ("turn_left", "turn_right"), "đi thẳng và rẽ phải": ("go_straight", "turn_right")}


def number(n: float) -> str:
    return f"{n:g}".replace(".", ",")


def look(r: random.Random, picture: float = .25, where: float = .15, group: float = .15) -> tuple[str, dict[str, Any]]:
    """'biển hình tròn, nền trắng, viền đỏ' and its selector."""
    said, shape = r.choice(list(SHAPES.items()))
    ground, edge = r.choice(LOOK[shape])
    parts = [*([f"nền {ground}"] if ground else []), *([f"viền {edge}"] if edge else [])]
    if len(parts) == 2 and r.random() < .3:
        parts.reverse()
    sel: dict[str, Any] = {"shape": shape, **({"background": COLOURS[ground]} if ground else {}), **({"border": COLOURS[edge]} if edge else {})}
    if len(parts) == 2 and r.random() < .15:               # colours only
        words, sep = parts, " "
        del sel["shape"]
    else:
        words, sep = [said, *parts], r.choice((" ", " ", ", "))
    first = "biển"
    if (kind := {"circle": ("biển cấm", "prohibitory") if edge == "đỏ" else None, "triangle": ("biển cảnh báo", "warning")}.get(shape)) and "shape" in sel and r.random() < group:
        first, sel["category"] = kind
    s = f"{first} {sep.join(words)}"
    if r.random() < picture:
        s += f" có hình {r.choice(list(PICTURES))}" if shape != "triangle" else " có hình người"
    elif r.random() < where:
        t, y = r.choice(list(WHERE.items()))
        s, sel = f"{s} {t}", {**sel, **y}
    return s, sel


def picture(r: random.Random, asks_what: bool) -> tuple[str, dict[str, Any]]:
    """'biển có hình xe tải'. Asked what the sign is, the picture doesn't say its name; otherwise it stands for the sign."""
    s, key = r.choice(list(PICTURES.items()))
    return f"biển có hình {s}" + r.choice(("", " bị gạch chéo") if key != "no_buses_and_trucks" else ("",)), {"only": True} if asks_what else {"meaning": key}


def vehicle(r: random.Random, pool: dict[str, str]) -> tuple[str, dict[str, Any]] | None:
    """A vehicle of the pool with a load, a gross mass, a size or seats."""
    kinds = {v for v in pool.values()}
    names = lambda *vs: [k for k, v in pool.items() if v in vs]
    x = r.random()
    if x < .6 and "truck" in kinds:
        t, n = r.choice(names("truck")), r.choice(WEIGHTS)
        said = number(n) + r.choice((" tấn", " tấn", " tấn", "T", "t"))
        w: dict[str, Any] = {"vehicle_class": "truck"}
        what = r.choice(("có khối lượng chuyên chở ", "có khối lượng chuyên chở ", "chở hàng ", "có tải trọng ", "", "có tổng trọng lượng ", "có trọng tải toàn bộ "))
        f = "gross" if "tổng" in what or "toàn bộ" in what else "load"
        bound = r.choice(("trên ", "dưới ", "", "", "up"))
        if bound == "up":
            return f"{t} {what}từ {said} trở lên", {**w, f"{f}_t": n}
        return f"{t} {what}{bound}{said}", {**w, {"trên ": f"{f}_gt", "dưới ": f"{f}_lt", "": f"{f}_t"}[bound]: n}
    if x < .75 and "motor_vehicle" in kinds:
        n = r.choice(WEIGHTS)
        return f"xe nặng {number(n)} tấn", {"vehicle_class": "motor_vehicle", "gross_t": n}
    if x < .9 and (ns := names("truck", "coach", "car")):
        t, (d, (f, vs)) = r.choice(ns), r.choice(list(SIZES.items()))
        n = r.choice(vs)
        return f"{t} {d} {number(n)}{r.choice((' m', ' m', ' mét', 'm'))}", {"vehicle_class": pool[t], f: n}
    if ns := names("coach", "car"):
        t, n = r.choice(ns), r.choice((4, 7, 9, 16, 24, 29, 45))
        b, f = r.choice((("", "seats"), ("", "seats"), ("trên ", "seats_gt"), ("dưới ", "seats_lt")))
        return f"{t} {b}{n} chỗ", {"vehicle_class": pool[t], f: n}
    return None


NO_KIND = re.compile(r"(^|, |[Nn]gười (lái|điều khiển) )\{xe\}(?! (này|kia|đó|loại))")


def other_names(path: Path, signs: list[tuple[str, str]]) -> dict[str, list[str]]:
    """Everyday sign names from ChatGPT (CSV: khoa, ten). A name of two signs, or another sign's official name, is refused."""
    if not path.exists():
        return {}
    key = lambda s: " ".join(re.findall(r"\w+", s.casefold().removeprefix("biển ")))
    official = {key(n): k for k, n in signs}
    rows = [(r["khoa"].strip(), re.sub(r"^biển (báo )?", "", r["ten"].strip(), flags=re.I)) for r in csv.DictReader(path.open(encoding="utf-8-sig"))]
    owners: dict[str, set[str]] = {}
    for k, n in rows:
        owners.setdefault(key(n), set()).add(k)
    known, out = {k for k, _ in signs}, {}
    for k, n in rows:
        if k in known and n and '"' not in n and len(owners[key(n)]) == 1 and official.get(key(n)) is None:
            out.setdefault(k, []).append(n)
    return out
