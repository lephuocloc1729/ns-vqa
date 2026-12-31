"""Data for the short reading fine-tune (owner, 2026-12-31): a new LoRA on Qwen3.5-4B that reads only
the number on a sign and its auxiliary plates.

Input: the reading crop of Test 3 (`eval/vlsp_test3.read_area`: the box plus 15% each side, 10% above and
120% of its height below) and the sign's code and name. Output: short JSON
    {"value": <number or null>, "unit": <"km/h" | "t" | "m" | "seats" | null>, "plates": [...]}
each plate {"kind", "text", and its kind's main field: time_windows (+ days), vehicles, distance_m, lanes}.
`plates` is [] when there is none. The prompt (`prompts/direction_b/read_ft_v1/spec.md`) holds no example
number. Guide boards and lane boards keep the base model's reading (read_v1) as before.

Owner's rules (2026-12-31):
- Synthetic images on Roboflow TRAIN frames (the dev set on DEV frames, another seed): law_db signs with a
  random number that is posted on real roads, plates drawn by code (time, vehicle, exception, distance,
  text). At least 60% have NO plate, among them a bare pole, another sign, or an advertisement board under
  the sign. About 2,000 images. Nothing from train_dev. law_db is read here only to make training images
  (CLAUDE.md, second exception); generated images live in the gitignored data/external/read_ft/.
- Real images: vlsp_train_clean, split as the second Qwen round (44 train / 26 dev images,
  `build_qwen2_data.vlsp_split`). A sign with an unreadable plate is left out, and so are the 4 signs of
  the one image whose speeds are given per lane (`LANE_SPEED_IMAGE_SHA256`). Real signs without plates are plates = [] examples.
- The checkpoint is chosen on the synthetic dev set and the 26 real dev images, with the formula
  `checkpoint_score` (fixed before training). train_dev is used only to run Test 3 once more.
- Upload of the vlsp_train_clean crops and the synthetic images is allowed for this run (Private, deleted
  after training).

Commands (none trains or uploads):
  preview    40 synthetic samples (+10 with a local board) and reports/read_ft_preview/index.html
  real       the real crops (refuses while a kept sign has a plate without kind or content)
  counts     what `real` would make, without writing images
  pack       2,000 train + 200 dev synthetic samples and the real crops, then two zips:
             data/external/kaggle_read_ft.zip (no VLSP file; checked by name and bytes) and
             data/external/kaggle_read_ft_vlsp.zip (the vlsp_train_clean crops only)
"""
from __future__ import annotations

import argparse
import hashlib
import html
import io
import json
import math
import random
import sys
import zipfile
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "finetune", ROOT / "tools" / "annotate_boxes"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import synth_signs as SY  # noqa: E402

VERSION = "read_ft_v1"
PROMPT_DIR = ROOT / "prompts" / "direction_b" / VERSION
OUT = ROOT / "data" / "external" / "read_ft"
VLSP_OUT = ROOT / "data" / "external" / "read_ft_vlsp"
PREVIEW = ROOT / "reports" / "read_ft_preview"
SEED, DEV_SEED = 20261231, 20270101
N_TRAIN, N_DEV = 2000, 200
PREVIEW_N = 40

READ_SIDE_MARGIN, READ_UP, READ_DOWN = 0.15, 0.10, 1.2      # eval/vlsp_test3.py (tested equal)
SIGN_SIZE = (24, 200)          # the sign's long side in frame pixels, log-uniform
PLATE_SIGN_SIZE = (40, 200)    # with plates: under 40 px a plate's letters are a few pixels, and a label for
                               # a plate that cannot be read would teach the model to make plates up
PLATE_BLUR_MAX = 0.8
VALUE_SHARE = 0.55             # samples whose main sign carries a number
PLATE_BLOCK, PLATES_PER_BLOCK = 20, 7   # in every 20 consecutive samples exactly 7 have plates: 65% have none
                                        # (owner: at least 60%), in the preview as in the full set
TWO_PLATES = 0.15              # of the samples with plates
UNDER = {"nothing": 0.30, "pole": 0.35, "other_sign": 0.20, "ad_board": 0.15}   # what is under a sign with no plate
# Local plates (a self-made lettered board on red or blue, label kind + text only) are 9 of the 28 real plates
# of vlsp_train_clean: about 25% of the plates (owner, 2026-12-31); the other kinds keep their ratios (x0.75).
LOCAL_SHARE = 0.25
PLATE_KINDS = {"time": 0.225, "vehicle": 0.15, "exception": 0.15, "distance": 0.1125, "text": 0.1125,
               "local": LOCAL_SHARE}
REAL_TRAIN_REPEAT = 4          # the 57 real train signs are few: each is 4 times in train (owner); dev once

# ------------------------------------------------------------------ numbers posted on real roads
# Our reading of QCVN 41:2024 and of usual posted values; decimals are printed with a comma.
VALUES: dict[str, tuple[float, ...]] = {
    "P.127": SY.MAX_SPEEDS,
    "R.306": SY.MIN_SPEEDS,
    "P.106b": (1.5, 2, 2.5, 3.5, 5, 7, 10),                       # truck gross mass, B.6
    "P.115": (2, 3, 5, 8, 10, 13, 15, 18, 20, 25, 30),            # gross mass limit, B.15 (bridges)
    "P.116": (6, 7, 8, 10, 11),                                   # axle load, B.16
    "P.117": (2.5, 2.7, 3, 3.2, 3.5, 3.8, 4, 4.2, 4.5, 4.75),      # height, B.17
    "P.118": (2, 2.2, 2.5, 2.8, 3, 3.2, 3.5),                     # width, B.18
    "P.119": (6, 8, 9, 10, 12, 15),                               # length, B.19
    "P.127a": SY.NIGHT_SPEEDS,                                    # night speed, B.27a
}
# Codes whose value the scene keeps (`direction_b.takes_value`) and that have a figure of their own: all of
# them but P.107a (owner, 2026-12-31: left out). DP.134 and R.307 end a limit: the scene keeps no number.
UNITS = {"P.127": "km/h", "R.306": "km/h", "P.106b": "t", "P.115": "t", "P.116": "t",
         "P.117": "m", "P.118": "m", "P.119": "m", "P.127a": "km/h"}
VALUE_WEIGHTS = {"P.127": 0.35, "P.127a": 0.05, "R.306": 0.15, "P.106b": 0.10, "P.115": 0.10, "P.116": 0.05,
                 "P.117": 0.10, "P.118": 0.05, "P.119": 0.05}


@dataclass(frozen=True)
class ValueTemplate:
    figure: str
    index: int
    of: int
    box: tuple[float, float, float, float]   # where the printed number (and its unit letter) is, 0..1
    ink: tuple[int, int, int]
    fill: tuple[int, int, int]
    suffix: str = ""                          # unit printed after the number
    sup: bool = False                         # the suffix raised and smaller (10ᵗ)
    find: bool = True


W, K = (255, 255, 255), (20, 20, 20)
VALUE_SPEC: dict[str, ValueTemplate] = {
    "P.127": ValueTemplate("image150.jpg", 0, 1, (0.20, 0.24, 0.80, 0.76), K, W),
    "R.306": ValueTemplate("image306.jpg", 0, 1, (0.22, 0.20, 0.78, 0.80), W, SY.BLUE),
    "P.106b": ValueTemplate("image100.jpg", 1, 3, (0.47, 0.41, 0.79, 0.57), W, K, "t"),
    "P.115": ValueTemplate("image126.jpg", 0, 1, (0.18, 0.24, 0.82, 0.68), K, W, "t", sup=True),
    "P.116": ValueTemplate("image128.jpg", 0, 1, (0.32, 0.18, 0.68, 0.56), K, W, "t", sup=True),
    "P.117": ValueTemplate("image130.jpg", 0, 1, (0.12, 0.34, 0.88, 0.67), K, W, " m"),
    "P.118": ValueTemplate("image132.jpg", 0, 1, (0.28, 0.37, 0.72, 0.63), K, W, "m"),
    "P.119": ValueTemplate("image134.jpg", 0, 1, (0.37, 0.63, 0.63, 0.80), K, W, " m", find=False),
    # the whole figure: the black disk ("ĐÊM 70") and its time panel, which the scene reads as a time plate
    # (kb/sign_catalog.yaml, P.127a: "perception emits it as a time plate")
    "P.127a": ValueTemplate("image152.jpg", 0, 1, (0.30, 0.28, 0.70, 0.48), W, K),
}
NIGHT_PANEL = (0.06, 0.78, 0.94, 0.96)     # P.127a's time panel inside image152's cut, 0..1
NIGHT_WINDOWS = [("22:00", "05:00"), ("22:00", "06:00"), ("21:00", "05:00"), ("23:00", "05:00"),
                 ("20:00", "06:00"), ("21:00", "06:00")]
# Signs with no number (value null): the second round's cut-outs without a number slot, and a few
# common signs that often carry plates. (code, figure, index, of)
PLAIN: list[tuple[str, str, int, int]] = [
    ("P.102", "image092.jpg", 0, 1), ("P.104", "image096.jpg", 0, 1), ("P.106a", "image100.jpg", 0, 3),
    ("P.130", "image166.jpg", 0, 1), ("P.131a", "image168.jpg", 0, 3), ("W.207a", "image202.jpg", 0, 5),
] + [(c, t.figure, t.index, t.of) for c, t in SY.SPEC.items() if not t.slots]


def fmt_number(v: float) -> str:
    return str(int(v)) if float(v).is_integer() else f"{v:g}".replace(".", ",")


def json_number(v: float) -> float | int:
    return int(v) if float(v).is_integer() else float(v)


# ------------------------------------------------------------------ templates (law_db, cut once)
_CACHE: dict[tuple[str, int], Image.Image] = {}


def cut(figure: str, index: int, of: int) -> Image.Image:
    key = (figure, index)
    if key not in _CACHE:
        with Image.open(SY.figure_dir() / figure) as fig:
            signs = SY.cut_signs(fig)
        if len(signs) != of:
            raise ValueError(f"{figure} cut into {len(signs)} signs, expected {of}")
        _CACHE[key] = signs[index]
    return _CACHE[key]


def draw_value(sign: Image.Image, t: ValueTemplate, value: float) -> Image.Image:
    """The sign with its printed number replaced (same place, the old digits' height)."""
    sign = sign.copy()
    alpha = sign.getchannel("A")
    slot = SY.Slot(t.box, t.fill, t.ink, (0,), find=t.find)
    x0, y0, x1, y1 = SY.digit_box(sign, slot)
    original = np.asarray(sign.convert("RGB"))
    fill = SY.sampled_fill(original, (x0, y0, x1, y1), slot) if t.find else t.fill
    d = ImageDraw.Draw(sign)
    pad = 0.08 * (y1 - y0)
    d.rectangle((x0 - pad, y0 - pad, x1 + pad, y1 + pad), fill=fill + (255,))
    num = fmt_number(value)
    h = y1 - y0
    if t.sup:                                  # "10" full height, a small raised "t"
        f = SY.fit_font(d, num, (x1 - x0) * 0.78, h)
        fs = SY.font(max(6, int(f.size * 0.45)))
        l, tp, r, b = d.textbbox((0, 0), num, font=f)
        ls, ts, rs, bs = d.textbbox((0, 0), t.suffix, font=fs)
        total = (r - l) + (rs - ls) + 2
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        nx = cx - total / 2 - l
        d.text((nx, cy - (tp + b) / 2), num, font=f, fill=t.ink + (255,))
        d.text((nx + (r - l) + 2 - ls, cy - (tp + b) / 2 + tp - ts), t.suffix, font=fs, fill=t.ink + (255,))
    else:
        text = num + t.suffix
        f = SY.fit_font(d, text, x1 - x0, h)
        l, tp, r, b = d.textbbox((0, 0), text, font=f)
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        d.text((cx - (l + r) / 2, cy - (tp + b) / 2), text, font=f, fill=t.ink + (255,))
    sign.putalpha(alpha)
    return sign


def draw_night_panel(sign: Image.Image, rng: random.Random) -> tuple[Image.Image, dict]:
    """P.127a's time panel repainted with a random night window: (sign, its time plate)."""
    a, b = rng.choice(NIGHT_WINDOWS)
    text = f"{hhmm_text(a, 1)} - {hhmm_text(b, 1)}"
    sign = sign.copy()
    alpha = sign.getchannel("A")
    w, h = sign.size
    x0, y0, x1, y1 = (NIGHT_PANEL[0] * w, NIGHT_PANEL[1] * h, NIGHT_PANEL[2] * w, NIGHT_PANEL[3] * h)
    d = ImageDraw.Draw(sign)
    d.rectangle((x0, y0, x1, y1), fill=W + (255,))
    f = SY.fit_font(d, text, (x1 - x0) * 0.85, (y1 - y0) * 0.6)
    l, tp, r, bt = d.textbbox((0, 0), text, font=f)
    d.text(((x0 + x1) / 2 - (l + r) / 2, (y0 + y1) / 2 - (tp + bt) / 2), text, font=f, fill=K + (255,))
    sign.putalpha(alpha)
    return sign, {"kind": "time", "text": text, "time_windows": [{"start": a, "end": b}]}


# ------------------------------------------------------------------ plates drawn by code
VEHICLE_WORDS = {   # plate text -> vehicle class (vqa/schemas.py VehicleClass)
    "XE TẢI": "truck", "Ô TÔ TẢI": "truck", "Ô TÔ CON": "passenger_car", "XE CON": "passenger_car",
    "Ô TÔ KHÁCH": "coach", "XE KHÁCH": "coach", "XE BUÝT": "city_bus", "TAXI": "taxi",
    "XE MÁY": "motorbike", "XE MÔ TÔ": "motorcycle", "XE THÔ SƠ": "rudimentary", "XE ĐẠP": "bicycle",
    "MÁY KÉO": "tractor", "XE BA BÁNH": "motor_tricycle", "Ô TÔ": "car",
}
# "ĐANG THI CÔNG" was replaced by "CÔNG TRƯỜNG" (2026-12-31): a train_dev notice holds it (the guard below).
TEXT_PLATES = ["ĐƯỜNG CỤT", "KHU VỰC TRƯỜNG HỌC", "ĐOẠN ĐƯỜNG HAY XẢY RA TAI NẠN", "CÔNG TRƯỜNG",
               "KHU DÂN CƯ", "ĐƯỜNG HẸP", "CHỢ", "BỆNH VIỆN", "CẦU YẾU", "ĐƯỜNG TRƠN"]
# Local boards: written here, not taken from train_dev (a test checks that none equals or holds a train_dev
# plate or notice text). Kept verbatim as the label's text.
LOCAL_PLATES = ["CẤM ĐỖ XE NGÀY CHẴN", "CẤM ĐỖ XE NGÀY LẺ", "KHÔNG ĐỖ XE TRÊN VỈA HÈ", "CẤM ĐỔ RÁC",
                "KHU VỰC CÓ CAMERA GIÁM SÁT", "CẤM TẬP KẾT VẬT LIỆU XÂY DỰNG", "TUYẾN PHỐ ĐI BỘ",
                "CẤM BÁN HÀNG RONG", "LỐI VÀO KHU TẬP THỂ", "CẤM QUAY ĐẦU TẠI NGÃ BA",
                "XE ĐƯA ĐÓN HỌC SINH ĐƯỢC DỪNG", "CHỈ DÀNH CHO XE CỨU THƯƠNG", "CẤM XE CẢI TIẾN",
                "CẤM XE BA GÁC", "BÃI GỬI XE PHÍA TRƯỚC", "ĐƯỜNG NỘI BỘ", "CẤM XE TẢI VÀO GIỜ CAO ĐIỂM",
                "XIN GIẢM TỐC ĐỘ", "KHU VỰC CẤM ĐỖ XE TẢI", "CẤM DỪNG XE TRƯỚC CỔNG CHỢ",
                "ĐƯỜNG CẤM XE KHÁCH", "XE MÁY DẮT BỘ", "CẤM CÂU CÁ TRÊN CẦU", "TRƯỜNG MẦM NON CHẬM LẠI"]
LOCAL_RED, LOCAL_BLUE = (200, 30, 30), (0, 90, 170)
AD_WORDS = ["NHÀ HÀNG", "KARAOKE", "SỬA XE", "TIỆM VÀNG", "CÀ PHÊ", "KHÁCH SẠN", "ĐIỆN THOẠI",
            "NHÀ THUỐC", "CỬA HÀNG", "GARA Ô TÔ", "PHỞ BÒ", "BIA HƠI"]
WINDOWS = [("06:00", "22:00"), ("06:00", "09:00"), ("16:00", "19:00"), ("22:00", "06:00"), ("07:00", "20:00"),
           ("06:30", "08:00"), ("16:30", "18:30"), ("00:00", "06:00"), ("05:00", "21:00"), ("09:00", "16:00")]


def hhmm_text(s: str, style: int) -> str:
    h, m = s.split(":")
    h = str(int(h))
    if style == 0:
        return f"{h}h" if m == "00" else f"{h}h{m}"
    return f"{h}:{m}"


def plate_content(kind: str, rng: random.Random) -> tuple[list[str], dict]:
    """(lines to draw, the target plate)."""
    if kind == "time":
        n = 2 if rng.random() < 0.3 else 1
        ws = sorted(rng.sample(WINDOWS, n))
        style = rng.randrange(2)
        parts = [f"{hhmm_text(a, style)}-{hhmm_text(b, style)}" for a, b in ws]
        lines = parts if n == 2 and rng.random() < 0.5 else [", ".join(parts)]
        return lines, {"kind": "time", "text": " ".join(lines) if len(lines) > 1 else lines[0],
                       "time_windows": [{"start": a, "end": b} for a, b in ws]}
    if kind in ("vehicle", "exception"):
        n = 2 if rng.random() < 0.25 else 1
        words = rng.sample(sorted(VEHICLE_WORDS), n)
        while n == 2 and VEHICLE_WORDS[words[0]] == VEHICLE_WORDS[words[1]]:
            words = rng.sample(sorted(VEHICLE_WORDS), n)
        body = ", ".join(words)
        text = ("TRỪ " + body) if kind == "exception" else body
        return [text], {"kind": kind, "text": text, "vehicles": [VEHICLE_WORDS[w] for w in words]}
    if kind == "distance":
        m = rng.choice([50, 100, 150, 200, 250, 300, 500, 1000, 1200, 1500, 2000])
        num = f"{m} m" if m < 1000 or rng.random() < 0.4 else f"{fmt_number(m / 1000)} km"
        text = rng.choice(["", "CÁCH ", "PHÍA TRƯỚC "]) + num
        return [text], {"kind": "distance", "text": text, "distance_m": m}
    if kind == "local":
        text = rng.choice(LOCAL_PLATES)
        return [text], {"kind": "local", "text": text}
    text = rng.choice(TEXT_PLATES)
    return [text], {"kind": "text", "text": text}


# Plate text needs Vietnamese letters (Ừ, Ả, Đ…): Arial Narrow Bold, the digits' font, has none.
PLATE_FONTS = [Path("C:/Windows/Fonts/arialbd.ttf"), Path("C:/Windows/Fonts/tahomabd.ttf"),
               Path("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf")]


def has_vietnamese(path: Path) -> bool:
    from PIL import ImageFont
    f = ImageFont.truetype(str(path), 40)
    return f.getmask("Ừ").size != f.getmask("\U000F0000").size


def plate_fonts() -> list[Path]:
    out = [f for f in PLATE_FONTS if f.is_file() and has_vietnamese(f)]
    if not out:
        raise SystemExit("no bold font with Vietnamese letters for the plates")
    return out


def plate_font(path: Path, size: int):
    from PIL import ImageFont
    return ImageFont.truetype(str(path), size)


def wrap(lines: list[str], limit: int = 14) -> list[str]:
    """A long one-line text goes on two lines, split at the space nearest its middle (as plates are painted)."""
    if len(lines) != 1 or len(lines[0]) <= limit or " " not in lines[0]:
        return lines
    t = lines[0]
    cuts = [i for i, ch in enumerate(t) if ch == " "]
    i = min(cuts, key=lambda c: abs(c - len(t) / 2))
    return [t[:i], t[i + 1:]]


def text_board(lines: list[str], width: int, rng: random.Random, bg=W, ink=K, border=True) -> Image.Image:
    """A rectangle `width` wide holding the lines, as large as fits."""
    probe = ImageDraw.Draw(Image.new("RGB", (4, 4)))
    face = rng.choice(plate_fonts())
    lines = wrap(lines)
    size = int(width * 0.30)
    while size > 6:
        f = plate_font(face, size)
        ws = [probe.textbbox((0, 0), ln, font=f) for ln in lines]
        if max(b[2] - b[0] for b in ws) <= width * 0.90:
            break
        size -= 1
    f = plate_font(face, size)
    lh = int(size * 1.25)
    h = lh * len(lines) + int(size * 0.5)
    im = Image.new("RGBA", (width, h), bg + (255,))
    d = ImageDraw.Draw(im)
    if border:
        d.rectangle((0, 0, width - 1, h - 1), outline=ink + (255,), width=max(1, width // 60))
    y = int(size * 0.25)
    for ln in lines:
        l, t, r, b = d.textbbox((0, 0), ln, font=f)
        d.text(((width - (r - l)) / 2 - l, y - t + (lh - (b - t)) / 2), ln, font=f, fill=ink + (255,))
        y += lh
    return im


# ------------------------------------------------------------------ one sample
@dataclass
class Sample:
    k: int
    code: str
    image: Image.Image
    target: dict
    under: str
    background: str
    params: dict
    data: bytes = b""             # the JPEG file as written (the image above is these bytes, decoded)


def choose_sign(rng: random.Random) -> tuple[str, Image.Image, float | None, list[dict]]:
    """(code, sign, value, the plates painted on the sign itself: P.127a's time panel)."""
    if rng.random() < VALUE_SHARE:
        code = rng.choices(list(VALUE_WEIGHTS), weights=list(VALUE_WEIGHTS.values()))[0]
        t = VALUE_SPEC[code]
        v = rng.choice(VALUES[code])
        sign = draw_value(cut(t.figure, t.index, t.of), t, v)
        if code == "P.127a":
            sign, plate = draw_night_panel(sign, rng)
            return code, sign, v, [plate]
        return code, sign, v, []
    code, fig, i, of = rng.choice(PLAIN)
    return code, cut(fig, i, of), None, []


def plate_kinds(rng: random.Random, n: int) -> list[str]:
    """n plate kinds by PLATE_KINDS' weights, without repeating a kind."""
    left = dict(PLATE_KINDS)
    out = []
    for _ in range(n):
        k = rng.choices(list(left), weights=list(left.values()))[0]
        out.append(k)
        left.pop(k)
    return out


def has_plates(k: int, seed: int) -> bool:
    block = random.Random(f"{seed}:plates:{k // PLATE_BLOCK}").sample(range(PLATE_BLOCK), PLATES_PER_BLOCK)
    return k % PLATE_BLOCK in block


def assembly(rng: random.Random, sign: Image.Image, with_plates: bool) -> tuple[Image.Image, Image.Image, str, list[dict]]:
    """The sign with what is under it, at template scale: (image, sign-only mask, under, plates)."""
    sw, sh = sign.size
    parts: list[tuple[Image.Image, int, int]] = []
    plates: list[dict] = []
    if with_plates:
        under = "plate"
        n = 2 if rng.random() < TWO_PLATES else 1
        kinds = plate_kinds(rng, n)
        y = sh + int(sh * rng.uniform(0.02, 0.10))
        for kind in kinds:
            lines, target = plate_content(kind, rng)
            if kind == "local":                # a self-made board: white letters on red or blue
                bg = LOCAL_RED if rng.random() < 0.5 else LOCAL_BLUE
                board = text_board(lines, int(sw * rng.uniform(0.85, 1.15)), rng, bg=bg, ink=W)   # inside the crop (sign + 15% each side)
            else:
                board = text_board(lines, int(sw * rng.uniform(0.80, 1.10)), rng)
            parts.append((board, (sw - board.width) // 2 + int(sw * rng.uniform(-0.04, 0.04)), y))
            plates.append(target)
            y += board.height + int(sh * rng.uniform(0.02, 0.06))
        pole = rng.random() < 0.7
    else:
        under = rng.choices(list(UNDER), weights=list(UNDER.values()))[0]
        pole = under in ("pole", "other_sign")
        if under == "other_sign":
            code, fig, i, of = rng.choice(PLAIN)
            other = cut(fig, i, of)
            s = sw * rng.uniform(0.8, 1.0) / other.width
            other = other.resize((max(4, int(other.width * s)), max(4, int(other.height * s))), Image.LANCZOS)
            parts.append((other, (sw - other.width) // 2, sh + int(sh * rng.uniform(0.05, 0.25))))
        elif under == "ad_board":
            words = rng.choice(AD_WORDS)
            lines = [words] + ([f"0{rng.randint(900, 999)} {rng.randint(100, 999)} {rng.randint(100, 999)}"]
                               if rng.random() < 0.5 else [])
            bg = tuple(rng.randint(0, 255) for _ in range(3))
            ink = W if sum(bg) < 380 else K
            board = text_board(lines, int(sw * rng.uniform(1.4, 2.6)), rng, bg=bg, ink=ink, border=False)
            parts.append((board, int(sw * rng.uniform(-0.9, 0.3)), sh + int(sh * rng.uniform(0.25, 0.6))))
    left = min([0] + [x for _, x, _ in parts])
    right = max([sw] + [x + p.width for p, x, _ in parts])
    bottom = max([sh] + [y + p.height for p, _, y in parts])
    if pole:
        bottom = max(bottom, int(sh * 2.4))
    asm = Image.new("RGBA", (right - left, bottom), (0, 0, 0, 0))
    if pole:
        pw = max(2, int(sw * rng.uniform(0.05, 0.09)))
        g = rng.randint(110, 190)
        px = -left + sw // 2 - pw // 2
        ImageDraw.Draw(asm).rectangle((px, sh // 2, px + pw, bottom), fill=(g, g, g + rng.randint(-10, 10), 255))
    for p, x, y in parts:
        asm.alpha_composite(p, (x - left, y))
    asm.alpha_composite(sign, (-left, 0))
    mask = Image.new("RGBA", asm.size, (0, 0, 0, 0))
    mask.alpha_composite(sign, (-left, 0))
    return asm, mask, under, plates


def read_area(box, w: int, h: int) -> tuple[int, int, int, int]:
    x0, y0, x1, y1 = box
    bw, bh = x1 - x0, y1 - y0
    return (max(0, math.floor(x0 - READ_SIDE_MARGIN * bw)), max(0, math.floor(y0 - READ_UP * bh)),
            min(w, math.ceil(x1 + READ_SIDE_MARGIN * bw)), min(h, math.ceil(y1 + READ_DOWN * bh)))


def make_sample(k: int, frames: list[dict], seed: int = SEED, yolo_dir: Path | None = None) -> Sample:
    rng = random.Random(f"{seed}:read_ft:{k}")
    code, sign, value, own = choose_sign(rng)
    with_plates = has_plates(k, seed) and not own      # P.127a's panel is its plate
    asm, mask, under, plates = assembly(rng, sign, with_plates)
    plates = own + plates
    if own:
        under = "own_panel"
    readable = with_plates or bool(own)
    lo, hi = PLATE_SIGN_SIZE if readable else SIGN_SIZE
    sign_long = math.exp(rng.uniform(math.log(lo), math.log(hi)))
    long_side = int(round(sign_long * max(asm.size) / max(sign.size)))
    state = rng.getstate()
    img, p = SY.transform(asm, rng, long_side)
    twin = random.Random()
    twin.setstate(state)
    m, _ = SY.transform(mask, twin, long_side)          # the same geometry: where the sign itself is
    ys, xs = np.nonzero(np.asarray(m.getchannel("A")) > 128)
    sb = (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)
    p.update(sign_long=round(sign_long, 1), under=under)
    for _ in range(40):
        fr = rng.choice(frames)
        spot = SY.free_spot(rng, img.size, tuple(fr["size"]), fr["boxes"])
        if spot:
            break
    else:
        raise RuntimeError(f"#{k}: no free spot in 40 frames")
    with Image.open((yolo_dir or SY.YOLO_DIR) / fr["image"]) as im:
        frame = im.convert("RGB")
    x, y = spot
    frame.paste(img, (x, y), img)
    box = (x + sb[0], y + sb[1], x + sb[2], y + sb[3])
    crop = frame.crop(read_area(box, frame.width, frame.height))
    blur = min(PLATE_BLUR_MAX if readable else 2.0,
               rng.choice([0, 0, 0, 0.5, 0.8, 1.2]) * max(1.0, crop.width / 256) ** 0.5)
    if blur:
        crop = crop.filter(ImageFilter.GaussianBlur(blur))
    p["blur"] = round(blur, 2)
    if rng.random() < 0.5:
        arr = np.asarray(crop).astype(float)
        nrng = np.random.default_rng(rng.randrange(2 ** 32))
        crop = Image.fromarray(np.clip(arr + nrng.normal(0, rng.uniform(2, 8), arr.shape), 0, 255).astype(np.uint8))
    q = rng.randint(*SY.JPEG_Q)
    buf = io.BytesIO()
    crop.save(buf, "JPEG", quality=q)
    buf.seek(0)
    out = Image.open(buf)
    out.load()
    p["jpeg"] = q
    target = {"value": json_number(value) if value is not None else None,
              "unit": UNITS[code] if value is not None else None, "plates": plates}
    return Sample(k, code, out, target, under, fr["image"], p, buf.getvalue())


# ------------------------------------------------------------------ prompt and target text
def catalog():
    from vqa.kb import load_catalog
    return load_catalog()


def sign_name(code: str, cat=None) -> str:
    cat = cat or catalog()
    if code in ("OTHER", "", None) or not cat.has(code):
        return "không có trong danh sách mã"
    return cat.get(code).name_vi


def prompt_template() -> str:
    return (PROMPT_DIR / "spec.md").read_text(encoding="utf-8")


def prompt_for(code: str, cat=None) -> str:
    return prompt_template().format(code=code or "OTHER", name=sign_name(code, cat))


def target_text(target: dict) -> str:
    return json.dumps(target, ensure_ascii=False)


# ------------------------------------------------------------------ real crops (vlsp_train_clean)
# the one clean-train image whose speeds are given per lane (owner): named by the sha256 of its image id,
# so no VLSP file name is in the code
LANE_SPEED_IMAGE_SHA256 = "6627b961e19f80aaad376c88606e109a601c948a59362cddb3bcf2d7678d311d"


def is_lane_speed_image(image_id: str) -> bool:
    return hashlib.sha256(image_id.encode()).hexdigest() == LANE_SPEED_IMAGE_SHA256
MIN_REAL_SIDE = 12


def plate_target(p: dict) -> dict | None:
    """A labelled plate as a target: kind, text and its kind's main field; None if it has no kind or no
    content (the annotator has not filled it)."""
    kind = p.get("kind")
    if not kind:
        return None
    out = {"kind": kind, "text": p.get("text") or None}
    main = {"time": ["time_windows", "days"], "vehicle": ["vehicles"], "exception": ["vehicles"],
            "lane": ["lanes"], "distance": ["distance_m"], "local": ["vehicles", "time_windows", "days"],
            "text": []}.get(kind, [])
    for f in main:
        v = p.get(f)
        if v in (None, "", []):
            continue
        if f == "vehicles":
            v = [x.get("class") if isinstance(x, dict) else x for x in v]
        if f == "time_windows":
            v = [{"start": w.get("start"), "end": w.get("end")} for w in v]
        out[f] = v
    if not out["text"] and len(out) == 2:
        return None
    if out["text"] is None:
        out.pop("text")
    return out


def real_rows(records: dict[str, dict], split: tuple[set[str], set[str]], cat=None) -> tuple[list[dict], dict]:
    """One row per kept sign: {id, image_id, split, box, crop_box, code, target}; and what was left out."""
    import content as C
    from vqa.perception.direction_b import takes_value
    cat = cat or catalog()
    dev, train = split
    codes82 = set(json.loads((ROOT / "data/external/qwen2_data/meta.json").read_text(encoding="utf-8"))["codes"]) \
        if (ROOT / "data/external/qwen2_data/meta.json").is_file() else None
    from read_ft_scorer import read_plates
    rows, skipped, unfilled, invalid = [], Counter(), [], []
    for image in sorted(records):
        r = records[image]
        if r.get("no_signs"):
            continue
        w, h = r["image_size"]
        for n, b in enumerate(r.get("boxes") or [], 1):
            code = b.get("code") or ""
            if C.is_notice(b):
                skipped["local notice"] += 1
                continue
            if C.is_board(code) or b.get("guide_board") or code.startswith(("I.", "IE.")):
                skipped["guide board (base model)"] += 1
                continue
            if b.get("lanes") or code.startswith(("R.411", "R.412", "R.415")):
                skipped["lane board or speeds per lane (base model)" if not is_lane_speed_image(image)
                        else "speeds per lane, one image (owner)"] += 1
                continue
            if b.get("unreadable") or not code:
                skipped["unreadable sign"] += 1
                continue
            plates = b.get("plates") or []
            if any(p.get("unreadable") for p in plates):
                skipped["unreadable plate (owner)"] += 1
                continue
            x0, y0, x1, y1 = b["box"]
            if min(x1 - x0, y1 - y0) < MIN_REAL_SIDE:
                skipped[f"side under {MIN_REAL_SIDE} px"] += 1
                continue
            targets = [plate_target(p) for p in plates]
            if any(t is None for t in targets):
                unfilled.append(f"{image} #{n} {code}")
            elif len(read_plates({"plates": targets})) != len(targets):
                # a labelled plate that does not validate (e.g. a time typed "10\"00"): the label file is
                # read-only here, so the sign is left out rather than taught with a broken field
                skipped["label plate does not validate (left out, label not changed)"] += 1
                invalid.append(f"{image} #{n} {code}")
                continue
            value = None
            if takes_value(code, cat) and b.get("value") not in (None, ""):
                value = json_number(float(str(b["value"]).replace(",", ".")))
            unit = (b.get("unit") or None) if value is not None else None
            shown = code if (codes82 is None or code in codes82) else "OTHER"
            rows.append({"id": f"{image}_{n}", "image_id": image, "split": "dev" if image in dev else "train",
                         "box": b["box"], "crop_box": list(read_area(b["box"], w, h)), "code": shown,
                         "label_code": code,
                         "target": {"value": value, "unit": unit, "plates": [t for t in targets if t]}})
    return rows, {"skipped": dict(skipped), "unfilled_plates": unfilled, "invalid_label_plates": invalid}


def load_real():
    import server as S
    import build_qwen2_data as Q2
    allowed = set(S.set_images("vlsp_train_clean"))
    recs = {i: r for (i, a), r in S.latest(S.SETS["vlsp_train_clean"][1] / "boxes.jsonl").items()
            if a == "An" and r.get("done")}
    if set(recs) - allowed:
        raise SystemExit("labels for images outside vlsp_train_clean")
    split = Q2.vlsp_split(recs, set(Q2.codes_55()), Q2.duplicate_groups())
    if (len(split[0]), len(split[1])) != (26, 44):
        raise SystemExit(f"split is {len(split[1])} train / {len(split[0])} dev, not 44 / 26 as round 2")
    stored = ROOT / "data/external/qwen2_vlsp/split.json"
    if stored.is_file():
        s = json.loads(stored.read_text(encoding="utf-8"))
        if set(s["dev_images"]) != split[0]:
            raise SystemExit("the dev images differ from round 2's stored split")
    return recs, split


def real_counts(rows: list[dict]) -> dict:
    c = {}
    for side in ("train", "dev"):
        rs = [r for r in rows if r["split"] == side]
        c[side] = {"signs": len(rs), "images": len({r["image_id"] for r in rs}),
                   "with_value": sum(r["target"]["value"] is not None for r in rs),
                   "with_plates": sum(bool(r["target"]["plates"]) for r in rs),
                   "plates": sum(len(r["target"]["plates"]) for r in rs),
                   "no_plates": sum(not r["target"]["plates"] for r in rs)}
    return c


# ------------------------------------------------------------------ checkpoint choice (fixed before training)
# finetune/read_ft_scorer.py: the same file runs in the notebook.
from read_ft_scorer import (INVENT_CAP, JSON_FLOOR, FORMULA, checkpoint_score, choose, parse_read,  # noqa: E402,F401
                            score_reply, share, summarize_scores)


# ------------------------------------------------------------------ preview page
def b64(im: Image.Image) -> str:
    import base64
    buf = io.BytesIO()
    im.convert("RGB").save(buf, "JPEG", quality=92)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


PREVIEW_LOCAL = 10


def local_samples(frames: list[dict], seed: int, start: int, n: int) -> list[Sample]:
    """The first n samples from `start` on whose plates include a local board (samples of the full set)."""
    out, k = [], start
    while len(out) < n:
        if has_plates(k, seed):
            s = make_sample(k, frames, seed)
            if any(p["kind"] == "local" for p in s.target["plates"]):
                out.append(s)
        k += 1
    return out


def preview(n: int = PREVIEW_N, seed: int = SEED, out_dir: Path = PREVIEW, n_local: int = PREVIEW_LOCAL) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob("s*.jpg"):
        old.unlink()
    frames = SY.train_frames()
    samples = [make_sample(k, frames, seed) for k in range(n)]
    extra = local_samples(frames, seed, n, n_local) if n_local else []
    tiles, manifest = [], []
    for s in samples + extra:
        name = f"s{s.k:03d}.jpg"
        s.image.save(out_dir / name, quality=95)
        manifest.append({"k": s.k, "file": name, "code": s.code, "target": s.target, "under": s.under,
                         "background": s.background, "params": s.params})
        shown = s.image.copy()
        shown.thumbnail((360, 360)) if max(shown.size) > 360 else None
        scale = max(1, int(160 / max(s.image.size)))
        if scale > 1:
            shown = s.image.resize((s.image.width * scale, s.image.height * scale), Image.NEAREST)
        under = {"plate": "biển phụ", "nothing": "không có gì", "pole": "cột", "other_sign": "biển khác",
                 "ad_board": "bảng quảng cáo", "own_panel": "bảng giờ của chính biển"}[s.under]
        if s is extra[0] if extra else False:
            tiles.append(f"</div><h2>Thêm {len(extra)} ảnh có biển phụ kiểu local (mẫu #{extra[0].k} trở đi của bộ train)</h2>"
                         "<div class='grid'>")
        tiles.append(f"<figure><img src='{html.escape(name)}' style='width:{shown.width}px'>"
                     f"<figcaption><b>#{s.k} {html.escape(s.code)}</b> · {s.image.width}×{s.image.height}px · dưới: {under}"
                     f"<pre>{html.escape(target_text(s.target))}</pre></figcaption></figure>")
    c = Counter(s.under for s in samples)
    c["plate"] += c.pop("own_panel", 0)
    prompt = prompt_for("P.127")
    page = f"""<!DOCTYPE html><html lang="vi"><meta charset="utf-8"><title>Đọc số và biển phụ: ảnh tổng hợp (xem thử)</title>
<style>body{{font:14px system-ui;margin:16px;background:#f4f4f4}}.grid{{display:flex;flex-wrap:wrap;gap:8px;align-items:flex-start}}
figure{{margin:0;background:#fff;padding:6px;border:1px solid #ddd;max-width:380px}}figcaption{{font-size:12px;color:#333}}
pre{{white-space:pre-wrap;font-size:11px;background:#f7f7f7;margin:4px 0 0;padding:4px}}img{{display:block;image-rendering:auto}}</style>
<h1>Fine-tune đọc số và biển phụ: {n} ảnh tổng hợp (seed {seed})</h1>
<p>Nền: khung hình Roboflow phần TRAIN. Biển: law_db (ngoại lệ thứ hai), số thay ngẫu nhiên trong các giá trị có thật.
Biển phụ vẽ bằng code; khoảng {LOCAL_SHARE:.0%} số biển phụ là bảng chữ kiểu local (nền đỏ hoặc xanh, chữ trắng, câu tự soạn), nhãn chỉ gồm kind và text.
P.127a: cả biển (đĩa "ĐÊM" và bảng giờ); bảng giờ là biển phụ thời gian như scene vẫn ghi. Ảnh là vùng cắt đọc như Test 3 (biển + 15% hai bên, 10% trên, 120% chiều cao phía dưới).
Ảnh nhỏ được phóng to để xem; mô hình nhận ảnh gốc. Dưới mỗi ảnh là câu trả lời đúng (nhãn huấn luyện).</p>
<p>Trong {n} ảnh: biển phụ {c['plate']}, không có biển phụ {n - c['plate']} ({(n - c['plate']) / n:.0%}; trong đó không có gì {c['nothing']},
cột {c['pole']}, biển khác {c['other_sign']}, bảng quảng cáo {c['ad_board']}). Bộ thật sinh {N_TRAIN} ảnh theo cùng tỉ lệ: cứ {PLATE_BLOCK} ảnh liên tiếp có đúng {PLATES_PER_BLOCK} ảnh có biển phụ
({1 - PLATES_PER_BLOCK / PLATE_BLOCK:.0%} không có). Ảnh có biển phụ: biển chính ≥ {PLATE_SIGN_SIZE[0]} px, mờ ≤ {PLATE_BLUR_MAX}.</p>
<details><summary>Prompt (ví dụ với P.127)</summary><pre>{html.escape(prompt)}</pre></details>
<div class="grid">{"".join(tiles)}</div></html>"""
    (out_dir / "index.html").write_text(page, encoding="utf-8")
    (out_dir / "manifest.json").write_text(json.dumps({"seed": seed, "n": n, "local_extra": len(extra), "samples": manifest},
                                                      ensure_ascii=False, indent=1), encoding="utf-8")
    return out_dir / "index.html"


# ------------------------------------------------------------------ the training package
ZIP_MAIN = ROOT / "data/external/kaggle_read_ft.zip"
ZIP_VLSP = ROOT / "data/external/kaggle_read_ft_vlsp.zip"
TRAINING = {"epochs": 2, "checkpoints": 3, "img_side": 768, "max_new_tokens": 320, "max_len": 2048,
            "batch": 2, "grad_acc": 4, "lr": 2e-4, "lora_r": 16, "seed": 3407}
# Round 2 on the same T4 (docs/finetune/stage1b_signcode_v2/train_run.json): 28.56 s per step of 8 samples
# with 1455 prompt tokens. A step's time is taken as proportional to its tokens; the smoke test measures it.
R2_STEP_SECONDS, R2_TOKENS = 28.56, 1455
EVAL_SECONDS_PER_REPLY = 3.0      # greedy, about 30-80 new tokens, cap 320
# max_new_tokens was 160 when the zips were packed (their meta.json says so); the longest answer is 270 tokens
# (a real sign with condition groups), so the smoke test stopped: raised to 320 (owner, 2026-12-31), zips unchanged.
SETUP_HOURS = 0.5
CHARS_PER_TOKEN = 2.6             # Vietnamese with accents, Qwen tokenizer (rough; the notebook prints the real count)


def image_tokens(w: int, h: int, side: int = TRAINING["img_side"], unit: int = 32) -> int:
    s = side / max(w, h)
    return max(1, round(w * s / unit)) * max(1, round(h * s / unit))


def estimate(sizes: list[tuple[int, int]], prompt_chars: float, target_chars: float, n_train: int, n_dev: int) -> dict:
    tokens = sum(image_tokens(w, h) for w, h in sizes) / max(1, len(sizes)) + (prompt_chars + target_chars) / CHARS_PER_TOKEN
    step = R2_STEP_SECONDS * tokens / R2_TOKENS
    t = TRAINING
    per_epoch = math.ceil(n_train / (t["batch"] * t["grad_acc"]))
    save = math.ceil(math.ceil(per_epoch * t["epochs"]) / t["checkpoints"])
    steps = save * t["checkpoints"]
    train_h = steps * step / 3600
    eval_h = t["checkpoints"] * n_dev * EVAL_SECONDS_PER_REPLY / 3600
    return {"tokens_per_sample": round(tokens), "seconds_per_step": round(step, 1), "steps": steps, "save_steps": save,
            "train_hours": round(train_h, 2), "eval_hours": round(eval_h, 2), "setup_hours": SETUP_HOURS,
            "total_hours": round(train_h + eval_h + SETUP_HOURS, 2),
            "basis": f"round 2: {R2_STEP_SECONDS} s/step at {R2_TOKENS} tokens; eval {EVAL_SECONDS_PER_REPLY} s per reply"}


def conversation(row: dict, prompt: str) -> dict:
    return {**row, "messages": [
        {"role": "user", "content": [{"type": "image", "image": row["image"]}, {"type": "text", "text": prompt}]},
        {"role": "assistant", "content": [{"type": "text", "text": target_text(row["target"])}]}]}


def synth_set(split: str, n: int, seed: int, out_dir: Path, cat) -> list[dict]:
    frames = SY.train_frames() if split == "train" else SY.split_frames("dev")
    if any(f["split"] != split for f in frames):
        raise SystemExit(f"a frame outside {split} reached the {split} set")
    (out_dir / split).mkdir(parents=True, exist_ok=True)
    rows = []
    for k in range(n):
        s = make_sample(k, frames, seed)
        name = f"{split}/{'t' if split == 'train' else 'd'}{k:04d}.jpg"
        (out_dir / name).write_bytes(s.data)
        rows.append(conversation({"id": f"synth_{split}_{k:04d}", "image": name, "split": split, "set": "synth",
                                  "code": s.code, "target": s.target, "under": s.under, "background": s.background,
                                  "size": list(s.image.size), "params": s.params}, prompt_for(s.code, cat)))
        if (k + 1) % 250 == 0:
            print(f"{split}: {k + 1}/{n}", flush=True)
    return rows


def plate_stats(rows: list[dict]) -> dict:
    plates = [p for r in rows for p in r["target"]["plates"]]
    n = len(rows)
    return {"samples": n, "with_plates": sum(bool(r["target"]["plates"]) for r in rows),
            "no_plate_share": round(sum(not r["target"]["plates"] for r in rows) / max(1, n), 4),
            "with_value": sum(r["target"]["value"] is not None for r in rows),
            "plates": len(plates), "plate_kinds": dict(Counter(p["kind"] for p in plates).most_common()),
            "local_share_of_plates": round(sum(p["kind"] == "local" for p in plates) / max(1, len(plates)), 4),
            "codes": dict(Counter(r["code"] for r in rows).most_common()),
            "under": dict(Counter(r.get("under", "real") for r in rows).most_common())}


def train_dev_texts() -> list[str]:
    """Every text (plates, condition groups, local notices, board lines) in the train_dev labels
    (vlsp_boxes_v1, annotator An), for the guard that no synthetic phrase comes from train_dev. Read here
    only to compare, never to build a sample."""
    from eval import vlsp_signcode_test1 as T1
    out: list[str] = []

    def walk(x):
        if isinstance(x, dict):
            for k, v in x.items():
                if k in ("text", "local_notice") and isinstance(v, str) and v.strip():
                    out.append(v)
                else:
                    walk(v)
        elif isinstance(x, list):
            for v in x:
                walk(v)
    for r in T1.latest(T1.BOXES).values():
        walk(r.get("boxes") or [])
    return out


def phrase_clash(phrase: str, texts: list[str]) -> str | None:
    from read_ft_scorer import norm_text
    a = norm_text(phrase)
    for t in texts:
        b = norm_text(t)
        if not b:
            continue
        if a == b or (len(a) >= 10 and a in b) or (len(b) >= 10 and b in a):
            return t
    return None


def pack() -> dict:
    import hashlib
    import shutil
    from finetune.build_crop_sft import check_zip, vlsp_hashes
    from finetune.build_qwen2_data import write_zip
    cat = catalog()
    clash = [(p, t) for p in LOCAL_PLATES + TEXT_PLATES if (t := phrase_clash(p, train_dev_texts()))]
    if clash:
        raise SystemExit(f"synthetic plate phrases match train_dev texts: {clash}")
    # real crops (vlsp_train_clean, round 2's split)
    recs, split = load_real()
    rows, info = real_rows(recs, split, cat)
    if info["unfilled_plates"]:
        raise SystemExit(f"{len(info['unfilled_plates'])} plates without kind or content: fill them first")
    dropped_other = [r["id"] for r in rows if r["code"] == "OTHER"]
    rows = [r for r in rows if r["code"] != "OTHER"]   # the pipeline reads an OTHER box with the base model
    import server as S
    allowed = set(S.set_images("vlsp_train_clean"))
    if VLSP_OUT.exists():
        shutil.rmtree(VLSP_OUT)
    real = []
    for r in rows:
        name = f"real/{r['split']}/{r['id']}.jpg"
        out = VLSP_OUT / name
        out.parent.mkdir(parents=True, exist_ok=True)
        with Image.open(S.image_file(r["image_id"], allowed)) as im:
            crop = im.convert("RGB").crop(tuple(r["crop_box"]))
            crop.save(out, quality=95)
        real.append(conversation({**r, "image": name, "set": "real", "size": list(crop.size)}, prompt_for(r["code"], cat)))
    # synthetic
    if OUT.exists():
        shutil.rmtree(OUT)
    OUT.mkdir(parents=True)
    train = synth_set("train", N_TRAIN, SEED, OUT, cat)
    dev = synth_set("dev", N_DEV, DEV_SEED, OUT, cat)
    real_train = [r for r in real if r["split"] == "train"]
    real_dev = [r for r in real if r["split"] == "dev"]
    n_train = len(train) + REAL_TRAIN_REPEAT * len(real_train)
    sizes = [tuple(r["size"]) for r in train + real_train]
    est = estimate(sizes, sum(len(r["messages"][0]["content"][1]["text"]) for r in train) / len(train),
                   sum(len(r["messages"][1]["content"][0]["text"]) for r in train) / len(train),
                   n_train, len(dev) + len(real_dev))
    jl = lambda rs: "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rs).encode("utf-8")
    ids_sha = lambda rs: hashlib.sha256("\n".join(r["id"] for r in rs).encode()).hexdigest()
    template = prompt_template()
    scorer = (ROOT / "finetune/read_ft_scorer.py").read_bytes()
    schemas = (ROOT / "vqa/schemas.py").read_bytes()
    meta = {"version": VERSION, "what": "short reading fine-tune: value and auxiliary plates (owner, 2026-12-31)",
            "prompt_template": template, "prompt_template_sha256": hashlib.sha256(template.encode()).hexdigest(),
            "training": TRAINING, "real_train_repeat": REAL_TRAIN_REPEAT,
            "expected_train_samples": n_train,
            "selection": {"formula": FORMULA, "invent_cap": INVENT_CAP, "json_floor": JSON_FLOOR,
                          "scorer_sha256": hashlib.sha256(scorer).hexdigest(),
                          "schemas_sha256": hashlib.sha256(schemas).hexdigest(),
                          "none_eligible": "reported as such; the conditions are never loosened"},
            "dev_list": {"synth_ids_sha256": ids_sha(dev), "real_ids_sha256": ids_sha(real_dev),
                         "synth": len(dev), "real": len(real_dev)},
            "synthetic": {"seed": SEED, "dev_seed": DEV_SEED, "train": plate_stats(train), "dev": plate_stats(dev),
                          "frames": "Roboflow TRAIN frames for train, DEV frames for dev; nothing from train_dev"},
            "real": {"train": plate_stats(real_train), "dev": plate_stats(real_dev), "skipped": info["skipped"],
                     "invalid_label_plates": info["invalid_label_plates"],
                     "dropped_shown_other": dropped_other},
            "estimate": est}
    main_extra = {"train.jsonl": jl(train), "dev.jsonl": jl(dev), "read_ft_scorer.py": scorer, "schemas.py": schemas,
                  "meta.json": json.dumps(meta, ensure_ascii=False, indent=1).encode("utf-8")}
    (OUT / "meta.json").write_bytes(main_extra["meta.json"])
    members = {r["image"]: OUT / r["image"] for r in train + dev}
    write_zip(ZIP_MAIN, members, main_extra)
    vmeta = {"version": VERSION, "what": "vlsp_train_clean reading crops; Private Kaggle dataset, deleted after training "
             "(owner, 2026-12-31)", "real_train_repeat": REAL_TRAIN_REPEAT, "train": len(real_train), "dev": len(real_dev),
             "dev_ids_sha256": ids_sha(real_dev)}
    vextra = {"real_train.jsonl": jl(real_train), "real_dev.jsonl": jl(real_dev),
              "real_meta.json": json.dumps(vmeta, ensure_ascii=False, indent=1).encode("utf-8")}
    write_zip(ZIP_VLSP, {r["image"]: VLSP_OUT / r["image"] for r in real}, vextra)
    vlsp = vlsp_hashes()
    check = check_zip(ZIP_MAIN, set(members) | set(main_extra), vlsp)
    with zipfile.ZipFile(ZIP_VLSP) as z:
        vnames = set(z.namelist())
    if vnames != {r["image"] for r in real} | set(vextra):
        raise SystemExit("the VLSP zip holds other members than the real crops and their rows")
    sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    out = {"main_zip": {"path": str(ZIP_MAIN.relative_to(ROOT)), "sha256": sha(ZIP_MAIN),
                        "mb": round(ZIP_MAIN.stat().st_size / 2**20, 1), **check},
           "vlsp_zip": {"path": str(ZIP_VLSP.relative_to(ROOT)), "sha256": sha(ZIP_VLSP),
                        "mb": round(ZIP_VLSP.stat().st_size / 2**20, 1), "members": len(vnames)},
           "train_samples": n_train, "synth": {"train": len(train), "dev": len(dev)},
           "real": {"train": len(real_train), "dev": len(real_dev), "dropped_shown_other": len(dropped_other)},
           "estimate": est}
    (OUT / "pack.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    return out


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["preview", "counts", "real", "pack"])
    ap.add_argument("--n", type=int, default=PREVIEW_N)
    a = ap.parse_args(argv)
    sys.stdout.reconfigure(encoding="utf-8")
    if a.command == "preview":
        print(preview(a.n))
        return
    if a.command == "pack":
        print(json.dumps(pack(), ensure_ascii=False, indent=1))
        return
    recs, split = load_real()
    rows, info = real_rows(recs, split)
    print(json.dumps({"counts": real_counts(rows), **info}, ensure_ascii=False, indent=1))
    if a.command == "real":
        if info["unfilled_plates"]:
            raise SystemExit(f"{len(info['unfilled_plates'])} plates without kind or content: fill them first")
        import server as S
        allowed = set(S.set_images("vlsp_train_clean"))
        for r in rows:
            out = VLSP_OUT / r["split"] / f"{r['id']}.jpg"
            out.parent.mkdir(parents=True, exist_ok=True)
            with Image.open(S.image_file(r["image_id"], allowed)) as im:
                im.convert("RGB").crop(tuple(r["crop_box"])).save(out, quality=95)
            r["image"] = f"{r['split']}/{r['id']}.jpg"
        (VLSP_OUT / "rows.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
                                             encoding="utf-8")


if __name__ == "__main__":
    main()
