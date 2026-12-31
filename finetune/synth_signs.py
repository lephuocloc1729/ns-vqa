"""Synthetic training crops for the second Qwen sign-code round (owner, 2026-12-23).

A law_db figure is cut into its signs (one per connected component, in reading order), each
sign's printed number is replaced by a random one where the sign carries a number, and the sign
is pasted on a Roboflow TRAIN frame with random size, angle, light, blur and occlusion. The crop
around it, with the margin of `prepare_crops.crop_box`, is the training image.

Rules (CLAUDE.md, "Second exception (owner, 2026-12-23)"):
- law_db figures are read here only to make TRAIN images. Cut-outs and generated images go to
  the gitignored `data/external/synth_signs/` (previews to the gitignored `reports/`) and are
  never committed. Inference code never reads law_db.
- Backgrounds of training images are Roboflow TRAIN frames. Roboflow DEV frames are used only
  for the synthetic dev set (another seed), never for training. No VLSP image is read.
- Never flipped or transposed: W.246b and W.246c, R.301b and R.301c are mirror images of each
  other, so a flip would change the code.
- Every random choice comes from `random.Random(f"{seed}:{code}:{k}")`, so a sample does not
  depend on which other codes or samples are made.

Commands:
  templates    write each code's cut-out (with its number slots drawn) to the preview folder
  preview      10 samples per code and reports/qwen2_synth_preview/index.html
"""
from __future__ import annotations

import argparse
import html
import io
import json
import math
import random
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools" / "annotate_boxes"))

YOLO_DIR = ROOT / "data" / "external" / "roboflow59_yolo"
OUT_DIR = ROOT / "data" / "external" / "synth_signs"
PREVIEW_DIR = ROOT / "reports" / "qwen2_synth_preview"
FONT = Path("C:/Windows/Fonts/ARIALNB.TTF")
FONT_FALLBACKS = [Path("C:/Windows/Fonts/arialbd.ttf"),
                  Path("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf")]
SEED = 20261225
UPSCALE = 4                  # figures are ~80 px; numbers are redrawn at 4x
MARGIN = 0.10                # prepare_crops.MARGIN
MARGIN_JITTER = 0.03
SIZE_RANGE = (28, 220)       # sign's long side in frame pixels, log-uniform
ROTATE = 10.0                # degrees, either way
OCCLUDE_P = 0.3
OCCLUDE_SHARE = (0.10, 0.30)
JPEG_Q = (70, 95)
MIN_COMPONENT = 0.20         # a component smaller than this share of the largest is caption text

# Only values posted on real roads (owner, 2026-12-26). QCVN 41:2024 B.27 e) names 120, 100, 90,
# 80, 60 and 50 km/h; 30, 40 and 70 are the usual values at bridges, tunnels and work zones
# (B.27 g, h; our reading). 20 and 110 are left out.
MAX_SPEEDS = (30, 40, 50, 60, 70, 80, 90, 100, 120)
# B.27a b): the night maximum is at most 80 km/h and is meant to be above a residential day limit.
NIGHT_SPEEDS = (50, 60, 70, 80)
# D.6: R.306 is used only outside residential areas, on fast roads (our reading: 50 to 100).
MIN_SPEEDS = (50, 60, 70, 80, 90, 100)
# Several numbers on one board: P.127b lanes fall from left to right by 10 or 20 (no lane below
# 50), P.127c vehicle groups fall by 0, 10 or 20 a step, not all equal (none below 40).
LANE_TOPS, LANE_FLOOR = (80, 90, 100, 120), 50
VEHICLE_TOPS, VEHICLE_FLOOR = (50, 60, 70, 80, 90, 100), 40


# ------------------------------------------------------------------ the spec
@dataclass(frozen=True)
class Slot:
    """A printed number. `box` (the cut-out's 0..1 coordinates) is where to look: the digits are
    the `ink` pixels inside it (`find`), or the whole box when `find` is False. Their bounding
    box is filled with `fill`, and the new number is drawn in `ink` at the old digits' height.
    `strike` is drawn last: "keep_red" puts the original red pixels back (R.307's line), "hatch"
    refills DP.134's white disk and draws its hatched band again."""
    box: tuple[float, float, float, float]
    fill: tuple[int, int, int]
    ink: tuple[int, int, int]
    values: tuple[int, ...]
    strike: str | None = None
    find: bool = True


@dataclass(frozen=True)
class Template:
    figure: str                        # law_db figure file
    index: int = 0                     # which sign of the figure, in reading order
    of: int = 1                        # how many signs the figure holds (checked)
    slots: tuple[Slot, ...] = ()
    order: str | None = None           # "lanes" | "vehicles": how several numbers on a board relate
    nested: bool = False               # keep components lying inside another (P.127a's disk)


WHITE, BLACK = (255, 255, 255), (20, 20, 20)
BLUE = (0, 102, 179)
RED_ON_WHITE = dict(fill=WHITE, ink=BLACK, values=MAX_SPEEDS)

# code -> template. Variant order inside family figures was read from the captions
# ("a) Biển số R.301a  b) ...") and is fixed here because captions name only the family.
SPEC: dict[str, Template] = {
    # with real crops in vlsp_train_clean
    "R.306": Template("image306.jpg", slots=(Slot((0.22, 0.20, 0.78, 0.80), BLUE, WHITE, MIN_SPEEDS),)),
    "P.110a": Template("image114.jpg"),
    "P.131b": Template("image168.jpg", 1, 3),
    "P.131c": Template("image168.jpg", 2, 3),
    "P.107": Template("image102.jpg"),
    "P.107b": Template("image106.jpg"),
    "R.403a": Template("image316.jpg", 0, 9),
    "P.127c": Template("image156.jpg", slots=(
        Slot((0.04, 0.02, 0.30, 0.25), **RED_ON_WHITE),
        Slot((0.37, 0.02, 0.63, 0.25), **RED_ON_WHITE),
        Slot((0.70, 0.02, 0.96, 0.25), **RED_ON_WHITE)), order="vehicles"),
    "DP.134": Template("image174.jpg", slots=(
        Slot((0.24, 0.28, 0.76, 0.72), WHITE, BLACK, MAX_SPEEDS, "hatch", find=False),)),
    "P.126": Template("image146.jpg"),
    "R.122": Template("image292.jpg"),
    "R.301a": Template("image294.jpg", 0, 4),
    "R.420": Template("image336.jpg"),
    "W.240": Template("image276.jpg"),
    "W.246a": Template("image288.jpg", 0, 3),
    # same family or pair, no real crop
    "R.307": Template("image308.jpg", slots=(
        Slot((0.22, 0.20, 0.78, 0.80), BLUE, WHITE, MIN_SPEEDS, "keep_red"),)),
    "R.301b": Template("image294.jpg", 1, 4),
    "R.301f": Template("image296.jpg", 1, 4),
    "R.301g": Template("image296.jpg", 2, 4),
    "R.301h": Template("image296.jpg", 3, 4),
    "R.403b": Template("image316.jpg", 1, 9),
    "P.127a": Template("image152.jpg", 1, 2, nested=True, slots=(       # the disk without its time plate
        Slot((0.25, 0.40, 0.75, 0.80), (10, 10, 10), WHITE, NIGHT_SPEEDS),)),
    "P.127b": Template("image154.jpg", slots=(
        Slot((0.04, 0.38, 0.32, 0.62), **RED_ON_WHITE),
        Slot((0.36, 0.38, 0.64, 0.62), **RED_ON_WHITE),
        Slot((0.68, 0.38, 0.96, 0.62), **RED_ON_WHITE)), order="lanes"),
    "DP.133": Template("image172.jpg"),
    "R.421": Template("image338.jpg"),
    "W.246b": Template("image288.jpg", 1, 3),
    "W.246c": Template("image288.jpg", 2, 3),
}
# Codes the proposal names but that get no synthetic image (docs/finetune/qwen_stage1_v2_plan.md).
NO_TEMPLATE = {"P.110b": "law_db B.10 has one figure (image114), the bicycle of P.110a; "
                         "P.110b's own pictogram is not in law_db"}


def figure_dir() -> Path:
    import server                      # tools/annotate_boxes/server.py
    return server.LAW_FIGURES


# ------------------------------------------------------------------ cutting a figure
def ink_mask(rgb: np.ndarray) -> np.ndarray:
    """Pixels that are not paper white: dark, or coloured."""
    r, g, b = (rgb[..., i].astype(int) for i in range(3))
    return (np.minimum(np.minimum(r, g), b) < 200) | ((np.maximum(np.maximum(r, g), b)
                                                       - np.minimum(np.minimum(r, g), b)) > 45)


def dilate(mask: np.ndarray, r: int) -> np.ndarray:
    out = mask.copy()
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            out |= np.roll(np.roll(mask, dy, 0), dx, 1)
    return out


def components(mask: np.ndarray) -> list[np.ndarray]:
    """4-connected components, as (N, 2) arrays of (y, x)."""
    h, w = mask.shape
    seen = np.zeros_like(mask, dtype=bool)
    out = []
    for y0, x0 in zip(*np.nonzero(mask)):
        if seen[y0, x0]:
            continue
        stack, pts = [(y0, x0)], []
        seen[y0, x0] = True
        while stack:
            y, x = stack.pop()
            pts.append((y, x))
            for ny, nx in ((y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1)):
                if 0 <= ny < h and 0 <= nx < w and mask[ny, nx] and not seen[ny, nx]:
                    seen[ny, nx] = True
                    stack.append((ny, nx))
        out.append(np.array(pts))
    return out


def reading_order(boxes: list[tuple[int, int, int, int]]) -> list[int]:
    """Indices of (x0, y0, x1, y1) boxes row by row, left to right. Two boxes share a row when
    their vertical spans overlap by more than half the smaller one."""
    rows: list[list[int]] = []
    for i in sorted(range(len(boxes)), key=lambda i: boxes[i][1]):
        b = boxes[i]
        for row in rows:
            r = boxes[row[0]]
            overlap = min(b[3], r[3]) - max(b[1], r[1])
            if overlap > 0.5 * min(b[3] - b[1], r[3] - r[1]):
                row.append(i)
                break
        else:
            rows.append([i])
    rows.sort(key=lambda row: min(boxes[i][1] for i in row))
    return [i for row in rows for i in sorted(row, key=lambda i: boxes[i][0])]


def convex_hull(points: np.ndarray) -> list[tuple[float, float]]:
    """Monotone chain over (x, y) points."""
    pts = sorted(set(map(tuple, points.tolist())))
    if len(pts) < 3:
        return [tuple(map(float, p)) for p in pts]

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
    lower, upper = [], []
    for p in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)
    for p in reversed(pts):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)
    return [tuple(map(float, p)) for p in lower[:-1] + upper[:-1]]


def cut_signs(fig: Image.Image, nested: bool = False) -> list[Image.Image]:
    """The figure's signs in reading order, each an RGBA image whose alpha is the convex hull of
    its component (so white inside the sign stays), upscaled UPSCALE times. Caption text is
    dropped: components with few pixels, or much thinner than the signs. A component inside
    another's box is part of that sign unless `nested`."""
    fig = fig.convert("RGB")
    big = fig.resize((fig.width * UPSCALE, fig.height * UPSCALE), Image.LANCZOS)
    rgb = np.asarray(fig)
    mask = ink_mask(rgb)
    mask[[0, -1], :] = False
    mask[:, [0, -1]] = False
    comps = components(mask)
    if not comps:
        return []
    biggest = max(len(c) for c in comps)
    comps = [c for c in comps if len(c) >= MIN_COMPONENT * biggest]
    boxes = [(int(c[:, 1].min()), int(c[:, 0].min()), int(c[:, 1].max()) + 1, int(c[:, 0].max()) + 1)
             for c in comps]
    thick = max(min(b[2] - b[0], b[3] - b[1]) for b in boxes)
    keep = [i for i, b in enumerate(boxes) if min(b[2] - b[0], b[3] - b[1]) >= 0.4 * thick
            and (nested or not any(j != i and o[0] <= b[0] and o[1] <= b[1] and o[2] >= b[2]
                                   and o[3] >= b[3] for j, o in enumerate(boxes)))]
    comps, boxes = [comps[i] for i in keep], [boxes[i] for i in keep]
    out = []
    for i in reading_order(boxes):
        c, (x0, y0, x1, y1) = comps[i], boxes[i]
        hull = convex_hull(np.stack([c[:, 1], c[:, 0]], 1))
        alpha = Image.new("L", big.size, 0)
        ImageDraw.Draw(alpha).polygon([((x + 0.5) * UPSCALE, (y + 0.5) * UPSCALE) for x, y in hull],
                                      fill=255)
        sign = big.copy()
        sign.putalpha(alpha)
        out.append(sign.crop((x0 * UPSCALE, y0 * UPSCALE, x1 * UPSCALE, y1 * UPSCALE)))
    return out


def template_image(code: str, figures: Path | None = None) -> Image.Image:
    t = SPEC[code]
    with Image.open((figures or figure_dir()) / t.figure) as fig:
        signs = cut_signs(fig, t.nested)
    if len(signs) != t.of:
        raise ValueError(f"{code}: {t.figure} cut into {len(signs)} signs, spec says {t.of}")
    return signs[t.index]


# ------------------------------------------------------------------ numbers
def font(size: int) -> ImageFont.FreeTypeFont:
    for f in [FONT, *FONT_FALLBACKS]:
        if f.is_file():
            return ImageFont.truetype(str(f), size)
    raise SystemExit("no TrueType font found for the digits")


def slot_values(t: Template, rng: random.Random) -> list[int]:
    n = len(t.slots)
    if t.order == "lanes":
        vals = [rng.choice(LANE_TOPS)]
        while len(vals) < n:
            nxt = [v for v in MAX_SPEEDS if LANE_FLOOR <= v and 10 <= vals[-1] - v <= 20]
            vals.append(rng.choice(nxt) if nxt else vals[-1])
        return vals
    if t.order == "vehicles":
        vals = [rng.choice(VEHICLE_TOPS)]
        while len(vals) < n:
            nxt = [v for v in MAX_SPEEDS if VEHICLE_FLOOR <= v and 0 <= vals[-1] - v <= 20]
            vals.append(rng.choice(nxt))
        if n > 1 and len(set(vals)) == 1:     # a board with one value for every group would be one P.127
            vals[-1] = rng.choice([v for v in MAX_SPEEDS if VEHICLE_FLOOR <= v and 10 <= vals[-2] - v <= 20])
        return vals
    return [rng.choice(s.values) for s in t.slots]


def is_ink(rgb: np.ndarray, ink: tuple[int, int, int]) -> np.ndarray:
    if sum(ink) > 600:                       # white digits
        return rgb.min(-1) > 170
    return rgb.max(-1) < 100                 # black digits (red rings are excluded: R > 100)


def digit_box(sign: Image.Image, slot: Slot) -> tuple[float, float, float, float]:
    """The old digits' bounding box in pixels."""
    w, h = sign.size
    x0, y0, x1, y1 = slot.box[0] * w, slot.box[1] * h, slot.box[2] * w, slot.box[3] * h
    if not slot.find:
        return x0, y0, x1, y1
    rgb = np.asarray(sign.convert("RGB"))[int(y0):int(y1), int(x0):int(x1)].astype(int)
    ys, xs = np.nonzero(is_ink(rgb, slot.ink))
    if len(xs) < 20:
        raise ValueError(f"no digits found in slot {slot.box}")
    return x0 + xs.min(), y0 + ys.min(), x0 + xs.max() + 1, y0 + ys.max() + 1


def sampled_fill(rgb: np.ndarray, box, slot: Slot) -> tuple[int, int, int]:
    """The colour behind the digits as printed in this figure: the median of the box's pixels
    that are neither ink nor red. `slot.fill` when too few are left."""
    x0, y0, x1, y1 = (int(v) for v in box)
    a = rgb[y0:y1, x0:x1].reshape(-1, 3).astype(int)
    red = (a[:, 0] > 150) & (a[:, 1] < 110) & (a[:, 2] < 110)
    ink = is_ink(a[None], slot.ink)[0]
    rest = a[~red & ~ink]
    if len(rest) < 30:
        return slot.fill
    return tuple(int(v) for v in np.median(rest, 0))


def fit_font(d: ImageDraw.ImageDraw, text: str, width: float, height: float):
    """The largest font whose digits are `height` tall (the old digits' height) and fit in
    `width` widened by a third, since a new number may have more digits."""
    size = int(height * 1.6)
    while size > 6:
        f = font(size)
        l, t, r, b = d.textbbox((0, 0), text, font=f)
        if b - t <= height and r - l <= width * 1.34:
            return f
        size -= 1
    return font(6)


def draw_number(sign: Image.Image, slot: Slot, value: int) -> None:
    """Replace one slot's number in place."""
    w, h = sign.size
    original = np.asarray(sign.convert("RGB")).copy()
    x0, y0, x1, y1 = digit_box(sign, slot)
    d = ImageDraw.Draw(sign)
    pad = 0.08 * (y1 - y0)
    fill = sampled_fill(original, (x0, y0, x1, y1), slot)
    if slot.strike == "hatch":
        cr = 0.40 * min(w, h)              # DP.134's inner white disk
        d.ellipse((w / 2 - cr, h / 2 - cr, w / 2 + cr, h / 2 + cr), fill=slot.fill + (255,))
    else:
        d.rectangle((x0 - pad, y0 - pad, x1 + pad, y1 + pad), fill=fill + (255,))
    text = str(value)
    f = fit_font(d, text, x1 - x0, y1 - y0)
    l, t, r, b = d.textbbox((0, 0), text, font=f)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    d.text((cx - (l + r) / 2, cy - (t + b) / 2), text, font=f, fill=slot.ink + (255,))
    if slot.strike == "keep_red":
        r_, g_, b_ = (original[..., i].astype(int) for i in range(3))
        red = (r_ > 150) & (g_ < 110) & (b_ < 110)
        arr = np.asarray(sign).copy()
        arr[red, :3] = original[red]
        sign.paste(Image.fromarray(arr))
    elif slot.strike == "hatch":
        # black hatched band from upper right to lower left, inside the white disk
        n, band = 11, 0.28 * w
        for k in range(n):
            off = (k / (n - 1) - 0.5) * band
            dx, dy = off / math.sqrt(2), off / math.sqrt(2)
            a = (w / 2 + cr * 0.72 + dx, h / 2 - cr * 0.72 + dy)
            b2 = (w / 2 - cr * 0.72 + dx, h / 2 + cr * 0.72 + dy)
            d.line((a, b2), fill=BLACK + (255,), width=max(1, int(0.012 * w)))


def numbered(code: str, sign: Image.Image, rng: random.Random) -> tuple[Image.Image, list[int]]:
    t = SPEC.get(code)                    # codes outside SPEC (OTHER figures) keep their printed numbers
    if t is None or not t.slots:
        return sign, []
    sign = sign.copy()
    alpha = sign.getchannel("A")
    vals = slot_values(t, rng)
    for s, v in zip(t.slots, vals):
        draw_number(sign, s, v)
    sign.putalpha(alpha)                  # drawing never widens the sign's outline
    return sign, vals


# ------------------------------------------------------------------ backgrounds
def split_frames(split: str, index: Path | None = None) -> list[dict]:
    """Roboflow frames of one split ("train" for training images, "dev" only for the synthetic
    dev set): {image, split, size, boxes, ...}."""
    if split not in ("train", "dev"):
        raise ValueError(split)
    rows = []
    with open(index or YOLO_DIR / "index.jsonl", encoding="utf-8") as fh:
        for line in fh:
            r = json.loads(line)
            if r["split"] == split and r["kind"] == "frame":
                rows.append(r)
    if any(r["split"] != split for r in rows):
        raise AssertionError(f"a frame outside {split} reached the backgrounds")
    return rows


def train_frames(index: Path | None = None) -> list[dict]:
    """Roboflow TRAIN frames (never dev)."""
    return split_frames("train", index)


def free_spot(rng: random.Random, size: tuple[int, int], frame: tuple[int, int],
              boxes: list, tries: int = 40) -> tuple[int, int] | None:
    """Top-left corner for a sign of `size` whose margin box stays inside the frame and clear of
    every labelled sign. Biased to the upper two thirds, where signs and sky are."""
    sw, sh = size
    fw, fh = frame
    pad = int(max(sw, sh) * (MARGIN + MARGIN_JITTER)) + 2
    if sw + 2 * pad >= fw or sh + 2 * pad >= fh:
        return None
    for _ in range(tries):
        x = rng.randint(pad, fw - sw - pad)
        y = int(pad + (fh - sh - 2 * pad) * rng.random() ** 1.6)
        if all(x + sw + pad < b[0] or x - pad > b[2] or y + sh + pad < b[1] or y - pad > b[3]
               for b in boxes):
            return x, y
    return None


# ------------------------------------------------------------------ one sample
@dataclass
class Sample:
    code: str
    k: int
    image: Image.Image
    background: str
    values: list[int]
    params: dict = field(default_factory=dict)


def transform(sign: Image.Image, rng: random.Random, long_side: int) -> tuple[Image.Image, dict]:
    """Size, aspect squash, shear, rotation, light. Never a flip."""
    p = {}
    squash = rng.uniform(0.80, 1.0)
    p["squash"] = round(squash, 3)
    w, h = sign.size
    s = long_side / max(w, h)
    if rng.random() < 0.5:
        nw, nh = w * s * squash, h * s
    else:
        nw, nh = w * s, h * s * squash
    img = sign.resize((max(4, round(nw)), max(4, round(nh))), Image.LANCZOS)
    shear = rng.uniform(-0.12, 0.12)
    p["shear"] = round(shear, 3)
    W, H = img.size
    extra = int(abs(shear) * H) + 1
    img = img.transform((W + extra, H), Image.AFFINE,
                        (1, shear, -extra if shear > 0 else 0, 0, 1, 0), Image.BICUBIC)
    angle = rng.uniform(-ROTATE, ROTATE)
    p["angle"] = round(angle, 2)
    img = img.rotate(angle, Image.BICUBIC, expand=True)
    rgb, a = img.convert("RGB"), img.getchannel("A")
    b, c, sat = rng.uniform(0.55, 1.3), rng.uniform(0.7, 1.25), rng.uniform(0.6, 1.25)
    p.update(brightness=round(b, 3), contrast=round(c, 3), saturation=round(sat, 3))
    rgb = ImageEnhance.Color(ImageEnhance.Contrast(ImageEnhance.Brightness(rgb).enhance(b)).enhance(c)).enhance(sat)
    if rng.random() < 0.4:                 # uneven light: a gradient across the sign
        g = np.linspace(rng.uniform(0.7, 1.0), rng.uniform(1.0, 1.2), rgb.width)
        if rng.random() < 0.5:
            g = g[::-1]
        arr = np.clip(np.asarray(rgb).astype(float) * g[None, :, None], 0, 255).astype(np.uint8)
        rgb = Image.fromarray(arr)
        p["gradient"] = True
    a = a.filter(ImageFilter.GaussianBlur(0.6))        # soft edge, as in a photo
    img = rgb.convert("RGBA")
    img.putalpha(a)
    return img, p


def occlude(crop: Image.Image, box: tuple[int, int, int, int], patch: Image.Image,
            rng: random.Random) -> float:
    """Cover 10-30% of the sign with a piece of another frame, from one side (a pole, a branch,
    another sign). Returns the covered share of the sign box."""
    x0, y0, x1, y1 = box
    bw, bh = x1 - x0, y1 - y0
    share = rng.uniform(*OCCLUDE_SHARE)
    side = rng.choice("lrtb")
    if side in "lr":
        cw = max(1, int(bw * share))
        rect = (x0, y0, x0 + cw, y1) if side == "l" else (x1 - cw, y0, x1, y1)
    else:
        ch = max(1, int(bh * share))
        rect = (x0, y0, x1, y0 + ch) if side == "t" else (x0, y1 - ch, x1, y1)
    rw, rh = rect[2] - rect[0], rect[3] - rect[1]
    piece = patch.resize((max(1, rw), max(1, rh)))
    crop.paste(piece, rect[:2])
    return round(share, 3)


def make_sample(code: str, k: int, template: Image.Image, frames: list[dict],
                seed: int = SEED, yolo_dir: Path | None = None) -> Sample:
    rng = random.Random(f"{seed}:{code}:{k}")
    yolo_dir = yolo_dir or YOLO_DIR
    sign, values = numbered(code, template, rng)
    lo, hi = SIZE_RANGE
    long_side = int(round(math.exp(rng.uniform(math.log(lo), math.log(hi)))))
    sign, p = transform(sign, rng, long_side)
    p["long_side"] = long_side
    p["values"] = values
    for _ in range(30):
        fr = rng.choice(frames)
        spot = free_spot(rng, sign.size, tuple(fr["size"]), fr["boxes"])
        if spot:
            break
    else:
        raise RuntimeError(f"{code}#{k}: no free spot in 30 frames")
    with Image.open(yolo_dir / fr["image"]) as im:
        frame = im.convert("RGB")
    x, y = spot
    frame.paste(sign, (x, y), sign)
    bx = (x, y, x + sign.width, y + sign.height)
    m = MARGIN + rng.uniform(-MARGIN_JITTER, MARGIN_JITTER)
    mx, my = sign.width * m, sign.height * m
    ox, oy = rng.uniform(-0.03, 0.03) * sign.width, rng.uniform(-0.03, 0.03) * sign.height
    cb = (max(0, int(x - mx + ox)), max(0, int(y - my + oy)),
          min(frame.width, int(math.ceil(bx[2] + mx + ox))), min(frame.height, int(math.ceil(bx[3] + my + oy))))
    crop = frame.crop(cb)
    p["margin"] = round(m, 3)
    if rng.random() < OCCLUDE_P:
        pf = rng.choice(frames)
        with Image.open(yolo_dir / pf["image"]) as im:
            px, py = rng.randint(0, im.width - 64), rng.randint(0, im.height - 64)
            patch = im.convert("RGB").crop((px, py, px + 64, py + 64))
        p["occluded"] = occlude(crop, (bx[0] - cb[0], bx[1] - cb[1], bx[2] - cb[0], bx[3] - cb[1]),
                                patch, rng)
    # blur in pixels of the 256-px image Qwen sees, mapped back to the crop's size
    blur = min(2.0, rng.choice([0, 0, 0, 0.5, 0.8, 1.2]) * max(1.0, crop.width / 256) ** 0.5)
    if blur:
        crop = crop.filter(ImageFilter.GaussianBlur(blur))
    p["blur"] = round(blur, 2)
    if rng.random() < 0.5:
        sigma = rng.uniform(2, 8)
        arr = np.asarray(crop).astype(float)
        nrng = np.random.default_rng(rng.randrange(2 ** 32))
        crop = Image.fromarray(np.clip(arr + nrng.normal(0, sigma, arr.shape), 0, 255).astype(np.uint8))
        p["noise"] = round(sigma, 2)
    q = rng.randint(*JPEG_Q)
    buf = io.BytesIO()
    crop.save(buf, "JPEG", quality=q)
    p["jpeg"] = q
    buf.seek(0)
    out = Image.open(buf)
    out.load()
    return Sample(code, k, out, fr["image"], values, p)


# ------------------------------------------------------------------ preview page
def real_counts() -> dict[str, int]:
    """Sign boxes in vlsp_train_clean pass 1 per code with both sides >= 32 px (labels only;
    plates are nested under their sign, so they are not counted)."""
    import server
    out: dict[str, int] = {}
    path = server.SETS["vlsp_train_clean"][1] / "boxes.jsonl"
    if not path.is_file():
        return out
    for rec in server.latest(path).values():
        for b in rec.get("boxes") or []:
            x0, y0, x1, y1 = b["box"]
            if min(x1 - x0, y1 - y0) >= 32 and b.get("code"):
                out[b["code"]] = out.get(b["code"], 0) + 1
    return out


def b64png(im: Image.Image, fmt: str = "PNG") -> str:
    import base64
    buf = io.BytesIO()
    im.save(buf, fmt)
    return f"data:image/{fmt.lower()};base64," + base64.b64encode(buf.getvalue()).decode()


def show_slots(code: str, tpl: Image.Image) -> Image.Image:
    im = Image.new("RGB", tpl.size, (200, 200, 200))
    im.paste(tpl, (0, 0), tpl)
    d = ImageDraw.Draw(im)
    for s in SPEC[code].slots:
        w, h = im.size
        d.rectangle((s.box[0] * w, s.box[1] * h, s.box[2] * w, s.box[3] * h), outline=(255, 0, 255), width=3)
    im.thumbnail((180, 180))
    return im


def preview(n: int = 10, seed: int = SEED, out_dir: Path | None = None) -> Path:
    out_dir = out_dir or PREVIEW_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    frames = train_frames()
    real = real_counts()
    rows, manifest = [], []
    for code in SPEC:
        tpl = template_image(code)
        tiles = []
        for k in range(n):
            s = make_sample(code, k, tpl, frames, seed)
            name = f"{code}_{k:02d}.jpg"
            s.image.save(out_dir / name, quality=95)
            manifest.append({"code": code, "k": k, "file": name, "background": s.background,
                             "params": s.params})
            vals = "/".join(map(str, s.values))
            tiles.append(f'<figure><img src="{html.escape(name)}" style="height:{min(160, max(64, s.image.height))}px">'
                         f'<figcaption>#{k} {s.image.width}×{s.image.height}'
                         f'{" · " + vals if vals else ""}{" · che" if "occluded" in s.params else ""}</figcaption></figure>')
        t = SPEC[code]
        rows.append(f'<section><h2>{html.escape(code)} <small>hình {html.escape(t.figure)} · biển {t.index + 1}/{t.of}'
                    f' · khung thật ≥32px: {real.get(code, 0)}</small></h2>'
                    f'<div class="row"><figure class="tpl"><img src="{b64png(show_slots(code, tpl))}">'
                    f'<figcaption>mẫu cắt{" · ô số (tím)" if t.slots else ""}</figcaption></figure>{"".join(tiles)}</div></section>')
    skipped = "".join(f"<li><b>{html.escape(c)}</b>: {html.escape(w)}</li>" for c, w in NO_TEMPLATE.items())
    page = f"""<!DOCTYPE html><html lang="vi"><meta charset="utf-8"><title>Qwen lần 2: ảnh tổng hợp (xem thử)</title>
<style>body{{font:14px system-ui;margin:16px;background:#f4f4f4}}h2{{font-size:16px;margin:18px 0 6px}}small{{color:#555;font-weight:normal}}
.row{{display:flex;flex-wrap:wrap;gap:6px;align-items:flex-end}}figure{{margin:0;background:#fff;padding:4px;border:1px solid #ddd}}
figure.tpl{{background:#eef}}figcaption{{font-size:11px;color:#444}}img{{display:block}}</style>
<h1>Qwen lần 2: ảnh tổng hợp, {n} ảnh mỗi mã (seed {seed})</h1>
<p>Nền: khung hình Roboflow phần TRAIN. Hình biển: law_db (ngoại lệ owner 2026-12-23). Không lật ngang.
Số trên biển được thay ngẫu nhiên (in dưới ảnh). Ảnh là vùng cắt quanh biển với lề {MARGIN}±{MARGIN_JITTER}, cỡ thật (Qwen tự phóng lên 256).
Trang này chỉ để duyệt; chưa sinh hàng loạt.</p>
<p>Không sinh: <ul>{skipped}</ul></p>
{"".join(rows)}</html>"""
    (out_dir / "index.html").write_text(page, encoding="utf-8")
    (out_dir / "manifest.json").write_text(json.dumps({"seed": seed, "n": n, "samples": manifest},
                                                      ensure_ascii=False, indent=1), encoding="utf-8")
    return out_dir / "index.html"


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["templates", "preview"])
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--seed", type=int, default=SEED)
    a = ap.parse_args(argv)
    if a.command == "templates":
        PREVIEW_DIR.mkdir(parents=True, exist_ok=True)
        for code in SPEC:
            show_slots(code, template_image(code)).save(PREVIEW_DIR / f"tpl_{code}.png")
        print(f"{len(SPEC)} templates -> {PREVIEW_DIR}")
    else:
        print(preview(a.n, a.seed))


if __name__ == "__main__":
    main()
