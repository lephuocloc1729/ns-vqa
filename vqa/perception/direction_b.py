"""Direction B's scene assembly (committee, 2026-12-20): code, not a model, builds the scene.

For each box the detector found there are two model replies:
- the sign-code model's label: one catalog code, OTHER, or nothing parsed;
- the base model's reading of a wider crop (`prompts/direction_b/<version>/`): a JSON object
  with what is printed (value, auxiliary plates, lane rows, a guide board's lines) and the
  sign's look (shape, border, background).

`assemble` turns them into the scene reply format of `vqa/perception/wire.py`, converted in
its final mode, then adds the guide boards with `vqa/perception/guide.py` as the guide call
does. The rules:

- OTHER or no parsed label is UNKNOWN (the engine's unreadable-sign handling then applies).
- A reading that is not one JSON object is left out entirely: the sign keeps its code and
  nothing else; nothing is guessed. A field that fails validation is dropped by wire.py.
- The look of a sign with a catalog code is the catalog's own (`visual`); the read look is used
  only for UNKNOWN signs, where the engine needs it to tell which claims the sign may bear on.
- A number is kept only for a code whose catalog effect takes one (a value condition or a
  max / min speed); its unit is the read unit, else the catalog's.
- Lane rows are kept only for a code with a lane effect (lane board, reserved lane, lane
  directions); a guide board's lines only when the code is an I / IE board or the reading
  says `guide_board`.
- `rank` (top to bottom within a column of boxes) and `side` (left or right third of the
  photo) come from the boxes.
- **Boards outside the code list (owner, 2026-12-31; rule fixed before any Test 3 result).** Lane
  boards (R.411, R.412, R.415) and most guide boards (I., IE.) are not among the code model's
  codes, so it answers OTHER. For an OTHER box the reading decides, and only when its content is
  valid; otherwise the sign stays a bare UNKNOWN:
  - **lane board:** the reading says `lane_board`, the shape is a rectangle or square on a blue
    background, and it gives at least 2 valid lane rows numbered 1..n. Rows with directions only
    make it R.411 (lane directions); rows with any vehicles or speed make it R.415a (lanes by
    vehicle). The rows are kept.
  - **guide board:** the reading says `guide_board`, the shape is a rectangle or square on a blue
    (I.) or green (IE.) background, and the board has at least one readable line, route, speed
    or other text (`guide.to_boards`). The board goes into `guide_boards`; the sign stays UNKNOWN
    with the read look (no single code names it), so the engine counts it as a read board, not an
    unread sign. The family (I or IE) is recorded in `Assembled.boards`; it sets nothing else.

- **The reading adapter (owner, 2026-12-31).** A box may also carry `read_ft`: the reply of the short
  reading LoRA (`prompts/direction_b/read_ft_v1/`, value and plates only, given the box's code). It is used
  for a box whose code is a catalog code that is neither a guide board (I., IE.) nor a lane code: value,
  unit and plates come from it alone (a reply that is not JSON leaves them out, with no fall back to the
  base reading). OTHER, no label, guide boards and lane boards keep the base model's reading. Without
  `read_ft` nothing changes.

- **Perception profiles (owner, 2026-12-31, after the train_dev error analysis; no training).** `b1` is
  everything above, unchanged. `b2` adds two rules:
  - a YOLO box whose short side is under MIN_SIDE_B2 = 18 px is dropped before the code step
    (`keep_box`). Chosen as the largest threshold that loses at most 2% of the right boxes on both
    Roboflow dev and vlsp_train_clean (not on train_dev). The price: a small sign far away, a prohibitory
    one included, can be lost;
  - an OTHER box taken as a guide board records its family (`Sign.board_family`, I or IE). The engine
    uses it only to answer "which group" (biển chỉ dẫn); no code is named, no road type is set, and
    what is allowed or forbidden stays unknown as before.
  A reading that is not JSON is still left out (both profiles).

Nothing here decides what is allowed, and nothing reads a label, a cache or a dataset file.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

from vqa.kb import Catalog, load_catalog
from vqa.perception import guide, wire
from vqa.schemas import SceneGraph

VERSION = "read_v1"
PROMPT_DIR = Path(__file__).resolve().parents[2] / "prompts" / "direction_b" / VERSION
OTHER = "OTHER"
UNKNOWN = "UNKNOWN"
READ_KINDS = ("sign", "guide_board", "lane_board", "none")
READ_FT_VERSION = "read_ft_v1"
READ_FT_FIELDS = ("value", "unit", "plates")
COLUMN_OVERLAP = 0.5        # two boxes share a column when their x-ranges overlap by half the narrower
MIN_SIDE_B2 = 18            # px, profile b2: boxes with a shorter short side are dropped before the code step
PROFILES = {"b1": {"min_side": None, "board_family": False},
            "b2": {"min_side": MIN_SIDE_B2, "board_family": True}}
DEFAULT_PROFILE = "b1"
# Where a scene's auxiliary plates come from (owner, 2027-01-01: "adapter" for the package given to the other group).
# all: every reply's plates (b1 and b2 as they were); adapter: only the reading adapter's (read_ft) plates; the boxes
# the base model reads (OTHER, guide boards, lane boards, and every box when no read_ft reply is given) keep their text,
# directions and lanes but no plate; none: no plate at all. Plates are removed from the reply before the sign is built.
PLATES_SOURCES = ("all", "adapter", "none")


def keep_box(box: list[float], profile: str = DEFAULT_PROFILE) -> bool:
    """Whether a detector box goes on to the code step under `profile`."""
    m = PROFILES[profile]["min_side"]
    return m is None or min(box[2] - box[0], box[3] - box[1]) >= m


@lru_cache(maxsize=None)
def read_prompt(version: str = VERSION) -> str:
    """The reading question: the spec, then the format examples (none from a dataset photo)."""
    d = PROMPT_DIR.parent / version
    spec = (d / "spec.md").read_text(encoding="utf-8").strip()
    rows = [json.loads(l) for l in (d / "examples.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    ex = "\n".join(json.dumps(r["output"], ensure_ascii=False) for r in rows)
    return f"{spec}\n\n# Examples (format only, not from any photo)\n\n{ex}\n"


def prompt_sha256(version: str = VERSION) -> str:
    return hashlib.sha256(read_prompt(version).encode("utf-8")).hexdigest()


# ---------------------------------------------------------------- the reading reply
def parse_read(text: Any) -> dict | None:
    """The first JSON object in the reply (thinking and code fences removed), or None."""
    if not isinstance(text, str):
        return None
    t = re.sub(r"(?s)<think>.*?</think>", "", text).split("</think>")[-1]
    t = re.sub(r"```(?:json)?", "", t)
    start = t.find("{")
    if start < 0:
        return None
    try:
        obj, _ = json.JSONDecoder().raw_decode(t[start:])
    except json.JSONDecodeError:
        return None
    return obj if isinstance(obj, dict) else None


def _number(v: Any) -> float | None:
    if isinstance(v, bool):
        return None
    if isinstance(v, (int, float)):
        return float(v)
    if isinstance(v, str) and re.fullmatch(r"\s*\d+(?:[.,]\d+)?\s*", v):
        return float(v.replace(",", "."))
    return None


def takes_value(code: str, catalog: Catalog) -> bool:
    if not catalog.has(code):
        return False
    e = catalog.get(code).effect
    return bool(e.value or e.max_speed or e.min_speed)


def value_unit(code: str, catalog: Catalog) -> str | None:
    e = catalog.get(code).effect
    if e.value:
        return e.value.unit
    return "km/h" if (e.max_speed or e.min_speed) else None


def has_lane_rows(code: str, catalog: Catalog) -> bool:
    if not catalog.has(code):
        return False
    row = catalog.get(code)
    return bool(row.effect.lane_board or row.effect.lane_reserved) or row.key == "lane_directions"


def is_board_code(code: str) -> bool:
    return code.startswith(guide.BOARD_CODES)


def known_code(code_label: Any, catalog: Catalog) -> str | None:
    label = code_label.strip() if isinstance(code_label, str) else ""
    if label in ("", OTHER, UNKNOWN):
        return None
    known, _ = wire.resolve_code(label, catalog)
    return known if known and known != UNKNOWN else None


def uses_read_ft(code_label: Any, catalog: Catalog) -> bool:
    """A box read by the reading adapter: a catalog code, not a guide board, not a lane code."""
    known = known_code(code_label, catalog)
    return bool(known) and not is_board_code(known) and not has_lane_rows(known, catalog)


@lru_cache(maxsize=None)
def read_ft_prompt_template(version: str = READ_FT_VERSION) -> str:
    return (PROMPT_DIR.parent / version / "spec.md").read_text(encoding="utf-8")


def read_ft_prompt(code: str, catalog: Catalog, version: str = READ_FT_VERSION) -> str:
    """The reading adapter's question for one box (finetune/read_ft_data.prompt_for)."""
    name = catalog.get(code).name_vi if code and catalog.has(code) else "không có trong danh sách mã"
    return read_ft_prompt_template(version).format(code=code or OTHER, name=name)


# ---------------------------------------------------------------- geometry
def ranks(boxes: list[list[float]]) -> list[int]:
    """1 = top: boxes whose x-ranges overlap by COLUMN_OVERLAP of the narrower one share a column."""
    n = len(boxes)
    parent = list(range(n))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in range(n):
        for j in range(i + 1, n):
            a, b = boxes[i], boxes[j]
            ov = min(a[2], b[2]) - max(a[0], b[0])
            if ov > COLUMN_OVERLAP * min(a[2] - a[0], b[2] - b[0]):
                parent[find(i)] = find(j)
    out = [0] * n
    cols: dict[int, list[int]] = {}
    for i in range(n):
        cols.setdefault(find(i), []).append(i)
    for members in cols.values():
        for r, i in enumerate(sorted(members, key=lambda i: (boxes[i][1], boxes[i][0])), 1):
            out[i] = r
    return out


def side(box: list[float], width: float) -> str:
    cx = (box[0] + box[2]) / 2
    return "left" if cx < width / 3 else ("right" if cx > 2 * width / 3 else "unknown")


# ---------------------------------------------------------------- assembly
@dataclass
class Assembled:
    scene: SceneGraph | None
    dropped: list[str] = field(default_factory=list)        # wire.py: parts left out
    raw_codes: dict[str, str] = field(default_factory=dict)  # wire.py: invalid codes as read
    unread: list[str] = field(default_factory=list)          # box ids whose reading was not JSON
    issues: list[str] = field(default_factory=list)          # guide boards: what was dropped
    errors: list[str] = field(default_factory=list)
    boards: list[dict] = field(default_factory=list)          # OTHER boxes taken as boards: {id, as, family|code}


LANE_DIRECTION_CODE = "R.411"
LANE_BOARD_CODE = "R.415a"
BOARD_SHAPES = ("rectangle", "square")
GUIDE_FAMILY = {"blue": "I", "green": "IE"}


def lane_rows(read: dict) -> list[dict] | None:
    """The reading's lane rows if they validate as LaneSpec and are numbered 1..n with n >= 2, else None."""
    from pydantic import ValidationError
    from vqa.schemas import LaneSpec
    rows = read.get("lanes")
    if not isinstance(rows, list) or len(rows) < 2:
        return None
    out = []
    for r in rows:
        if not isinstance(r, dict):
            return None
        r = {**r, "vehicles": wire._vehicles(r.get("vehicles", []))}
        try:
            LaneSpec.model_validate(r)
        except ValidationError:
            return None
        out.append(r)
    lanes = sorted(int(LaneSpec.model_validate(r).lane) for r in out)
    return out if lanes == list(range(1, len(out) + 1)) else None


def other_board(read: dict | None) -> tuple[str, Any] | None:
    """For an OTHER box: ("lane", (code, rows)) or ("guide", (family, board)) by the fixed rule, else None."""
    if read is None or read.get("shape") not in BOARD_SHAPES:
        return None
    bg = read.get("background")
    if read.get("kind") == "lane_board" and bg == "blue" and (rows := lane_rows(read)) is not None:
        lr = [r for r in rows]
        has_vs = any(r.get("vehicles") or r.get("max_speed") is not None or r.get("min_speed") is not None for r in lr)
        if has_vs:
            return "lane", (LANE_BOARD_CODE, lr)
        if all(r.get("directions") for r in lr):
            return "lane", (LANE_DIRECTION_CODE, lr)
        return None
    if read.get("kind") == "guide_board" and bg in GUIDE_FAMILY and isinstance(read.get("board"), dict):
        parsed, _ = guide.to_boards({"boards": [read["board"]]})
        if parsed:
            return "guide", (GUIDE_FAMILY[bg], read["board"])
    return None


def sign_entry(code_label: Any, read: dict | None, box: list[float], rank: int, side_: str,
               catalog: Catalog, taken: dict | None = None, board_family: bool = False) -> tuple[dict, dict | None]:
    """One wire.py sign and the guide board it carries (or None). `taken` receives how an OTHER
    box was taken as a board, if it was."""
    label = code_label.strip() if isinstance(code_label, str) else ""
    code = UNKNOWN if label in ("", OTHER, UNKNOWN) else label
    known, _ = wire.resolve_code(code, catalog)
    known = known if known and known != UNKNOWN else None
    if not known and (ob := other_board(read)) is not None:
        what, (tag, content) = ob
        if what == "lane":
            s = {"code": tag, "box": [int(round(v)) for v in box], "rank": rank, "side": side_, "lanes": content}
            v = catalog.get(tag).visual
            s.update(shape=v.shape, border=v.border, background=v.background)
            if isinstance(read.get("plates"), list):
                s["plates"] = [p for p in read["plates"] if isinstance(p, dict)]
            if taken is not None:
                taken.update({"as": "lane_board", "code": tag})
            return s, None
        s = {"code": UNKNOWN, "box": [int(round(v)) for v in box], "rank": rank, "side": side_,
             "shape": read["shape"], "background": read["background"]}
        if isinstance(read.get("border"), str):
            s["border"] = read["border"]
        if board_family:
            s["board_family"] = tag
        if taken is not None:
            taken.update({"as": "guide_board", "family": tag})
        return s, content
    s: dict[str, Any] = {"code": code, "box": [int(round(v)) for v in box], "rank": rank, "side": side_}
    if known:
        v = catalog.get(known).visual
        s.update(shape=v.shape, border=v.border, background=v.background)
    board = None
    if read is None:
        return s, None
    if not known:
        for k in ("shape", "border", "background"):
            if isinstance(read.get(k), str):
                s[k] = read[k]
    if known and takes_value(known, catalog):
        num = _number(read.get("value"))
        if num is not None:
            s["value"] = num
            unit = read.get("unit") if isinstance(read.get("unit"), str) else None
            s["unit"] = unit or value_unit(known, catalog)
    if isinstance(read.get("plates"), list):
        s["plates"] = [p for p in read["plates"] if isinstance(p, dict)]
    if known and has_lane_rows(known, catalog) and isinstance(read.get("lanes"), list):
        s["lanes"] = [r for r in read["lanes"] if isinstance(r, dict)]
    if isinstance(read.get("board"), dict) and known and (is_board_code(known) or read.get("kind") == "guide_board"):
        board = read["board"]
    return s, board


def assemble(scene_id: str, items: list[dict], image_size: tuple[int, int],
             catalog: Catalog | None = None, profile: str = DEFAULT_PROFILE, plates_source: str = "all") -> Assembled:
    """items: [{"id", "box": [x0, y0, x1, y1], "code": the code model's label, "read": the reading
    reply's text, optionally "read_ft": the reading adapter's reply}] for one image. Returns the scene
    (schema 1.3 when a guide board was read)."""
    catalog = catalog or load_catalog()
    prof = PROFILES[profile]
    if plates_source not in PLATES_SOURCES:
        raise ValueError(f"plates_source {plates_source!r} is not one of {PLATES_SOURCES}")
    items = [it for it in items if keep_box(list(map(float, it["box"])), profile)]
    boxes = [list(map(float, it["box"])) for it in items]
    rk = ranks(boxes)
    signs, boards, unread, taken_all = [], [], [], []
    for it, b, r in zip(items, boxes, rk):
        ft = "read_ft" in it and uses_read_ft(it.get("code"), catalog)
        src = it.get("read_ft") if ft else it.get("read")
        read = parse_read(src)
        if src is not None and read is None:
            unread.append(it["id"])
        if ft and read is not None:
            read = {k: read[k] for k in READ_FT_FIELDS if k in read}
        if read is not None and (plates_source == "none" or (plates_source == "adapter" and not ft)):
            read = {k: v for k, v in read.items() if k != "plates"}
        taken: dict = {}
        s, board = sign_entry(it.get("code"), read, b, r, side(b, image_size[0]), catalog, taken,
                              board_family=prof["board_family"])
        if taken:
            taken_all.append({"id": it["id"], **taken})
        signs.append(s)
        if board is not None:
            boards.append(board)
    res = wire.to_scene({"signs": signs}, scene_id, final=True, catalog=catalog)
    if res.scene is None:
        return Assembled(None, res.dropped, res.raw_codes, unread, [], res.errors, taken_all)
    parsed, issues = guide.to_boards({"boards": boards}) if boards else ([], [])
    scene = guide.apply(res.scene, parsed)
    return Assembled(scene, res.dropped, res.raw_codes, unread, issues, [], taken_all)
