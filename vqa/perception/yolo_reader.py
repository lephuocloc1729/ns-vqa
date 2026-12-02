"""System B's sign reader: a local vision model reads one YOLO box
(docs/plans/committee-review-3.md, parts 2 and 3).

YoloDetector names most signs by itself. Two kinds of class need reading:
`speed_limit` / `min_speed_limit` (the number) and `other_prohibition_signs` (the
sign itself). `LocalSignReader.read` crops the box (with some margin), sends the crop
to the vision model with `prompts/yolo-reader/<version>/`, and returns a `Reading`, or
None when nothing usable came back (the sign then stays UNKNOWN, and the engine's
unreadable-sign handling applies).

The prompt is the same for every image: the spec plus, when a code is asked for, the
catalog's prohibitory codes and names. Nothing is looked up per image.

Reader v2 (`LocalTextReader`, B-YOLO; docs/plans/committee-review-3.md part 5, owner 2026-12-02):
YOLO's class is the sign's code. The reader gets one crop per sign (the sign and the space below it)
and reads only the number on the sign and the text of its plates, which become `Plate` objects here:
the reader's fields decide the plate kind, and the reader never names a code.
"""

from __future__ import annotations

import base64
import hashlib
import io
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

from vqa.kb import Catalog, load_catalog
from vqa.llm.client import LLMError
from pydantic import ValidationError

from vqa.perception.yolo import Need, Reading, TextReading, takes_value
from vqa.schemas import (CompareOp, Confidence, DayParity, Plate, PlateKind, TimeWindow, VehicleAttr,
                         VehicleClass, VehicleSpec)

VERSION = "v1"
PROMPTS = Path(__file__).resolve().parents[2] / "prompts" / "yolo-reader"

OUTPUT_SCHEMA = {
    "type": "object",
    "properties": {
        "value": {"type": ["number", "null"]},
        "code": {"type": ["string", "null"]},
        "confidence": {"type": "string", "enum": ["high", "medium", "low"]},
    },
    "required": ["value", "code", "confidence"],
    "additionalProperties": False,
}
SPEED_RANGE = (5, 150)     # km/h, as the guide-board reader accepts


@lru_cache(maxsize=4)
def config(version: str = VERSION) -> dict[str, Any]:
    return yaml.safe_load((PROMPTS / version / "config.yaml").read_text(encoding="utf-8"))


@lru_cache(maxsize=4)
def system_prompt(version: str = VERSION) -> str:
    return (PROMPTS / version / "spec.md").read_text(encoding="utf-8").strip() + "\n"


def prompt_id(version: str = VERSION) -> str:
    h = hashlib.sha256((system_prompt(version) + (PROMPTS / version / "config.yaml")
                        .read_text(encoding="utf-8")).encode("utf-8")).hexdigest()
    return f"yolo-reader/{version}@{h[:12]}"


def prohibitory_codes(catalog: Catalog) -> list[tuple[str, str]]:
    """(code, Vietnamese name) of every prohibitory row: the choices for need="code"."""
    return [(s.code, s.name_vi) for s in catalog.signs if s.category == "prohibitory"]


def crop(image: Any, box: tuple[int, int, int, int], *, padding: float, min_side: int) -> Any:
    """The box with a margin, clipped to the image, upscaled when it is tiny."""
    from PIL import Image

    x0, y0, x1, y1 = box
    pad = padding * max(x1 - x0, y1 - y0)
    w, h = image.size
    c = image.crop((max(0, int(x0 - pad)), max(0, int(y0 - pad)), min(w, int(x1 + pad)), min(h, int(y1 + pad))))
    side = min(c.size)
    if side and side < min_side:
        k = min_side / side
        c = c.resize((round(c.size[0] * k), round(c.size[1] * k)), Image.LANCZOS)
    return c


def image_block(img: Any) -> dict:
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format="JPEG", quality=90)
    return {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg",
                                        "data": base64.b64encode(buf.getvalue()).decode("ascii")}}


def to_reading(data: Any, need: Need, hint_code: str | None, catalog: Catalog) -> Reading | None:
    """The reply as a Reading, or None when it reads nothing usable."""
    if not isinstance(data, dict):
        return None
    conf = data.get("confidence")
    level = Confidence(conf) if conf in ("high", "medium", "low") else Confidence.low
    value = data.get("value")
    value = float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else None
    if need == "value":
        lo, hi = SPEED_RANGE
        if value is None or not lo <= value <= hi:
            return None
        return Reading(code=hint_code, value=value, unit="km/h", confidence=level)
    code = data.get("code")
    if not isinstance(code, str) or not catalog.has(code.strip()):
        return None
    return Reading(code=code.strip(), value=value, unit=None, confidence=level)


class LocalSignReader:
    """A SignReader backed by a vision model client (System B: a LocalLLMClient)."""

    def __init__(self, client: Any, *, version: str = VERSION, catalog: Catalog | None = None) -> None:
        self.client = client
        self.version = version
        self.catalog = catalog or load_catalog()
        self.calls = 0
        self.issues: list[str] = []

    def request_text(self, need: Need, hint_code: str | None) -> str:
        if need == "value":
            return f"Read the number on this sign ({hint_code or 'speed sign'}). Reply with the JSON object."
        choices = "\n".join(f"- {c}: {n}" for c, n in prohibitory_codes(self.catalog))
        return f"Name this prohibitory sign. Choose `code` from:\n{choices}\nReply with the JSON object."

    def read(self, image: Any, box: tuple[int, int, int, int], need: Need,
             hint_code: str | None) -> Reading | None:
        if image is None:
            return None
        cfg = config(self.version)
        c = crop(image, box, padding=cfg["crop_padding"], min_side=cfg["crop_min_side"])
        self.calls += 1
        try:
            reply = self.client.json_reply(
                system=system_prompt(self.version),
                user=[image_block(c), {"type": "text", "text": self.request_text(need, hint_code)}],
                max_tokens=cfg["max_tokens"], purpose="yolo sign reader", output_schema=OUTPUT_SCHEMA)
        except LLMError as e:
            self.issues.append(f"reader call failed ({type(e).__name__})")
            return None
        return to_reading(reply.data, need, hint_code, self.catalog)


# --------------------------------------------------------------------------- reader v2 (B-YOLO)

TEXT_VERSION = "v3"   # v2: the first reader check (2026-12-02); v3 after it
_CLASSES = [c.value for c in VehicleClass if c is not VehicleClass.every_vehicle]
TEXT_OUTPUT_SCHEMA = {
    "type": "object",
    "properties": {
        "value": {"type": ["number", "null"]},
        "plates": {"type": "array", "items": {
            "type": "object",
            "properties": {
                "text": {"type": "string"},
                "time_windows": {"type": "array", "items": {
                    "type": "object",
                    "properties": {"start": {"type": "string"}, "end": {"type": "string"}},
                    "required": ["start", "end"], "additionalProperties": False}},
                "days": {"type": ["string", "null"], "enum": ["even", "odd", None]},
                "vehicles": {"type": "array", "items": {
                    "type": "object",
                    "properties": {
                        "class": {"type": "string", "enum": _CLASSES},
                        "conditions": {"type": "array", "items": {
                            "type": "object",
                            "properties": {"attr": {"type": "string", "enum": [a.value for a in VehicleAttr]},
                                           "op": {"type": "string", "enum": [o.value for o in CompareOp]},
                                           "value": {"type": "number"}},
                            "required": ["attr", "op", "value"], "additionalProperties": False}}},
                    "required": ["class", "conditions"], "additionalProperties": False}},
                "exempt": {"type": "boolean"},
                "distance_m": {"type": ["number", "null"]},
                "local": {"type": "boolean"},
            },
            "required": ["text", "time_windows", "days", "vehicles", "exempt", "distance_m", "local"],
            "additionalProperties": False}},
        "confidence": {"type": "string", "enum": ["high", "medium", "low"]},
    },
    "required": ["value", "plates", "confidence"],
    "additionalProperties": False,
}


def to_plates(items: Any) -> tuple[list[Plate], list[str]]:
    """The reply's plates as Plate objects, and what was dropped. The kind follows the fields: a local
    plate stays one plate; an ordinary one becomes a vehicle (or exception), a time and a distance plate
    for what it states, or a text plate when it states none of them. Only the first local plate is kept."""
    plates: list[Plate] = []
    issues: list[str] = []
    if not isinstance(items, list):
        return plates, ["plates is not a list"]
    for k, it in enumerate(items, start=1):
        if not isinstance(it, dict):
            issues.append(f"plate {k}: not an object")
            continue
        text = (it.get("text") or "").strip() or None
        tws = []
        for tw in it.get("time_windows") or []:
            try:
                tws.append(TimeWindow.model_validate(tw))
            except ValidationError:
                issues.append(f"plate {k}: bad time window {tw!r}")
        days = it.get("days") if it.get("days") in ("even", "odd") else None
        vehicles = []
        for v in it.get("vehicles") or []:
            try:
                vehicles.append(VehicleSpec.model_validate(v))
            except ValidationError:
                issues.append(f"plate {k}: bad vehicle {v!r}")
        dist = it.get("distance_m")
        dist = float(dist) if isinstance(dist, (int, float)) and not isinstance(dist, bool) and dist > 0 else None
        common = {"text": text}
        if it.get("local"):
            if text is None:
                issues.append(f"plate {k}: a local plate with no text")
            elif any(p.kind == PlateKind.local for p in plates):
                issues.append(f"plate {k}: a second local plate")
            else:
                plates.append(Plate(kind=PlateKind.local, vehicles=vehicles, time_windows=tws,
                                    days=DayParity(days) if days else None, **common))
            continue
        made = []
        if vehicles:
            made.append(Plate(kind=PlateKind.exception if it.get("exempt") else PlateKind.vehicle,
                              vehicles=vehicles, **common))
        if tws or days:
            made.append(Plate(kind=PlateKind.time, time_windows=tws, days=DayParity(days) if days else None,
                              **common))
        if dist is not None:
            made.append(Plate(kind=PlateKind.distance, distance_m=dist, **common))
        if not made and text is not None:
            made.append(Plate(kind=PlateKind.text, **common))
        plates += made
    return plates, issues


def to_text_reading(data: Any) -> TextReading | None:
    """Reader v2's reply as a TextReading, or None when it isn't a reply at all."""
    if not isinstance(data, dict):
        return None
    conf = data.get("confidence")
    level = Confidence(conf) if conf in ("high", "medium", "low") else Confidence.low
    value = data.get("value")
    value = float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else None
    plates, issues = to_plates(data.get("plates", []))
    return TextReading(value=value, plates=tuple(plates), confidence=level, issues=tuple(issues))


class LocalTextReader:
    """A TextReader backed by a vision model client (B-YOLO: the 27B)."""

    def __init__(self, client: Any, *, version: str = TEXT_VERSION, catalog: Catalog | None = None) -> None:
        self.client = client
        self.version = version
        self.catalog = catalog or load_catalog()
        self.calls = 0
        self.issues: list[str] = []

    def crop_cfg(self) -> dict[str, float]:
        cfg = config(self.version)
        return {k: cfg[k] for k in ("side", "below", "above")}

    def request_text(self, code: str, wants: bool) -> str:
        name = self.catalog.get(code).name_vi
        _, unit = takes_value(self.catalog, code)
        number = (f"Read the number on the sign, in {unit}." if wants
                  else "This sign carries no number: `value` is null.")
        return (f"The sign at the top of this crop is {code} ({name}). {number} "
                "Then read every plate mounted below it. Reply with the JSON object.")

    def read_text(self, image: Any, box: tuple[int, int, int, int], code: str,
                  takes_value: bool) -> TextReading | None:
        if image is None:
            return None
        cfg = config(self.version)
        c = crop(image, box, padding=0.0, min_side=cfg["crop_min_side"])
        self.calls += 1
        try:
            reply = self.client.json_reply(
                system=system_prompt(self.version),
                user=[image_block(c), {"type": "text", "text": self.request_text(code, takes_value)}],
                max_tokens=cfg["max_tokens"], purpose="yolo text reader", output_schema=TEXT_OUTPUT_SCHEMA)
        except LLMError as e:
            self.issues.append(f"reader call failed ({type(e).__name__})")
            return None
        r = to_text_reading(reply.data)
        if r is not None:
            self.issues += list(r.issues)
        return r
