"""System B's sign perception: a YOLO26 detector turned into our SceneGraph
(docs/plans/committee-review-3.md, part 2).

    detector = YoloDetector()                     # checks the weights against the manifest
    result = perceive("photo.jpg", detector)      # YoloScene: .scene, .records, .pending
    scene = result.scene

One Sign per detection, with its code (vqa.perception.yolo_classes), its box on
the original image (`position.box`), a confidence level (high >= 0.8, medium >=
0.5, low below) and, for catalog codes, the catalog row's look. Signs are
numbered top-down, then left to right; `rank_top_down` is that order over the
whole image (the detector knows no poles).

YOLO gives no plates, text, lanes or guide boards, and no number on speed signs.
Those classes stay UNKNOWN (unreadable) until a `SignReader` reads them: that is
the hook for System B's local vision model. Without a reader the engine's
unreadable-sign handling applies to them.

Weights: the checkpoint is a gitignored file under models/. The committed
manifest (models/yolo26m_vtsdb100.yaml) pins its sha256 and class list, and the
detector refuses any other file. `VQA_YOLO_WEIGHTS` points to another copy of the
same file. Ultralytics is an optional extra (`.[yolo]`), imported only when a
detector is built.

Inference reads the image and the weights only: no stored scenes, no other images.
"""

from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Protocol

import yaml

from vqa.kb import Catalog, load_catalog
from vqa.perception.yolo_classes import CLASSES, Look, YoloClass, normalize_label
from vqa.schemas import Colour, Confidence, Plate, Position, SceneGraph, Shape, Sign

ROOT = Path(__file__).resolve().parents[2]
MANIFEST_PATH = ROOT / "models" / "yolo26m_vtsdb100.yaml"
SOURCE = "yolo26m_vtsdb100"


# --------------------------------------------------------------------------- detections

@dataclass(frozen=True)
class Detection:
    """One detector box, in pixels on the original image."""

    label: str
    score: float
    box: tuple[float, float, float, float]   # x0, y0, x1, y1
    class_id: int | None = None


def confidence_level(score: float) -> Confidence:
    if score >= 0.8:
        return Confidence.high
    if score >= 0.5:
        return Confidence.medium
    return Confidence.low


# --------------------------------------------------------------------------- the reader hook

Need = Literal["value", "code"]


@dataclass(frozen=True)
class Reading:
    """What a reader read on one sign's crop. `code` must be a catalog code (for
    need="code"); `value` is the number on the sign (for need="value", and for a
    code whose rule needs one)."""

    code: str | None = None
    value: float | None = None
    unit: str | None = None
    confidence: Confidence = Confidence.medium


@dataclass(frozen=True)
class TextReading:
    """What reader v2 read in one sign's crop (B-YOLO, docs/plans/committee-review-3.md part 5): the
    number on the sign and the plates below it. Never a code: YOLO's class is the sign's code."""

    value: float | None = None
    plates: tuple[Plate, ...] = ()
    confidence: Confidence = Confidence.medium
    issues: tuple[str, ...] = ()


class TextReader(Protocol):
    """Reader v2's hook: read the number on the sign `code` (when `takes_value`) and its plates,
    from the crop `box` (the sign and the space below it)."""

    def read_text(self, image: Any, box: tuple[int, int, int, int], code: str,
                  takes_value: bool) -> TextReading | None: ...


class SignReader(Protocol):
    """The hook for System B's local vision model: read one detected sign.

    Called once per detection whose class lacks the number (need="value", with
    `hint_code` the sign's code, e.g. "P.127") or the sign itself (need="code",
    `hint_code` None). `image` is the PIL image, `box` the detection's box.
    Return None when nothing can be read: the sign then stays UNKNOWN.
    """

    def read(self, image: Any, box: tuple[int, int, int, int], need: Need,
             hint_code: str | None) -> Reading | None: ...


# --------------------------------------------------------------------------- conversion

@dataclass(frozen=True)
class SignRecord:
    """How one sign of the scene came from its detection (for reports, not for the engine)."""

    sign_id: str
    label: str
    score: float
    status: str               # catalog | unmodelled | read_value | read_code | unmapped
    qcvn_code: str            # the earlier project's code for the class
    to_read: Need | None      # what a reader still has to read; None when nothing is left
    read: bool = False        # a reader filled the sign


@dataclass
class YoloScene:
    scene: SceneGraph
    records: list[SignRecord] = field(default_factory=list)

    @property
    def pending(self) -> list[SignRecord]:
        """Signs a reader has yet to read."""
        return [r for r in self.records if r.to_read]


def _look_fields(look: Look | None) -> dict:
    if look is None:
        return {}
    return {"shape": Shape(look.shape), "border": Colour(look.border), "background": Colour(look.background)}


def _catalog_look(catalog: Catalog, code: str) -> Look | None:
    v = catalog.get(code).visual
    try:
        Shape(v.shape), Colour(v.border), Colour(v.background)
    except ValueError:
        return None
    return Look(v.shape, v.border, v.background)


def _int_box(box: tuple[float, float, float, float],
             size: tuple[int, int] | None) -> tuple[int, int, int, int]:
    x0, y0, x1, y1 = (int(round(v)) for v in box)
    if size:
        w, h = size
        x0, x1 = max(0, min(w, x0)), max(0, min(w, x1))
        y0, y1 = max(0, min(h, y0)), max(0, min(h, y1))
    return x0, y0, x1, y1


def to_scene(detections: list[Detection], scene_id: str, *, image: Any = None,
             reader: SignReader | None = None, catalog: Catalog | None = None,
             text_reader: TextReader | None = None, crop_cfg: dict | None = None) -> YoloScene:
    """Detections to a SceneGraph. With a reader (and the image it reads from), the
    signs whose class lacks a number or a code are read; the rest stay UNKNOWN.

    With a text_reader instead (B-YOLO), YOLO's class is every sign's code; the text reader reads
    the number on each sign whose catalog row takes one, and the plates below it."""
    catalog = catalog or load_catalog()
    size = tuple(image.size) if image is not None and hasattr(image, "size") else None
    ordered = sorted(detections, key=lambda d: (d.box[1], d.box[0]))
    signs: list[Sign] = []
    records: list[SignRecord] = []
    for k, det in enumerate(ordered, start=1):
        sid = f"s{k}"
        box = _int_box(det.box, size)
        cls = CLASSES.get(normalize_label(det.label))
        conf = confidence_level(det.score)
        position = Position(rank_top_down=k, box=box)
        if cls is None:
            # A label the map does not know (another checkpoint): unreadable, no look.
            signs.append(Sign(id=sid, code="UNKNOWN", confidence=conf, position=position))
            records.append(SignRecord(sid, det.label, det.score, "unmapped", "", None))
            continue
        if text_reader is not None:
            region = plate_region(box, [_int_box(d.box, size) for d in ordered if d is not det], size,
                                  **(crop_cfg or {}))
            sign, to_read, was_read = _sign_text(sid, cls, conf, position, catalog, image, region, text_reader)
        else:
            sign, to_read, was_read = _sign(sid, cls, conf, position, catalog, image, box, reader)
        signs.append(sign)
        records.append(SignRecord(sid, det.label, det.score, cls.status, cls.qcvn_code, to_read, was_read))
    scene = SceneGraph(scene_id=scene_id, signs=signs)
    return YoloScene(scene, records)


def _sign(sid: str, cls: YoloClass, conf: Confidence, position: Position, catalog: Catalog,
          image: Any, box: tuple[int, int, int, int],
          reader: SignReader | None) -> tuple[Sign, Need | None, bool]:
    if cls.status == "catalog":
        if not catalog.has(cls.qcvn_code):
            raise ValueError(f"{cls.qcvn_code} is mapped as a catalog code but is not in the catalog")
        return Sign(id=sid, code=cls.qcvn_code, value=cls.value, unit=cls.unit, confidence=conf,
                    position=position, **_look_fields(_catalog_look(catalog, cls.qcvn_code))), None, False

    unreadable = Sign(id=sid, code="UNKNOWN", confidence=conf, position=position, **_look_fields(cls.look))
    if cls.status == "unmodelled":
        return unreadable, None, False

    need: Need = "value" if cls.status == "read_value" else "code"
    hint = cls.qcvn_code or None
    reading = reader.read(image, box, need, hint) if reader is not None else None
    if reading is None:
        return unreadable, need, False
    if need == "value":
        if reading.value is None:
            return unreadable, need, False
        code = cls.qcvn_code
        unit = reading.unit or cls.unit
    else:
        if not reading.code or not catalog.has(reading.code):
            return unreadable, need, False
        code, unit = reading.code, reading.unit
    look = _catalog_look(catalog, code) or cls.look
    # the detector and the reader both have to be sure: the weaker of the two
    order = [Confidence.low, Confidence.medium, Confidence.high]
    level = min(conf, reading.confidence, key=order.index)
    return Sign(id=sid, code=code, value=reading.value, unit=unit, confidence=level,
                position=position, **_look_fields(look)), None, True


# B-YOLO (reader v2): sanity ranges for a number read on a sign, by the catalog's unit
VALUE_RANGES = {"km/h": (5, 150), "t": (0.5, 100), "m": (1, 10), "seats": (4, 80)}


def takes_value(catalog: Catalog, code: str) -> tuple[bool, str | None]:
    """Whether the catalog row reads a number off the sign, and its unit."""
    e = catalog.get(code).effect
    if e.value is not None:
        return True, e.value.unit
    if e.max_speed or e.min_speed:
        return True, "km/h"
    return False, None


def plate_region(box: tuple[int, int, int, int], others: list[tuple[int, int, int, int]],
                 size: tuple[int, int] | None, *, side: float = 0.3, below: float = 1.5,
                 above: float = 0.15) -> tuple[int, int, int, int]:
    """The sign's box widened by `side` of its width on each side and extended down by `below`
    of its height, where plates are mounted. It stops above the next detected sign below that
    overlaps it horizontally, so it never takes in a second sign. Clipped to the image."""
    x0, y0, x1, y1 = box
    w, h = x1 - x0, y1 - y0
    rx0, rx1 = x0 - side * w, x1 + side * w
    ry0, ry1 = y0 - above * h, y1 + below * h
    for ox0, oy0, ox1, oy1 in others:
        if oy0 >= y1 - 0.1 * h and ox0 < rx1 and ox1 > rx0:   # a sign below, overlapping horizontally
            ry1 = min(ry1, oy0)
    out = [int(round(v)) for v in (rx0, ry0, rx1, ry1)]
    if size:
        W, H = size
        out = [max(0, min(W, out[0])), max(0, min(H, out[1])), max(0, min(W, out[2])), max(0, min(H, out[3]))]
    return tuple(out)


def _sign_text(sid: str, cls: YoloClass, conf: Confidence, position: Position, catalog: Catalog,
               image: Any, region: tuple[int, int, int, int],
               reader: TextReader) -> tuple[Sign, Need | None, bool]:
    """B-YOLO: YOLO's class is the code. Classes YOLO can't name (`other_prohibition_signs`) or whose
    effect isn't modelled stay UNKNOWN and are not read: their plates would bear on no rule."""
    unreadable = Sign(id=sid, code="UNKNOWN", confidence=conf, position=position, **_look_fields(cls.look))
    if cls.status not in ("catalog", "read_value") or not cls.qcvn_code or not catalog.has(cls.qcvn_code):
        return unreadable, None, False
    code = cls.qcvn_code
    wants, unit = takes_value(catalog, code)
    reading = reader.read_text(image, region, code, wants) if image is not None else None
    value, level = cls.value, conf
    if wants and reading is not None and reading.value is not None:
        lo, hi = VALUE_RANGES.get(unit or "", (0, float("inf")))
        if lo <= reading.value <= hi:
            value = reading.value
            order = [Confidence.low, Confidence.medium, Confidence.high]
            level = min(conf, reading.confidence, key=order.index)
    if cls.status == "read_value" and value is None:          # a speed sign with no number read
        return unreadable, "value", reading is not None
    plates = list(reading.plates) if reading is not None else []
    look = _look_fields(_catalog_look(catalog, code) or cls.look)
    try:
        sign = Sign(id=sid, code=code, value=value, unit=(unit or cls.unit) if value is not None else None,
                    confidence=level, position=position, plates=plates, **look)
    except ValueError:                                         # plates the schema refuses together
        sign = Sign(id=sid, code=code, value=value, unit=(unit or cls.unit) if value is not None else None,
                    confidence=level, position=position, **look)
    return sign, None, reading is not None


# --------------------------------------------------------------------------- the detector

def load_manifest(path: str | Path = MANIFEST_PATH) -> dict:
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def weights_path(manifest: dict) -> Path:
    env = os.environ.get("VQA_YOLO_WEIGHTS")
    return Path(env) if env else ROOT / manifest["path"]


def check_weights(path: Path, manifest: dict) -> None:
    if not path.is_file():
        raise FileNotFoundError(
            f"YOLO weights not found at {path}. Copy them as models/README.md says, "
            "or set VQA_YOLO_WEIGHTS to a copy of the same file.")
    digest = sha256_file(path)
    if digest != manifest["sha256"]:
        raise ValueError(f"YOLO weights at {path} have sha256 {digest}, "
                         f"not the manifest's {manifest['sha256']}")


class YoloDetector:
    """Runs the manifest's YOLO26 checkpoint (Ultralytics, imported lazily)."""

    def __init__(self, manifest_path: str | Path = MANIFEST_PATH, *, device: str | None = None,
                 conf: float = 0.25, imgsz: int = 640, model: Any = None) -> None:
        self.manifest = load_manifest(manifest_path)
        self.device = device or os.environ.get("VQA_YOLO_DEVICE") or None
        self.conf = conf
        self.imgsz = imgsz
        if model is None:
            path = weights_path(self.manifest)
            check_weights(path, self.manifest)
            try:
                from ultralytics import YOLO
            except ImportError as e:   # pragma: no cover - depends on the extra
                raise ImportError("System B's detector needs the yolo extra: pip install -e '.[yolo]'") from e
            model = YOLO(str(path))
        self.model = model
        names = getattr(model, "names", None)
        if names is not None:
            got = [names[i] for i in sorted(names)] if isinstance(names, dict) else list(names)
            if got != self.manifest["classes"]:
                raise ValueError("the checkpoint's class names differ from the manifest's")

    @property
    def model_id(self) -> str:
        return f"{SOURCE}@{self.manifest['sha256'][:12]}"

    def detect(self, image: Any) -> list[Detection]:
        kwargs = {"conf": self.conf, "imgsz": self.imgsz, "verbose": False}
        if self.device:
            kwargs["device"] = self.device
        results = self.model.predict(source=image, **kwargs)
        if not results:
            return []
        result = results[0]
        boxes = getattr(result, "boxes", None)
        if boxes is None:
            return []
        names = getattr(result, "names", None) or self.model.names
        out = []
        for b in boxes:
            cid = int(b.cls.item())
            out.append(Detection(label=str(names[cid]), score=float(b.conf.item()),
                                 box=tuple(float(v) for v in b.xyxy[0].tolist()), class_id=cid))
        return out


def perceive(image_path: str | Path, detector: YoloDetector, *,
             reader: SignReader | None = None, text_reader: TextReader | None = None,
             crop_cfg: dict | None = None) -> YoloScene:
    """One image to a YoloScene. The scene id is the image's sha256 prefix."""
    from PIL import Image, ImageOps

    data = Path(image_path).read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    with Image.open(image_path) as im:
        image = ImageOps.exif_transpose(im).convert("RGB")
    return to_scene(detector.detect(image), f"yolo-{digest[:12]}", image=image, reader=reader,
                    text_reader=text_reader, crop_cfg=crop_cfg)
