"""System B's YOLO perception adapter (vqa/perception/yolo.py, docs/plans/committee-review-3.md, part 2).

No network and no weights for the class-map and conversion tests; the smoke test at
the end runs only where the checkpoint and Ultralytics are installed.
"""

from __future__ import annotations

import hashlib
from collections import Counter
from types import SimpleNamespace

import pytest
import yaml

from vqa.kb import load_catalog
from vqa.perception import yolo
from vqa.perception.yolo import (
    Detection, Reading, YoloDetector, check_weights, confidence_level, load_manifest, to_scene,
)
from vqa.perception.yolo_classes import CLASSES, normalize_label
from vqa.reasoning.engine import Engine
from vqa.schemas import Confidence, SpeedOk, Vehicle, Verdict

MANIFEST = load_manifest()


# ---------------------------------------------------------------- the class map

def test_the_map_covers_exactly_the_checkpoints_92_classes():
    labels = [normalize_label(n) for n in MANIFEST["classes"]]
    assert len(labels) == 92 == len(set(labels))
    assert set(labels) == set(CLASSES)


def test_class_counts_by_status():
    counts = Counter(c.status for c in CLASSES.values())
    assert counts == {"catalog": 80, "unmodelled": 9, "read_value": 2, "read_code": 1}


def test_catalog_classes_resolve_in_our_catalog_and_the_others_do_not():
    cat = load_catalog()
    for label, c in CLASSES.items():
        if c.status == "catalog":
            assert cat.has(c.qcvn_code), label
        elif c.status == "unmodelled":
            # if the catalog gains one of these codes, map the class to it
            assert not cat.has(c.qcvn_code), label
            assert c.look is not None, label
        else:
            assert c.look is not None, label


def test_the_ambiguous_prohibition_class_is_never_given_a_code():
    c = CLASSES["other_prohibition_signs"]
    assert c.status == "read_code" and c.qcvn_code == ""


# ---------------------------------------------------------------- conversion

def det(label, score=0.9, box=(10, 10, 50, 50)):
    return Detection(label=label, score=score, box=box)


def test_one_sign_per_detection_numbered_top_down_with_box_and_confidence():
    r = to_scene([det("No_entry", 0.95, (100, 200, 140, 240)),
                  det("No_trucks_over_2.5T", 0.6, (100.4, 40.6, 140, 80)),
                  det("Pedestrian_crossing", 0.3, (5, 300, 40, 335))], "t")
    s1, s2, s3 = r.scene.signs
    assert [s.id for s in r.scene.signs] == ["s1", "s2", "s3"]
    assert (s1.code, s1.value, s1.unit, s1.confidence) == ("P.106b", 2.5, "t", Confidence.medium)
    assert s1.position.box == (100, 41, 140, 80) and s1.position.rank_top_down == 1
    assert (s2.code, s2.confidence) == ("P.102", Confidence.high)
    assert (s3.code, s3.confidence) == ("W.224", Confidence.low)
    # catalog rows give the look
    assert (s2.shape.value, s2.border.value, s2.background.value) == ("circle", "none", "red")
    assert r.pending == []


def test_confidence_levels():
    assert confidence_level(0.8) == Confidence.high
    assert confidence_level(0.5) == Confidence.medium
    assert confidence_level(0.49) == Confidence.low


def test_boxes_are_clipped_to_the_image():
    r = to_scene([det("No_entry", box=(-5, -3, 120, 90))], "t", image=SimpleNamespace(size=(100, 80)))
    assert r.scene.signs[0].position.box == (0, 0, 100, 80)


def test_a_code_we_do_not_have_is_unknown_with_its_visual_category():
    r = to_scene([det("No_trailers"), det("Tunnel", box=(60, 60, 90, 90))], "t")
    trailers, tunnel = r.scene.signs
    assert trailers.code == tunnel.code == "UNKNOWN"
    assert Engine.visual_category(trailers) == "red_circle"
    assert Engine.visual_category(tunnel) == "board"
    assert r.records[0].qcvn_code == "P.108" and r.records[0].to_read is None


def test_speed_and_other_prohibition_classes_wait_for_a_reader():
    r = to_scene([det("speed_limit"), det("min_speed_limit", box=(60, 60, 90, 90)),
                  det("Other_prohibition_signs", box=(10, 100, 40, 130))], "t")
    assert [s.code for s in r.scene.signs] == ["UNKNOWN"] * 3
    assert [s.value for s in r.scene.signs] == [None] * 3
    assert [(p.qcvn_code, p.to_read) for p in r.pending] == \
        [("P.127", "value"), ("R.306", "value"), ("", "code")]
    assert [Engine.visual_category(s) for s in r.scene.signs] == ["red_circle", "blue_circle", "red_circle"]


class FakeReader:
    def __init__(self, readings):
        self.readings = readings
        self.calls = []

    def read(self, image, box, need, hint_code):
        self.calls.append((box, need, hint_code))
        return self.readings.get((need, hint_code))


def test_a_reader_fills_the_number_and_the_code():
    reader = FakeReader({("value", "P.127"): Reading(value=50, confidence=Confidence.high),
                         ("code", None): Reading(code="P.106a", confidence=Confidence.low)})
    r = to_scene([det("speed_limit", 0.9), det("Other_prohibition_signs", 0.9, box=(10, 100, 40, 130))],
                 "t", image=SimpleNamespace(size=(200, 200)), reader=reader)
    speed, other = r.scene.signs
    assert (speed.code, speed.value, speed.unit, speed.confidence) == ("P.127", 50, "km/h", Confidence.high)
    # the weaker of the detector's and the reader's confidence
    assert (other.code, other.confidence) == ("P.106a", Confidence.low)
    assert r.pending == [] and all(rec.read for rec in r.records)
    assert reader.calls[0] == ((10, 10, 50, 50), "value", "P.127")


def test_a_reading_that_is_empty_or_not_in_the_catalog_leaves_the_sign_unknown():
    reader = FakeReader({("value", "P.127"): Reading(value=None),
                         ("code", None): Reading(code="P.999")})
    r = to_scene([det("speed_limit"), det("Other_prohibition_signs", box=(10, 100, 40, 130))],
                 "t", reader=reader)
    assert [s.code for s in r.scene.signs] == ["UNKNOWN", "UNKNOWN"]
    assert len(r.pending) == 2


def test_an_unmapped_label_is_unknown_without_a_look():
    r = to_scene([det("Some_new_class")], "t")
    s = r.scene.signs[0]
    assert s.code == "UNKNOWN" and s.shape is None and r.records[0].status == "unmapped"


def test_an_unread_speed_sign_makes_a_speed_claim_unknown_and_a_read_one_decides_it():
    engine = Engine()
    claim = SpeedOk(vehicle=Vehicle(**{"class": "passenger_car"}), speed_kmh=60)
    unread = to_scene([det("speed_limit")], "t").scene
    a = engine.answer(unread, claim)
    assert a.verdict == Verdict.unknown and "s1" in a.uncertain_signs
    reader = FakeReader({("value", "P.127"): Reading(value=50, confidence=Confidence.high)})
    read = to_scene([det("speed_limit")], "t", reader=reader).scene
    assert engine.answer(read, claim).verdict == Verdict.no


# ---------------------------------------------------------------- the detector and its weights

def _manifest_for(tmp_path, data: bytes, classes):
    w = tmp_path / "w.pt"
    w.write_bytes(data)
    m = {"path": str(w), "sha256": hashlib.sha256(data).hexdigest(), "classes": classes}
    mp = tmp_path / "m.yaml"
    mp.write_text(yaml.safe_dump(m), encoding="utf-8")
    return w, m, mp


def test_weights_that_do_not_match_the_manifest_are_refused(tmp_path, monkeypatch):
    w, m, mp = _manifest_for(tmp_path, b"real weights", ["a"])
    check_weights(w, m)
    w.write_bytes(b"other weights")
    with pytest.raises(ValueError, match="sha256"):
        check_weights(w, m)
    monkeypatch.setenv("VQA_YOLO_WEIGHTS", str(w))
    with pytest.raises(ValueError, match="sha256"):
        YoloDetector(mp)           # refused before Ultralytics is imported
    with pytest.raises(FileNotFoundError):
        check_weights(tmp_path / "missing.pt", m)


class FakeBox:
    def __init__(self, cid, conf, xyxy):
        self.cls = SimpleNamespace(item=lambda: cid)
        self.conf = SimpleNamespace(item=lambda: conf)
        self.xyxy = [SimpleNamespace(tolist=lambda: list(xyxy))]


class FakeModel:
    def __init__(self, names, boxes):
        self.names = names
        self.boxes = boxes
        self.kwargs = None

    def predict(self, source, **kwargs):
        self.kwargs = kwargs
        return [SimpleNamespace(boxes=self.boxes, names=self.names)]


def test_a_model_with_other_class_names_is_refused():
    with pytest.raises(ValueError, match="class names"):
        YoloDetector(model=FakeModel({0: "No_entry"}, []))


def test_detect_reads_ultralytics_boxes():
    names = dict(enumerate(MANIFEST["classes"]))
    model = FakeModel(names, [FakeBox(0, 0.91, (1.0, 2.0, 30.0, 40.0)), FakeBox(13, 0.7, (5, 5, 9, 9))])
    d = YoloDetector(model=model, conf=0.3)
    dets = d.detect(object())
    assert dets[0] == Detection("No_entry", 0.91, (1.0, 2.0, 30.0, 40.0), 0)
    assert dets[1].label == "speed_limit"
    assert model.kwargs["conf"] == 0.3
    assert d.model_id == "yolo26m_vtsdb100@" + MANIFEST["sha256"][:12]


def test_ultralytics_is_imported_lazily():
    import ast
    tree = ast.parse(open(yolo.__file__, encoding="utf-8").read())
    top = [n for n in tree.body if isinstance(n, (ast.Import, ast.ImportFrom))]
    names = [a.name for n in top for a in n.names] + [n.module for n in top if isinstance(n, ast.ImportFrom)]
    assert not any(str(x).startswith(("ultralytics", "torch")) for x in names)


# ---------------------------------------------------------------- real weights (local only)

def _real_weights_available():
    try:
        import ultralytics  # noqa: F401
    except ImportError:
        return False
    return yolo.weights_path(MANIFEST).is_file()


@pytest.mark.skipif(not _real_weights_available(), reason="needs the yolo extra and models/ weights")
def test_smoke_the_real_checkpoint_runs_on_a_drawn_sign(tmp_path):
    from PIL import Image, ImageDraw
    im = Image.new("RGB", (640, 480), (120, 140, 120))
    ImageDraw.Draw(im).ellipse((260, 180, 380, 300), fill="white", outline="red", width=14)
    p = tmp_path / "drawn.png"
    im.save(p)
    r = yolo.perceive(p, YoloDetector())
    assert r.scene.scene_id.startswith("yolo-")
    assert all(s.position.box is not None for s in r.scene.signs)
