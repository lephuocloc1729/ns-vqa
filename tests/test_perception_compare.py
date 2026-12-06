"""The perception comparison (docs/plans/committee-review-3.md part 5, owner 2026-12-02): B-YOLO's
text reader (YOLO decides every code; reader v2 reads only numbers and plates), B-Qwen (no YOLO
backup), and the comparison script. Fake detector and fake local server: no GPU, no Claude call."""

from __future__ import annotations

import json

import pytest
from PIL import Image

import vqa.pipeline as pl
from app.api.profiles import PROFILES
from eval import compare_perception as cp
from eval import freeze as fz
from tests.test_system_b import (MODEL_ID, PARSER, PROG, Q, SCENE, SCOPE, VLM_SCENE, WRITER, WRITER_NO,
                                 FakeDetector, KeyedServer, NoClaude, NoDetector, photo, system_b)  # noqa: F401
from vqa.kb import load_catalog
from vqa.perception import yolo
from vqa.perception.yolo import Detection, TextReading, plate_region, takes_value, to_scene
from vqa.perception.yolo_reader import LocalTextReader, to_plates, to_text_reading
from vqa.schemas import Confidence, PlateKind

READER2 = "# Read the text on one traffic sign and its plates"
CAT = load_catalog()


def plate(text="", tws=(), days=None, vehicles=(), exempt=False, dist=None, local=False):
    return {"text": text, "time_windows": list(tws), "days": days, "vehicles": list(vehicles), "exempt": exempt,
            "distance_m": dist, "local": local}


class ScriptedReader:
    """A TextReader with fixed replies by code, recording every call."""

    def __init__(self, by_code: dict[str, TextReading | None]):
        self.by_code, self.calls = by_code, []

    def read_text(self, image, box, code, takes_value):
        self.calls.append((code, takes_value, box))
        return self.by_code.get(code)


def scene_of(dets, reader, size=(640, 480)):
    return to_scene(dets, "t", image=Image.new("RGB", size), catalog=CAT, text_reader=reader).scene


# ---------------------------------------------------------------- the profiles and switches

def test_the_two_profiles_differ_from_system_b_and_b2_by_one_switch_each():
    assert PROFILES["system_b_yolo"] == {**PROFILES["system_b"], "read_plates": True}
    assert PROFILES["system_b_qwen"] == {**PROFILES["system_b2"], "yolo_backup": False}
    c = pl.PipelineConfig()
    assert c.read_plates is False and c.yolo_backup is True        # every frozen behaviour by default
    for p in ("phase52", "system_b", "system_b2"):
        assert {"read_plates", "yolo_backup"} <= set(fz.LATER_SWITCHES[p])
    # part 7 (owner, 2026-12-05): frozen for the private ablation, equal to the API profiles
    for p in ("system_b_yolo", "system_b_qwen"):
        assert fz.pipeline_config(p) == pl.PipelineConfig(**PROFILES[p])


# ---------------------------------------------------------------- the crop

def test_the_plate_region_widens_extends_down_and_stops_above_the_next_sign():
    assert plate_region((100, 100, 200, 200), [], (1000, 1000)) == (70, 85, 230, 350)
    below = (110, 300, 190, 380)                                # a second sign 100 px under the first
    assert plate_region((100, 100, 200, 200), [below], (1000, 1000))[3] == 300
    beside = (400, 300, 480, 380)                               # not under it: ignored
    assert plate_region((100, 100, 200, 200), [beside], (1000, 1000))[3] == 350
    assert plate_region((0, 0, 100, 100), [], (120, 160)) == (0, 0, 120, 160)    # clipped


def test_takes_value_follows_the_catalog_effect():
    assert takes_value(CAT, "P.127") == (True, "km/h") and takes_value(CAT, "R.306") == (True, "km/h")
    assert takes_value(CAT, "P.106b") == (True, "t") and takes_value(CAT, "P.117") == (True, "m")
    assert takes_value(CAT, "P.102") == (False, None) and takes_value(CAT, "W.227") == (False, None)


# ---------------------------------------------------------------- YOLO decides the code

def test_yolo_names_the_sign_and_the_reader_adds_the_number_and_plates():
    time_plate = TextReading(value=None, plates=tuple(to_plates([plate("6h - 22h", [{"start": "06:00",
                                                                                         "end": "22:00"}])])[0]),
                             confidence=Confidence.high)
    r = ScriptedReader({"P.127": TextReading(value=60, confidence=Confidence.medium), "P.106a": time_plate})
    s = scene_of([Detection("speed_limit", 0.95, (100, 50, 160, 110)),
                  Detection("no_trucks", 0.9, (300, 50, 360, 110))], r)
    assert [(x.code, x.value, x.unit) for x in s.signs] == [("P.127", 60.0, "km/h"), ("P.106a", None, None)]
    assert s.signs[0].confidence == Confidence.medium              # the weaker of detector and reader
    assert [p.kind for p in s.signs[1].plates] == [PlateKind.time]
    assert [(c, w) for c, w, _ in r.calls] == [("P.127", True), ("P.106a", False)]


def test_a_speed_sign_with_no_number_read_stays_unknown():
    s = scene_of([Detection("speed_limit", 0.95, (100, 50, 160, 110))], ScriptedReader({"P.127": None}))
    assert s.signs[0].code == "UNKNOWN"
    s = scene_of([Detection("speed_limit", 0.95, (100, 50, 160, 110))],
                 ScriptedReader({"P.127": TextReading(value=900)}))      # out of range
    assert s.signs[0].code == "UNKNOWN"


def test_a_number_is_kept_only_where_the_row_takes_one():
    r = ScriptedReader({"P.102": TextReading(value=40), "P.106b": TextReading(value=10, confidence=Confidence.high)})
    s = scene_of([Detection("no_entry", 0.95, (100, 50, 160, 110)),
                  Detection("no_trucks_over_2.5t", 0.95, (300, 50, 360, 110))], r)
    assert (s.signs[0].code, s.signs[0].value) == ("P.102", None)
    assert (s.signs[1].code, s.signs[1].value, s.signs[1].unit) == ("P.106b", 10.0, "t")   # replaces the 2.5
    s = scene_of([Detection("no_trucks_over_2.5t", 0.95, (300, 50, 360, 110))],
                 ScriptedReader({"P.106b": TextReading(value=500)}))      # out of range: the class's 2.5
    assert (s.signs[0].value, s.signs[0].unit) == (2.5, "t")


def test_classes_yolo_cannot_name_stay_unknown_and_are_not_read():
    r = ScriptedReader({})
    s = scene_of([Detection("other_prohibition_signs", 0.95, (100, 50, 160, 110)),
                  Detection("no_trailers", 0.95, (300, 50, 360, 110))], r)       # unmodelled P.108
    assert [x.code for x in s.signs] == ["UNKNOWN", "UNKNOWN"] and r.calls == []
    assert s.signs[0].border is not None                         # its look still tells the engine its kind


def test_the_reader_is_never_asked_for_a_code():
    t = LocalTextReader(client=None, catalog=CAT)
    assert "P.127" in t.request_text("P.127", True) and "km/h" in t.request_text("P.127", True)
    assert "no number" in t.request_text("P.102", False)
    from vqa.perception.yolo_reader import TEXT_OUTPUT_SCHEMA
    assert "code" not in TEXT_OUTPUT_SCHEMA["properties"]
    assert t.read_text(None, (0, 0, 1, 1), "P.127", True) is None and t.calls == 0


# ---------------------------------------------------------------- plates from the reply

def test_plate_fields_decide_the_kind():
    truck = {"class": "truck", "conditions": [{"attr": "load_t", "op": "gt", "value": 10}]}
    ps, issues = to_plates([
        plate("6h - 22h", [{"start": "06:00", "end": "22:00"}]),
        plate("XE TẢI > 10T", vehicles=[truck]),
        plate("TRỪ XE BUÝT", vehicles=[{"class": "city_bus", "conditions": []}], exempt=True),
        plate("500m", dist=500),
        plate("KHU VỰC TRƯỜNG HỌC"),
        plate(""),                                                # a picture-only plate: nothing read
    ])
    assert [p.kind for p in ps] == [PlateKind.time, PlateKind.vehicle, PlateKind.exception, PlateKind.distance,
                                    PlateKind.text]
    assert ps[1].vehicles[0].conditions[0].value == 10 and ps[3].distance_m == 500 and issues == []
    assert all(p.code is None for p in ps)                        # the reader names no code


def test_a_plate_with_vehicles_and_times_becomes_two_plates_and_bad_parts_are_dropped():
    ps, issues = to_plates([plate("XE TẢI 6H-9H", [{"start": "06:00", "end": "09:00"}, {"start": "6h", "end": "9"}],
                                  vehicles=[{"class": "truck", "conditions": []}, {"class": "spaceship"}])])
    assert [p.kind for p in ps] == [PlateKind.vehicle, PlateKind.time]
    assert len(ps[1].time_windows) == 1 and len(issues) == 2


def test_local_plates_keep_their_text_and_only_the_first_is_kept():
    ps, issues = to_plates([plate("CẤM ĐỖ XE 7H-17H", [{"start": "07:00", "end": "17:00"}], local=True),
                            plate("CẤM XE TẢI", local=True), plate("", local=True)])
    assert [p.kind for p in ps] == [PlateKind.local] and ps[0].text == "CẤM ĐỖ XE 7H-17H"
    assert len(issues) == 2
    assert to_text_reading("nonsense") is None
    r = to_text_reading({"value": True, "plates": [], "confidence": "odd"})
    assert r.value is None and r.confidence == Confidence.low


# ---------------------------------------------------------------- end to end, fake server

def test_b_yolo_reads_each_sign_once_and_answers_with_the_rules(tmp_path, monkeypatch, photo):
    server = KeyedServer({PARSER: PROG, WRITER: WRITER_NO,
                          READER2: {"value": None, "plates": [], "confidence": "high"}})
    try:
        p = system_b(tmp_path, monkeypatch, server, [Detection("No_cars", 0.93, (100, 50, 160, 110))],
                     read_plates=True)
        a = p.answer(photo, Q)
    finally:
        server.close()
    assert sorted(server.requests) == sorted([PARSER, READER2, WRITER])
    per = a.trace["perception"]
    assert per["prompt_id"].startswith("yolo-reader/v3@") and per["reader"]["calls"] == 1 and per["plates"] == 0
    assert (a.answered_by, a.verdict) == ("rules", "no")


def test_b_yolo_puts_the_read_plate_under_its_sign(tmp_path, monkeypatch, photo):
    reply = {"value": 50, "confidence": "high",
             "plates": [plate("XE TẢI", vehicles=[{"class": "truck", "conditions": []}])]}
    server = KeyedServer({READER2: reply})
    try:
        p = system_b(tmp_path, monkeypatch, server, [Detection("speed_limit", 0.9, (100, 50, 160, 110))],
                     read_plates=True)
        res, info = p._perceive(photo)
    finally:
        server.close()
    s = res.scene.signs[0]
    assert (s.code, s.value) == ("P.127", 50.0) and [x.kind for x in s.plates] == [PlateKind.vehicle]
    assert info["plates"] == 1


def b_qwen(tmp_path, monkeypatch, server):
    p = system_b(tmp_path, monkeypatch, server, [], vlm_first=True, guide_reading=True, yolo_backup=False)
    p._detector = NoDetector()                                   # raises if YOLO ever runs
    return p


def test_b_qwen_answers_from_the_vision_models_scene(tmp_path, monkeypatch, photo):
    server = KeyedServer({PARSER: PROG, SCENE: VLM_SCENE, WRITER: WRITER_NO})
    try:
        a = b_qwen(tmp_path, monkeypatch, server).answer(photo, Q)
    finally:
        server.close()
    assert (a.answered_by, a.verdict) == ("rules", "no") and a.trace["perception"]["backend"] == "vlm_first"


def test_b_qwen_never_runs_yolo_after_an_empty_or_failed_read(tmp_path, monkeypatch, photo):
    server = KeyedServer({PARSER: PROG, SCENE: {"signs": [], "road": {"type": "unknown"}, "vehicles": []},
                          SCOPE: {"road_scene": False, "place": "lớp học"}})
    try:
        a = b_qwen(tmp_path, monkeypatch, server).answer(photo, Q)
    finally:
        server.close()
    assert a.answered_by == "scope_check"
    server = KeyedServer({PARSER: PROG, SCENE: "not a scene"})
    try:
        a = b_qwen(tmp_path / "2", monkeypatch, server).answer(photo, Q)
    finally:
        server.close()
    per = a.trace["perception"]
    assert per["ok"] is False and per["yolo_backup"] is False and per["vlm"]["ok"] is False
    assert a.answered_by != "rules" or a.verdict not in ("yes", "no", "value")


# ---------------------------------------------------------------- the comparison script

def test_a_stored_program_round_trips_and_unknown_questions_fail():
    from vqa.schemas import QueryProgram
    for prog in ({"intent": "permitted", "action": "enter", "vehicle": {"class": "car"}},
                 {"intent": "speed_limit", "vehicle": {"class": "motor_vehicle"}, "kind": "max",
                  "vehicles": [{"class": "passenger_car"}, {"class": "truck"}]}):
        q = QueryProgram.model_validate({"program": prog, "out_of_scope": False, "missing_slots": []})
        stored = {"x": {"id": "x", "question": Q, "status": "ok", "attempts": 1, "errors": [],
                        "query": json.loads(json.dumps(q.model_dump(mode="json", by_alias=True)))}}
        r = cp.StoredParser(stored).parse(Q)
        assert r.status == "ok" and r.query == q and r.attempts == 1
    with pytest.raises(KeyError):
        cp.StoredParser(stored).parse("another question")
    oos = cp.StoredParser({"y": {"id": "y", "question": "?", "status": "out_of_scope", "query": None}}).parse("?")
    assert oos.query is None and oos.status == "out_of_scope"


def test_parse_runs_once_and_run_needs_a_clean_tree(tmp_path):
    out = tmp_path / "programs.jsonl"
    out.write_text("{}\n")
    with pytest.raises(SystemExit, match="parsed once"):
        cp.parse(out=out, questions=[])
    with pytest.raises(SystemExit, match="not clean"):
        cp.run("system_b_yolo", programs=out, git=lambda: {"clean": False, "dirty": ["x"], "commit": "c"})
    with pytest.raises(SystemExit, match="must be one of"):
        cp.run("system_b2", programs=out)


def write_run(path, system, rows):
    path.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in [{"system": system}, *rows]))
    return path


def test_grading_judges_each_answer_text_once_and_the_report_pairs_the_runs(tmp_path, monkeypatch):
    qs = [{"id": "a", "question": "qa?", "question_type": "Yes/No", "answer": "Có", "image_id": "i"},
          {"id": "b", "question": "qb?", "question_type": "Natural QA", "answer": "50 km/h", "image_id": "i"},
          {"id": "c", "question": "qc?", "question_type": "Natural QA", "answer": "Cấm rẽ trái", "image_id": "i"}]
    monkeypatch.setattr(cp.ed, "load_questions", lambda *a, **k: qs)

    def rec(i, t, text, decided=True):
        return {"id": i, "question_type": t, "text": text, "decided": decided, "trigger": None if decided else "unknown"}

    y = write_run(tmp_path / "y.jsonl", "system_b_yolo",
                  [rec("a", "Yes/No", "Có."), rec("b", "Natural QA", "50 km/h"), rec("c", "Natural QA", "", False)])
    q = write_run(tmp_path / "q.jsonl", "system_b_qwen",
                  [rec("a", "Yes/No", "Không."), rec("b", "Natural QA", "50 km/h"), rec("c", "Natural QA", "Cấm rẽ trái")])

    class FakeJudge:
        calls = []

        def grade(self, question, gold, pred):
            from eval.judge import Verdict
            self.calls.append(pred)
            return Verdict("correct", "ok", 0.01)

    assert cp.estimate([y, q], out_dir=tmp_path, per_call=0.01)["answers_to_judge"] == 2   # "50 km/h" once
    j = FakeJudge()
    cp.judge([y, q], 1.0, out_dir=tmp_path, judge_obj=j)
    cp.judge([y, q], 1.0, out_dir=tmp_path, judge_obj=j)              # nothing left to grade
    assert j.calls == ["50 km/h", "Cấm rẽ trái"]
    rep = cp.report([y, q], out_dir=tmp_path)
    assert rep["system_b_yolo"]["decided"] == 2 and rep["system_b_qwen"]["decided"] == 3
    assert rep["system_b_yolo"]["overall"] == pytest.approx(2 / 3)       # a right, b right, c undecided
    assert rep["system_b_qwen"]["overall"] == pytest.approx(2 / 3)       # a wrong, b and c right
    d = rep["qwen_minus_yolo"]
    assert d["b_better"] == ["c"] and d["a_better"] == ["a"] and d["same"] == 1
    assert rep["system_b_yolo"]["not_decided_by_cause"] == {"unknown": 1}


def test_the_reader_development_photos_are_apart_from_train_dev_and_validation():
    from pathlib import Path
    root = Path(__file__).resolve().parents[1] / "data" / "splits"
    rd = json.loads((root / "reader_dev.json").read_text())
    held = set(json.loads((root / "train_dev.json").read_text())["images"]) \
        | set(json.loads((root / "train_validation.json").read_text())["images"])
    assert len(rd["images"]) == len(set(rd["images"])) == 27 and not set(rd["images"]) & held
    for g in json.loads((root / "duplicates.json").read_text())["groups"]:
        ids = {(x["split"], x["image_id"]) for x in g["images"]}
        mine = {i for s, i in ids if s == "train" and i in rd["images"]}
        others = {(s, i) for s, i in ids if s != "train" or i in held}
        assert not (mine and others), f"{sorted(mine)} share a duplicate group with {sorted(others)}"


def test_the_reader_check_writes_each_photos_signs_and_plates(tmp_path, monkeypatch, photo):
    reply = {"value": 40, "confidence": "high", "plates": [plate("6h-22h", [{"start": "06:00", "end": "22:00"}])]}
    server = KeyedServer({READER2: reply})
    monkeypatch.setenv("VQA_LOCAL_BASE_URL", server.url)
    monkeypatch.setenv("VQA_LOCAL_MODEL", MODEL_ID)
    real = cp._pipeline

    def with_detector(system, **kw):
        p = real(system, cache_dir=tmp_path / "scenes", **kw)
        p._detector = FakeDetector([Detection("speed_limit", 0.9, (100, 50, 160, 110))])
        return p

    monkeypatch.setattr(cp, "_pipeline", with_detector)
    try:
        out = cp.reader_check(out_dir=tmp_path, ids=["a"], sdk=NoClaude(), image_path=lambda i: photo)
    finally:
        server.close()
    [r] = [json.loads(x) for x in out.read_text().splitlines()]
    assert r["signs"][0]["code"] == "P.127" and r["signs"][0]["value"] == 40
    assert r["signs"][0]["plates"][0]["kind"] == "time" and r["reader"]["calls"] == 1


def test_claude_scenes_answers_from_system_as_stored_scene_and_reads_no_photo(photo, tmp_path, monkeypatch):
    """Part 7's train_dev row: B-Qwen's pipeline with System A's stored scene in place of perception."""
    from vqa.schemas import SceneGraph

    monkeypatch.setenv("VQA_LOCAL_MODEL", MODEL_ID)
    img = photo
    scene = SceneGraph.model_validate({"scene_id": "s", "signs": [{"id": "s1", "code": "P.103a"}]})
    pipe = cp._pipeline("claude_scenes", cache_dir=tmp_path / "c")
    assert pipe.config.vlm_first and not pipe.config.yolo_backup              # B-Qwen's pipeline
    cp.use_stored_scenes(pipe, {img.stem: scene.model_dump(mode="json")}, None)
    res, info = pipe._perceive(img)
    assert res.ok and res.scene.signs[0].code == "P.103a" and info["backend"] == "stored_claude_scenes"
    with pytest.raises(KeyError, match="no stored Claude scene"):
        pipe._perceive(tmp_path / "other.jpg")


# ---------------------------------------------------------------- the GPU check of the system switch

def test_parse_check_compares_with_the_stored_programs_and_never_overwrites_them(tmp_path, monkeypatch):
    from vqa.parsing.claude_parser import ParseResult
    from vqa.schemas import QueryProgram
    prog = {"program": {"intent": "permitted", "action": "enter", "vehicle": {"class": "car"}},
            "out_of_scope": False, "missing_slots": []}
    q = QueryProgram.model_validate(prog)
    stored_q = json.loads(json.dumps(q.model_dump(mode="json", by_alias=True)))
    programs = tmp_path / "programs.jsonl"
    rows = [{"what": "x"}, {"id": "a", "question": "qa?", "status": "ok", "query": stored_q},
            {"id": "b", "question": "qb?", "status": "ok", "query": stored_q},
            {"id": "c", "question": "qc?", "status": "ok", "query": stored_q}]
    programs.write_text("".join(json.dumps(r) + "\n" for r in rows))
    before = programs.read_text()

    class Parser:
        llm = type("L", (), {"model": "qwen3.5-27b-q4_k_m"})()

        def parse(self, question):
            if question == "qc?":
                raise RuntimeError("context overflow")
            return ParseResult(status="ok" if question == "qa?" else "out_of_scope",
                               query=q if question == "qa?" else None, errors=[], attempts=1)

    class Pipe:
        parser, config = Parser(), type("C", (), {"parser_model": "local"})()

    monkeypatch.setattr(cp, "_pipeline", lambda *a, **k: Pipe())
    qs = [{"id": i, "question": f"q{i}?"} for i in "abcd"]
    rep = cp.parse_check(limit=3, programs=programs, out_dir=tmp_path, questions=qs)
    assert rep["questions"] == 3 and rep["same_program"] == 1 and rep["same_status"] == 1
    assert rep["errors"] == ["c"] and rep["different"] == ["b"] and rep["parser_model"] == "qwen3.5-27b-q4_k_m"
    assert programs.read_text() == before


def test_agree_counts_matching_answers_signs_and_times(tmp_path):
    def rec(i, verdict, text, codes, s, decided=True):
        return {"id": i, "verdict": verdict, "text": text, "decided": decided, "seconds": s,
                "scene": {"signs": [{"code": c} for c in codes]}}

    old = write_run(tmp_path / "old.jsonl", "system_b_qwen",
                    [rec("a", "yes", "Có.", ["P.102"], 10), rec("b", "no", "Không.", ["P.127"], 20),
                     rec("c", "unknown", "", [], 30, False)])
    new = write_run(tmp_path / "new.jsonl", "system_b_qwen",
                    [rec("a", "yes", "Có. ", ["P.102"], 12), rec("b", "yes", "Có.", ["P.127", "P.102"], 22)])
    rep = cp.agree(new, old)
    assert rep["questions"] == 2 and rep["missing_in_new"] == ["c"]
    assert rep["same_verdict"] == 1 and rep["same_text"] == 1 and rep["same_signs"] == 1 and rep["same_decided"] == 2
    assert rep["verdict_changes"] == ["b: no -> yes"] and rep["seconds_median"] == {"new": 17.0, "old": 15.0}


def test_engine_calls_never_overlap_when_questions_run_in_threads():
    """janus has one Prolog per process: the script serializes every engine call, the parser's included."""
    import threading
    import time
    from concurrent.futures import ThreadPoolExecutor

    class Engine:
        def __init__(self):
            self.busy, self.overlaps, self.calls = False, 0, 0

        def answer(self, scene, program):
            if self.busy:
                self.overlaps += 1
            self.busy = True
            time.sleep(0.005)
            self.busy, self.calls = False, self.calls + 1
            return scene

    eng = Engine()
    pipe = type("P", (), {})()
    pipe.engine = eng
    pipe.parser = type("Q", (), {"engine": eng})()            # the parser shares the pipeline's engine
    cp.serialize_prolog(pipe)
    cp.serialize_prolog(pipe)                                   # idempotent: wrapped once
    with ThreadPoolExecutor(6) as ex:
        out = list(ex.map(lambda i: pipe.engine.answer(i, None), range(30)))
    assert out == list(range(30)) and eng.calls == 30 and eng.overlaps == 0
    assert pipe.parser.engine.answer is pipe.engine.answer
    assert isinstance(cp._PROLOG, type(threading.Lock()))
