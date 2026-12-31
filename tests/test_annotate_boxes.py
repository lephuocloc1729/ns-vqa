"""tools/annotate_boxes: the local box-labelling page for VLSP train_dev (no model, no network).

These tests use the split file and the catalog only; no image is opened."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

pytest.importorskip("yaml")

HERE = Path(__file__).resolve().parents[1] / "tools" / "annotate_boxes"


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, HERE / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


S = _load("server")


def test_the_assignment_covers_train_dev_with_six_shared_images():
    images = S.dev_images()
    a = S.build_assignment(images)
    parts = [set(p) for p in a["parts"].values()]
    assert len(images) == 60 and len(a["shared"]) == 6 and len(parts) == 4
    assert set(a["shared"]).union(*parts) == set(images)
    assert sum(map(len, parts)) == 54 and all(len(p) in (13, 14) for p in parts)
    assert all(not (p & q) for i, p in enumerate(parts) for q in parts[i + 1:])
    assert not set(a["shared"]) & set().union(*parts)
    assert S.build_assignment(images) == a                       # fixed by the seed


def test_only_train_dev_images_are_served():
    allowed = set(S.dev_images())
    for bad in ("public_test_0_1", "private_test_0_1", "train_0_1", "../train_0_17", "x"):
        if bad not in allowed:
            with pytest.raises(PermissionError):
                S.image_file(bad, allowed)


def test_suggestions_never_carry_another_split(tmp_path, monkeypatch):
    gold = tmp_path / "gold.jsonl"
    gold.write_text("\n".join(json.dumps(r) for r in [
        {"image_id": "public_test_0_1", "split": "public_dev", "signs": [{"code": "P.131a"}]},
        {"image_id": "train_0_17", "split": "train", "signs": [{"code": "P.102"}, {"code": "UNKNOWN"}]},
    ]), encoding="utf-8")
    monkeypatch.setattr(S, "GOLD_SIGNS", gold)
    assert S.suggestions({"train_0_17"}) == {"train_0_17": ["P.102"]}


def test_the_catalog_expands_family_rows_and_adds_not_in_catalog():
    codes = {c["code"] for c in S.catalog()}
    assert {"W.207a", "W.207c", "P.127", S.NOT_IN_CATALOG} <= codes
    assert not any("(" in c for c in codes)


def _body(**kw):
    b = {"image_id": "train_0_17", "annotator": "An", "part": "1", "image_size": [800, 600],
         "boxes": [{"box": [10.4, 20, 50, 70], "code": "P.102", "aux_plate": True, "unreadable": False}]}
    b.update(kw)
    return b


def test_a_save_keeps_label_fields_only_and_checks_them():
    allowed, codes = {"train_0_17"}, {c["code"] for c in S.catalog()}
    r = S.clean_record(_body(extra="ignored", image="data:image/jpeg;base64,xx"), allowed, codes)
    assert set(r) == {"image_id", "annotator", "part", "saved_at", "image_size", "no_signs", "done", "boxes"}
    assert r["boxes"] == [{"box": [10, 20, 50, 70], "code": "P.102", "aux_plate": True, "unreadable": False}]
    clipped = S.clean_record(_body(boxes=[{"box": [-5, -5, 900, 700], "code": ""}]), allowed, codes)
    assert clipped["boxes"][0]["box"] == [0, 0, 800, 600]
    for bad in (_body(image_id="public_test_0_1"), _body(annotator=""), _body(annotator="<b>"),
                _body(boxes=[{"box": [0, 0, 9, 9], "code": "P.999zz"}]),
                _body(no_signs=True), _body(done=True, boxes=[{"box": [0, 0, 9, 9], "code": ""}])):
        with pytest.raises(ValueError):
            S.clean_record(bad, allowed, codes)
    assert S.clean_record(_body(done=True, boxes=[{"box": [0, 0, 9, 9], "code": "", "unreadable": True}]), allowed, codes)["done"]
    assert S.clean_record(_body(done=True, no_signs=True, boxes=[]), allowed, codes)["done"]
    # the server's own size wins: a page claiming a bigger image cannot widen the boxes
    own = S.clean_record(_body(boxes=[{"box": [0, 0, 900, 700], "code": "P.102"}]), allowed, codes,
                         {"train_0_17": (400, 300)})
    assert own["image_size"] == [400, 300] and own["boxes"][0]["box"] == [0, 0, 400, 300]
    with pytest.raises(ValueError):
        S.clean_record(_body(image_size=[0, 0]), allowed, codes)


def test_saves_append_and_the_last_line_per_image_and_annotator_wins(tmp_path):
    f = tmp_path / "boxes.jsonl"
    allowed, codes = {"train_0_17"}, {c["code"] for c in S.catalog()}
    S.append(S.clean_record(_body(), allowed, codes), f)
    S.append(S.clean_record(_body(annotator="Bình"), allowed, codes), f)
    S.append(S.clean_record(_body(boxes=[]), allowed, codes), f)
    assert len(f.read_text(encoding="utf-8").splitlines()) == 3
    cur = S.latest(f)
    assert cur[("train_0_17", "An")]["boxes"] == [] and len(cur[("train_0_17", "Bình")]["boxes"]) == 1


def test_agreement_matches_boxes_by_iou():
    R = _load("review_page")
    a = [{"box": [0, 0, 10, 10], "code": "P.102", "unreadable": False}, {"box": [50, 50, 60, 60], "code": "W.224", "unreadable": False}]
    b = [{"box": [1, 1, 10, 10], "code": "P.102", "unreadable": False}, {"box": [80, 80, 90, 90], "code": "W.224", "unreadable": False}]
    assert len(R.match(a, b)) == 1
    recs = {("img", "An"): {"done": True, "no_signs": False, "boxes": a}, ("img", "Bình"): {"done": True, "no_signs": False, "boxes": b}}
    ag = R.agreement(recs, ["img"])
    assert ag["summary"]["pairs"] == 1 and ag["summary"]["mean_box_f1"] == 0.5 and ag["summary"]["code_agreement"] == 1.0


# ---------- the code picker: search by code or Vietnamese name, law_db pictures ----------

def _codes(query, limit=40):
    return [c["code"] for c in S.search(S.catalog(), query, limit)]


def test_fold_drops_vietnamese_marks_and_case():
    assert S.fold("Tốc độ tối đa") == "toc do toi da"
    assert S.fold("ĐƯỜNG Đông") == "duong dong"


@pytest.mark.parametrize("query", ["toc do", "Tốc độ", "TOC DO", "tốc do", "  toc   do "])
def test_name_search_ignores_marks_and_puts_the_speed_limit_first(query):
    got = _codes(query)
    assert got[0] == "P.127"
    assert {"P.127", "P.127a", "R.306", "DP.134"} <= set(got)


def test_name_search_needs_every_word_to_start_a_word_of_the_name():
    for c in S.search(S.catalog(), "cam re trai"):
        words = S.fold(c["name"]).replace(",", " ").split()
        assert all(any(w.startswith(x) for w in words) for x in ("cam", "re", "trai")), c
    assert _codes("cam re trai")[0] == "P.123a"            # "Cấm rẽ trái" starts with the query
    assert "P.112" in _codes("nguoi di bo")                  # "Cấm người đi bộ", words in another order
    assert "P.127" not in _codes("toc dong")                 # a word only inside another word does not count


def test_code_search_accepts_any_spelling_of_the_code():
    for q in ("P.127", "p127", "p 127", "P127"):
        assert _codes(q) == ["P.127", "P.127a", "P.127b", "P.127c"], q
    assert _codes("w.207c") == ["W.207c"]
    assert _codes("") == _codes("   ") and len(_codes("", 400)) == 300


def test_search_results_carry_group_and_picture_kind_only():
    groups = {c["group"] for c in S.catalog()}
    assert groups == {"cam", "hieu_lenh", "nguy_hiem", "chi_dan", "phu", ""}
    assert {c["code"]: c["group"] for c in S.catalog()}["P.127"] == "cam"
    assert set(S.search(S.catalog(), "toc do")[0]) == {"code", "name", "group", "fig"}


def test_caption_codes_reads_variant_groups():
    assert S.caption_codes("Hình C.7 - Biển số W.207(a,b,c)") == {"W.207a", "W.207b", "W.207c"}
    assert S.caption_codes("Hình D.2 - Biển số R301 (a,b)") == {"R.301a", "R.301b"}
    assert S.caption_codes("Hình B.27b - Biển số P.127") == {"P.127"}
    assert S.caption_codes("Hình 9b - Biển chỉ dẫn bắt đầu đường cao tốc") == set()


def test_sign_figures_prefers_the_exact_figure_then_the_family_one(tmp_path):
    rows = {c: r["source"] for r in S.catalog_rows() for c in S.row_codes(r)}

    def art(stem, *figs):
        src = rows[stem]
        text = " ".join(f"<<IMAGE: {f} /IMAGE>> {cap}\n" for f, cap in figs)
        return src["law_id"], {"id": src["article_id"], "text": text}

    laws = {}
    for law_id, a in (art("P.127", ("img_chart.jpg", "Hình B.27a - Toán đồ"), ("img_p127.jpg", "Hình B.27b - Biển số P.127")),
                      art("W.207c", ("img_w207ae.jpg", "Hình C.7 - Biển số W.207(a,b,c,d,e)")),
                      art("P.103b", ("img_p103.jpg", "Hình B.3 - Biển số P.103"))):
        laws.setdefault(law_id, []).append(a)
    law = tmp_path / "law.json"
    law.write_text(json.dumps([{"id": k, "articles": v} for k, v in laws.items()]), encoding="utf-8")
    figdir = tmp_path / "figs"
    figdir.mkdir()
    for f in ("img_chart.jpg", "img_p127.jpg", "img_w207ae.jpg", "img_p103.jpg"):
        (figdir / f).write_bytes(b"x")
    got = S.sign_figures(law, figdir)
    assert got["P.127"] == ("img_p127.jpg", "exact")          # not the speed chart in the same article
    assert got["W.207c"] == ("img_w207ae.jpg", "exact")
    assert "W.207f" not in got                                  # its figure is not in this article
    assert got["P.103b"] == ("img_p103.jpg", "family")         # the family figure shows every variant
    (figdir / "img_p103.jpg").unlink()
    assert "P.103b" not in S.sign_figures(law, figdir)          # a missing file gives no picture


def test_the_server_listens_on_loopback_only():
    assert S.HOST == "127.0.0.1"
    assert "--host" not in (HERE / "server.py").read_text(encoding="utf-8")


# ---------- stage 2: the sign-content form (tools/annotate_boxes/content.py) ----------

C = _load("content")
from vqa.schemas import (  # noqa: E402
    Action, CompareOp, ConditionGroup, DayParity, LaneSpec, Plate, PlateKind, Sign, TimeWindow,
    VehicleAttr, VehicleClass, VehicleSpec,
)

GUIDE = (Path(__file__).resolve().parents[1] / "docs" / "gold_signs_guide.md").read_text(encoding="utf-8")


def _walk(fields, owner=""):
    for f in fields:
        yield f
        item = f.get("item") if f["type"] == "list" else f
        if item and item.get("type") == "object":
            yield from _walk(item["fields"])


def _names(model):
    return [f.alias or n for n, f in model.model_fields.items()]


def test_the_form_is_generated_from_the_pydantic_models():
    spec = C.form_spec()
    assert [f["name"] for f in spec["plate"]] == _names(Plate)
    assert [f["name"] for f in spec["sign"]] == C.SIGN_FIELDS and set(C.SIGN_FIELDS) <= set(_names(Sign))
    by = {f["name"]: f for f in spec["plate"]}
    assert [o["value"] for o in by["kind"]["options"]] == [k.value for k in PlateKind]
    assert by["kind"]["required"] and not by["text"]["required"]
    assert [o["value"] for o in by["days"]["options"]] == [d.value for d in DayParity]
    assert [o["value"] for o in by["actions"]["item"]["options"]] == [a.value for a in Action]
    veh = {f["name"]: f for f in by["vehicles"]["item"]["fields"]}
    assert list(veh) == _names(VehicleSpec)
    assert [o["value"] for o in veh["class"]["options"]] == [c.value for c in VehicleClass]
    cond = {f["name"]: f for f in veh["conditions"]["item"]["fields"]}
    assert [o["value"] for o in cond["attr"]["options"]] == [a.value for a in VehicleAttr]
    assert [o["value"] for o in cond["op"]["options"]] == [o.value for o in CompareOp]
    tw = {f["name"]: f for f in by["time_windows"]["item"]["fields"]}
    assert list(tw) == _names(TimeWindow) and tw["start"]["type"] == "time"
    assert tw["start"]["pattern"] == TimeWindow.model_json_schema()["properties"]["start"]["pattern"]
    assert [f["name"] for f in by["rules"]["item"]["fields"]] == _names(ConditionGroup)
    lanes = {f["name"]: f for f in {f["name"]: f for f in spec["sign"]}["lanes"]["item"]["fields"]}
    assert list(lanes) == _names(LaneSpec) and lanes["lane"]["min"] == 1
    assert [o["value"] for o in lanes["directions"]["item"]["options"]] == \
        list(LaneSpec.model_fields["directions"].annotation.__args__[0].__args__)


def test_every_form_field_has_vietnamese_help_and_an_example_and_no_help_is_stale():
    spec = C.form_spec()
    fields = [f for part in ("sign", "plate", "board", "scene") for f in _walk(spec[part])]
    assert all(f["help"] and f["example"] for f in fields), [f["name"] for f in fields if not f["help"]]
    from vqa.schemas import (BoardSpeed, Condition, GuideBoard, GuideEntry, Road, RoadMarking, SceneGraph,
                             SceneVehicle, TrafficSignal)
    models = {"Sign": Sign, "Plate": Plate, "ConditionGroup": ConditionGroup, "LaneSpec": LaneSpec,
              "VehicleSpec": VehicleSpec, "TimeWindow": TimeWindow, "Condition": Condition,
              "GuideBoard": GuideBoard, "GuideEntry": GuideEntry, "BoardSpeed": BoardSpeed,
              "SceneGraph": SceneGraph, "Road": Road, "RoadMarking": RoadMarking, "TrafficSignal": TrafficSignal,
              "SceneVehicle": SceneVehicle}
    for key in C.HELP:
        model, field = key.split(".")
        assert field in _names(models[model]), key


def test_labels_name_every_enum_value_and_units_come_from_the_guide():
    enums = {"VehicleClass": VehicleClass, "Action": Action, "VehicleAttr": VehicleAttr, "CompareOp": CompareOp,
             "DayParity": DayParity, "PlateKind": PlateKind}
    for name, enum in enums.items():
        assert set(C.LABELS[name]) == {e.value for e in enum}, name
    from vqa.schemas import BoardSpeed, GuideEntry
    lane_dirs = set(LaneSpec.model_fields["directions"].annotation.__args__[0].__args__)
    board_dirs = set(GuideEntry.model_fields["direction"].annotation.__args__)
    assert set(C.LABELS["direction"]) == lane_dirs | board_dirs == set(C.ARROWS)
    assert set(C.LABELS["speed_kind"]) == set(BoardSpeed.model_fields["kind"].annotation.__args__)
    assert C.LABELS["VehicleClass"]["coach"] == "xe khách"
    assert "xe ba bánh" in C.LABELS["VehicleClass"]["motor_tricycle"]
    assert "`km/h`, `t`, `m`, `seats`" in GUIDE and C.UNITS == ["km/h", "t", "m", "seats"]
    assert {o["value"] for o in {f["name"]: f for f in C.form_spec()["sign"]}["unit"]["options"]} == set(C.UNITS)


def test_kind_fields_cover_every_plate_field_and_only_local_gets_actions_and_rules():
    shown = set(C.COMMON_PLATE_FIELDS).union(*C.KIND_FIELDS.values())
    assert shown == set(_names(Plate))
    assert set(C.KIND_FIELDS) == {k.value for k in PlateKind}
    for kind, fields in C.KIND_FIELDS.items():
        if kind != "local":
            assert not {"actions", "rules"} & set(fields)
            with pytest.raises(Exception):
                Plate.model_validate({"kind": kind, "actions": ["park"]})


def test_kind_fields_match_what_the_engine_reads_from_each_kind():
    """vqa/reasoning/facts.py turns a plate into facts; a field the form shows for a kind must change
    them, and a field it hides must not (distance_m is read by engine.py, not facts.py)."""
    from vqa.kb import load_catalog
    from vqa.reasoning.facts import sign_facts

    cat = load_catalog()
    samples = {"time_windows": [{"start": "06:00", "end": "22:00"}], "days": "odd",
               "vehicles": [{"class": "truck"}], "lanes": [2], "actions": ["park"],
               "rules": [{"vehicles": [{"class": "truck"}], "time_windows": [{"start": "06:00", "end": "09:00"}]}],
               "distance_m": 500}

    def facts(plate):
        return {str(x) for x in sign_facts(Sign.model_validate({"id": "s1", "code": "P.106b", "plates": [plate]}), cat)}

    for kind in C.KIND_FIELDS:
        base = {"kind": kind, "text": "ABC"}
        for field, v in samples.items():
            try:
                Plate.model_validate({**base, field: v})
            except Exception:
                assert field not in C.KIND_FIELDS[kind], (kind, field)    # the model refuses it: hidden
                continue
            read = facts({**base, field: v}) != facts(base)
            if field == "distance_m":
                assert not read and C.KIND_FIELDS["distance"] == ["distance_m"]
                continue
            assert read == (field in C.KIND_FIELDS[kind]), (kind, field, read)


def _main(**kw):
    b = {"box": [100, 200, 150, 250], "code": "P.106b", "aux_plate": True, "unreadable": False}
    b.update(kw)
    return b


def _errs(box):
    return C.check_record({"boxes": [box]})["boxes"][0]["errors"]


def test_errors_are_in_vietnamese_next_to_the_wrong_field():
    e = _errs(_main(value="abc", plates=[
        {"box": [0, 0, 9, 9], "kind": "time", "time_windows": [{"start": "6h", "end": "22:00"}]},
        {"box": [0, 0, 9, 9], "kind": "local"},
        {"box": [0, 0, 9, 9]}]))
    by = {x["path"]: x["msg"] for x in e}
    assert by["value"].startswith("Phải là một số")
    assert "HH:MM" in by["plates.0.time_windows.0.start"]
    assert "nguyên văn" in by["plates.1"]                         # Plate._local_fields
    assert by["plates.2.kind"] == "Chưa điền (bắt buộc)."
    cross = _errs(_main(rules=[{"vehicles": [{"class": "truck"}]}],
                        plates=[{"box": [0, 0, 9, 9], "kind": "time", "time_windows": [{"start": "06:00", "end": "22:00"}]}]))
    assert cross[0]["path"] == "sign" and "rules" in cross[0]["msg"]      # Sign._rules_xor_plates
    assert _errs(_main(value=50, value_unreadable=True))[0]["path"] == "value"
    assert _errs(_main(aux_plate=False, plates=[{"box": [0, 0, 9, 9], "kind": "text"}]))[0]["path"] == "aux_plate"


def test_cleaning_keeps_what_was_typed_but_only_the_fields_of_the_kind():
    spec = C.form_spec()
    p = C.clean_plate({"kind": "exception", "text": " TRỪ XE BUÝT ", "vehicles": [{"class": "city_bus"}],
                       "time_windows": [{"start": "06:00", "end": "09:00"}], "secret": "x"}, spec)
    assert p == {"kind": "exception", "text": "TRỪ XE BUÝT", "vehicles": [{"class": "city_bus"}]}
    c = C.clean_content({"value": "2,5", "unit": "t", "rules": [{"vehicles": [{"class": "truck", "conditions": [
        {"attr": "gross_t", "op": "gt", "value": "1,5"}]}]}], "other": 1}, spec)
    assert c["value"] == "2.5" and c["rules"][0]["vehicles"][0]["conditions"][0]["value"] == "1.5" and "other" not in c
    assert C.clean_plate({"kind": "lane", "lanes": "1, 2"}, spec)["lanes"] == ["1", "2"]


def _save_body(boxes, done=False, content_done=False, scene=None):
    body = {"image_id": "train_0_17", "annotator": "An", "part": "1", "image_size": [800, 600], "done": done,
            "content_done": content_done, "boxes": boxes}
    if scene is not None:
        body["scene"] = scene
    return body


def test_old_stage_one_records_stay_valid_and_only_pass_two_needs_valid_content():
    allowed, codes = {"train_0_17"}, {c["code"] for c in S.catalog()}
    old = S.clean_record(_save_body([{"box": [10, 20, 50, 70], "code": "P.102", "aux_plate": True, "unreadable": False}], True),
                         allowed, codes)
    assert old["done"] and set(old["boxes"][0]) == {"box", "code", "aux_plate", "unreadable"}
    assert C.check_record(old)["ok"]
    bad = [_main(plates=[{"box": [100, 250, 150, 270], "kind": "time", "time_windows": [{"start": "6h", "end": "22:00"}]}])]
    draft = S.clean_record(_save_body(bad), allowed, codes)            # a half-filled form is kept as typed
    assert draft["boxes"][0]["plates"][0]["time_windows"][0]["start"] == "6h"
    first = S.clean_record(_save_body(bad, True), allowed, codes)      # pass 1 needs boxes and codes only
    assert first["done"] and "content_done" not in first
    with pytest.raises(ValueError, match="nội dung còn lỗi"):
        S.clean_record(_save_body(bad, True, True), allowed, codes)
    with pytest.raises(ValueError, match="xong lượt 1"):               # pass 2 comes after pass 1
        S.clean_record(_save_body(bad, False, True), allowed, codes)
    good = [_main(plates=[{"box": [100, 250, 150, 270], "kind": "time", "time_windows": [{"start": "06:00", "end": "22:00"}]}])]
    both = S.clean_record(_save_body(good, True, True), allowed, codes)
    assert both["done"] and both["content_done"]


def test_export_goes_through_wire_and_matches_the_preview():
    rec = {"image_id": "train_0_17", "annotator": "An", "done": True, "boxes": [
        _main(value="2.5", unit="t", plates=[
            {"box": [100, 250, 150, 270], "kind": "exception", "text": "TRỪ XE BUÝT", "vehicles": [{"class": "city_bus"}]},
            {"box": [100, 270, 150, 290], "kind": "time", "code": "S.508a", "text": "6h-22h",
             "time_windows": [{"start": "06:00", "end": "22:00"}]},
            {"box": [100, 290, 150, 300], "unreadable": True, "kind": "time"}]),
        {"box": [10, 20, 60, 70], "code": "P.127b", "aux_plate": False, "unreadable": False,
         "lanes": [{"lane": 1, "max_speed": "80"}, {"lane": 2, "vehicles": [{"class": "car"}], "max_speed": 60}]},
        {"box": [300, 20, 360, 70], "code": "", "aux_plate": False, "unreadable": True},
        {"box": [400, 90, 460, 150], "code": S.NOT_IN_CATALOG, "aux_plate": False, "unreadable": False,
         "local_notice": "KHU VỰC CẤM DỪNG XE TẢI"}]}
    out = C.export_signs(rec)
    assert out["ok"], out
    signs = [Sign.model_validate(s) for s in out["signs"]]           # valid scene-graph signs
    assert [s.id for s in signs] == ["s1", "s2", "s3"]                 # by rank, s1 = highest top edge; the notice is not a sign
    assert [s.code for s in signs] == ["P.127b", "UNKNOWN", "P.106b"]
    p106 = signs[2]
    assert p106.value == 2.5 and p106.unit == "t" and [p.kind.value for p in p106.plates] == ["exception", "time"]
    assert p106.plates[0].vehicles[0].cls == VehicleClass.city_bus
    assert signs[0].lanes[0].max_speed == 80 and signs[0].lanes[1].vehicles[0].cls == VehicleClass.car
    assert out["unreadable"] == ["s2"] and out["not_in_catalog"] == []
    assert out["notes"] == []
    assert out["unreadable_plates"] == [{"sign": "s3", "kind": "time", "box": [100, 290, 150, 300]}]
    assert out["local_notices"] == [{"id": "n1", "text": "KHU VỰC CẤM DỪNG XE TẢI", "box": [400, 90, 460, 150]}]
    assert out["ignore_in_scoring"] == [{"id": "n1", "box": [400, 90, 460, 150], "why": "local_notice"}]
    assert "KHU VỰC" not in json.dumps(out["scene"], ensure_ascii=False)     # never inside a Sign or the SceneGraph
    preview = C.check_record(rec)["boxes"][0]["sign"]               # the page's preview of the same box
    assert preview == out["signs"][2]


def test_the_form_never_reads_model_outputs_or_other_splits():
    """Stage 2 starts empty: nothing is filled from a model output, a cache, a log, or another split;
    the stage-1 code chips (train_dev rows of gold_signs_v1 only) never reach the content form."""
    page = (HERE / "index.html").read_text(encoding="utf-8")
    stage2 = page[page.index("/* ---------- stage 2: sign content"):page.index("/* ---------- edits and saving")]
    for text, name in (((HERE / "content.py").read_text(encoding="utf-8"), "content.py"), (stage2, "stage-2 script")):
        low = text.lower()
        for bad in ("cache/", "scene_cache", "logs/", "replay", "public_test", "private_test", "gold_signs_v1", "annotations/",
                    "suggestions", "localstorage"):
            assert bad not in low, (name, bad)


def test_unreadable_plates_keep_their_box_and_kind_outside_the_sign():
    spec = C.form_spec()
    assert C.clean_plate({"unreadable": True, "kind": "time", "text": "6h-?", "time_windows": [{"start": "06:00"}]}, spec) == \
        {"unreadable": True, "kind": "time"}
    assert C.clean_plate({"unreadable": True, "kind": "nonsense"}, spec) == {"unreadable": True}
    allowed, codes = {"train_0_17"}, {c["code"] for c in S.catalog()}
    rec = S.clean_record(_save_body([_main(plates=[
        {"box": [100, 250, 150, 270], "kind": "exception", "vehicles": [{"class": "city_bus"}]},
        {"box": [100, 270, 150, 290], "unreadable": True, "kind": "time", "text": "?"},
        {"box": [100, 290, 150, 300], "unreadable": True}])], True), allowed, codes)
    assert rec["done"] and rec["boxes"][0]["plates"][1] == {"box": [100, 270, 150, 290], "unreadable": True, "kind": "time"}
    rec["image_id"] = "train_0_17"
    out = C.export_signs(rec)
    assert out["ok"]
    assert [p["kind"] for p in out["signs"][0]["plates"]] == ["exception"]          # readable plates only
    assert out["unreadable_plates"] == [{"sign": "s1", "kind": "time", "box": [100, 270, 150, 290]},
                                        {"sign": "s1", "kind": None, "box": [100, 290, 150, 300]}]
    res = C.check_record(rec)["boxes"][0]                                           # the page's preview shows them too
    assert res["unreadable_plates"] == out["unreadable_plates"] and res["errors"] == []


def test_local_notice_is_kept_only_on_not_in_catalog_boxes_and_exported_apart():
    spec = C.form_spec()
    assert spec["notice"]["name"] == "local_notice" and spec["notice"]["help"] and spec["notice"]["example"]
    assert "local_notice" not in _names(Sign) and "local_notice" in GUIDE                 # the guide's field, not the model's
    assert C.clean_content({"code": S.NOT_IN_CATALOG, "local_notice": "  ĐÈN ĐỎ ĐƯỢC PHÉP ĐI THẲNG "}, spec) == \
        {"local_notice": "ĐÈN ĐỎ ĐƯỢC PHÉP ĐI THẲNG"}
    assert C.clean_content({"code": "P.127", "local_notice": "x"}, spec) == {}
    allowed, codes = {"train_0_17"}, {c["code"] for c in S.catalog()}
    rec = S.clean_record(_save_body([{"box": [10, 10, 90, 60], "code": S.NOT_IN_CATALOG, "aux_plate": False,
                                      "unreadable": False, "local_notice": "KHU VỰC CẤM ĐỖ Ô TÔ"}], True), allowed, codes)
    assert rec["boxes"][0]["local_notice"] == "KHU VỰC CẤM ĐỖ Ô TÔ"
    out = C.export_signs(rec)
    assert out["ok"] and out["signs"] == [] and out["scene"]["signs"] == [] and out["not_in_catalog"] == []
    assert out["local_notices"] == [{"id": "n1", "text": "KHU VỰC CẤM ĐỖ Ô TÔ", "box": [10, 10, 90, 60]}]
    assert out["ignore_in_scoring"] == [{"id": "n1", "box": [10, 10, 90, 60], "why": "local_notice"}]


# ---------- guide boards (GuideBoard / GuideEntry / BoardSpeed, schema 1.3) ----------

from vqa.schemas import BoardSpeed, GuideBoard, GuideEntry, SceneGraph  # noqa: E402


def _board_box(**kw):
    b = {"box": [10, 10, 200, 80], "code": "I.414a", "aux_plate": False, "unreadable": False}
    b.update(kw)
    return b


def test_the_board_form_is_generated_from_the_guide_models():
    spec = C.form_spec()
    assert [f["name"] for f in spec["board"]] == _names(GuideBoard)
    assert spec["board_prefixes"] == ["I.", "IE."]
    by = {f["name"]: f for f in spec["board"]}
    entry = {f["name"]: f for f in by["entries"]["item"]["fields"]}
    assert list(entry) == _names(GuideEntry) and entry["text"]["required"]
    assert [o["value"] for o in entry["direction"]["options"]] == list(GuideEntry.model_fields["direction"].annotation.__args__)
    assert all(o["icon"] and o["label"] for o in entry["direction"]["options"])          # an arrow for every direction
    assert entry["distance_m"]["units"] == {"km": 1000, "m": 1}                            # typed in km or m, stored in metres
    speed = {f["name"]: f for f in by["speeds"]["item"]["fields"]}
    assert list(speed) == _names(BoardSpeed)
    assert [o["value"] for o in speed["kind"]["options"]] == ["max", "min"]
    assert by["route"]["type"] == "str" and by["other"]["type"] == "list" and by["other"]["item"]["type"] == "str"
    plate_dist = {f["name"]: f for f in spec["plate"]}["distance_m"]
    assert plate_dist["units"] == {"km": 1000, "m": 1}


def test_board_content_is_kept_only_for_i_and_ie_codes():
    spec = C.form_spec()
    board = {"entries": [{"text": " VSIP ", "distance_m": 4000, "direction": "straight"}], "route": "QL1A"}
    assert C.clean_content({"code": "IE.453a", "guide_board": board}, spec)["guide_board"] == \
        {"entries": [{"text": "VSIP", "distance_m": 4000, "direction": "straight"}], "route": "QL1A"}
    assert "guide_board" not in C.clean_content({"code": "P.127", "guide_board": board}, spec)
    assert C.is_board("I.414a") and C.is_board("IE.453a") and not C.is_board("P.127") and not C.is_board(None)


def test_board_errors_and_the_value_warning():
    errs = C.check_record({"boxes": [_board_box(guide_board={"entries": [{"distance_m": "4km", "direction": "up"}],
                                                             "speeds": [{"kind": "max"}]})]})["boxes"][0]["errors"]
    by = {e["path"]: e["msg"] for e in errs}
    assert by["guide_board.entries.0.text"] == "Chưa điền (bắt buộc)."
    assert by["guide_board.entries.0.distance_m"].startswith("Phải là một số")
    assert by["guide_board.entries.0.direction"] == "Giá trị không có trong danh sách."
    assert by["guide_board.speeds.0.value"] == "Chưa điền (bắt buộc)."
    res = C.check_record({"boxes": [_board_box(value=4, unit="m",
                                               guide_board={"entries": [{"text": "VSIP", "distance_m": 4000}]})]})
    box = res["boxes"][0]
    assert res["ok"] and box["errors"] == []                                    # a warning does not block "done"
    assert box["warnings"][0]["path"] == "value" and "distance_m" in box["warnings"][0]["msg"]
    assert C.check_record({"boxes": [_main(value=50)]})["boxes"][0]["warnings"] == []        # not for other codes
    allowed, codes = {"train_0_17"}, {c["code"] for c in S.catalog()}
    with pytest.raises(ValueError, match="nội dung còn lỗi"):
        S.clean_record(_save_body([_board_box(guide_board={"entries": [{"direction": "left"}]})], True, True), allowed, codes)


def test_export_lists_guide_boards_with_their_box_ids_as_a_schema_13_scene():
    rec = {"image_id": "train_0_17", "annotator": "An", "done": True, "boxes": [
        _main(value=50),
        _board_box(guide_board={"entries": [{"text": "VSIP", "distance_m": 4000, "direction": "straight"},
                                            {"text": "QL 13", "direction": "left"}],
                                "speeds": [{"kind": "max", "value": "80"}], "route": "CT.01", "other": ["LỐI RA"]}),
        _board_box(box=[300, 5, 380, 40], code="IE.453a")]}                 # a board left empty: no GuideBoard
    out = C.export_signs(rec)
    assert out["ok"], out
    assert out["guide_board_sign_ids"] == ["s2"]                              # the box's id among the signs (by rank)
    assert [s["code"] for s in out["signs"]] == ["IE.453a", "I.414a", "P.106b"]
    g = GuideBoard.model_validate(out["guide_boards"][0])
    assert g.entries[0].text == "VSIP" and g.entries[0].distance_m == 4000 and g.entries[0].direction == "straight"
    assert g.entries[1].direction == "left" and g.speeds[0].value == 80 and g.route == "CT.01" and g.other == ["LỐI RA"]
    scene = SceneGraph.model_validate({"scene_id": "train_0_17", "signs": out["signs"], "guide_boards": out["guide_boards"]})
    assert len(scene.guide_boards) == 1                                        # valid as a schema-1.3 scene
    assert all(s["value"] is None for s in out["signs"] if s["code"].startswith(("I.", "IE.")))
    preview = C.check_record(rec)["boxes"][1]
    assert preview["guide_board"] == out["guide_boards"][0]                   # the page's preview shows the same board


def test_the_guide_example_vsip_4km():
    """docs/annotation/vlsp_boxes_guide.md: "VSIP 4Km" -> text "VSIP", distance_m 4000 (the page converts
    km to metres as vqa/perception/guide.py parse_distance_m reads "4Km")."""
    from vqa.perception.guide import parse_distance_m
    guide = (HERE.parents[1] / "docs" / "annotation" / "vlsp_boxes_guide.md").read_text(encoding="utf-8")
    assert '"VSIP 4Km"' in guide and "distance_m 4000" in guide
    assert parse_distance_m("4Km") == 4000
    page = (HERE / "index.html").read_text(encoding="utf-8")
    assert '(sel.value === "km" ? 1000 : 1)' in page


# ---------- the whole-image form ("Cả ảnh"), two passes, one person for every part ----------

from vqa.schemas import Road, RoadMarking, RoadType, SceneVehicle, TrafficSignal, VehicleAction  # noqa: E402


def _literal(model, field):
    return list(model.model_fields[field].annotation.__args__[0].__args__) \
        if model.model_fields[field].annotation.__args__[-1] is type(None) else \
        list(model.model_fields[field].annotation.__args__)


def test_the_scene_form_is_generated_from_the_scene_models():
    spec = C.form_spec()
    top = {f["name"]: f for f in spec["scene"]}
    assert list(top) == ["road", "vehicles", "signals"] and set(top) <= set(_names(SceneGraph))
    road = {f["name"]: f for f in top["road"]["fields"]}
    assert list(road) == _names(Road)
    assert [o["value"] for o in road["type"]["options"]] == [t.value for t in RoadType]
    assert road["intersection_ahead"] == {**road["intersection_ahead"], "type": "bool", "optional": True}
    assert road["divided"]["type"] == "bool" and road["lanes"]["type"] == "int"
    mk = {f["name"]: f for f in road["markings"]["item"]["fields"]}
    assert list(mk) == [n for n in _names(RoadMarking) if n != "confidence"]      # confidence kept at its default
    assert [o["value"] for o in mk["kind"]["options"]] == list(RoadMarking.model_fields["kind"].annotation.__args__)
    assert [o["value"] for o in mk["pattern"]["options"]] == _literal(RoadMarking, "pattern")
    assert mk["kind"]["required"] and mk["between"]["item"]["min"] == 1
    sig = {f["name"]: f for f in top["signals"]["item"]["fields"]}
    assert list(sig) == [n for n in _names(TrafficSignal) if n != "confidence"]
    assert [o["value"] for o in sig["colour"]["options"]] == list(TrafficSignal.model_fields["colour"].annotation.__args__)
    assert sig["colour"]["required"] and sig["flashing"]["type"] == "bool" and not sig["flashing"]["optional"]
    assert [o["icon"] for o in sig["arrow"]["options"]] == ["·", "←", "↑", "→"]          # arrows drawn like the board's
    veh = {f["name"]: f for f in top["vehicles"]["item"]["fields"]}
    assert list(veh) == [n for n in _names(SceneVehicle) if n not in ("id", "confidence", "speed_kmh")]
    assert [o["value"] for o in veh["action"]["options"]] == [a.value for a in VehicleAction]
    assert [o["value"] for o in veh["target"]["options"]] == [c.value for c in VehicleClass]


def test_scene_cleaning_keeps_what_was_typed_and_not_seen_is_empty():
    raw = {"road": {"type": "", "lanes": "3", "intersection_ahead": "false", "divided": None, "bogus": 1,
                    "markings": [{"kind": "center", "pattern": "solid", "colour": "yellow", "between": "1, 2"}, {}]},
           "signals": [{"colour": "red", "countdown": "25", "flashing": True}], "vehicles": [{"class": "truck"}], "context": {"weather": "x"}}
    assert C.clean_scene(raw) == {"road": {"lanes": "3", "intersection_ahead": False,
                                           "markings": [{"kind": "center", "pattern": "solid", "colour": "yellow", "between": ["1", "2"]}, {}]},
                                  "signals": [{"colour": "red", "countdown": "25", "flashing": True}],
                                  "vehicles": [{"class": "truck"}]}
    assert C.clean_scene("nonsense") == {} and C.clean_scene(None) == {}


def test_scene_errors_are_in_vietnamese_by_path_and_block_only_pass_two():
    scene = {"road": {"lanes": "ba", "markings": [{"pattern": "solid"}]}, "signals": [{"arrow": "left"}],
             "vehicles": [{"action": "park"}]}
    res = C.check_record({"image_id": "train_0_17", "boxes": [_main()], "scene": scene})
    by = {e["path"]: e["msg"] for e in res["scene_errors"]}
    assert by["scene.road.lanes"].startswith("Phải là")
    assert by["scene.road.markings.0.kind"] == "Chưa điền (bắt buộc)."
    assert by["scene.signals.0.colour"] == "Chưa điền (bắt buộc)."
    assert by["scene.vehicles.0.class"] == "Chưa điền (bắt buộc)."
    assert not res["ok"] and res["scene_graph"] is None and res["boxes"][0]["errors"] == []
    allowed, codes = {"train_0_17"}, {c["code"] for c in S.catalog()}
    first = S.clean_record(_save_body([_main()], True, scene=scene), allowed, codes)
    assert first["done"] and first["scene"]["road"]["lanes"] == "ba"           # kept as typed, pass 1 still done
    with pytest.raises(ValueError, match="nội dung còn lỗi"):
        S.clean_record(_save_body([_main()], True, True, scene=scene), allowed, codes)


def _full_scene():
    return {"road": {"type": "urban", "lanes": "2", "intersection_ahead": True,
                     "markings": [{"kind": "lane_line", "pattern": "dashed", "colour": "white", "between": [1, 2]}]},
            "signals": [{"colour": "red", "countdown": 25}],
            "vehicles": [{"class": "passenger_car", "action": "park"}, {"class": "truck", "lane": 2}]}


def test_export_is_a_full_scene_graph_valid_with_scenegraph():
    rec = {"image_id": "train_0_17", "annotator": "An", "done": True, "content_done": True,
           "boxes": [_main(value=2.5, unit="t")], "scene": _full_scene()}
    out = C.export_signs(rec)
    assert out["ok"] and out["content_done"], out
    g = SceneGraph.model_validate(out["scene"])
    assert g.scene_id == "train_0_17" and g.schema_version == "1.2" and g.context.datetime is None
    assert [s.model_dump(mode="json", by_alias=True) for s in g.signs] == out["signs"]
    assert g.road.type == RoadType.urban and g.road.lanes == 2 and g.road.intersection_ahead and g.road.divided is None
    assert g.road.markings[0].between == [1, 2] and g.signals[0].countdown == 25 and g.signals[0].arrow == "none"
    assert [(v.id, v.cls.value, v.action.value, v.lane) for v in g.vehicles] == \
        [("v1", "passenger_car", "park", None), ("v2", "truck", "unknown", 2)]
    assert all(m.confidence.value == "medium" for m in g.road.markings)          # confidence left at the default
    assert C.check_record(rec)["scene_graph"] == out["scene"]                    # the page's preview is the export
    with_board = {**rec, "boxes": rec["boxes"] + [_board_box(guide_board={"entries": [{"text": "VSIP", "distance_m": 4000}]})]}
    assert C.export_signs(with_board)["scene"]["schema_version"] == "1.3"


def test_old_records_without_scene_export_a_default_scene_and_can_finish_pass_two():
    old = {"image_id": "train_0_17", "annotator": "An", "done": True, "boxes": [_main()]}
    out = C.export_signs(old)
    assert out["ok"] and not out["content_done"]
    g = SceneGraph.model_validate(out["scene"])
    assert g.road.type == RoadType.unknown and g.vehicles == [] and g.signals == []
    allowed, codes = {"train_0_17"}, {c["code"] for c in S.catalog()}
    rec = S.clean_record(_save_body([_main()], True, True), allowed, codes)
    assert rec["content_done"] and "scene" not in rec                          # an empty form is not stored
    nosign = S.clean_record({**_save_body([], True, True, scene=_full_scene()), "no_signs": True}, allowed, codes)
    assert nosign["content_done"] and nosign["scene"]["vehicles"][0]["class"] == "passenger_car"


def test_the_page_has_two_passes_and_sends_the_image_form():
    page = (HERE / "index.html").read_text(encoding="utf-8")
    assert 'id="cdonebtn"' in page and "e.ctrlKey && e.shiftKey && e.key === \"Enter\"" in page
    assert "content_done: !!CUR.content_done, scene:" in page
    assert "function stage1Done()" in page and "$(\"donebtn\").disabled = !stage1Done();" in page   # pass 1: boxes and codes
    assert "function contentOk() { return stage1Done() && !!CHECK && CHECK.ok; }" in page
    assert 'FORM().scene.map(f => fieldHTML(f, CUR, `scene.${f.name}`))' in page                     # generated, not hand-made
    assert 'data-t="tribool"' in page and "không thấy rõ" in page


def test_one_person_can_label_every_part_with_shared_images_once():
    R = _load("review_page")
    a = S.assignment()
    every = R.assigned(a, "all")
    assert len(every) == len(set(every)) == 60 and every[:6] == a["shared"]
    assert R.assigned(a, "2") == a["shared"] + a["parts"]["2"] and R.assigned(a, "") == []
    page = (HERE / "index.html").read_text(encoding="utf-8")
    assert "[...new Set(a.shared.concat(...Object.values(a.parts)))]" in page
    assert "Tất cả ${CFG.images.length} ảnh (một người gán hết)" in page


def test_agreement_covers_any_image_labelled_under_two_names():
    R = _load("review_page")
    box = [{"box": [0, 0, 10, 10], "code": "P.102", "unreadable": False}]
    recs = {("train_0_91", "An"): {"done": True, "no_signs": False, "boxes": box},
            ("train_0_91", "An-lan2"): {"done": True, "no_signs": False, "boxes": box},
            ("train_0_92", "An"): {"done": True, "no_signs": False, "boxes": box},
            ("train_0_93", "An"): {"done": True, "no_signs": False, "boxes": box},
            ("train_0_93", "An-lan2"): {"done": False, "no_signs": False, "boxes": []}}
    ag = R.agreement(recs)
    assert ag["summary"]["pairs"] == 1 and ag["rows"][0]["image"] == "train_0_91"
    assert ag["summary"]["mean_box_f1"] == 1.0 and ag["summary"]["code_agreement"] == 1.0


# ---------- owner decisions of 2026-12-22: local notices as v6, road and vehicle conventions ----------

def test_a_not_in_catalog_box_without_text_stays_an_unknown_sign():
    rec = {"image_id": "train_0_17", "annotator": "An", "done": True, "boxes": [
        {"box": [10, 10, 60, 60], "code": S.NOT_IN_CATALOG, "aux_plate": False, "unreadable": False},
        {"box": [10, 5, 90, 30], "code": S.NOT_IN_CATALOG, "aux_plate": False, "unreadable": False, "local_notice": "CẤM ĐỖ XE"},
        _main()]}
    out = C.export_signs(rec)
    assert out["ok"] and [s["code"] for s in out["signs"]] == ["UNKNOWN", "P.106b"]
    assert [s["id"] for s in out["signs"]] == ["s1", "s2"] and out["not_in_catalog"] == ["s1"]
    assert [n["id"] for n in out["local_notices"]] == ["n1"] and [x["id"] for x in out["ignore_in_scoring"]] == ["n1"]
    res = C.check_record(rec)
    assert res["ok"] and res["boxes"][1]["sign"] is None and res["boxes"][1]["id"] == "n1"
    assert [s["id"] for s in res["scene_graph"]["signs"]] == ["s1", "s2"]      # the preview matches the export


def test_a_local_notice_carries_no_plate():
    box = {"box": [10, 10, 90, 60], "code": S.NOT_IN_CATALOG, "aux_plate": True, "unreadable": False,
           "local_notice": "CẤM ĐỖ XE", "plates": [{"box": [10, 60, 90, 80], "kind": "time"}]}
    res = C.check_record({"image_id": "train_0_17", "boxes": [box]})
    assert not res["ok"] and res["boxes"][0]["errors"][0]["path"] == "aux_plate"
    assert not C.export_signs({"image_id": "train_0_17", "boxes": [box]})["ok"]


def test_the_owner_conventions_are_in_the_help_and_the_guide():
    guide = (HERE.parents[1] / "docs" / "annotation" / "vlsp_boxes_guide.md").read_text(encoding="utf-8")
    help_ = {k: " ".join(v) for k, v in C.HELP.items()}
    assert "trong khu dân cư" in help_["Road.type"] and "rào hộ lan" in help_["Road.type"]
    assert "chiều xe của camera" in help_["Road.lanes"]
    assert "dải cây" in help_["Road.divided"] and "vạch sơn → không" in help_["Road.divided"]
    assert "car chỉ khi không rõ loại ô tô" in help_["SceneVehicle.class"]
    for text in ("trong khu dân cư", "chiều xe của camera", "chỉ có vạch sơn", "passenger_car", "car chỉ khi không rõ loại ô tô",
                 "ignore_in_scoring", "khác `docs/gold_signs_guide.md`", "flashing", "speed_kmh",
                 "xe buýt", "city_bus", "NGÀY LẺ", "days odd", "unreadable_plates", "distance_m", "P.127 hoặc R.306"):
        assert text in guide, text


def test_the_earlier_decisions_still_hold(tmp_path):
    ex = {k: " ".join(" ".join(r) for r in rows) for k, rows in C.EXAMPLES.items()}
    assert "TRỪ XE BUÝT" in ex["exception"] and "city_bus" in ex["exception"] and C.LABELS["VehicleClass"]["city_bus"] == "xe buýt"
    assert "kind text" in ex["rules (biển chính)"]                         # several (vehicle, time) pairs -> rules + kind text
    assert "NGÀY LẺ" in ex["time"] and "days: odd" in ex["time"]           # "NGÀY LẺ" -> kind time, days odd
    speeds = " ".join(C.HELP["GuideBoard.speeds"])
    assert "Chỉ đĩa tốc độ in trên bảng" in speeds and "P.127/R.306" in speeds      # a separate disc is its own box
    out = tmp_path / "boxes.jsonl"                                          # boxes.jsonl is append-only
    S.append({"image_id": "a", "annotator": "An", "n": 1}, out)
    first = out.read_text(encoding="utf-8")
    S.append({"image_id": "a", "annotator": "An", "n": 2}, out)
    assert out.read_text(encoding="utf-8").startswith(first) and len(out.read_text(encoding="utf-8").splitlines()) == 2
    assert S.latest(out)[("a", "An")]["n"] == 2                            # the last line wins, the first is kept


# ---------- the second labelling set: vlsp_train_clean (owner, 2026-12-23) ----------

def test_the_clean_train_set_is_the_70_finetune_images_and_never_train_dev_or_validation():
    clean = S.set_images("vlsp_train_clean")
    split = json.loads(S.FINETUNE_SPLIT.read_text(encoding="utf-8"))
    val = set(json.loads(S.VALIDATION_SPLIT.read_text(encoding="utf-8"))["images"])
    assert len(clean) == 70 and set(clean) == set(split["train"]["images"])
    assert not set(clean) & set(S.dev_images()) and not set(clean) & val
    assert all(i.startswith("train_") for i in clean)
    assert S.SETS["vlsp_train_clean"][1] == S.ROOT / "data/annotations/vlsp_train_boxes_v1"
    assert S.SETS["train_dev"][1] == S.OUT_DIR                       # train_dev labels stay where they were


def test_the_clean_set_is_refused_if_it_holds_a_held_out_image(tmp_path, monkeypatch):
    dev = S.dev_images()[0]
    split = tmp_path / "ft.json"
    split.write_text(json.dumps({"train": {"images": ["train_0_10", dev]}}), encoding="utf-8")
    monkeypatch.setattr(S, "FINETUNE_SPLIT", split)
    with pytest.raises(SystemExit):
        S.set_images("vlsp_train_clean")
    # a train image in a duplicate group with a public image is refused too
    split.write_text(json.dumps({"train": {"images": ["train_0_10"]}}), encoding="utf-8")
    dup = tmp_path / "dup.json"
    dup.write_text(json.dumps({"groups": [{"splits": ["public", "train"], "images": [
        {"split": "public", "image_id": "public_test_0_9"}, {"split": "train", "image_id": "train_0_10"}]}]}),
        encoding="utf-8")
    monkeypatch.setattr(S, "DUPLICATES", dup)
    with pytest.raises(SystemExit):
        S.set_images("vlsp_train_clean")
    with pytest.raises(SystemExit):
        S.set_images("public")


def test_each_set_serves_and_saves_only_its_own_images(tmp_path):
    clean, dev = set(S.set_images("vlsp_train_clean")), set(S.dev_images())
    codes = {c["code"] for c in S.catalog()}
    for bad in ("public_test_0_1", "private_test_0_1", sorted(dev)[0]):
        with pytest.raises(PermissionError):
            S.image_file(bad, clean)
        with pytest.raises(ValueError):
            S.clean_record(_body(image_id=bad), clean, codes)
    with pytest.raises(PermissionError):
        S.image_file(sorted(clean)[0], dev)
    img = sorted(clean)[0]
    f = tmp_path / "vlsp_train_boxes_v1" / "boxes.jsonl"
    S.append(S.clean_record(_body(image_id=img), clean, codes), f)
    rec = S.latest(f)[(img, "An")]
    assert set(rec) == {"image_id", "annotator", "part", "saved_at", "image_size", "no_signs", "done", "boxes"}


def test_the_clean_set_has_its_own_assignment_in_its_own_folder(tmp_path):
    a = S.assignment("vlsp_train_clean", out_dir=tmp_path)
    assert (tmp_path / "assignment.json").exists()
    assert set(a["shared"]).union(*map(set, a["parts"].values())) == set(S.set_images("vlsp_train_clean"))
    assert "VLSP train (clean)" in a["what"] and "64 in 4 parts" in a["what"]
    assert S.assignment("vlsp_train_clean", out_dir=tmp_path) == a                # kept once made


def test_the_server_takes_the_set_and_writes_to_that_sets_file():
    src = (HERE / "server.py").read_text(encoding="utf-8")
    assert '"--set"' in src and "append(record, self.boxes)" in src and "latest(self.boxes)" in src
    page = (HERE / "index.html").read_text(encoding="utf-8")
    assert "CFG.images.length" in page and "Tất cả 60 ảnh" not in page


def test_the_review_page_takes_the_set_and_writes_its_own_file(tmp_path, monkeypatch):
    R = _load("review_page")
    from PIL import Image
    img = S.set_images("vlsp_train_clean")[0]
    labels, images, out = tmp_path / "labels", tmp_path / "images", tmp_path / "reports" / "clean_review.html"
    images.mkdir()
    Image.new("RGB", (800, 600)).save(images / f"{img}.jpg")
    codes = {c["code"] for c in S.catalog()}
    S.append(S.clean_record(_body(image_id=img, done=True), {img}, codes), labels / "boxes.jsonl")
    monkeypatch.setitem(S.SETS, "vlsp_train_clean", ("VLSP train (clean)", labels))
    monkeypatch.setitem(R.OUTS, "vlsp_train_clean", out)
    monkeypatch.setattr(S, "TRAIN_IMAGES", images)
    R.main(["--set", "vlsp_train_clean"])
    page = out.read_text(encoding="utf-8")
    assert "Soát khung biển báo, VLSP train (clean)" in page and f"{img} k1" in page and "1/70 ảnh" in page
    assert (labels / "assignment.json").exists()                       # its own assignment, in its own folder
    assert R.OUTS["train_dev"] == S.ROOT / "reports/vlsp_boxes_review.html"     # the train_dev page is untouched
    # a record of an image outside the set is refused
    S.append(S.clean_record(_body(image_id="train_0_17"), {"train_0_17"}, codes), labels / "boxes.jsonl")
    with pytest.raises(SystemExit):
        R.main(["--set", "vlsp_train_clean"])
