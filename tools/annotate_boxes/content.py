"""Stage 2 of the VLSP box labelling: what a sign and its auxiliary plates say.

The form the page shows is generated here from the Pydantic models in vqa/schemas.py
(Sign, Plate, ConditionGroup, LaneSpec, VehicleSpec, Condition, TimeWindow): field names,
types, enums and the HH:MM pattern all come from the models, so a model change shows up
in the form (and the tests fail until its help text is written). Only these are written
by hand, each checked by a test against the model or the code it comes from:

- HELP: one Vietnamese line and one example per field (docs/gold_signs_guide.md, CLAUDE.md);
- KIND_FIELDS: which plate fields each kind shows, as vqa/reasoning/facts.py reads them;
- labels: Vietnamese names of enum values, from vqa/answer/template.py where it has them;
- UNITS: the sign units docs/gold_signs_guide.md lists.

Labels are checked with the models themselves (Plate.model_validate per plate, then
Sign.model_validate for the cross-field rules), and the per-image export goes through
vqa/perception/wire.py exactly as a model's scene reply does.

Nothing here reads a model output, a cache, a log or another split: every value is typed
by the annotator.
"""

from __future__ import annotations

import re
import sys
import types
from enum import Enum
from pathlib import Path
from typing import Annotated, Any, Literal, Union, get_args, get_origin

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pydantic import BaseModel, ValidationError  # noqa: E402

from vqa.answer.template import ACTION_VI, DAYS_VI, LIMIT_ATTR_VI, LIMIT_OP_VI, VEHICLE_VI  # noqa: E402
from vqa.perception.guide import BOARD_CODES  # noqa: E402  ("I.", "IE.": the codes read as guide boards)
from vqa.schemas import (  # noqa: E402
    GUIDE_SCHEMA_VERSION, ConditionGroup, GuideBoard, LaneSpec, Plate, Road, RoadMarking, SceneGraph, SceneVehicle, Sign, TrafficSignal,
)

UNKNOWN = "UNKNOWN"
NOT_IN_CATALOG = "NOT_IN_CATALOG"

# docs/gold_signs_guide.md, "value, unit": "the number on the sign and its unit: km/h, t, m, seats"
UNITS = ["km/h", "t", "m", "seats"]

# The main sign's own fields in the form (its code and box come from stage 1; plates have boxes).
SIGN_FIELDS = ["value", "unit", "rules", "lanes"]

# Plate fields per kind, as vqa/reasoning/facts.py (sign_facts) reads them; kind, code and text are
# shown for every kind (facts.py reads every plate's text for "trừ chủ nhật"-style days).
# distance_m: engine.py reads it from an S.501 plate for the sign's scope.
# tests/test_annotate_boxes.py checks this table against sign_facts.
COMMON_PLATE_FIELDS = ["kind", "code", "text"]
KIND_FIELDS: dict[str, list[str]] = {
    "time": ["time_windows", "days"],
    "vehicle": ["vehicles"],
    "exception": ["vehicles"],
    "lane": ["lanes"],
    "distance": ["distance_m"],
    "text": [],
    "local": ["vehicles", "actions", "time_windows", "days", "rules"],
}

# Plate codes the catalog has, and the kind vqa/schemas.py's PlateKind comments give them; picking
# the code fills an empty kind (the annotator can change it). S.501 has no kind there.
CODE_KIND = {"S.508a": "time", "S.508b": "time", "S.505a": "vehicle", "S.H,6": "exception", "S.504": "lane"}

# Vietnamese labels for enum values. From vqa/answer/template.py where it has them.
PLATE_KIND_VI = {
    "time": "giờ (S.508)",
    "vehicle": "chỉ áp dụng cho loại xe (S.505a)",
    "exception": "ngoại lệ: không áp dụng cho xe (S.H,6)",
    "lane": "chỉ áp dụng cho làn (S.504)",
    "distance": "khoảng cách / phạm vi (m)",
    "text": "chữ khác (S.509 hoặc biển phụ chữ khác)",
    "local": "biển tự làm của địa phương (không có trong QCVN 41)",
}
DIRECTION_VI = {"straight": "đi thẳng", "left": "rẽ trái", "right": "rẽ phải", "u_turn": "quay đầu",
                "slight_left": "chếch trái", "slight_right": "chếch phải", "none": "không có mũi tên"}
# The arrow drawn beside each direction in the form (LaneSpec.directions, GuideEntry.direction).
ARROWS = {"straight": "↑", "left": "←", "right": "→", "slight_left": "↖", "slight_right": "↗", "u_turn": "↶", "none": "·"}
SPEED_KIND_VI = {"max": "tốc độ tối đa (đĩa viền đỏ)", "min": "tốc độ tối thiểu (đĩa nền xanh)"}
# Which label table a Literal field uses ("Model.field" -> LABELS key).
LITERAL_LABELS = {"LaneSpec.directions": "direction", "GuideEntry.direction": "direction", "BoardSpeed.kind": "speed_kind",
                  "TrafficSignal.arrow": "direction"}
# Number fields typed with a unit and stored in metres (the page converts: "4 km" -> 4000).
METRE_FIELDS = {"Plate.distance_m", "GuideEntry.distance_m"}
DISTANCE_UNITS = {"km": 1000, "m": 1}
OP_SYMBOL = {"gt": ">", "ge": "≥", "lt": "<", "le": "≤"}
LABELS: dict[str, dict[str, str]] = {
    "VehicleClass": VEHICLE_VI,
    "Action": ACTION_VI,
    "VehicleAttr": LIMIT_ATTR_VI,
    "CompareOp": {k: f"{OP_SYMBOL[k]} ({v})" for k, v in LIMIT_OP_VI.items()},
    "DayParity": DAYS_VI,
    "PlateKind": PLATE_KIND_VI,
    "direction": DIRECTION_VI,
    "speed_kind": SPEED_KIND_VI,
    # the whole-image form (road, markings, signals, vehicles; prompts/scene/v6/spec.md)
    "RoadType": {"urban": "đô thị", "rural": "ngoài đô thị", "expressway": "đường cao tốc", "unknown": "không xác định"},
    "VehicleAction": {"driving": "đang chạy", "go_straight": "đi thẳng", "turn_left": "rẽ trái", "turn_right": "rẽ phải",
                      "u_turn": "quay đầu", "overtake": "vượt xe", "stop": "dừng", "park": "đỗ",
                      "crossing_line": "đè / vượt vạch", "unknown": "không rõ (ảnh tĩnh không cho thấy)"},
    "RoadMarking.kind": {"center": "vạch giữa hai chiều", "lane_line": "vạch phân làn cùng chiều", "edge": "vạch mép đường",
                         "hatched": "vùng kẻ sọc", "stop_line": "vạch dừng"},
    "RoadMarking.pattern": {"solid": "nét liền", "dashed": "nét đứt", "double_solid": "hai vạch liền",
                            "solid_dashed": "liền bên trái, đứt bên phải", "dashed_solid": "đứt bên trái, liền bên phải"},
    "RoadMarking.colour": {"white": "trắng", "yellow": "vàng"},
    "TrafficSignal.kind": {"vehicle": "đèn cho xe", "pedestrian": "đèn cho người đi bộ"},
    "TrafficSignal.colour": {"red": "đỏ", "yellow": "vàng", "green": "xanh", "off": "tắt"},
}

# Fields the forms leave out: kept at the model's default (owner, 2026-12-22: "confidence để mặc định";
# vehicle ids are numbered v1, v2, ... on export; speed_kmh is not asked for).
EXCLUDED = {"RoadMarking.confidence", "TrafficSignal.confidence", "SceneVehicle.confidence", "SceneVehicle.id",
            "SceneVehicle.speed_kmh"}
SCENE_FIELDS = ["road", "vehicles", "signals"]

# One line and one example per field: "Model.field" -> (what to write, example).
HELP: dict[str, tuple[str, str]] = {
    "Sign.value": ("Con số in trên biển chính (tốc độ, tải trọng, chiều cao, số chỗ…). Để trống nếu biển không có số. "
                   "Biển làn ghi tốc độ ở 'Bảng làn', không ghi ở đây.",
                   "P.127 ghi 50 → 50; P.106b ghi 2,5t → 2.5"),
    "Sign.unit": ("Đơn vị của con số: km/h, t (tấn), m (mét), seats (số chỗ).", "P.127 → km/h; P.106b → t; P.107a 29 chỗ → seats"),
    "Sign.rules": ("Bảng nhiều cặp (xe, giờ): khi biển phụ ghi nhiều nhóm xe, mỗi nhóm một khung giờ riêng. "
                   "Mỗi nhóm một dòng. Dùng thay cho biển phụ kind time/vehicle, không dùng cả hai.",
                   "'Xe tải ≤1,5t: 6h-9h, 16h-19h30; xe tải >1,5t: 6h-21h' → 2 nhóm"),
    "Sign.lanes": ("Bảng làn (P.127b, P.127c, R.412, R.415…): mỗi làn một dòng, hoặc mỗi làn và nhóm xe một dòng. "
                   "Làn 1 là làn ngoài cùng bên trái.",
                   "P.127b 3 làn 80/60/60 → làn 1 max 80, làn 2 max 60, làn 3 max 60"),
    "ConditionGroup.vehicles": ("Các xe của nhóm này. Để trống = mọi xe mà biển áp dụng.", "xe tải, trọng tải toàn bộ > 1.5"),
    "ConditionGroup.time_windows": ("Khung giờ của nhóm, dạng HH:MM. Để trống = cả ngày.", "6h-9h → 06:00–09:00"),
    "ConditionGroup.days": ("Chỉ khi biển ghi ngày chẵn hoặc ngày lẻ.", "'Ngày lẻ' → odd"),
    "ConditionGroup.text": ("Chữ của nhóm này, nguyên văn (không bắt buộc).", "XE TẢI > 1,5T: 6H-21H"),
    "LaneSpec.lane": ("Số làn, đếm từ trái sang, bắt đầu từ 1.", "làn ngoài cùng bên trái → 1"),
    "LaneSpec.vehicles": ("Xe của dòng này. Để trống = mọi xe trên làn đó.", "làn ô tô con → xe ô tô con"),
    "LaneSpec.max_speed": ("Tốc độ tối đa ghi cho làn (km/h).", "80"),
    "LaneSpec.min_speed": ("Tốc độ tối thiểu ghi cho làn (km/h), nếu có.", "60"),
    "LaneSpec.directions": ("Mũi tên trên làn (biển R.411). Bỏ trống với biển khác.", "mũi tên thẳng và phải → đi thẳng, rẽ phải"),
    "Plate.kind": ("Loại biển phụ: giờ, loại xe, ngoại lệ, làn, khoảng cách, chữ khác, hay biển tự làm của địa phương. "
                   "Chọn kind trước: form chỉ hiện các trường của kind đó.",
                   "'Trừ xe buýt' → exception; '6h-22h' → time; biển đỏ chữ trắng tự làm → local"),
    "Plate.code": ("Mã biển phụ nếu nhận ra (có hình để so). Không chắc thì để trống.", "S.508a"),
    "Plate.text": ("Chữ trên biển phụ, ghi nguyên văn (giữ dấu, giữ chữ hoa). Biển local bắt buộc có.",
                   "TRỪ XE BUÝT; 6h-22h; CẤM ĐỖ XE NGÀY LẺ"),
    "Plate.time_windows": ("Các khung giờ, dạng HH:MM (24 giờ). Mỗi khung một dòng. Khung qua nửa đêm: giờ kết thúc nhỏ hơn giờ bắt đầu.",
                           "'6h-22h' → 06:00–22:00; '6h30-8h, 16h30-18h30' → 2 dòng"),
    "Plate.days": ("Chỉ khi biển ghi ngày chẵn hoặc ngày lẻ.", "'Ngày chẵn' → even"),
    "Plate.vehicles": ("Các loại xe biển phụ nêu tên, kèm điều kiện nếu có.",
                       "'Trừ xe buýt' → xe buýt (kind exception); 'xe khách' = coach; 'xe ba bánh' = motor_tricycle"),
    "Plate.actions": ("Chỉ với biển local: các hành vi biển cấm (thay cho hành vi của biển chính).",
                      "'CẤM ĐỖ XE' → đỗ xe"),
    "Plate.rules": ("Chỉ với biển local ghi nhiều cặp (xe, giờ): mỗi cặp một nhóm.", "'Ô tô: 6h-9h; xe máy: 16h-19h' → 2 nhóm"),
    "Plate.lanes": ("Các làn biển áp dụng (S.504), đếm từ trái, cách nhau bằng dấu phẩy.", "'Làn 1, làn 2' → 1, 2"),
    "Plate.distance_m": ("Khoảng cách hoặc chiều dài ghi trên biển, đổi ra mét.", "'500m' → 500; '1,2 km' → 1200"),
    "TimeWindow.start": ("Giờ bắt đầu, HH:MM.", "6h → 06:00"),
    "TimeWindow.end": ("Giờ kết thúc, HH:MM (24:00 = hết ngày).", "22h → 22:00; 19h30 → 19:30"),
    "VehicleSpec.class": ("Loại xe (tên theo vqa/schemas.py VehicleClass).",
                          "'xe khách' → coach; 'xe ba bánh', 'xe lam' → motor_tricycle; 'các loại xe' → every_vehicle"),
    "VehicleSpec.conditions": ("Điều kiện số của loại xe, nếu biển ghi.", "'xe tải trên 1,5 tấn' → trọng tải toàn bộ > 1.5"),
    "Condition.attr": ("Đại lượng: khối lượng, số chỗ, chiều cao…", "trọng tải toàn bộ (gross_t)"),
    "Condition.op": ("So sánh: > trên, ≥ từ, < dưới, ≤ không quá.", "'trên 1,5 tấn' → >"),
    "Condition.value": ("Con số (dấu chấm hoặc dấu phẩy đều được).", "1.5"),
    # the whole image (conventions of prompts/scene/v6/spec.md)
    "SceneGraph.road": ("Con đường camera đang đi. Ô nào không thấy rõ thì để 'không thấy rõ'.", "đường phố 2 làn có ngã tư phía trước"),
    "SceneGraph.vehicles": ("Chỉ xe đang rõ ràng làm việc mà biển có thể quy định (rẽ, dừng, đỗ, vượt, đi trong làn có biển làn). "
                            "Không thì để trống.", "ô tô con đỗ dưới biển cấm đỗ → passenger_car, park"),
    "SceneGraph.signals": ("Đèn giao thông hướng về đường của camera, mỗi đèn đang sáng một dòng "
                           "(đèn đỏ tròn và mũi tên xanh rẽ trái cùng sáng → 2 dòng). Không có thì để trống.",
                           "đèn đỏ tròn, đếm ngược 25 → vehicle, red, không mũi tên, 25"),
    # owner, 2026-12-22: road.type, lanes and divided as below
    "Road.type": ("urban: trong khu dân cư (nhà, cửa hàng liền nhau hai bên); rural: ngoài khu dân cư; "
                  "expressway: đường cao tốc (biển IE, rào hộ lan). Không rõ → 'không thấy rõ' (lưu là unknown).",
                  "phố có cửa hàng liền nhau hai bên → urban"),
    "Road.lanes": ("Chỉ đếm làn theo chiều xe của camera. Không đếm được thì để trống.", "chiều của camera có 3 làn → 3"),
    "Road.intersection_ahead": ("Có nút giao (ngã ba, ngã tư) ngay phía trước không.", "thấy ngã tư phía trước → có"),
    "Road.divided": ("Có: giữa hai chiều có dải phân cách cứng (bê tông, rào, dải cây). Chỉ có vạch sơn → không.",
                     "dải cây giữa hai chiều → có; chỉ có vạch vàng → không"),
    "Road.markings": ("Vạch sơn trên đường camera đang đi, chỉ những vạch thấy rõ; mỗi vạch một dòng.",
                      "vạch vàng liền giữa đường → center, solid, yellow"),
    "RoadMarking.kind": ("center: giữa hai chiều; lane_line: giữa hai làn cùng chiều; edge: mép đường; "
                         "hatched: vùng kẻ sọc; stop_line: vạch dừng ngang làn.", "vạch đứt trắng giữa 2 làn cùng chiều → lane_line"),
    "RoadMarking.pattern": ("Kiểu nét, nhìn dọc theo đường: solid_dashed = liền bên trái, đứt bên phải; dashed_solid ngược lại.",
                            "hai vạch vàng liền → double_solid"),
    "RoadMarking.colour": ("Màu vạch.", "vàng"),
    "RoadMarking.between": ("Với lane_line: hai làn mà vạch ngăn cách (làn 1 = trái cùng), cách nhau bằng dấu phẩy.", "1, 2"),
    "TrafficSignal.kind": ("Đèn cho xe hay cho người đi bộ.", "đèn hình người đi bộ → pedestrian"),
    "TrafficSignal.colour": ("Màu đèn đang sáng; off nếu đèn tắt.", "đỏ"),
    "TrafficSignal.arrow": ("Hướng mũi tên của đèn; 'không có mũi tên' với đèn tròn.", "mũi tên xanh rẽ trái → rẽ trái"),
    "TrafficSignal.flashing": ("Đèn đang nhấp nháy không (ảnh tĩnh thường không thấy: để mặc định).", "vàng nhấp nháy → có"),
    "TrafficSignal.countdown": ("Số giây đếm ngược trên đèn, nếu có.", "25"),
    "SceneVehicle.class": ("Loại xe. 'Ô tô con' là passenger_car; car chỉ khi không rõ loại ô tô.",
                           "ô tô con → passenger_car; ô tô không rõ loại → car; xe máy → motorbike"),
    "SceneVehicle.lane": ("Làn xe đang đi (1 = trái cùng), nếu rõ.", "2"),
    "SceneVehicle.action": ("Việc xe đang làm; 'không rõ' khi ảnh tĩnh không cho thấy.", "xe đang rẽ trái → turn_left"),
    "SceneVehicle.target": ("Chỉ khi vượt: loại xe bị vượt.", "vượt xe tải → truck"),
    # guide boards (schema 1.3; conventions of prompts/scene/v5-guide/spec.md)
    "GuideBoard.entries": ("Mỗi dòng địa danh hoặc số hiệu đường trên bảng một dòng, từ trên xuống.",
                           "'VSIP 4Km ↑' → 1 dòng: text VSIP, 4 km, đi thẳng"),
    "GuideBoard.speeds": ("Chỉ đĩa tốc độ in trên bảng: max (viền đỏ) hay min (nền xanh) và con số. Đĩa gắn riêng là một biển: "
                          "vẽ khung P.127/R.306, không ghi ở đây.",
                          "đĩa đỏ 80 → max 80; đĩa xanh 60 → min 60"),
    "GuideBoard.route": ("Biển số hiệu đường trên bảng, ghi như in.", "QL1A; CT.01"),
    "GuideBoard.other": ("Các dòng chữ khác trên bảng, mỗi dòng một hàng (tiêu đề, 'ĐỊA PHẬN', 'LỐI RA', số điện thoại, cột km).",
                         "EXPRESSWAY"),
    "GuideEntry.text": ("Dòng chữ đúng như in, giữ dấu và chữ hoa, không kèm khoảng cách.", "KHU CÔNG NGHIỆP; TP. A; QL 0"),
    "GuideEntry.distance_m": ("Khoảng cách in cùng dòng: gõ số và chọn đơn vị km hoặc m, tự đổi ra mét. Để trống nếu không có.",
                              "'4Km' → 4 km = 4000 m; '150 M' → 150 m"),
    "GuideEntry.direction": ("Mũi tên đi cùng dòng; 'không có mũi tên' khi dòng không có mũi tên.", "mũi tên chỉ lên → đi thẳng"),
    "BoardSpeed.kind": ("max: đĩa viền đỏ (tốc độ tối đa); min: đĩa nền xanh (tốc độ tối thiểu).", "đĩa đỏ 80 → max"),
    "BoardSpeed.value": ("Con số trên đĩa (km/h).", "80"),
}

# Not a Sign field: the text of a NOT_IN_CATALOG box (docs/gold_signs_guide.md, `local_notice`: a standalone
# local notice, its text verbatim). Kept in the label record and exported apart, never inside a Sign.
NOTICE_FIELD = {"name": "local_notice", "type": "str", "optional": True, "required": False,
                "help": "Chỉ với khung NOT_IN_CATALOG là bảng thông báo địa phương đứng riêng: chữ trên bảng, nguyên văn "
                        "(giữ dấu, giữ chữ hoa). Có chữ thì khung không còn là biển: không vào signs, chỉ vào local_notices "
                        "(kèm khung) và được bỏ qua khi chấm Test 2. Để trống nếu đây là một biển lạ, không phải bảng chữ.",
                "example": "KHU VỰC CẤM DỪNG XE TẢI"}

# The full example table behind the "?" button: per kind, a plate as written and as filled in.
EXAMPLES: dict[str, list[tuple[str, str]]] = {
    "time": [("6h-22h", "time_windows: 06:00–22:00"),
             ("6h30-8h, 16h30-18h30", "time_windows: 06:30–08:00, 16:30–18:30"),
             ("22h-6h", "time_windows: 22:00–06:00 (qua nửa đêm)"),
             ("NGÀY LẺ", "days: odd (kind time, không có giờ)")],
    "vehicle": [("Hình xe tải trên biển phụ S.505a", "vehicles: xe ô tô tải (truck)"),
                ("XE KHÁCH", "vehicles: xe khách (coach)")],
    "exception": [("TRỪ XE BUÝT", "kind exception, vehicles: xe buýt (city_bus)"),
                  ("Trừ xe ba bánh", "vehicles: xe ba bánh có động cơ (motor_tricycle)")],
    "lane": [("Làn 1, làn 2 (S.504)", "lanes: 1, 2")],
    "distance": [("500 m", "distance_m: 500"), ("1,2 km", "distance_m: 1200")],
    "text": [("Chữ khác mà kind trên không diễn tả được", "chỉ ghi text nguyên văn")],
    "local": [("CẤM ĐỖ XE TỪ 6H-18H (biển đỏ tự làm)",
               "text nguyên văn, actions: đỗ xe, time_windows: 06:00–18:00"),
              ("CẤM CÁC LOẠI XE TẢI", "text nguyên văn, vehicles: xe ô tô tải"),
              ("XE BUÝT ĐƯỢC PHÉP ĐI", "text nguyên văn, vehicles: xe buýt (engine hiểu 'được phép' là ngoại lệ)")],
    "rules (biển chính)": [("Xe tải ≤1,5t: 6h-9h và 16h-19h30; xe tải >1,5t: 6h-21h",
                            "2 nhóm: [truck, gross_t ≤ 1.5; 06:00–09:00, 16:00–19:30], [truck, gross_t > 1.5; 06:00–21:00]; "
                            "biển phụ đó chọn kind text, không chọn time/vehicle")],
    "lanes (biển chính)": [("P.127c: làn 1 ô tô 80, làn 2 ô tô 60, xe máy 50",
                            "3 dòng: [1, car, max 80], [2, car, max 60], [2, motorbike, max 50]")],
}


# --------------------------------------------------------------------------- #
# The form, generated from the models
# --------------------------------------------------------------------------- #

def _labels_for(enum_name: str, values: list[str]) -> list[dict]:
    names = LABELS.get(enum_name, {})
    return [{"value": v, "label": names.get(v, v)} for v in values]


def _type_spec(ann: Any, owner: str) -> dict:
    """The widget for one annotation (unwrapping Annotated / Optional / list)."""
    meta: list[Any] = []
    while get_origin(ann) is Annotated:
        ann, *more = get_args(ann)
        meta += more
    optional = False
    if get_origin(ann) in (Union, types.UnionType):
        args = [a for a in get_args(ann) if a is not type(None)]
        optional, ann = True, args[0]
    spec: dict[str, Any]
    if get_origin(ann) is list:
        spec = {"type": "list", "item": _type_spec(get_args(ann)[0], owner)}
    elif get_origin(ann) is Literal:
        key = LITERAL_LABELS.get(owner, owner)
        spec = {"type": "enum", "enum": key, "options": _labels_for(key, list(get_args(ann)))}
        if key == "direction":
            for o in spec["options"]:
                o["icon"] = ARROWS[o["value"]]
    elif isinstance(ann, type) and issubclass(ann, Enum):
        spec = {"type": "enum", "enum": ann.__name__, "options": _labels_for(ann.__name__, [e.value for e in ann])}
    elif isinstance(ann, type) and issubclass(ann, BaseModel):
        spec = {"type": "object", "model": ann.__name__, "fields": model_fields(ann)}
    elif ann is bool:
        spec = {"type": "bool"}
    elif ann is float:
        spec = {"type": "number"}
    elif ann is int:
        spec = {"type": "int"}
    elif ann is str:
        spec = {"type": "str"}
    else:
        raise TypeError(f"{owner}: no widget for {ann!r}")
    for m in meta:                                   # pydantic keeps Field() constraints in metadata
        for c in getattr(m, "metadata", [m]):
            if getattr(c, "pattern", None):
                spec["pattern"] = c.pattern
                if spec["type"] == "str" and "[0-5]\\d" in c.pattern:
                    spec["type"] = "time"            # the HH:MM pattern of TimeWindow
            if getattr(c, "ge", None) is not None:
                spec["min"] = c.ge
    spec["optional"] = optional
    return spec


def model_fields(model: type[BaseModel], only: list[str] | None = None) -> list[dict]:
    out = []
    for name, f in model.model_fields.items():
        if only is not None and name not in only:
            continue
        key = f.alias or name
        if f"{model.__name__}.{key}" in EXCLUDED:
            continue
        spec = _type_spec(f.annotation if not f.metadata else Annotated[(f.annotation, *f.metadata)], f"{model.__name__}.{name}")
        text, example = HELP.get(f"{model.__name__}.{key}", ("", ""))
        out.append({"name": key, **spec, "required": f.is_required(), "help": text, "example": example})
        if f"{model.__name__}.{key}" in METRE_FIELDS:
            out[-1]["units"] = DISTANCE_UNITS
    if only is not None:
        out.sort(key=lambda s: only.index(s["name"]))
    return out


def form_spec() -> dict:
    """What the page renders: the main sign's fields and the plate's, with labels and help."""
    sign = model_fields(Sign, SIGN_FIELDS)
    for f in sign:
        if f["name"] == "unit":                      # str in the model; the guide's four units
            f.update(type="enum", enum="unit", options=[{"value": u, "label": u} for u in UNITS])
    return {
        "sign": sign,
        "notice": NOTICE_FIELD,
        "plate": model_fields(Plate),
        "board": model_fields(GuideBoard),
        "scene": model_fields(SceneGraph, SCENE_FIELDS),
        "board_prefixes": list(BOARD_CODES),
        "common_plate_fields": COMMON_PLATE_FIELDS,
        "kind_fields": KIND_FIELDS,
        "code_kind": CODE_KIND,
        "examples": EXAMPLES,
    }


# --------------------------------------------------------------------------- #
# Cleaning what the page sends (stored as typed, even when not valid yet)
# --------------------------------------------------------------------------- #

MAX_LIST = 50
MAX_STR = 300


def _clean_value(spec: dict, v: Any) -> Any:
    t = spec["type"]
    if v is None or v == "" or v == [] or v == {}:
        return None
    if t == "list":
        if isinstance(v, str) and spec["item"]["type"] == "int":      # "1, 2" for lanes
            v = [x for x in re.split(r"[,\s;]+", v) if x]
        if not isinstance(v, list):
            return None
        items = [_clean_value(spec["item"], x) for x in v[:MAX_LIST]]
        if spec["item"]["type"] == "object":
            items = [x if x is not None else {} for x in items]       # keep empty rows the annotator added
        else:
            items = [x for x in items if x is not None]
        return items or None
    if t == "object":
        if not isinstance(v, dict):
            return None
        return {f["name"]: c for f in spec["fields"] if (c := _clean_value(f, v.get(f["name"]))) is not None}
    if t == "bool":
        return v if isinstance(v, bool) else {"true": True, "false": False}.get(str(v).strip().lower())
    if isinstance(v, bool):
        return None
    if t in ("number", "int"):
        if isinstance(v, (int, float)):
            return v
        return str(v).strip().replace(",", ".")[:30] or None          # kept as typed; the model checks it
    return str(v).strip()[:MAX_STR] or None


def clean_content(raw: dict, spec: dict | None = None) -> dict:
    """The stage-2 keys of one main box, as typed: value, unit, value_unreadable, rules, lanes.
    Plates are cleaned by clean_plate (they also carry a box)."""
    spec = spec or form_spec()
    out: dict[str, Any] = {}
    for f in spec["sign"]:
        if (c := _clean_value(f, raw.get(f["name"]))) is not None:
            out[f["name"]] = c
    if raw.get("value_unreadable"):
        out["value_unreadable"] = True
    if raw.get("code") == NOT_IN_CATALOG and (c := _clean_value(NOTICE_FIELD, raw.get("local_notice"))) is not None:
        out["local_notice"] = c
    if is_board(raw.get("code")):
        board = _clean_value({"type": "object", "fields": spec["board"]}, raw.get("guide_board"))
        if board:
            out["guide_board"] = board
    return out


def is_board(code: Any) -> bool:
    """An I / IE code: a guide board (vqa/perception/guide.py BOARD_CODES)."""
    return isinstance(code, str) and code.startswith(BOARD_CODES)


def clean_scene(raw: Any, spec: dict | None = None) -> dict:
    """The whole-image form (road with markings, vehicles, signals), as typed."""
    spec = spec or form_spec()
    if not isinstance(raw, dict):
        return {}
    return _clean_value({"type": "object", "fields": spec["scene"]}, raw) or {}


def clean_plate(raw: dict, spec: dict | None = None) -> dict:
    """One plate's fields, as typed, keeping only the fields its kind shows. An unreadable plate
    keeps its kind only (if the annotator could tell it), beside its box."""
    spec = spec or form_spec()
    kind = raw.get("kind") if raw.get("kind") in KIND_FIELDS else None
    if raw.get("unreadable"):
        return {"unreadable": True, **({"kind": kind} if kind else {})}
    shown = set(COMMON_PLATE_FIELDS) | set(KIND_FIELDS.get(kind, []))
    out: dict[str, Any] = {}
    for f in spec["plate"]:
        if f["name"] in shown and (c := _clean_value(f, raw.get(f["name"]))) is not None:
            out[f["name"]] = c
    if raw.get("unreadable"):
        out["unreadable"] = True
    return out


# --------------------------------------------------------------------------- #
# Checking with the models, in Vietnamese
# --------------------------------------------------------------------------- #

_VALUE_ERRORS = {
    "a local plate keeps its text": "Biển phụ local phải ghi nguyên văn chữ trên biển (ô text).",
    "actions and rules are only read from local plates": "Chỉ biển phụ local mới có hành vi (actions) hoặc nhóm (rules).",
    "use either condition groups (rules) or vehicle/time plates, not both":
        "Biển đã có bảng nhiều cặp (rules) thì biển phụ không được là kind time hoặc vehicle: "
        "ghi các cặp vào rules và chọn kind text cho biển phụ đó.",
    "condition groups come from one place only":
        "Nhóm (xe, giờ) chỉ được ghi ở một chỗ: hoặc rules của biển chính, hoặc rules của biển phụ local.",
    "at most one local plate": "Mỗi biển chính có nhiều nhất một biển phụ local.",
}


def _vi(err: dict) -> str:
    t, ctx = err["type"], err.get("ctx") or {}
    if t == "missing":
        return "Chưa điền (bắt buộc)."
    if t in ("enum", "literal_error"):
        return "Giá trị không có trong danh sách."
    if t == "string_pattern_mismatch":
        return "Giờ phải dạng HH:MM, ví dụ 06:00 hoặc 19:30."
    if t in ("float_parsing", "float_type"):
        return "Phải là một số, ví dụ 1.5."
    if t in ("int_parsing", "int_type", "int_from_float"):
        return "Phải là số nguyên, ví dụ 2."
    if t == "greater_than_equal":
        return f"Phải lớn hơn hoặc bằng {ctx.get('ge')}."
    if t == "value_error":
        msg = str(ctx.get("error", err.get("msg", "")))
        for en, vi in _VALUE_ERRORS.items():
            if en in msg:
                return vi
        return "Không hợp lệ: " + msg
    return f"Không hợp lệ ({t}): {err.get('msg', '')}"


def _errors(prefix: str, e: ValidationError) -> list[dict]:
    out = []
    for x in e.errors():
        loc = ".".join(str(p) for p in x["loc"])
        out.append({"path": ".".join(p for p in (prefix, loc) if p), "msg": _vi(x)})
    return out


def _payload(d: dict, drop: tuple[str, ...]) -> dict:
    return {k: v for k, v in d.items() if k not in drop}


def sign_code(box: dict) -> str:
    code = box.get("code") or ""
    return UNKNOWN if not code or code == NOT_IN_CATALOG else code


def is_notice(box: dict) -> bool:
    """A standalone local notice: a NOT_IN_CATALOG box with its text typed (owner, 2026-12-22, as
    prompts/scene/v6/spec.md: not a sign). It stays a box in the tool, but is exported only in
    local_notices and skipped when Test 2 is scored. Unlike docs/gold_signs_guide.md, where such a
    board is an UNKNOWN sign."""
    return box.get("code") == NOT_IN_CATALOG and bool(str(box.get("local_notice") or "").strip())


def rank_ids(boxes: list[dict]) -> list[str]:
    """Sign ids by rank_top_down (docs/gold_signs_guide.md: 1 for the highest sign in the image):
    the box whose top edge is highest is s1. Ties keep the drawing order. Local notices are not
    signs: they are numbered n1, n2, ... in the same top-down order, and signs are ranked without them."""
    order = sorted(range(len(boxes)), key=lambda i: (boxes[i]["box"][1], i))
    ids = [""] * len(boxes)
    n_sign = n_notice = 0
    for i in order:
        if is_notice(boxes[i]):
            n_notice += 1
            ids[i] = f"n{n_notice}"
        else:
            n_sign += 1
            ids[i] = f"s{n_sign}"
    return ids


def wire_sign(box: dict, rank: int, plate_codes: set[str] | None = None) -> tuple[dict, list[dict], list[str]]:
    """(the sign in wire.py's reply format, errors keyed by path in the box, notes).

    An unreadable value is left out and named in the notes (docs/gold_signs_guide.md: "leave out
    what you can't read and say so in notes"). Unreadable plates are left out of the sign's plates
    and listed by `side_lists` (owner, 2026-12-22)."""
    errors: list[dict] = []
    notes: list[str] = []
    sid = f"s{rank}"
    w: dict[str, Any] = {"code": sign_code(box), "confidence": "low" if box.get("unreadable") else "high",
                         "rank": rank, "box": [int(v) for v in box["box"]]}
    if box.get("value_unreadable"):
        if box.get("value") not in (None, ""):
            errors.append({"path": "value", "msg": "Đã tích 'không đọc được số' thì để trống giá trị."})
        notes.append(f"{sid}: giá trị trên biển không đọc được")
    elif box.get("value") not in (None, ""):
        w["value"] = box["value"]
    if box.get("unit"):
        w["unit"] = box["unit"]
    for name in ("rules", "lanes"):
        if box.get(name):
            w[name] = box[name]
    plates = []
    for k, p in enumerate(box.get("plates") or []):
        if p.get("unreadable"):
            continue
        if p.get("code") and plate_codes is not None and p["code"] not in plate_codes:
            errors.append({"path": f"plates.{k}.code", "msg": "Mã biển phụ không có trong danh mục."})
        body = _payload(p, ("box", "unreadable"))
        try:
            Plate.model_validate(body)
            plates.append(body)
        except ValidationError as e:
            errors += _errors(f"plates.{k}", e)
    if box.get("plates") and not box.get("aux_plate"):
        errors.append({"path": "aux_plate", "msg": "Có khung biển phụ thì phải tích 'có biển phụ bên dưới'."})
    w["plates"] = plates
    return w, errors, notes


def side_lists(box: dict, sid: str) -> dict:
    """What a box adds beside its Sign (owner, 2026-12-22): the unreadable plates (main sign id,
    kind if chosen, box) and the text of a NOT_IN_CATALOG box (local_notice)."""
    out: dict[str, Any] = {
        "unreadable_plates": [{"sign": sid, "kind": p.get("kind"), "box": [int(v) for v in p["box"]]}
                              for p in box.get("plates") or [] if p.get("unreadable")]}
    if is_notice(box):
        out["local_notice"] = {"id": sid, "text": box["local_notice"], "box": [int(v) for v in box["box"]]}
    return out


def _notice_errors(box: dict) -> list[dict]:
    if box.get("plates"):
        return [{"path": "aux_plate", "msg": "Bảng thông báo địa phương (có chữ local_notice) không phải biển, "
                                            "nên không mang biển phụ: xóa khung biển phụ, hoặc xóa chữ nếu đây là một biển."}]
    return []


def check_box(box: dict, rank: int, plate_codes: set[str] | None = None) -> tuple[dict | None, list[dict], list[str]]:
    """(the Sign as one element of a scene graph's "signs", or None; errors; notes)."""
    w, errors, notes = wire_sign(box, rank, plate_codes)
    sign = {"id": f"s{rank}", "code": w["code"], "confidence": w["confidence"],
            "position": {"rank_top_down": rank, "box": w["box"]}, "plates": w["plates"]}
    for name in ("value", "unit", "rules", "lanes"):
        if name in w:
            sign[name] = w[name]
    for name, model in (("rules", ConditionGroup), ("lanes", LaneSpec)):
        for k, item in enumerate(sign.get(name) or []):
            try:
                model.model_validate(item)
            except ValidationError as e:
                errors += _errors(f"{name}.{k}", e)
    try:
        Sign.model_validate({"id": sign["id"], "code": sign["code"], **{k: sign[k] for k in ("value", "unit") if k in sign}})
    except ValidationError as e:
        errors += _errors("", e)
    if errors:
        return None, errors, notes
    try:
        s = Sign.model_validate(sign)                 # the cross-field rules
    except ValidationError as e:
        return None, [{"path": "sign", "msg": _vi(x)} for x in e.errors()], notes
    return s.model_dump(mode="json", by_alias=True), [], notes


def check_board(box: dict) -> tuple[dict | None, list[dict], list[dict]]:
    """(the box's GuideBoard as one element of a scene graph's guide_boards, or None; errors;
    warnings). Only for I / IE codes. A number in value/unit is a warning, not an error: the
    distance on a guide board is GuideEntry.distance_m, not the sign's value."""
    if not is_board(box.get("code")):
        return None, [], []
    warnings = []
    if box.get("value") not in (None, "") or box.get("unit"):
        warnings.append({"path": "value", "msg": "Mã I./IE. là bảng chỉ dẫn: số km trên bảng ghi vào distance_m của "
                                                  "'Bảng chỉ dẫn', không phải value. Chỉ giữ value nếu biển thật sự có số riêng."})
    raw = box.get("guide_board")
    if not raw:
        return None, [], warnings
    try:
        board = GuideBoard.model_validate(raw)
    except ValidationError as e:
        return None, _errors("guide_board", e), warnings
    return board.model_dump(mode="json"), [], warnings


def scene_parts(raw: dict | None) -> tuple[dict, list[dict]]:
    """The whole-image form as SceneGraph fields (road, vehicles numbered v1.., signals), and its
    errors by path ("scene.road.lanes", "scene.vehicles.0.class"). Each part is checked with its model."""
    raw = raw or {}
    out: dict[str, Any] = {}
    errors: list[dict] = []
    try:
        out["road"] = Road.model_validate(raw.get("road") or {}).model_dump(mode="json")
    except ValidationError as e:
        errors += _errors("scene.road", e)
    for name, model in (("vehicles", SceneVehicle), ("signals", TrafficSignal)):
        items = []
        for k, item in enumerate(raw.get(name) or []):
            body = {**item, "id": f"v{k + 1}"} if name == "vehicles" else item
            try:
                items.append(model.model_validate(body).model_dump(mode="json", by_alias=True))
            except ValidationError as e:
                errors += _errors(f"scene.{name}.{k}", e)
        out[name] = items
    return out, errors


def scene_graph(image_id: str, signs: list[dict], boards: list[dict], scene_raw: dict | None) -> tuple[dict | None, list[dict]]:
    """The whole SceneGraph of one image (everything but context), checked with SceneGraph.model_validate."""
    parts, errors = scene_parts(scene_raw)
    if errors:
        return None, errors
    try:
        g = SceneGraph.model_validate({"scene_id": image_id, "signs": signs, "guide_boards": boards, **parts,
                                       # with boards the scene is schema 1.3, as vqa/perception/guide.py apply() marks it
                                       **({"schema_version": GUIDE_SCHEMA_VERSION} if boards else {})})
    except ValidationError as e:
        return None, _errors("scene", e)
    return g.model_dump(mode="json", by_alias=True), []


def check_record(record: dict, plate_codes: set[str] | None = None) -> dict:
    """Per box: errors (Vietnamese, by path), warnings, the scene-graph preview of the sign and,
    for a guide board, of its GuideBoard. For the image: the whole-image form's errors and the
    full SceneGraph preview (when every part is valid). `ok` covers boxes and the image form."""
    boxes = record.get("boxes") or []
    ids = rank_ids(boxes)
    out = []
    for b, sid in zip(boxes, ids):
        if is_notice(b):                              # not a sign (v6): no Sign, only local_notices
            out.append({"id": sid, "errors": _notice_errors(b), "warnings": [], "notes": [], "sign": None,
                        "guide_board": None, **side_lists(b, sid)})
            continue
        sign, errors, notes = check_box(b, int(sid[1:]), plate_codes)
        board, berr, warnings = check_board(b)
        out.append({"id": sid, "errors": errors + berr, "warnings": warnings, "notes": notes, "sign": sign,
                    "guide_board": board, **side_lists(b, sid)})
    boxes_ok = not any(x["errors"] for x in out)
    order = sorted((i for i in range(len(boxes)) if ids[i].startswith("s")), key=lambda i: int(ids[i][1:]))
    graph, scene_errors = None, []
    if boxes_ok:
        graph, scene_errors = scene_graph(record.get("image_id") or "image", [out[i]["sign"] for i in order],
                                          [out[i]["guide_board"] for i in order if _filled(out[i]["guide_board"])],
                                          record.get("scene"))
    else:
        scene_errors = scene_parts(record.get("scene"))[1]
    return {"boxes": out, "scene_errors": scene_errors, "scene_graph": graph,
            "ok": boxes_ok and not scene_errors}


def _filled(board: dict | None) -> bool:
    return bool(board) and any(board[k] for k in ("entries", "speeds", "route", "other"))


def export_signs(record: dict, catalog=None, plate_codes: set[str] | None = None) -> dict:
    """One image's labels as scene-graph signs, through vqa/perception/wire.py (strict mode),
    for scoring stage 2. Signs are listed by rank (s1 = highest)."""
    from vqa.perception.wire import to_scene

    boxes = record.get("boxes") or []
    ids = rank_ids(boxes)
    order = sorted((i for i in range(len(boxes)) if ids[i].startswith("s")), key=lambda i: int(ids[i][1:]))
    notices = sorted((i for i in range(len(boxes)) if ids[i].startswith("n")), key=lambda i: int(ids[i][1:]))
    wires, notes, errors, boards, board_ids = [], [], [], [], []
    for i in notices:
        errors += [{**e, "sign": ids[i]} for e in _notice_errors(boxes[i])]
    for i in order:
        w, err, nt = wire_sign(boxes[i], int(ids[i][1:]), plate_codes)
        board, berr, _ = check_board(boxes[i])
        wires.append(w)
        notes += nt
        errors += [{**e, "sign": ids[i]} for e in err + berr]
        if _filled(board):
            boards.append(board)
            board_ids.append(ids[i])
    res = to_scene({"signs": wires}, record["image_id"], catalog=catalog)
    graph = None
    if not errors and res.ok:                         # the full SceneGraph: signs, guide boards, road, vehicles, signals
        signs = [s.model_dump(mode="json", by_alias=True) for s in res.scene.signs]
        graph, serr = scene_graph(record["image_id"], signs, boards, record.get("scene"))
        errors += serr
    if errors or not res.ok:
        return {"image_id": record["image_id"], "annotator": record.get("annotator"), "ok": False,
                "errors": errors + [{"msg": m} for m in res.errors]}
    return {
        "image_id": record["image_id"],
        "annotator": record.get("annotator"),
        "done": bool(record.get("done")),
        "no_signs": bool(record.get("no_signs")),
        "ok": True,
        "signs": [s.model_dump(mode="json", by_alias=True) for s in res.scene.signs],
        "content_done": bool(record.get("content_done")),
        "scene": graph,
        "guide_boards": graph.get("guide_boards", []),
        "guide_board_sign_ids": board_ids,
        "unreadable": [ids[i] for i in order if boxes[i].get("unreadable")],
        "not_in_catalog": [ids[i] for i in order if boxes[i].get("code") == NOT_IN_CATALOG],
        # standalone local notices (v6: not signs): text and box, and the boxes Test 2's scoring skips
        "local_notices": [side_lists(boxes[i], ids[i])["local_notice"] for i in notices],
        "ignore_in_scoring": [{"id": ids[i], "box": [int(v) for v in boxes[i]["box"]], "why": "local_notice"} for i in notices],
        "unreadable_plates": [p for i in order for p in side_lists(boxes[i], ids[i])["unreadable_plates"]],
        "notes": notes,
    }


__all__ = ["form_spec", "clean_content", "clean_plate", "check_record", "check_box", "export_signs",
           "rank_ids", "KIND_FIELDS", "HELP", "LABELS", "UNITS", "EXAMPLES"]
