"""The YOLO26 detector's 92 classes, mapped to our sign codes (System B,
docs/plans/committee-review-3.md, part 2 and "Reuse from the earlier project").

Adapted from the earlier project's class map (`~/UNIVERSITY/Capstone/NeuroSymbolic`,
`src/deps/detection/yolo26s.py`, `_EXACT_CLASSES`, `_AMBIGUOUS_CLASSES`,
`_FAMILY_CLASSES`), which follows the owner-reviewed VTSDB100 workbook. The QCVN
code and article of every class are kept as that project had them; what is new
here is how each class reaches our SceneGraph:

- ``catalog``: the code is in our catalog (kb/sign_catalog*.yaml). The sign gets
  that code, plus a value when the class fixes one (P.106b at 2.5 t).
- ``unmodelled``: the code is not in our catalog (P.108, P.121, ...), or is the
  earlier project's own LOCAL.001/002. The sign is UNKNOWN with the visual look
  of its group, so the engine's unreadable-sign handling applies
  (CLAUDE.md, "An unreadable sign makes closed-world answers unknown").
- ``read_value``: the class names the sign but not its number (``speed_limit``,
  ``min_speed_limit``). It stays UNKNOWN with its look until a reader
  (vqa.perception.yolo.SignReader, a local vision model) reads the number.
- ``read_code``: the class names no single sign (``other_prohibition_signs``).
  It stays UNKNOWN until a reader names the sign.

Labels are matched after `normalize_label` (lower case, "_" for other characters).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal

Status = Literal["catalog", "unmodelled", "read_value", "read_code"]


@dataclass(frozen=True)
class Look:
    shape: str
    border: str
    background: str


RED_CIRCLE = Look("circle", "red", "white")
BLUE_CIRCLE = Look("circle", "none", "blue")
BLUE_BOARD = Look("rectangle", "white", "blue")


@dataclass(frozen=True)
class YoloClass:
    qcvn_code: str          # the earlier project's code for the class ("" when there is none)
    article: str            # its QCVN 41 article in the earlier project ("" when there is none)
    status: Status
    value: float | None = None
    unit: str | None = None
    look: Look | None = None   # for the signs that stay UNKNOWN; catalog rows carry their own
    note: str = ""


def _c(code: str, article: str, value: float | None = None, unit: str | None = None,
       note: str = "") -> YoloClass:
    return YoloClass(code, article, "catalog", value, unit, None, note)


def _u(code: str, article: str, look: Look, note: str) -> YoloClass:
    return YoloClass(code, article, "unmodelled", None, None, look, note)


def normalize_label(label: str) -> str:
    return re.sub(r"[^a-z0-9.]+", "_", str(label or "").strip().lower()).strip("_")


CLASSES: dict[str, YoloClass] = {
    "no_entry": _c("P.102", "B.2"),
    "no_cars": _c("P.103a", "B.3"),
    "no_cars_turn_right": _c("P.103b", "B.3"),
    "no_cars_turn_left": _c("P.103c", "B.3"),
    "no_motorcycles": _c("P.104", "B.4"),
    "no_trucks": _c("P.106a", "B.6"),
    # This VTSDB100 class is specifically the 2.5 t variant. QCVN's rule depends on
    # the payload limit printed on the sign, so the value is kept.
    "no_trucks_over_2.5t": _c("P.106b", "B.6", 2.5, "t"),
    "no_pedestrians": _c("P.112", "B.12"),
    "height_limit": _c("P.117", "B.17"),
    "no_turn_left": _c("P.123a", "B.23"),
    "no_turn_right": _c("P.123b", "B.23"),
    "no_u_turn": _c("P.124a", "B.24"),
    "no_turn_left_and_u_turn": _c("P.124c", "B.24"),
    "no_honking": _c("P.128", "B.28"),
    "no_stopping_and_parking": _c("P.130", "B.30"),
    "no_parking": _c("P.131a", "B.31"),
    # The odd/even-day parking bans are their own codes in QCVN 41; the earlier
    # project's time_condition attribute is the code itself here.
    "no_parking_odd_days": _c("P.131b", "B.31"),
    "no_parking_even_days": _c("P.131c", "B.31"),
    "no_straight_ahead": _c("P.136", "B.36"),
    "no_turn_left_and_right": _c("P.137", "B.37"),
    "no_cars_u_turn": _c("P.124b", "B.24"),
    "no_buses_and_trucks": _c("P.107", "B.7"),
    "no_bicycles": _c("P.110a", "B.10"),
    "give_way": _c("W.208", "C.8"),
    "width_limit": _c("P.118", "B.18"),
    "weight_limit": _c("P.115", "B.15"),
    "axle_weight_limit": _c("P.116", "B.16"),
    "no_overtaking": _c("P.125", "B.25"),
    "end_no_overtaking": _c("DP.133", "B.33"),
    "end_all_prohibitions": _c("DP.135", "B.35"),
    "road_closed": _c("P.101", "B.1"),
    "pedestrian_crossing": _c("W.224", "C.24"),
    "children_crossing": _c("W.225", "C.25"),
    "road_works": _c("W.227", "C.27"),
    "two_way_traffic": _c("W.204", "C.4"),
    "railway_crossing_with_gates": _c("W.211", "C.11"),
    "go_straight": _c("R.301a", "D.1a"),
    "turn_left_only": _c("R.301e", "D.1a"),
    "turn_right_only": _c("R.301d", "D.1a"),
    # R.303 is in the catalog with effect_unmodelled: the engine already treats it
    # like an unreadable blue circle for closed-world claims.
    "roundabout": _c("R.303", "D.3"),
    "main_road": _c("I.401", "E.1"),
    "end_main_road": _c("I.402", "E.2"),
    "hospital": _c("I.425", "E.26"),
    "bus_stop": _c("I.434a", "E.36"),
    "market": _c("I.442", "E.45"),
    "one_way_road": _c("I.407a", "E.7"),
    "u_turn_area": _c("I.409", "E.12"),
    "clearance_height": _c("W.239b", "C.39"),
    # The earlier project kept this class as the W.239 family (W.239a or W.239b),
    # since its variant was not reviewed. Clearance height is its own class above
    # (W.239b), and our catalog names W.239a "Đường cáp điện ở phía trên", the
    # overhead power line itself, so the class maps to W.239a here.
    "overhead_power_lines": _c("W.239a", "C.39", note="earlier project: W.239 family"),
    "slow_down": _c("W.245a", "C.45"),
    "accident_area": _c("W.244", "C.44"),
    "end_dual_carriageway": _c("W.236", "C.36"),
    "road_reserved_for_cars": _c("R.403a", "D.11"),
    "reserved_for_disabled": _c("I.446", "E.49"),
    "residential_area": _c("R.420", "D.20"),
    "end_residential_area": _c("R.421", "D.21"),
    "parking_area": _c("I.408", "E.8"),
    "end_min_speed_limit_30": _c("R.307", "D.7"),
    # The class is the 5 % slope; W.219/W.220 carry no rule value in our catalog.
    "steep_descent_5_percent": _c("W.219", "C.19"),
    "steep_ascent_5_percent": _c("W.220", "C.20"),
    "dangerous_curve_left": _c("W.201a", "C.1"),
    "dangerous_curve_right": _c("W.201b", "C.1"),
    "cliff_ahead": _c("W.215a", "C.15"),
    "road_narrows": _c("W.203a", "C.3"),
    "road_narrows_left": _c("W.203b", "C.3"),
    "road_narrows_right": _c("W.203c", "C.3"),
    "crossroad": _c("W.205a", "C.5"),
    "t_junction": _c("W.205d", "C.5"),
    "t_junction_right": _c("W.205b", "C.5"),
    "t_junction_left": _c("W.205c", "C.5"),
    "intersection_with_non_priority_road": _c("W.207a", "C.7"),
    "intersection_with_non_priority_road_right": _c("W.207b", "C.7"),
    "intersection_with_non_priority_road_left": _c("W.207c", "C.7"),
    "road_bump": _c("W.221b", "C.21"),
    "multiple_curves": _c("W.202a", "C.2"),
    "underpass": _c("W.218", "C.18"),
    "pedestrian_crossing_zone": _c("I.423b", "E.23a"),
    "pedestrian_overpass": _c("I.424d", "E.25"),
    "dead_end": _c("I.405c", "E.5"),
    "keep_right": _c("R.302a", "D.2"),

    # ---- codes our catalog does not have: UNKNOWN, with the look of their group
    "no_trailers": _u("P.108", "B.8", RED_CIRCLE, "P.108 is not in the catalog"),
    "no_vehicles_carrying_dangerous_goods": _u("P.106c", "B.6", RED_CIRCLE,
                                               "P.106c is not in the catalog"),
    "min_distance_between_vehicles": _u("P.121", "B.21", RED_CIRCLE, "P.121 is not in the catalog"),
    "checkpoint": _u("P.129", "B.29", RED_CIRCLE, "P.129 is not in the catalog"),
    # The dataset spells these "R.E,11a"/"R.E,11b" (expressway tunnel boards).
    "tunnel": _u("R.E.11a", "D.21", BLUE_BOARD, "R.E.11a is not in the catalog"),
    "end_tunnel": _u("R.E.11b", "D.21", BLUE_BOARD, "R.E.11b is not in the catalog"),
    # I.437 is the earlier QCVN numbering; QCVN 41:2024 starts an expressway with IE.452,
    # which a detector class cannot be checked against, so the board stays unreadable.
    "expressway": _u("I.437", "E.40", BLUE_BOARD, "I.437 is not in the catalog"),
    # Project-defined codes of the earlier project (not QCVN codes).
    "no_slow_moving_vehicles": _u("LOCAL.001", "", RED_CIRCLE,
                                  "the earlier project's own code, not a QCVN code"),
    "no_motorcycles_and_slow_vehicles": _u("LOCAL.002", "", RED_CIRCLE,
                                           "the earlier project's own code, not a QCVN code"),

    # ---- the number or the sign has to be read from the crop
    "speed_limit": YoloClass("P.127", "B.27", "read_value", unit="km/h", look=RED_CIRCLE,
                             note="maximum-speed sign; the class has no km/h value"),
    "min_speed_limit": YoloClass("R.306", "D.6", "read_value", unit="km/h", look=BLUE_CIRCLE,
                                 note="minimum-speed sign; the class has no km/h value"),
    # The class groups several prohibition signs. It must not be treated as P.109
    # (tractor prohibition) or any other single sign: the reader names it, or it
    # stays unreadable.
    "other_prohibition_signs": YoloClass("", "", "read_code", look=RED_CIRCLE,
                                         note="groups several prohibition signs; no single code"),
}
