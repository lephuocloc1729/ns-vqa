"""Check question patterns written outside this repo (sentences with blanks such as {xe}).

    .venv/bin/python -m eval.finetune.patterns            # every CSV in eval/runs/finetune/data/patterns/

CSV columns: ma_muc (item), cau_hoi (pattern). An item fixes the program, so a pattern may only
use that item's blanks, all of them, and must keep its kind of question. A person still reads them.
"""

from __future__ import annotations

import csv
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eval.finetune import gen_data as g  # noqa: E402
from eval.finetune import round3  # noqa: E402

DIR = g.OUT / "patterns"
XA = "xe hành_động"
# item: (blanks, yes/no question?); None = either kind
ITEMS: dict[str, tuple[str, bool | None]] = {
    "permitted": (XA, True), "permitted_time": (XA + " giờ", True), "permitted_lane": ("xe làn", True), "forbidden": (XA, True),
    "forbidden_window": (XA + " khoảng_giờ", True), "required": (XA, True), "exists_violation": ("", True), "violation_kind": ("xe", False),
    "speed_ok": ("xe tốc_độ", True), "speed_limit": ("xe", False), "speed_limit_min": ("xe", False), "speed_limit_is": ("tốc_độ", True),
    "lanes_for": ("xe", False), "lanes_where": ("tốc_độ", False), "lane_vehicles": ("làn", False), "lane_reserved_is": ("làn xe", True),
    "lanes_only": ("xe các_làn", True), "meaning": ("biển", False), "meaning_group": ("biển", False), "meaning_conduct": ("biển", False),
    "is_sign": ("tên_biển", True), "present": ("tên_biển", True), "count": ("nhóm_biển", False), "count_is": ("số nhóm_biển", True),
    "applies_to": ("biển", False), "sign_applies": ("biển xe", True), "which_vehicles": ("hành_động", False), "ban_times": (XA, False),
    "guide": ("địa_danh", False), "guide_direction": ("địa_danh", False), "guide_claim": ("địa_danh km", True),
    "guide_claim_direction": ("hướng địa_danh", True), "rule_permitted": (XA + " nơi", True), "marking_meaning": ("vạch", False),
    "marking_is": ("vạch", True), "signal_meaning": ("", False), "officer_signal": ("hiệu_lệnh", False),
    "officer_permits": ("hiệu_lệnh phía hành_động", True), "precedence": ("nguồn nguồn2", False), "precedence_is": ("nguồn nguồn2", True),
    "right_of_way": ("", False), "must_yield": ("xe_khác", True), "duties": ("việc", False), "vehicle_class": ("mô_tả_xe", False),
    "vehicle_class_is": ("mô_tả_xe loại_xe_luật", True), "all_of": ("xe xe2 hành_động", True), "any_of": ("xe hành_động hành_động2", True),
    "verify": ("tên_biển", True), "choose": ("xe xe2 hành_động", False), "explain": (XA, False), "multi": ("biển", False),
    "out_of_scope": ("lỗi", False),
    # second list: the forms of the same query types that the first 52 items leave out
    "permitted_sign": ("biển xe hành_động", True), "forbidden_sign": ("biển xe hành_động", True), "forbidden_any": (XA + " khoảng_giờ", True),
    "exists_violation_time": ("giờ", True), "speed_ok_lane": ("xe tốc_độ làn", True), "speed_limit_lane": ("xe làn", False),
    "speed_limit_range": ("xe", False), "speed_limit_min_is": ("tốc_độ", True), "lanes_for_speed": ("xe tốc_độ", False),
    "lanes_where_banned": ("tốc_độ", False), "lane_vehicles_banned": ("làn", False), "meaning_scope": ("biển", False),
    "meaning_placement": ("biển", False), "meaning_article": ("biển", False), "meaning_limit": ("biển giới_hạn", False),
    "meaning_all": ("", False), "is_sign_group": ("biển nhóm_biển", True), "present_group": ("nhóm_biển", True),
    "count_is_min": ("số nhóm_biển", True), "which_vehicles_allowed": ("hành_động", False), "ban_times_sign": ("biển", False),
    "guide_places": ("", False), "guide_by_direction": ("hướng", False), "guide_route": ("", False), "guide_claim_ahead": ("phía_trước", True),
    "rule_light": ("màu_đèn xe hành_động", True), "rule_emergency_lane": ("xe lý_do", True), "rule_maneuver": ("xe thao_tác", True),
    "marking_is_opposite": ("vạch", True), "officer_signal_side": ("hiệu_lệnh phía", False), "all_of_banned": ("xe xe2 hành_động", True),
    "all_of_actions": ("xe hành_động hành_động2", True), "any_of_banned": ("xe xe2 hành_động", True), "verify_no_violation": ("", True),
    "choose_speed": ("tốc_độ tốc_độ2", False), "multi_speed_lane": ("xe", False), "out_of_scope_points": ("lỗi", False),
    "out_of_scope_junction": ("", False)}
# third list (2026-12-27): the program forms that only Claude's templates covered
MORE: dict[str, tuple[str, bool | None]] = {
    "choose_vehicles": ("các_xe hành_động", False), "choose_vehicles_banned": ("các_xe hành_động", False),
    "choose_speeds": ("các_tốc_độ", False), "choose_speeds_wrong": ("các_tốc_độ", False), "choose_times": ("các_giờ xe hành_động", False),
    "choose_wrong_lane": ("xe các_làn xe2 các_làn2", False), "choose_sign_present": ("các_biển", False), "choose_sign_absent": ("các_biển", False),
    "speed_limit_min_lane": ("xe làn", False), "speed_limit_two": ("xe xe2", False), "speed_limit_is_vehicle": ("xe tốc_độ", True),
    "speed_limit_min_is_vehicle": ("xe tốc_độ", True), "speed_ok_road": ("xe tốc_độ loại_đường", True),
    "rule_speed_road": ("xe tốc_độ loại_đường", True), "rule_light_past": ("màu_đèn xe hành_động", True), "rule_reverse": ("xe nơi", True),
    "all_of_range": ("xe khoảng_tốc_độ", True), "all_of_limits": ("tốc_độ tốc_độ2", True), "all_of_priority": (XA, True),
    "all_of_day": ("hành_động ngày", True), "permitted_window": (XA + " khoảng_giờ", True), "permitted_when": ("hành_động thời_điểm", True),
    "forbidden_time": (XA + " thời_điểm", True), "required_placement": ("vị_trí_biển xe hành_động", True), "explain_allowed": (XA, False),
    "which_vehicles_time": ("giờ hành_động", False), "which_vehicles_allowed_time": ("giờ hành_động", False),
    "which_vehicles_sign": ("biển hành_động", False), "which_vehicles_allowed_sign": ("biển hành_động", False),
    "sign_applies_both": ("biển xe xe2", True), "is_sign_code": ("mã_biển", True), "road_ban_is": ("lệnh_cấm", True),
    "multi_conduct": ("biển", False), "multi_scope": ("biển", False), "multi_article": ("biển", False), "meaning_all_group": ("", False),
    "meaning_all_conduct": ("", False), "marking_meaning_all": ("", False), "verify_no_group": ("nhóm_biển", True),
    "verify_light_stop": ("màu_đèn xe", True), "verify_officer_stop": ("hiệu_lệnh phía", True), "count_less": ("số nhóm_biển", True),
    "count_more": ("số nhóm_biển", True), "count_max": ("số nhóm_biển", True), "count_vehicle": ("nhóm_biển xe", False), "count_all": ("", False),
    "count_all_vehicle": ("xe", False), "guide_listed": ("địa_danh", True), "guide_road_type": ("", False), "guide_claim_road": ("tên_đường", True),
    "must_yield_from": ("đường_tôi xe_khác", True), "must_yield_roundabout": ("xe_khác", True), "right_of_way_from": ("đường_tôi", False),
    "right_of_way_roundabout": ("", False), "oos_unrelated": ("", None), "oos_parking": ("", None), "oos_pedestrian": ("", None),
    "oos_symbol": ("hình", False), "oos_need_not": ("", True)}
ITEMS.update(MORE)
# fourth list (second round, 2026-12-27): forms of real questions that run 1 got wrong because no pattern had them
NEWER: dict[str, tuple[str, bool | None]] = {
    "choose_vehicles_sign": ("biển các_xe hành_động", False), "choose_vehicles_banned_sign": ("biển các_xe", False),
    "choose_vehicles_time": ("giờ các_xe hành_động", False), "times_each": ("xe hành_động các_giờ", True), "vehicles_each": ("các_xe hành_động", True),
    "choose_violators": ("các_xe hành_động", False), "explain_violators": ("các_xe hành_động", False),
    "choose_sign_missing_group": ("các_nhóm_biển", False), "speed_breaks": ("tốc_độ", True), "speed_breaks_vehicle": ("xe tốc_độ", True),
    "act_breaks": (XA, True), "which_vehicles_banned_by": ("biển", False), "meaning_warns": ("biển_cảnh_báo", False),
    "meaning_guides": ("biển_chỉ_dẫn", False), "meaning_way": ("biển_hiệu_lệnh", False), "is_sign_says": ("điều_báo", True),
    "limits_of_road": ("", False), "load_limit_time": ("xe hành_động giờ", True),
    "oos_road_side": ("", None), "oos_behaviour": ("", None), "oos_why_rule": ("", False), "oos_vehicle_state": ("", None),
    "oos_papers": ("", None), "oos_crash": ("", None)}
ITEMS.update(NEWER)
ITEMS.update(round3.ITEMS)                  # fifth list (the parser's second version)
# words without which the question no longer means its program
NEEDS = {"rule_speed_road": "ngoài khu dân cư", "rule_light_past": "qua vạch dừng", "rule_reverse": r"\blùi\b", "all_of_priority": "ưu tiên",
         "all_of_day": r"\bchỉ\b|duy nhất|ngoài \{ngày\}", "must_yield_roundabout": "vòng xuyến|vòng xoay", "right_of_way_roundabout": "vòng xuyến|vòng xoay",
         "count_less": r"ít hơn|dưới|chưa đến|(nhỏ|thấp) hơn (?!hoặc)", "count_more": r"\bhơn\b|\btrên \{số\}|vượt quá", "count_max": "không quá|tối đa|nhiều nhất|không vượt quá|không nhiều hơn|không lớn hơn|nhỏ hơn hoặc bằng",
         "speed_limit_min_lane": "tối thiểu|thấp nhất|chậm nhất|ít nhất|giới hạn dưới", "speed_limit_min_is_vehicle": "tối thiểu|thấp nhất|chậm nhất|ít nhất|giới hạn dưới",
         "all_of_limits": "tối thiểu|thấp nhất|chậm nhất|ít nhất|giới hạn dưới", "verify_no_group": "không", "permitted_window": "suốt|toàn bộ|liên tục|cả khoảng|trong khoảng|từ đầu đến cuối|bất kỳ lúc nào",
         "multi_article": r"\bđiều\b", "explain_violators": "vì sao|tại sao|lý do|nguyên nhân|căn cứ|điều gì khiến", "choose_violators": "vi phạm|sai|trái quy định|phạt|không chấp hành",
         "speed_breaks": "vi phạm|quá tốc độ|trái quy định|sai", "speed_breaks_vehicle": "vi phạm|quá tốc độ|trái quy định|sai",
         "act_breaks": "vi phạm|trái quy định|sai", "oos_why_rule": "vì sao|tại sao|lý do|mục đích|nguyên nhân|nhằm|đặc điểm nào|yếu tố nào", "limits_of_road": "tối thiểu|thấp nhất|chậm nhất|thấp hơn"}
NEEDS.update(round3.NEEDS)
YES_NO = re.compile(r"\b(không|hông|ko|chưa|chứ|à|hả|đúng hay sai|phải không|thôi ạ|có khi nào)\b|\bsao\?$")
TRUE_FALSE = re.compile(r"đúng hay sai|đúng không|phải không|phải hông|\bcó phải\b(?! gọi)")
DRIVES = re.compile(r"\b(đi|lái|chạy) \{xe\}", re.I)        # not for a hand cart, or for "all vehicles"


def problems(item: str, text: str) -> list[str]:
    if item not in ITEMS:
        return ["unknown item"]
    want, yes_no = ITEMS[item]
    out = []
    if set(re.findall(r"\{([^{}]*)\}", text)) != set(want.split()):         # a blank may come twice: same value
        out.append("blanks")
    if re.search(r"\d", re.sub(r"\{[^{}]*\}", "", text)):
        out.append("a number of its own")
    if yes_no and not YES_NO.search(text.casefold()):
        out.append("not yes/no")
    if yes_no is False and TRUE_FALSE.search(text.casefold()):
        out.append("became yes/no")
    if item in NEEDS and not re.search(NEEDS[item], text.casefold()):
        out.append("lost a word it needs")
    return out


def load(folder: Path = DIR) -> list[dict[str, str]]:
    rows = []
    for f in sorted(folder.glob("*.csv")):
        with open(f, encoding="utf-8-sig", newline="") as h:
            rows += [{**r, "file": f.name} for r in csv.DictReader(h)]
    return rows


def main() -> None:
    rows = load()
    n = Counter(r["ma_muc"] for r in rows)
    seen: dict[str, str] = {}
    for r in rows:
        bad = problems(r["ma_muc"], r["cau_hoi"])
        if (k := g.norm(r["cau_hoi"])) in seen:
            bad.append(f"same as one in {seen[k]}")
        seen[k] = r["ma_muc"]
        if bad:
            print(f"{r['ma_muc']}: {r['cau_hoi']}  <- {', '.join(bad)}")
    print(f"{len(rows)} patterns, {len(n)}/{len(ITEMS)} items; fewer than 5: {[k for k, v in n.items() if v < 5]}; "
          f"still missing: {len(ITEMS) - len(set(n) & set(ITEMS))}")


if __name__ == "__main__":
    main()
