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

DIR = g.OUT / "patterns"
XA = "xe hành_động"
# item: (blanks, yes/no question?)
ITEMS: dict[str, tuple[str, bool]] = {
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
    if not yes_no and TRUE_FALSE.search(text.casefold()):
        out.append("became yes/no")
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
