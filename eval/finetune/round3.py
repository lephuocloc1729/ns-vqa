"""Third pattern list, for the parser's second version (docs/plans/finetune-parser-v2.md, step 2): question forms that
version 1 got wrong on parser_dev or train_dev. The items say what to ask; the sentences come from ChatGPT, and the code
fills the blanks and writes the program from the same values.

    .venv/bin/python -m eval.finetune.round3      # -> eval/runs/finetune/version2/patterns_prompt.txt, for ChatGPT

Its two CSV replies go in eval/runs/finetune/data/patterns/ as v2_1.csv and v2_2.csv; `eval.finetune.patterns` checks them.
"""

from __future__ import annotations

import random
import re
from typing import Any

from eval.finetune import gen_data as g

OPEN, YESNO, FREE = False, True, None
# item: (blanks, yes/no question?, how many, what to ask, for ChatGPT)
ASKED: dict[str, tuple[str, bool | None, int, str]] = {
    # the act, the sign and nothing more
    "ban_days_sign": ("biển hành_động", OPEN, 8, "{biển} cấm {hành_động} vào NHỮNG NGÀY NÀO hoặc THỜI GIAN NÀO (không nhắc loại xe)"),
    "ban_from_to": ("lệnh_cấm", OPEN, 8, "biển {lệnh_cấm} có hiệu lực TỪ ĐÂU ĐẾN ĐÂU (hỏi về quãng đường, không hỏi giờ)"),
    "sign_tells_ahead": ("biển", OPEN, 10, "{biển} cho biết PHÍA TRƯỚC có gì, là khu vực nào, là loại đường nào"),
    "conduct_ahead": ("điều_báo", OPEN, 8, "gặp đoạn đường phía trước {điều_báo}, người lái xe PHẢI LÀM GÌ"),
    "bans_ahead": ("", OPEN, 16, "đi qua đoạn đường này phải chú ý những BIỂN CẤM NÀO (hỏi tên biển, không hỏi hành vi bị cấm)"),
    "faster_vehicles": ("các_xe tốc_độ", OPEN, 8, "trong {các_xe}, xe nào ĐƯỢC CHẠY {tốc_độ} theo biển tốc độ ở đây"),
    "limit_exists": ("số_đo", OPEN, 8, "ở đây CÓ biển giới hạn {số_đo} của xe không, NẾU CÓ thì là bao nhiêu (hỏi cả hai ý trong một câu)"),
    "limit_words": ("số_đo_ghi quá_mức", YESNO, 8, "biển ghi {số_đo_ghi} có phải là biển cấm xe {quá_mức} không"),
    "guide_names": ("bảng_chỉ_dẫn", OPEN, 8, "{bảng_chỉ_dẫn} GHI TÊN những nơi nào, những điểm đến nào"),
    # answerable questions that version 1 refused
    "seen_vehicle_breaks": ("xe_trong_ảnh", YESNO, 8, "{xe_trong_ảnh} có VI PHẠM luật giao thông, vi phạm biển báo không"),
    "seen_vehicles_right": ("", YESNO, 16, "các xe trong ảnh có đỗ, dừng hoặc đi ĐÚNG quy định, đúng chỗ không"),
    "parity_breaks": ("ngày_chẵn_lẻ hành_động", YESNO, 8, "{ngày_chẵn_lẻ} mà {hành_động} ở đây thì có VI PHẠM không, có bị cấm không (không nhắc loại xe)"),
    "speeds_with_reasons": ("các_trường_hợp", OPEN, 8, "trong các trường hợp {các_trường_hợp}, trường hợp nào ĐÚNG quy định về tốc độ ở đây"),
    "act_with_reason": ("xe hành_động lý_do_riêng", YESNO, 8, "{xe} có ĐƯỢC {hành_động} ở đây {lý_do_riêng} không (lý do của người lái, không làm đổi quy định)"),
    # questions that look answerable but aren't
    "oos_two_places": ("", OPEN, 20, "khoảng cách giữa HAI NƠI khác nhau, không phải từ chỗ đặt biển đến một nơi (tự đặt tên tỉnh, thành phố thật)"),
    "oos_count_things": ("", OPEN, 20, "đếm những thứ KHÔNG PHẢI biển báo trong ảnh (xe, người, cây, đèn đường, nhà...)"),
    "oos_sign_object": ("", FREE, 20, "bản thân TẤM BIỂN như một đồ vật (làm bằng gì, cao bao nhiêu, cũ hay mới, ai lắp, có bị che không)"),
    "oos_when_taken": ("", FREE, 20, "ảnh chụp KHI NÀO, Ở ĐÂU, thời tiết ra sao"),
}
ITEMS = {k: v[:2] for k, v in ASKED.items()}
NEEDS = {"ban_from_to": "đến đâu|tới đâu|phạm vi|đoạn nào|quãng đường", "limit_exists": "nếu có|bao nhiêu|mấy", "bans_ahead": "biển cấm|biển báo cấm",
         "seen_vehicle_breaks": "vi phạm|trái|sai|đúng (luật|quy định)", "faster_vehicles": "được|có thể", "guide_names": "nơi|điểm|địa danh|địa điểm|đâu"}
OOS = {"oos_two_places": "the distance between two places, not from the sign to a place", "oos_count_things": "counting things that are not signs",
       "oos_sign_object": "the sign as an object, not what it means", "oos_when_taken": "when or where the photo was taken"}

MEASURES = {"chiều cao": "height_limit", "chiều rộng": "width_limit", "chiều dài": "length_limit", "tổng trọng lượng": "gross_weight_limit",
            "tải trọng trục": "axle_load_limit"}
OVER = {"cao hơn": ("height_limit", (2.2, 2.5, 3, 3.2, 3.5, 4, 4.5), "m"), "rộng hơn": ("width_limit", (2, 2.3, 2.5, 3, 3.2), "m"),
        "dài hơn": ("length_limit", (8, 10, 12, 16), "m"), "có tổng trọng lượng lớn hơn": ("gross_weight_limit", (5, 8, 10, 13, 20), "tấn")}
BOARDS = ("biển chỉ dẫn này", "biển chỉ dẫn trong ảnh", "bảng chỉ đường trong ảnh", "biển ghi khoảng cách", "biển chỉ dẫn bên phải đường", "biển chỉ dẫn phía trên đường")
SEEN = ("ô tô con", "xe tải", "xe máy", "xe khách", "xe buýt", "xe đạp", "xe bán tải", "taxi")
SEEN_AS = ("màu đỏ", "màu trắng", "màu đen", "màu xanh", "đang dừng", "đang đỗ", "đi đầu", "bên phải ảnh", "bên trái ảnh")
PARITY = {"ngày chẵn": "even", "ngày lẻ": "odd"}
REASONS = ("vì đang vội", "vì mới biết lái", "vì đường vắng", "để kịp giờ làm", "vì trời mưa", "vì xe chở nhẹ", "theo dòng xe")
OWN_REASONS = ("vì đang vội", "trong vài phút", "để mua đồ", "vì đường đang vắng", "để chờ người nhà", "vì không thấy cảnh sát giao thông")

# acts that are easily taken for one another, and the items that get twins (`twin`)
NEAR_ACTS = ({"dừng": "stop", "đỗ": "park", "đi vào": "enter"}, {"rẽ trái": "turn_left", "rẽ phải": "turn_right", "quay đầu": "u_turn"})
TWINS = {"permitted", "forbidden", "permitted_time", "forbidden_time", "permitted_sign", "forbidden_sign", "parity_breaks"}


def num(x: float) -> str:
    return f"{x:g}".replace(".", ",")


def make(fill: Any, item: str, t: str) -> tuple[dict[str, str], dict[str, Any]]:
    """The blanks' values and the program for one pattern. `fill` is from_patterns.Fill."""
    from eval.finetune import from_patterns as fp

    r: random.Random = fill.r
    G, P, pick = fill.g, g.P, fill.g.pick
    if item in OOS:
        return {}, {"out_of_scope": True, "out_of_scope_reason": OOS[item]}
    if item == "ban_days_sign":
        (a, x), (s, y) = pick({k: v for k, v in g.ACTS.items() if v in ("stop", "park", "enter", "turn_left", "turn_right", "u_turn")}), fill.sign(t, orders=True, named=0, cat=.1)
        return {"biển": s, "hành_động": a}, P(intent="ban_times", action=x, sign=y)
    if item == "ban_from_to":
        k, n = r.choice([(k, n) for k, n in G.signs if k in fill.orders and n.startswith("Cấm") and "(" not in n and len(n) < 40])
        return {"lệnh_cấm": n[:1].lower() + n[1:]}, P(intent="meaning", sign={"meaning": k}, aspect="scope")
    if item == "sign_tells_ahead":
        while True:                                      # not a round or red one: those give orders, they don't tell what is ahead
            s, y = fill.sign(t, what=True, named=0, cat=.1)
            if y.get("shape") not in ("circle", "octagon") and y.get("category") not in ("prohibitory", "mandatory") and "red" not in (y.get("background"), y.get("border") if y.get("shape") != "triangle" else ""):
                break
        return {"biển": s}, P(intent="meaning", sign=y)
    if item == "conduct_ahead":
        out, p = fill.newer("is_sign_says", t)
        return out, P(intent="meaning", sign={"meaning": p["program"]["meaning"]}, aspect="conduct")
    if item == "bans_ahead":
        return {}, P(intent="meaning", sign={"category": "prohibitory"})
    if item == "faster_vehicles":
        names, vs = {k: v for k, v in g.MOTOR.items() if v not in ("motor_vehicle", "special_machine")}, []
        for n in r.sample(list(names), len(names)):
            if len(vs) < 4 and not any(fp.overlap(names[n], w["vehicle_class"]) for _, w in vs):
                vs.append((n, {"vehicle_class": names[n]}))
        vs = vs[:r.choice((2, 3, 3, 4))]
        if r.random() < .35:
            vs[0] = r.choice((("xe cứu thương đang đi làm nhiệm vụ", {"vehicle_class": "motor_vehicle", "priority": True}),
                              ("xe chữa cháy đang đi làm nhiệm vụ", {"vehicle_class": "motor_vehicle", "priority": True})))
        s = G.speed()
        return ({"các_xe": fp.listed([n for n, _ in vs], t, "các_xe"), "tốc_độ": f"{s} km/h"},
                P(intent="choose", options=[{"label": n, "claim": {"intent": "speed_ok", "vehicle": w, "speed_kmh": s}} for n, w in vs]))
    if item == "limit_exists":
        n, k = pick(MEASURES)
        return {"số_đo": n}, P(intent="multi", parts=[{"intent": "present", "meaning": k}, {"intent": "meaning", "sign": {"meaning": k}, "aspect": "limit"}])
    if item == "limit_words":
        said, (k, vs, unit) = pick(OVER)
        v = f"{num(r.choice(vs))} {unit}"
        return {"số_đo_ghi": v, "quá_mức": f"{said} {v}"}, P(intent="is_sign", sign={"only": True}, meaning=k)
    if item == "guide_names":
        return {"bảng_chỉ_dẫn": r.choice(BOARDS)}, P(intent="guide", ask="destinations")
    if item == "seen_vehicle_breaks":
        return {"xe_trong_ảnh": f"chiếc {r.choice(SEEN)} {(x := r.choice(SEEN_AS))}" + ("" if "ảnh" in x else r.choice(("", " trong ảnh")))}, P(intent="exists_violation")
    if item == "seen_vehicles_right":
        return {}, P(intent="verify", claim={"intent": "exists_violation"}, expect=False)
    if item == "parity_breaks":
        (d, y), (a, x) = pick(PARITY), pick({k: v for k, v in g.ACTS.items() if v in ("stop", "park")})
        return {"ngày_chẵn_lẻ": d, "hành_động": a}, P(intent="forbidden", action=x, when={"day_parity": y})
    if item == "speeds_with_reasons":
        ss, why = r.sample(range(30, 125, 5), 3), r.sample(REASONS, 2)
        said = [f"chạy {ss[0]} km/h {why[0]}", f"chạy {ss[1]} km/h {why[1]}", f"chạy {ss[2]} km/h"]
        pairs = r.sample(list(zip(said, ss)), 3)
        return ({"các_trường_hợp": fp.listed([n for n, _ in pairs], t, "các_trường_hợp")},
                P(intent="choose", options=[{"label": n, "claim": {"intent": "speed_ok", "speed_kmh": s}} for n, s in pairs]))
    if item == "act_with_reason":
        (v, w), (a, x) = fill.veh(t), pick({k: g.ACTS[k] for k in g.ACTS if g.ACTS[k] in ("stop", "park", "enter", "u_turn")})
        why = r.choice([x for x in OWN_REASONS if a in ("dừng", "đỗ") or x in ("vì đang vội", "vì đường đang vắng", "vì không thấy cảnh sát giao thông")])
        return {"xe": v, "hành_động": a, "lý_do_riêng": why}, P(intent="permitted", action=x, vehicle=w)
    raise KeyError(item)


def twin(fill: Any, item: str, t: str, values: dict[str, str], wire: dict) -> tuple[str, dict, dict] | None:
    """The same question with one detail changed (pattern, values, program): another act, the named sign for "this sign"
    or the other way round, or no time. None where the item has no such detail."""
    p = wire.get("program") or {}
    if item not in TWINS or p.get("intent") not in ("permitted", "forbidden") or "action" not in p:
        return None
    r, ways = fill.r, ["act"]
    blank = "giờ" if "{giờ}" in t else "thời_điểm"
    bare = re.sub(r"^\{%s\}(, | thì )" % blank, "", t)
    bare = re.sub(r"(?<=\S) \{%s\}(?! (thì|là)\b|,)" % blank, "", bare)
    if "when" in p and "{" + blank + "}" not in bare:
        ways += ["time", "time"]
    if "{biển}" in t and (p.get("sign") == {"only": True} or "meaning" in p.get("sign", {})):
        ways += ["sign", "sign"]
    way = r.choice(ways)
    if way == "time":
        return bare[:1].upper() + bare[1:], {k: v for k, v in values.items() if k != blank}, g.P(**{k: v for k, v in p.items() if k != "when"})
    if way == "sign":
        if "meaning" in p["sign"]:
            return t, {**values, "biển": r.choice(g.THIS)}, g.P(**{**p, "sign": {"only": True}})
        k, n = r.choice([(k, n) for k, n in fill.g.signs if k in fill.orders])
        return t, {**values, "biển": f'biển "{n}"'}, g.P(**{**p, "sign": {"meaning": k}})
    near = [x for x in NEAR_ACTS if p["action"] in x.values()]
    if not near:
        return None
    a, x = r.choice([(a, x) for a, x in near[0].items() if x != p["action"]])
    return t, {**values, "hành_động": a}, g.P(**{**p, "action": x})


HEAD = """Hãy viết các MẪU CÂU HỎI về ảnh giao thông bằng tiếng Việt, theo văn phong trang trọng, rõ ràng như câu hỏi trong đề thi lái xe. Không trả lời câu hỏi.

QUY TẮC
1. Viết đúng số câu ghi ở mỗi mục. Các câu trong một mục phải khác nhau thật sự về cách hỏi, không chỉ đổi một hai từ.
2. Văn phong trung tính. KHÔNG dùng: ạ, nhỉ, hả, vậy, à, chứ, hông, "cho em hỏi", "mọi người", "các bác", mình, em. Không dùng "tôi".
3. Câu gọn, khoảng 8 đến 25 từ, nghe tự nhiên khi đọc lên.
4. Giữ nguyên các chỗ trống trong ngoặc nhọn, ví dụ {xe}. Dùng đủ các chỗ trống của mục, mỗi chỗ đúng một lần, không thêm chỗ trống mới. Đổi vị trí chỗ trống trong câu để các câu khác nhau.
5. Câu phải tự nhiên với MỌI giá trị của chỗ trống. {xe} có thể là "xe tải", "xe đạp" hay "xe kéo tay", nên không viết "lái {xe}" hay "đi {xe}". {biển} đã có sẵn chữ "biển".
6. Hỏi đúng ý của mục, giữ đúng phần VIẾT HOA trong mô tả. Không thêm xe, biển, giờ, con số, làn đường hay điều kiện khác. Không tự viết chữ số.
7. Mục [CÓ/KHÔNG] phải là câu hỏi có/không. Mục [MỞ] không được thành câu có/không, không dùng "đúng không", "phải không", "có phải". Mục [TỰ DO] viết kiểu nào cũng được.
8. Mục có {biển} hoặc {bảng_chỉ_dẫn}: không viết thêm "trong ảnh". Mục khác: có thể viết "trong ảnh" ở 1 đến 3 câu.

CHỖ TRỐNG
{xe}: "xe tải", "xe đạp" | {các_xe}: "xe tải, xe khách và xe máy" | {hành_động}: "đỗ", "rẽ trái", "đi vào" | {tốc_độ}: "60 km/h" | {biển}: "biển này", "biển tròn nền trắng viền đỏ" | {lệnh_cấm}: "cấm vượt", "cấm xe máy" | {điều_báo}: "có đường trơn", "giao nhau với đường sắt" | {số_đo}: "chiều cao", "tổng trọng lượng" | {số_đo_ghi}: "3,5 m" | {quá_mức}: "cao hơn 3,5 m" | {bảng_chỉ_dẫn}: "biển chỉ dẫn này", "bảng chỉ đường trong ảnh" | {xe_trong_ảnh}: "chiếc xe tải màu đỏ" | {ngày_chẵn_lẻ}: "ngày chẵn", "ngày lẻ" | {các_trường_hợp}: "chạy 50 km/h vì đang vội, chạy 70 km/h và chạy 90 km/h vì đường vắng" | {lý_do_riêng}: "vì đang vội", "trong vài phút"

CÁC MỤC
"""
TAIL = """
Các mục có tên bắt đầu bằng oos_ hỏi điều mà BIỂN BÁO KHÔNG TRẢ LỜI ĐƯỢC. Mỗi câu một tình huống khác nhau.

ĐẦU RA
Chỉ in một khối mã CSV, dòng đầu là ma_muc,cau_hoi. Đặt mọi câu hỏi trong dấu ngoặc kép. ma_muc là tên tiếng Anh của mục. Không đánh số, không giải thích.
Làm thành hai lần: lần này các mục 1 đến 11. Khi tôi nhắn "tiếp", in các mục còn lại, cũng bắt đầu bằng dòng ma_muc,cau_hoi.
"""


def prompt() -> str:
    kind = {OPEN: "MỞ", YESNO: "CÓ/KHÔNG", FREE: "TỰ DO"}
    return HEAD + "\n".join(f"{n} {k} [{kind[y]}, {m} câu]: {what}" for n, (k, (_, y, m, what)) in enumerate(ASKED.items(), 1)) + "\n" + TAIL


if __name__ == "__main__":
    out = g.c.OUT / "version2" / "patterns_prompt.txt"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(prompt(), encoding="utf-8")
    print(f"{len(ASKED)} items, {sum(v[2] for v in ASKED.values())} patterns to write -> {out}")
