"""Synthetic questions for the small LoRA trial (test 5, docs/runbooks/finetune-checks.md).

    .venv/bin/python -m eval.finetune.trial_data            # writes eval/runs/finetune/trial/{train,heldout}.jsonl

The program is written first and the Vietnamese question is filled in from a template, so no
dataset question and no model output goes in. Every program passes the parser's own validator.
Held-out questions use one wording per template that training never sees. The sign keys come from
kb/ (all catalog rows), because the `mini` prompt has no catalog.

This data only proves that training, conversion and serving work. It is far too uniform to train
the real parser: that needs varied wording and a person checking samples.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Callable

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eval.finetune import common as c  # noqa: E402

SEED = 20261227
VEHICLES = {"xe ô tô": "car", "xe ô tô con": "passenger_car", "xe tải": "truck", "xe khách": "coach",
            "xe buýt": "city_bus", "xe máy": "motorbike", "xe gắn máy": "moped", "xe đạp": "bicycle",
            "xe ba bánh có động cơ": "motor_tricycle", "xe thô sơ": "rudimentary", "máy kéo": "tractor",
            "xe taxi": "taxi", "các loại xe": "every_vehicle"}
ONE_KIND = {k: v for k, v in VEHICLES.items() if v != "every_vehicle"}     # value questions take one kind
ACTIONS = {"đi vào": "enter", "đi thẳng": "go_straight", "rẽ trái": "turn_left", "rẽ phải": "turn_right",
           "quay đầu": "u_turn", "vượt": "overtake", "dừng": "stop", "đỗ": "park"}
TOPICS = {"chuyển làn": "lane_change", "vượt xe": "overtaking", "chuyển hướng": "turning",
          "dừng, đỗ xe": "stopping_parking", "gặp xe ưu tiên": "priority_vehicle_signal",
          "lái xe trên cao tốc": "expressway"}
GROUPS = {"biển cấm": "prohibitory", "biển hiệu lệnh": "mandatory", "biển cảnh báo": "warning",
          "biển chỉ dẫn": "information"}
FINES = ("vượt đèn đỏ", "đỗ xe sai quy định", "chạy quá tốc độ", "đi ngược chiều", "không đội mũ bảo hiểm",
         "đi sai làn")

Example = tuple[list[str], dict[str, Any]]          # (wordings, the last one held out; wire reply)


def _program(p: dict) -> dict:
    return {"program": p}


def templates(rng: random.Random, signs: list[tuple[str, str]]) -> dict[str, Callable[[], Example]]:
    pick = lambda d: rng.choice(list(d.items()))      # noqa: E731
    hour = lambda: rng.randint(0, 23)                 # noqa: E731
    speed = lambda: rng.choice(range(30, 125, 5))     # noqa: E731

    def permitted():
        (v, vc), (a, ac) = pick(VEHICLES), pick(ACTIONS)
        return ([f"{v.capitalize()} có được {a} ở đây không?", f"Tại đây {v} được phép {a} phải không?",
                 f"Cho hỏi {v} {a} ở chỗ này thì có được không?"],
                _program({"intent": "permitted", "action": ac, "vehicle": {"vehicle_class": vc}}))

    def permitted_at():
        (v, vc), (a, ac), h = pick(VEHICLES), pick(ACTIONS), hour()
        return ([f"Lúc {h} giờ, {v} có được {a} không?", f"{v.capitalize()} được {a} vào lúc {h} giờ đúng không?",
                 f"Nếu đang là {h} giờ thì {v} có được phép {a} không?"],
                _program({"intent": "permitted", "action": ac, "vehicle": {"vehicle_class": vc},
                          "when": {"time": f"{h:02d}:00"}}))

    def forbidden():
        (v, vc), (a, ac) = pick(VEHICLES), pick(ACTIONS)
        return ([f"{v.capitalize()} bị cấm {a} ở đây, đúng hay sai?", f"Đoạn đường này cấm {v} {a} đúng không?",
                 f"Có phải {v} không được phép {a} tại đây không?"],
                _program({"intent": "forbidden", "action": ac, "vehicle": {"vehicle_class": vc}}))

    def forbidden_window():
        (v, vc), (a, ac), h = pick(VEHICLES), pick(ACTIONS), rng.randint(0, 18)
        e = rng.randint(h + 1, 23)
        return ([f"{v.capitalize()} bị cấm {a} trong suốt thời gian từ {h}:00 đến {e}:00, đúng hay sai?",
                 f"Trong cả khung giờ {h}:00 - {e}:00, {v} không được {a}, đúng không?",
                 f"Từ {h}:00 tới {e}:00 lúc nào {v} cũng bị cấm {a} phải không?"],
                _program({"intent": "forbidden", "action": ac, "vehicle": {"vehicle_class": vc},
                          "when": {"start": f"{h:02d}:00", "end": f"{e:02d}:00", "quantifier": "all"}}))

    def speed_ok():
        (v, vc), s = pick(VEHICLES), speed()
        return ([f"{v.capitalize()} chạy {s} km/h ở đây có được không?", f"Đi {v} với tốc độ {s} km/h có hợp lệ không?",
                 f"{v.capitalize()} đang chạy {s} km/h thì có đúng quy định không?"],
                _program({"intent": "speed_ok", "speed_kmh": s, "vehicle": {"vehicle_class": vc}}))

    def lane_speed_ok():
        (v, vc), s, n = pick(VEHICLES), speed(), rng.randint(1, 4)
        return ([f"Ở làn {n} tính từ trái, {v} chạy {s} km/h được không?",
                 f"{v.capitalize()} có được chạy {s} km/h trên làn thứ {n} từ trái sang không?",
                 f"Trên làn số {n} kể từ bên trái, {v} đi {s} km/h có đúng không?"],
                _program({"intent": "speed_ok", "speed_kmh": s, "vehicle": {"vehicle_class": vc}, "lane": n}))

    def speed_limit():
        (v, vc), (k, kc) = pick(ONE_KIND), pick({"tối đa": "max", "tối thiểu": "min"})
        p = {"intent": "speed_limit", "vehicle": {"vehicle_class": vc}}
        return ([f"Tốc độ {k} của {v} ở đây là bao nhiêu?", f"{v.capitalize()} được chạy {k} bao nhiêu km/h?",
                 f"Cho biết vận tốc {k} cho phép đối với {v} trên đoạn này."],
                _program({**p, "kind": kc}))

    def speed_limit_is():
        (k, kc), s = pick({"tối đa": "max", "tối thiểu": "min"}), speed()
        return ([f"Tốc độ {k} ở đây là {s} km/h, đúng hay sai?", f"Đoạn đường này quy định tốc độ {k} {s} km/h đúng không?",
                 f"Có phải vận tốc {k} trên đường này là {s} km/h không?"],
                _program({"intent": "speed_limit_is", "kind": kc, "value_kmh": s}))

    def is_sign():
        key, name = rng.choice(signs)
        return ([f"Biển này là biển \"{name}\", đúng hay sai?", f"Đây có phải là biển \"{name}\" không?",
                 f"Biển báo trong ảnh có nghĩa là \"{name}\" phải không?"],
                _program({"intent": "is_sign", "sign": {"only": True}, "meaning": key}))

    def present():
        key, name = rng.choice(signs)
        return ([f"Trong ảnh có biển \"{name}\" không?", f"Ảnh có xuất hiện biển \"{name}\", đúng hay sai?",
                 f"Có thấy biển \"{name}\" nào trong hình không?"],
                _program({"intent": "present", "meaning": key}))

    def present_group():
        g, gc = pick(GROUPS)
        return ([f"Trong ảnh có {g} nào không?", f"Ảnh có {g}, đúng hay sai?", f"Hình này có thấy {g} không?"],
                _program({"intent": "present", "category": gc}))

    def meaning():
        x, aspect = pick({"có ý nghĩa gì": "name", "thuộc nhóm nào": "group", "có hiệu lực đến đâu": "scope"})
        return ([f"Biển này {x}?", f"Biển báo trong ảnh {x}?", f"Cho hỏi biển báo này {x}?"],
                _program({"intent": "meaning", "sign": {"only": True}, "aspect": aspect}))

    def count():
        g, gc = pick(GROUPS)
        return ([f"Trong ảnh có bao nhiêu {g}?", f"Có mấy {g} trong hình?", f"Hãy đếm số {g} xuất hiện trong ảnh."],
                _program({"intent": "count", "sign": {"category": gc}}))

    def lanes_for():
        v, vc = pick(ONE_KIND)
        return ([f"{v.capitalize()} được đi ở những làn nào?", f"Những làn nào dành cho {v} đi?",
                 f"Lái {v} thì được chạy trên làn nào?"],
                _program({"intent": "lanes_for", "vehicle": {"vehicle_class": vc}}))

    def ban_times():
        (v, vc), (a, ac) = pick(ONE_KIND), pick(ACTIONS)
        return ([f"{v.capitalize()} bị cấm {a} vào những khung giờ nào?", f"Khi nào thì {v} không được {a}?",
                 f"Giờ nào trong ngày {v} bị cấm {a}?"],
                _program({"intent": "ban_times", "action": ac, "vehicle": {"vehicle_class": vc}}))

    def which_vehicles():
        a, ac = pick(ACTIONS)
        return ([f"Những loại xe nào bị cấm {a} ở đây?", f"Xe nào không được {a} tại đây?",
                 f"Liệt kê các phương tiện bị cấm {a} trên đoạn đường này."],
                _program({"intent": "which_vehicles", "action": ac}))

    def duties():
        t, tc = pick(TOPICS)
        return ([f"Khi {t}, người lái xe phải làm gì?", f"Người điều khiển phương tiện cần làm gì khi {t}?",
                 f"Luật yêu cầu tài xế làm những gì lúc {t}?"],
                _program({"intent": "duties", "topic": tc}))

    def choose_time():
        (v, vc), (a, ac), hs = pick(VEHICLES), pick(ACTIONS), sorted(rng.sample(range(24), 3))
        said = f"{hs[0]} giờ, {hs[1]} giờ và {hs[2]} giờ"
        return ([f"{v.capitalize()} có được {a} lúc {said} không?", f"Trong các thời điểm {said}, lúc nào {v} được {a}?",
                 f"Lúc nào trong số {said} thì {v} được phép {a}?"],
                _program({"intent": "choose", "options": [
                    {"label": f"{h} giờ", "claim": {"intent": "permitted", "action": ac,
                                                      "vehicle": {"vehicle_class": vc}, "when": {"time": f"{h:02d}:00"}}}
                    for h in hs]}))

    def fine():
        x = rng.choice(FINES)
        return ([f"Lỗi {x} bị phạt bao nhiêu tiền?", f"Mức phạt cho hành vi {x} là bao nhiêu?",
                 f"{x.capitalize()} thì phải nộp phạt mấy triệu?"],
                {"out_of_scope": True, "out_of_scope_reason": "fine amount"})

    return {f.__name__: f for f in (permitted, permitted_at, forbidden, forbidden_window, speed_ok, lane_speed_ok,
                                    speed_limit, speed_limit_is, is_sign, present, present_group, meaning, count,
                                    lanes_for, ban_times, which_vehicles, duties, choose_time, fine)}


def catalog_signs() -> list[tuple[str, str]]:
    """(key, Vietnamese name) of every catalog row whose name points to one key only."""
    from vqa.kb import listed_signs, load_catalog

    rows = [(s.key, s.name_vi) for s in listed_signs(load_catalog(), "parser", c.PARSER_VERSION)]
    keys_of: dict[str, set[str]] = {}
    for k, n in rows:
        keys_of.setdefault(n.casefold(), set()).add(k)
    return sorted({(k, n) for k, n in rows if len(keys_of[n.casefold()]) == 1 and '"' not in n})


def reply_text(wire: dict, engine: Any) -> str:
    """The reply to learn: checked as the parser checks one, fields in the schema's order (which
    llama.cpp's grammar enforces), defaults left out."""
    from vqa.parsing import validator
    from vqa.parsing.wire import compact, from_wire, to_query

    w = from_wire(wire)
    if errs := validator.check(to_query(w, c.CONTEXT_YEAR), engine):
        raise ValueError(f"{wire}: {errs}")
    return json.dumps(compact(w), ensure_ascii=False, separators=(",", ":"))


def build(n_train: int = 600, n_heldout: int = 57, seed: int = SEED, engine: Any = None) -> tuple[list[dict], list[dict]]:
    from vqa.reasoning.engine import Engine

    engine, rng = engine or Engine(), random.Random(seed)
    makers = templates(rng, catalog_signs())
    system, seen = c.prompt_text("mini"), set()

    def draw(n: int, heldout: bool) -> list[dict]:
        out, names, tries = [], list(makers), 0
        while len(out) < n:
            tries += 1
            if tries > 200 * n:
                raise ValueError(f"only {len(out)} of {n} different questions could be made")
            name = names[tries % len(names)]
            wordings, wire = makers[name]()
            q = wordings[-1] if heldout else rng.choice(wordings[:-1])
            if q in seen:
                continue
            seen.add(q)
            out.append({"id": f"{'held' if heldout else 'train'}_{len(out):04d}", "template": name, "messages": [
                {"role": "system", "content": system}, {"role": "user", "content": f"Question: {q}"},
                {"role": "assistant", "content": reply_text(wire, engine)}]})
        return out

    held = draw(n_heldout, True)
    train = draw(n_train, False)
    rng.shuffle(train)
    return train, held


def overlap(rows: list[dict]) -> list[str]:
    """Questions that equal a gold or train_dev question (letters and digits only): must be none."""
    from eval.finetune.checks import _dev_questions, gold_questions

    norm = lambda s: "".join(ch for ch in s.casefold() if ch.isalnum())     # noqa: E731
    test = {norm(q["question"]) for q in [*gold_questions(), *_dev_questions()]}
    return [r["id"] for r in rows if norm(r["messages"][1]["content"].removeprefix("Question: ")) in test]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--train", type=int, default=600)
    ap.add_argument("--heldout", type=int, default=57)
    ap.add_argument("--out", type=Path, default=c.OUT / "trial")
    a = ap.parse_args()
    train, held = build(a.train, a.heldout)
    # the test questions stay out of training: drop the few that match one by chance
    drop = set(overlap(train + held))
    a.out.mkdir(parents=True, exist_ok=True)
    for name, rows in (("train", train), ("heldout", held)):
        rows = [r for r in rows if r["id"] not in drop]
        (a.out / f"{name}.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
                                             encoding="utf-8")
        print(f"{name}: {len(rows)} questions, {dict(Counter(r['template'] for r in rows))}")
    print(f"dropped, same as a test question: {len(drop)} -> {a.out}")


if __name__ == "__main__":
    main()
