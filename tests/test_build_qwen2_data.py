"""finetune/build_qwen2_data.py: the VLSP split, OTHER sources (tracks, the per-track cap, the
second look at rejected candidates, synthetic outside codes), the short dev list, the question, the
selection rule (also in the notebook), the schedule and estimate, the zips."""
from __future__ import annotations

import inspect
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "finetune"))
import build_qwen2_data as B  # noqa: E402

C55 = {"P.102", "I.414a_not", "W.201a"}


def box(code, xyxy, **kw):
    return {"box": list(xyxy), "code": code, "aux_plate": False, "unreadable": False, **kw}


def rec(size, *boxes):
    return {"image_size": list(size), "boxes": list(boxes), "done": True}


# ------------------------------------------------------------------ VLSP
def test_kinds():
    assert B.vlsp_kind(box("P.102", (0, 0, 40, 40)), C55) == "r55"
    assert B.vlsp_kind(box("R.306", (0, 0, 40, 40)), C55) == "new"
    assert B.vlsp_kind(box("P.110b", (0, 0, 40, 40)), C55) == "dropped"
    for c in ("I.414c", "R.411", "NOT_IN_CATALOG", "IE.452"):
        assert B.vlsp_kind(box(c, (0, 0, 40, 40)), C55) == "other"
    assert B.vlsp_kind(box("", (0, 0, 40, 40)), C55) is None
    assert B.vlsp_kind(box("P.102", (0, 0, 40, 40), unreadable=True), C55) is None


def test_images_with_real_new_boxes_and_their_duplicates_are_dev():
    recs = {"a": rec((500, 400), box("R.306", (10, 10, 60, 60)), box("P.102", (100, 10, 150, 60))),
            "b": rec((500, 400), box("P.102", (10, 10, 60, 60))),                 # near-duplicate of a
            "c": rec((500, 400), box("R.306", (10, 10, 30, 30)), box("P.102", (100, 10, 150, 60))),  # new box < 32
            "d": rec((500, 400), box("I.414c", (10, 10, 90, 60)))}
    dev, train = B.vlsp_split(recs, C55, [{"a", "b"}, {"x", "y"}])
    assert dev == {"a", "b"} and train == {"c", "d"}


def test_vlsp_rows_keep_dev_images_out_of_train():
    recs = {"a": rec((500, 400), box("R.306", (10, 10, 60, 60)), box("P.102", (100, 10, 150, 60))),
            "c": rec((500, 400), box("R.306", (10, 10, 30, 30)), box("P.102", (25, 25, 80, 80)),
                     box("P.102", (300, 10, 350, 60))),
            "d": rec((500, 400), box("I.414c", (10, 10, 90, 60)), box("P.110b", (200, 10, 250, 60)),
                     box("P.102", (252, 10, 300, 60)))}
    rows, info = B.vlsp_rows(recs, C55, [])
    by = {(r["vlsp_image"], r["box_index"]): r for r in rows}
    assert by[("a", 0)]["set"] == "real_new" and by[("a", 0)]["split"] == "dev"
    assert ("a", 1) not in by                                   # a dev image gives no train crop
    assert ("c", 1) not in by                                   # touches the small R.306 box
    assert by[("c", 2)]["set"] == "vlsp_r55" and by[("c", 2)]["split"] == "train"
    assert by[("d", 0)]["code"] == B.OTHER and by[("d", 0)]["set"] == "vlsp_other"
    assert ("d", 1) not in by and ("d", 2) not in by            # P.110b used nowhere, nor what touches it
    assert not any(r["code"] == "P.110b" or r.get("orig_code") == "P.110b" for r in rows)
    assert {r["video"] for r in rows if r["split"] == "train"}.isdisjoint(
        {r["video"] for r in rows if r["split"] == "dev"})


# ------------------------------------------------------------------ Roboflow OTHER
FRAMES = {"f1": {"image": "images/train/f1.jpg", "split": "train", "size": [1280, 720], "video": "v1", "group": "v1",
                 "boxes": [[500, 100, 540, 140]]},
          "f2": {"image": "images/dev/f2.jpg", "split": "dev", "size": [1280, 720], "video": "v2", "group": "v2",
                 "boxes": []}}


def decision(cid, image, b, kind="board", verdict="no"):
    return {"candidate": cid, "image": image, "box": list(b), "kind": kind, "verdict": verdict}


def test_review_split_sorts_candidates():
    d = {"ok": decision("ok", "f1", (100, 100, 160, 160)),
         "touch": decision("touch", "f1", (545, 100, 600, 150)),          # crop margin reaches the label
         "touch_yes": decision("touch_yes", "f2", (100, 100, 150, 150)),  # touches an accepted board
         "small": decision("small", "f1", (800, 100, 820, 160)),
         "board": decision("board", "f2", (148, 100, 220, 150), verdict="yes"),
         "sign": decision("sign", "f2", (400, 100, 450, 150), kind="sign", verdict="yes")}
    g = B.review_split(d, FRAMES)
    names = {k: {x["candidate"] for x in v} for k, v in g.items()}
    assert names["rejected_ok"] == {"ok"}
    assert names["rejected_touch"] == {"touch", "touch_yes"}
    assert names["small"] == {"small"} and names["board_yes"] == {"board"} and names["sign_yes"] == {"sign"}


def test_rejected_candidates_are_used_only_after_the_second_look():
    d = {"ok": decision("ok", "f1", (100, 100, 160, 160)), "ok2": decision("ok2", "f1", (300, 300, 360, 360)),
         "board": decision("board", "f2", (148, 100, 220, 150), verdict="yes")}
    g = B.review_split(d, FRAMES)
    rows = B.other_rows(g, {})
    assert {r["set"] for r in rows} == {"rf_board"}
    rows = B.other_rows(g, {"ok": {"use": True}, "ok2": {"use": False}})
    assert sorted(r["candidate"] for r in rows) == ["board", "ok"]
    assert all(r["code"] == B.OTHER for r in rows)
    assert {r["split"] for r in rows if r["candidate"] == "ok"} == {"train"}


def test_the_second_look_saves_only_shown_candidates():
    cands = {"ok": {"candidate": "ok", "image": "f1", "box": [1, 2, 40, 50]}}
    assert B.clean_rejected({"candidate": "ok", "use": True}, cands) == {"candidate": "ok", "image": "f1",
                                                                         "box": [1, 2, 40, 50], "use": True}
    with pytest.raises(ValueError):
        B.clean_rejected({"candidate": "touch", "use": True}, cands)
    with pytest.raises(ValueError):
        B.clean_rejected({"candidate": "ok", "use": "yes"}, cands)


def test_synthetic_plan_uses_train_frames_for_train_and_another_seed_for_dev():
    plan = B.synth_plan(60, 20)
    train = [p for p in plan if p[0] == "train"]
    dev = [p for p in plan if p[0] == "dev"]
    assert len(train) == 60 * len(B.NEW_CODES) and len(dev) == 20 * len(B.NEW_CODES)
    assert {p[3] for p in train} == {B.SY.SEED} and {p[3] for p in dev} == {B.SYNTH_DEV_SEED} != {B.SY.SEED}
    assert "P.110b" not in B.NEW_CODES and len(B.NEW_CODES) == 27


# ------------------------------------------------------------------ question, selection, estimate
def test_the_question_lists_every_code_and_other_last():
    q = B.question(["P.102", "R.306"], {"P.102": "Cấm đi ngược chiều", "R.306": "Tốc độ tối thiểu cho phép"})
    lines = q.splitlines()
    assert lines[1] == "- P.102: Cấm đi ngược chiều" and lines[-2].startswith(f"- {B.OTHER}:")
    assert B.OTHER in lines[-1]


def r(step, r55, other_rate, synth, other):
    return {"step": step, "r55_exact": r55, "r55_other_rate": other_rate, "synth_exact": synth, "other_recall": other}


def test_selection_is_the_mean_of_three_with_two_exclusions():
    res = {"checkpoint-1": r(1, 0.97, 0.00, 0.80, 0.70),
           "checkpoint-2": r(2, 0.955, 0.00, 0.99, 0.99),     # R55 more than 1 point below round 1
           "checkpoint-3": r(3, 0.97, 0.03, 0.99, 0.99),      # calls 3% of R55 OTHER
           "checkpoint-4": r(4, 0.9602, 0.02, 0.90, 0.80)}    # exactly on both limits: eligible
    out = B.select_checkpoint(res)
    assert out["best"] == "checkpoint-4"
    assert not out["table"]["checkpoint-2"]["eligible"] and not out["table"]["checkpoint-3"]["eligible"]
    assert out["table"]["checkpoint-1"]["score"] == round((0.97 + 0.80 + 0.70) / 3, 4)


def test_selection_ties_go_to_fewer_steps_and_real_new_is_ignored():
    res = {"checkpoint-9": {**r(9, 0.97, 0.0, 0.9, 0.9), "real_new_exact_reported_only": 0.1},
           "checkpoint-5": {**r(5, 0.97, 0.0, 0.9, 0.9), "real_new_exact_reported_only": 0.9}}
    assert B.select_checkpoint(res)["best"] == "checkpoint-5"
    assert B.select_checkpoint({"c": r(1, 0.5, 0.5, 1, 1)})["best"] is None


def test_the_notebook_uses_the_same_selection_function_and_safe_defaults():
    nb = json.loads((ROOT / "finetune/kaggle_qwen2_signcode.ipynb").read_text(encoding="utf-8"))
    src = "\n".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code")
    assert inspect.getsource(B.select_checkpoint) in src
    assert "SMOKE_TEST = True" in src and "ALLOW_OTHER_SHORT = False" in src
    assert 'meta["ready_for_full_run"] or ALLOW_OTHER_SHORT' in src
    assert "real_new_exact_reported_only" in src
    assert inspect.getsource(B.schedule) in src
    assert "EPOCHS, BATCH, GRAD_ACC, LR, LORA_R = 1.5," in src and "N_CHECKPOINTS = 3" in src
    assert 'meta["dev_list"]["ids_sha256"]' in src            # the dev list fixed before training
    assert "SYNTH_DEV_PER_CODE" not in src and "OTHER_DEV_LIMIT" not in src and "EVAL_SKIP_FIRST" not in src
    assert 'SEL["r55_dev_is_full"]' in src and "dev_r55_full.jsonl" in src
    for word in ("FLIP", "flip(", "mirror("):
        assert word not in src


def test_the_notebook_finishes_and_keeps_every_checkpoint_when_none_is_eligible():
    nb = json.loads((ROOT / "finetune/kaggle_qwen2_signcode.ipynb").read_text(encoding="utf-8"))
    cells = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
    for c in cells:
        compile(c, "cell", "exec")
    part_c = next(c for c in cells if "choice = select_checkpoint(results" in c)
    assert "KHÔNG CHECKPOINT NÀO ĐẠT" in part_c and '"không checkpoint nào đạt"' in part_c
    assert "if best is None and SMOKE_TEST:" in part_c          # only the smoke test picks a fallback
    loop = part_c[part_c.index("for ck in checkpoints(OUT):"):part_c.index("choice = select_checkpoint")]
    assert '"scores.json"' in loop and "save_wrong(d / f\"wrong_{name}.jsonl\"" in loop   # written inside the loop
    train = next(c for c in cells if "SFTTrainer(" in c)
    assert "def on_save" in train and "callbacks=[timer, saver]," in train and '"train_run.json"' in train
    last = cells[-1]
    assert "output_check.json" in last and "< 500" in last and "vlsp_hashes" in last
    for c in cells:                                             # nothing writes an image
        assert ".save(" not in c or "save_wrong" in c or "save_steps" in c or "save_strategy" in c


def test_schedule_matches_round_one_and_gives_three_checkpoints():
    assert B.schedule(2108, 2, 4) == (528, 132)
    steps, save = B.schedule(4438, 1.5, 3)
    assert save * 3 == steps and steps >= 555 * 1.5 and steps - 555 * 1.5 < 3


def test_estimate_scales_round_one():
    same = B.estimate(2108, 504, B.R1["question_chars"], checkpoints=4, epochs=2)
    assert same["steps"] == 528 and abs(same["seconds_per_step"] - B.R1["seconds_per_step"]) < 0.1
    assert abs(same["train_hours"] - 3.08) < 0.05
    longer = B.estimate(4000, 1430, 3200, checkpoints=4, epochs=2)
    assert longer["scale_vs_round1"] > 1.4 and longer["over_10_hours"]
    short = B.estimate(4000, 1000, 3200)
    assert short["epochs"] == 1.5 and short["checkpoints"] == 3
    more = B.estimate(4000, 1000, 3200, extra_eval=504)
    assert more["eval_hours"] > short["eval_hours"] and more["extra_eval_images"] == 504


def test_other_shortfall():
    s = B.other_shortfall(100, 850)
    assert s["need_for_15pct"] == 150 and s["missing_for_15pct"] == 50
    assert s["need_for_20pct"] == 213 and s["missing_for_20pct"] == 113
    assert B.other_shortfall(500, 850)["missing_for_15pct"] == 0


def test_geometry():
    assert B.xyxy_crop((100, 100, 200, 150), 1000, 1000) == (90, 95, 210, 155)
    assert B.touches((0, 0, 10, 10), (5, 5, 20, 20)) and not B.touches((0, 0, 10, 10), (10, 0, 20, 10))


def test_outputs_are_gitignored_and_the_vlsp_zip_is_apart():
    for p in (B.DATA, B.VLSP_DATA, B.ZIP_MAIN, B.ZIP_VLSP):
        assert p.relative_to(ROOT).parts[:2] == ("data", "external")
    assert B.ZIP_MAIN != B.ZIP_VLSP and "vlsp" not in B.ZIP_MAIN.name


# ------------------------------------------------------------------ tracks and the per-track cap
def orow(rid, track, n, split="train"):
    return {"id": rid, "split": split, "track": track, "frame": f"images/{split}/v1_out{n:04d}_png_x.jpg",
            "box": [0, 0, 40, 40]}


def test_cap_keeps_three_crops_spread_over_each_track():
    rows = [orow(f"a{n}", "t1", n) for n in range(7)] + [orow("b0", "t2", 3), orow("b1", "t2", 4)] \
        + [orow(f"d{n}", "t1", n, "dev") for n in range(5)]
    out = B.cap_per_track(rows, 3)
    ids = {r["id"] for r in out}
    assert {"a0", "a3", "a6"} <= ids and not {"a1", "a2", "a4", "a5"} & ids    # first, middle, last
    assert {"b0", "b1"} <= ids                                                  # a short track keeps all
    assert sum(r["split"] == "dev" for r in out) == 3                           # splits are capped apart
    assert B.spread([1, 2, 3], 5) == [1, 2, 3] and B.spread([1, 2, 3, 4], 1) == [3]


def test_review_tracks_follow_the_review_groups_and_place_probe_decisions():
    frames = {"v1_out0001_png_a": {"video": "v1", "size": [1280, 720]},
              "v1_out0002_png_b": {"video": "v1", "size": [1280, 720]},
              "v1_out0003_png_c": {"video": "v1", "size": [1280, 720]}}
    cands = {"g1": {"id": "g1", "image": "v1_out0001_png_a", "kind": "board", "box": [100, 100, 200, 160]},
             "g2": {"id": "g2", "image": "v1_out0002_png_b", "kind": "board", "box": [105, 100, 205, 160]}}
    decisions = {"g1": decision("g1", "v1_out0001_png_a", (100, 100, 200, 160)),
                 "p1": decision("p1", "v1_out0002_png_b", (106, 101, 204, 160)),      # the probe's box for g2
                 "p2": decision("p2", "v1_out0003_png_c", (900, 500, 960, 560)),
                 "p3": decision("p3", "v1_out0002_png_b", (902, 502, 962, 562))}
    t = B.review_tracks(decisions, frames, cands, [["g1", "g2"]])
    assert t["g1"] == t["g2"] == t["p1"] == "g0"
    assert t["p2"] == t["p3"] and t["p2"].startswith("p")


def test_progress_counts_groups_per_split_and_kind():
    cands = {"a": {"split": "train", "kind": "board"}, "b": {"split": "train", "kind": "board"},
             "c": {"split": "train", "kind": "board"}, "d": {"split": "dev", "kind": "sign"}}
    dec = {"a": decision("a", "f", (0, 0, 40, 40), verdict="yes"), "b": decision("b", "f", (0, 0, 40, 40)),
           "d": decision("d", "f", (0, 0, 40, 40), kind="sign", verdict="yes")}
    p = B.progress(cands, [["a", "b"], ["c"], ["d"]], dec)
    assert p["train_board"] == {"candidates": 3, "decided": 2, "accepted": 1, "groups": 2, "groups_done": 1,
                                "groups_started": 0, "groups_untouched": 1}
    assert p["dev_sign"]["groups_done"] == 1 and p["dev_board"]["groups"] == 0
    assert B.board_yield(cands, [["a", "b"], ["c"]], dec) == 1.0


# ------------------------------------------------------------------ synthetic OTHER
def test_outside_codes_take_only_figures_that_picture_the_code_alone():
    figures = {"P.102": ("f1.jpg", "exact"), "P.101": ("f2.jpg", "exact"), "P.105": ("f3.jpg", "family"),
               "W.211": ("f4.jpg", "exact"), "W.212": ("f4.jpg", "exact"), "W.213": ("f5.jpg", "exact"),
               "S.501": ("f6.jpg", "exact"), "P.110b": ("f7.jpg", "exact"), "P.103b": ("f8.jpg", "exact"),
               "P.103x": ("f1.jpg", "exact"), "I.401": ("f9.jpg", "exact")}
    cats = {c: "prohibitory" for c in figures} | {"W.211": "warning", "W.212": "warning", "W.213": "warning",
                                                  "S.501": "auxiliary", "I.401": "information"}
    listed = {"P.102", "P.103a"}
    out, why = B.outside_codes(figures, cats, listed, lambda f: 2 if f == "f5.jpg" else 1)
    got = {c["code"]: c for c in out}
    assert set(got) == {"P.101", "P.103b", "I.401"}
    assert got["P.103b"]["family_listed"] == ["P.103a"] and got["P.101"]["family_listed"] == []
    assert why["family figure"] == 1 and why["figure shared with another code"] == 2
    assert why["figure cuts into several signs"] == 1 and why["plate, marking or other category"] == 1
    assert why["figure shared with a listed code or P.110b"] == 1                # P.103x shares P.102's figure


def test_synthetic_other_is_used_only_when_approved_for_the_template_seen():
    codes = [{"code": "P.101", "template_sha256": "aa"}, {"code": "W.204", "template_sha256": "bb"},
             {"code": "W.206", "template_sha256": "cc"}]
    review = {"P.101": {"use": True, "template_sha256": "aa"}, "W.204": {"use": True, "template_sha256": "old"},
              "W.206": {"use": False, "template_sha256": "cc"}}
    assert B.approved_outside(codes, review) == {"P.101"}
    shown = {"P.101": {"figure": "f.jpg", "template_sha256": "aa"}}
    assert B.clean_synth_other({"code": "P.101", "use": True}, shown) == {
        "code": "P.101", "figure": "f.jpg", "template_sha256": "aa", "use": True}
    with pytest.raises(ValueError):
        B.clean_synth_other({"code": "W.204", "use": True}, shown)
    with pytest.raises(ValueError):
        B.clean_synth_other({"code": "P.101", "use": 1}, shown)


def test_synthetic_other_is_spread_over_codes_and_capped():
    rows = [{"orig_code": c, "k": k, "id": f"{c}{k}"} for c in ("W.204", "P.101", "I.401") for k in range(5)]
    take = B.synth_other_take(rows, {"P.101", "W.204"}, 5)
    assert [(r["orig_code"], r["k"]) for r in take] == [("P.101", 0), ("W.204", 0), ("P.101", 1), ("W.204", 1),
                                                        ("P.101", 2)]
    assert len(B.synth_other_take(rows, {"P.101"}, 50)) == 5 and B.synth_other_take(rows, {"P.101"}, -3) == []


def test_other_plan_fills_the_gap_with_at_most_half_synthetic():
    p = B.other_plan(850, 100, 500)                 # need 150: 50 synthetic
    assert (p["need"], p["synth"], p["missing"], p["missing_real"]) == (150, 50, 0, 0)
    p = B.other_plan(850, 40, 500)                  # synthetic capped at the real 40: 70 missing
    assert (p["synth"], p["missing"], p["real_needed"], p["missing_real"]) == (40, 70, 75, 35)
    p = B.other_plan(850, 100, 20)                  # only 20 approved
    assert (p["synth"], p["missing"], p["real_needed"], p["missing_real"]) == (20, 30, 130, 30)
    p = B.other_plan(850, 200, 500)
    assert p["synth"] == 0 and p["missing"] == 0 and p["share"] == round(200 / 1050, 4)


# ------------------------------------------------------------------ the short dev list
def dev_rows():
    rows = [{"id": f"r{c}{i}", "set": "r55", "code": c} for c in ("P.102", "W.201a") for i in range(30)]
    rows += [{"id": f"s{c}{i}", "set": "synth", "code": c} for c in B.NEW_CODES for i in range(20)]
    rows += [{"id": f"o{i}", "set": "rf_board", "code": B.OTHER} for i in range(300)]
    return rows


def test_dev_list_is_fixed_and_keeps_every_code():
    a, info = B.dev_list(dev_rows(), ["P.102", "W.201a"])
    b, _ = B.dev_list(list(reversed(dev_rows())), ["P.102", "W.201a"])
    assert [r["id"] for r in a] == [r["id"] for r in b]                       # same list whatever the order
    assert info["counts"] == {"r55": 60, "synth": 10 * len(B.NEW_CODES), "rf_board": 200}
    assert info["r55_is_full"] and info["missing_codes"] == []
    c, _ = B.dev_list(dev_rows(), ["P.102", "W.201a"], seed=1)
    assert [r["id"] for r in c] != [r["id"] for r in a]
    t, tinfo = B.dev_list(dev_rows(), ["P.102", "W.201a", "P.999"], r55_per_code=5)
    assert tinfo["counts"]["r55"] == 10 and not tinfo["r55_is_full"] and tinfo["missing_codes"] == ["P.999"]


def test_round_one_score_is_taken_on_the_same_images(tmp_path):
    wrong = tmp_path / "wrong.jsonl"
    wrong.write_text("".join(json.dumps({"id": i}) + "\n" for i in ("x1", "x2", "y9")), encoding="utf-8")
    assert B.round1_exact(["x1", "x2", "x3", "x4"], wrong) == 0.5
    assert B.round1_exact(["x3", "x4"], wrong) == 1.0
    assert B.round1_exact(B.read_jsonl(B.ROUND1_WRONG) and [r["id"] for r in B.read_jsonl(B.ROUND1_WRONG)]
                          + [f"ok{i}" for i in range(504 - 15)]) == B.ROUND1_R55_EXACT
