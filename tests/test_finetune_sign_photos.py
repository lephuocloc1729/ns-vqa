"""Whole photos for the 9B (docs/plans/finetune-perception-9b.md, version 2). Made-up data only."""

import json
import random

import pytest
from PIL import Image

from eval.finetune import sign_photos as sp
from eval.finetune import train_signs as ts


def _row(name, *codes):
    return {"file": name, "size": [640, 360], "signs": [{"code": c, "box": [10 * n, 5, 30, 30]} for n, c in enumerate(codes)]}


def test_answer_and_prompt():
    signs = [{"code": "P.127", "box": [320, 90, 64, 36]}, {"code": "P.102", "box": [0, 0, 64, 36]}]
    assert json.loads(sp.answer_text(signs, 640, 360)) == [{"code": "P.102", "box": [0, 0, 100, 100]}, {"code": "P.127", "box": [500, 250, 600, 350]}]
    text = sp.prompt_text({"P.102", "W.203b", "I.408"})
    assert sp.listed(text) == {"P.102", "W.203b", "I.408"} and "[hẹp bên trái]" in text
    assert sp.scope(sp.listed(text)) == {"P.102", "W.203b"}     # the parking board is not scored


def test_balanced_choice_keeps_rare_codes():
    rows = {f"images/train/{n}.png": _row(f"images/train/{n}.png", "P.102") for n in range(50)}
    rows["images/train/99.png"] = _row("images/train/99.png", "W.220", "P.102")
    got = sp.balanced(rows, 5, random.Random(1))
    assert len(got) == 5 and "images/train/99.png" in got
    assert len(sp.largest_cap(rows, 12, 1)) == 12


def test_held_out_photos_have_no_copy_in_training(monkeypatch):
    monkeypatch.setattr(sp, "KEEP", 1)
    far = (1 << 64) - 1
    train = {f"images/train/{n}.png": _row(f"images/train/{n}.png", "P.102") for n in (1, 2, 3)}
    held = {"images/val/9.png": _row("images/val/9.png", "P.102")}
    hashed = [["images/val/9.png", 0, 0], ["images/train/1.png", 1, 1], ["images/train/2.png", far, far], ["images/train/3.png", far, far]]
    full, pilot, out = sp.choose(train, held, hashed)
    assert out == ["images/val/9.png"] and set(full) == {"images/train/2.png", "images/train/3.png"} and set(pilot) <= set(full)


def test_holding_out_does_not_use_up_a_rare_sign():
    far = (1 << 64) - 1
    train = {f"images/train/{n}.png": _row(f"images/train/{n}.png", "W.220" if n < 5 else "P.102") for n in range(300)}
    held = {"images/val/1.png": _row("images/val/1.png", "W.220"), "images/val/2.png": _row("images/val/2.png", "P.102")}
    hashed = [["images/val/1.png", 0, 0], ["images/val/2.png", far, far],
              *[[n, 0, 0] if k < 5 else [n, far, far] if k < 9 else [n, 0x5555555555555555, 0x3333333333333333] for k, n in enumerate(train)]]
    got, gone = sp.hold_out(train, held, hashed)
    assert got == ["images/val/2.png"] and len(gone) == 4


def test_counting():
    inside = {"P.102", "P.127", "W.203a", "W.203b"}
    gold = [{"P.102"}, {"P.127"}, {"P.127"}, sp.expand("W.203(a,b,c)"), {"I.408"}]
    got = sp.reply_codes('[{"code": "P.127", "box": [1,2,3,4]}, {"code":"P.102"}, {"code": "P.102"}, {"code": "W.203b"}, {"code": "other"}, {"code": "I.4')
    assert sp.count(gold, got, inside) == (3, 4, 4)             # one P.102 too many, one P.127 missed, boards ignored
    assert sp.f1([(3, 4, 4)]) == pytest.approx(0.75) and sp.reply_codes("no sign") == []


@pytest.mark.parametrize("figures, word", [((.5, .6, .6, .6), "GO ON"), ((.5, .59, .6, .7), "STOP: less"), ((.5, .9, .6, .59), "STOP: it learned")])
def test_the_pilots_rule(figures, word):
    assert sp.pilot_verdict(*figures).startswith(word)


def _folder(tmp_path, n=12):
    (tmp_path / "prompt.txt").write_text(sp.prompt_text({"P.102", "P.127"}))
    (tmp_path / "heldout.jsonl").write_text("".join(json.dumps({"id": f"v{i}", "answer": '[{"code": "P.102"}]'}) + "\n" for i in range(n)))
    return [{"image_id": f"{s}{i}", "split": s, "signs": [{"code": "P.102"}]} for s in ("train", "public_dev") for i in range(n)]


def _run(path, ids, code):
    path.write_text('{"kind": "sign_photos"}\n' + "".join(json.dumps({"id": i, "reply": f'[{{"code": "{code}"}}]'}) + "\n" for i in ids))
    return path


def test_pilot_and_final(tmp_path, capsys):
    gold = _folder(tmp_path)
    ids = [f"v{i}" for i in range(12)] + [f"train{i}" for i in range(12)]
    bad, good = _run(tmp_path / "a", ids, "P.127"), _run(tmp_path / "b", ids, "P.102")
    assert sp.pilot(bad, good, tmp_path, gold).startswith("GO ON")
    with pytest.raises(SystemExit, match="no answer"):
        sp.pilot(bad, _run(tmp_path / "c", ids[:-1], "P.102"), tmp_path, gold)
    dev = [f"public_dev{i}" for i in range(12)]
    scene = tmp_path / "s"
    scene.write_text("".join(json.dumps({"image_id": i, "scene": {"signs": [{"code": "P.102"}]} if n % 2 else None}) + "\n" for n, i in enumerate(dev)))
    kw = dict(untuned=_run(tmp_path / "u", dev, "P.127"), tuned=_run(tmp_path / "t", dev, "P.102"), large=_run(tmp_path / "l", dev, "P.127"),
              scene=scene, small_scene=scene, folder=tmp_path, gold=gold, runs=tmp_path / "runs")
    rep = sp.final(**kw)
    assert rep["target_1_fine_tuning_helps"] and rep["better_27b_row"].endswith("scene prompt") and rep["rows"]["Fine-tuned 9B"]["f1"] == 1.0
    assert rep["target_2_beats_the_27b"]
    assert len(rep["rows"]) == 5 and rep["minus_untuned_9b_scene_prompt"]["difference"] > 0
    with pytest.raises(SystemExit, match="scored once"):
        sp.final(**kw)


def test_the_other_public_photos(tmp_path):
    gold = _folder(tmp_path)
    old, new = [f"public_dev{i}" for i in range(12)], ["public_test_2_7", "n1", "n2"]
    checked = tmp_path / "checked.txt"
    checked.write_text("public_test_2_7: P.102 P.102\nn1: P.102 P.102?\nn2: \n")

    def readings(name, ids, code):
        scene = tmp_path / f"{name}_scene"
        scene.write_text("".join(json.dumps({"image_id": i, "scene": None}) + "\n" for i in ids))
        return {"untuned": _run(tmp_path / f"{name}_u", ids, "P.127"), "tuned": _run(tmp_path / f"{name}_t", ids, code),
                "large": _run(tmp_path / f"{name}_l", ids, "P.127"), "scene": scene, "small_scene": scene}
    kw = dict(new=readings("new", new, "P.102"), old=readings("old", old, "P.102"), folder=tmp_path, gold=gold, runs=tmp_path)
    with pytest.raises(SystemExit, match="expected 45"):
        sp.more_photos(checked, **kw)
    rep = sp.more_photos(checked, **kw, photos_=3)
    row = {k: v["rows"]["Fine-tuned 9B"] for k, v in rep.items()}
    assert [(r["right"], r["signs"], r["named"]) for r in row.values()][:3] == [(2, 4, 3), (2, 3, 3), (1, 2, 2)]
    every = rep["all public photos"]
    assert every["photos"] == 15 and every["rows"]["Fine-tuned 9B"]["signs"] == 16 and len(every["rows"]) == 5
    with pytest.raises(SystemExit, match="scored once"):
        sp.more_photos(checked, **kw, photos_=3)


def test_yolo_is_scored_like_the_others(tmp_path):
    from vqa.perception.yolo import Detection

    gold = _folder(tmp_path)
    old, new = [f"public_dev{i}" for i in range(12)], ["n1"]
    (tmp_path / "checked.txt").write_text("n1: P.102 P.127\n")
    Image.new("RGB", (64, 64)).save(tmp_path / "x.jpg")
    label = next(k for k, v in __import__("vqa.perception.yolo_classes", fromlist=["CLASSES"]).CLASSES.items() if v.qcvn_code == "P.102")

    class Detector:
        model_id = "y"

        def detect(self, image):
            return [Detection(label, 0.9, (0, 0, 9, 9)), Detection("not a class", 0.9, (0, 0, 9, 9))]
    kw = dict(checked=tmp_path / "checked.txt", tuned_new=_run(tmp_path / "tn", new, "P.102"), tuned_old=_run(tmp_path / "to", old, "P.102"),
              detector=Detector(), folder=tmp_path, gold=gold, runs=tmp_path, image_path=lambda i, _s: tmp_path / "x.jpg")
    rep = sp.yolo_row(**kw)
    r = rep["the other public photos"]
    assert (r["right"], r["signs"], r["named"]) == (1, 2, 1)
    assert rep["all public photos"]["fine_tuned_9b_minus_yolo"]["difference"] == 0
    with pytest.raises(SystemExit, match="once"):
        sp.yolo_row(**kw)


def test_the_27b_gets_the_same_photo_and_prompt(tmp_path):
    _folder(tmp_path)
    (tmp_path / "public_dev").mkdir()
    (tmp_path / "public_dev" / "x.jpg").write_bytes(b"jpg")
    (tmp_path / "public_dev.jsonl").write_text('{"id": "x", "image": "public_dev/x.jpg"}\n')
    sent = []

    class Client:
        model_id = "m"

        def _request(self, method, path, body):
            sent.append(body)
            return {"choices": [{"message": {"content": "[]"}}]}

    out = sp.answer("m", "", "public_dev", Client(), tmp_path, tmp_path / "runs")
    text = sent[0]["messages"][0]["content"][1]["text"]
    assert text == (tmp_path / "prompt.txt").read_text() and sent[0]["temperature"] == 0 and sp.replies(out) == {"x": []}
    with pytest.raises(SystemExit, match="once"):
        sp.answer("m", "", "public_dev", Client(), tmp_path, tmp_path / "runs")


def test_every_model_sees_the_same_size(tmp_path):
    assert ts.LONG_SIDE == sp.LONG_SIDE
    im = Image.effect_noise((640, 360), 50)
    assert ts.fit(im).tobytes() == sp.fit(im).tobytes() and ts.fit(im).size == (1280, 720)
    big = Image.new("RGB", (4000, 2000))
    rows = [{"image_id": "p", "split": "public_dev", "signs": []}]
    big.save(tmp_path / "p.png")
    sp.tests(rows, lambda i, s: tmp_path / f"{i}.png", tmp_path / "out")
    assert Image.open(tmp_path / "out" / "public_dev" / "p.jpg").size == (1280, 640)
    assert json.loads((tmp_path / "out" / "public_dev.jsonl").read_text()) == {"id": "p", "image": "public_dev/p.jpg"}
