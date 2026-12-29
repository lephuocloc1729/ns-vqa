"""The sign-naming crops and pages (docs/plans/finetune-perception-9b.md). Made-up data only."""

import json

import pytest
from PIL import Image

from eval.finetune import sign_naming as sn


def test_class_codes_and_prompt():
    got = sn.class_codes({0: "No_entry", 1: "Speed_limit_40", 2: "Min_speed_limit_30", 3: "Checkpoint", 4: "Other_prohibition_signs",
                          5: "Railway_crossing_with_gates", 6: "No_U_turn"})
    assert got == {0: "P.102", 1: "P.127", 2: "R.306", 3: "other", 5: "W.210", 6: "P.124b"}
    names = [x.split(": ", 1)[1] for x in sn.prompt_text(sn.HINTS).splitlines() if x[1:2] == "."]
    assert len(names) == len(set(names)) == len(sn.HINTS)      # no two choices read the same
    text = sn.prompt_text({"P.102", "P.127"})
    assert "\nP.102: " in text and text.strip().splitlines()[-1].startswith("other: ")


def test_crop_box_stays_inside_the_photo():
    assert sn.crop_box([100, 100, 40, 20], 640, 360) == (94, 97, 146, 123)
    assert sn.crop_box([0, 0, 40, 20], 42, 21) == (0, 0, 42, 21)


def _row(file, code):
    return {"file": file, "code": code, "box": [0, 0, 30, 30], "size": [64, 64], "class": 0}


def test_near_copies_of_held_out_photos_are_not_trained_on():
    held = [_row("images/val/900.png", "P.102"), _row("images/val/901_aug_1.png", "P.102")]
    train = [_row("images/train/1.png", "P.102"), _row("images/train/1_aug_5.png", "P.102"), _row("images/train/2.png", "P.102"),
             *[_row(f"images/train/2_aug_{k}.png", "P.102") for k in range(9)]]
    far = (1 << 64) - 1
    hashed = [["images/val/900.png", 0, 0], ["images/train/1.png", 3, 1], ["images/train/2.png", far, far]]
    got, out = sn.pick(train, held, hashed)
    assert [r["file"] for r in out] == ["images/val/900.png"]
    assert {sn.base_name(r["file"]) for r in got} == {"2"}
    assert sum("_aug_" in r["file"] for r in got) == 3          # at most three altered copies of one photo


def test_training_crops_are_capped(monkeypatch):
    monkeypatch.setattr(sn, "CAP", 5)
    monkeypatch.setattr(sn, "FILL", 3)
    far = (1 << 64) - 1
    train = [_row(f"images/train/{n}.png", "P.102") for n in range(20)] + [_row("images/train/3.png", "P.102")]
    hashed = [["images/val/900.png", 0, 0], *[[f"images/train/{n}.png", far, far] for n in range(20)]]
    got, _ = sn.pick(train, [_row("images/val/900.png", "P.102")], hashed)
    assert len(got) == 5 == len({r["file"] for r in got})


GOLD = [{"image_id": "a", "split": "train", "signs": [
    {"id": "s1", "code": "P.102", "shape": "circle", "position": {"rank_top_down": 1, "side": "left"}},
    {"id": "s2", "code": "UNKNOWN", "shape": "circle"}, {"id": "s3", "code": "R.411", "shape": "rectangle"},
    {"id": "s4", "code": "P.127", "value": 50.0, "unit": "km/h", "shape": "circle"}]}]


def test_box_page_and_import(tmp_path):
    signs = sn.test_signs(GOLD)
    assert [s["key"] for s in signs] == ["a:s1", "a:s4"]
    Image.new("RGB", (200, 100)).save(tmp_path / "a.jpg")
    path = lambda i, _s: tmp_path / f"{i}.jpg"                   # noqa: E731
    page = sn.boxes_page(signs, tmp_path, path)
    assert page.count("data-k=") >= 2 and "P.127 50 km/h" in page and 'src="a.jpg"' in page and "ROWS" not in page
    kw = dict(signs=signs, out=tmp_path / "b.json", image_path=path)
    with pytest.raises(SystemExit, match="no box yet"):
        sn.import_boxes('{"a:s1": [0.1, 0.2, 0.3, 0.4]}', **kw)
    assert sn.import_boxes('{"a:s1": [0.1, 0.2, 0.3, 0.4], "a:s4": null}', **kw) == {"signs": 2, "with_box": 1}
    assert json.loads((tmp_path / "b.json").read_text())[0]["box"] == pytest.approx([20, 20, 60, 40])
    with pytest.raises(SystemExit, match="once"):
        sn.import_boxes('{"a:s1": null, "a:s4": null}', **kw)


def test_check_page_tells_similar_signs_apart():
    page = sn.check_page([{"crop": "train/1.jpg", "code": "W.203b"}, {"crop": "train/2.jpg", "code": "P.102"}])
    assert "[hẹp bên trái]" in page and page.count("<figure data-i") == 2 and "ROWS" not in page
