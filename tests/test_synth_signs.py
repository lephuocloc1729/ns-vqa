"""finetune/synth_signs.py: cutting law_db figures, number replacement, determinism, train-only
backgrounds, no flips. Uses drawn figures and fake frames; the law_db checks skip without it."""
from __future__ import annotations

import io
import json
import random
import re
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "finetune"))
import synth_signs as T  # noqa: E402

RED, BLUE, GREEN, YELLOW = (220, 30, 40), (0, 102, 179), (20, 160, 60), (250, 220, 0)


def drawn_figure() -> Image.Image:
    """Two signs on the top row, one below, a caption under each: like a law_db family figure."""
    im = Image.new("RGB", (200, 150), "white")
    d = ImageDraw.Draw(im)
    d.ellipse((10, 10, 60, 60), outline=RED, width=8)         # a ring: white inside
    d.ellipse((120, 12, 170, 62), fill=BLUE)
    d.rectangle((60, 85, 110, 130), fill=GREEN)
    for x, y in ((15, 66), (122, 68), (62, 136)):
        d.text((x, y), "a) Bien", fill=(0, 0, 0))
    return im


def test_a_figure_cuts_into_its_signs_in_reading_order_without_captions():
    signs = T.cut_signs(drawn_figure())
    assert len(signs) == 3
    centre = [np.asarray(s.convert("RGB"))[s.height // 2, s.width // 2] for s in signs]
    assert tuple(centre[0]) == (255, 255, 255)       # the ring's white middle is kept ...
    assert signs[0].getpixel((signs[0].width // 2, signs[0].height // 2))[3] == 255   # ... opaque
    assert tuple(centre[1]) == BLUE and tuple(centre[2]) == GREEN
    assert all(s.width >= 40 * T.UPSCALE for s in signs)


def test_corners_outside_a_round_sign_are_transparent():
    s = T.cut_signs(drawn_figure())[1]
    assert s.getpixel((1, 1))[3] == 0


def test_a_sign_inside_another_is_kept_only_when_asked():
    im = Image.new("RGB", (100, 120), "white")
    d = ImageDraw.Draw(im)
    d.rectangle((5, 5, 95, 115), outline=(0, 0, 0), width=3)
    d.ellipse((20, 15, 80, 75), fill=RED)
    assert len(T.cut_signs(im)) == 1
    assert len(T.cut_signs(im, nested=True)) == 2


def test_reading_order_is_row_by_row():
    boxes = [(100, 0, 150, 50), (0, 60, 50, 110), (0, 2, 50, 52)]
    assert T.reading_order(boxes) == [2, 0, 1]


def number_sign(text: str = "60", bg=BLUE, ink=(255, 255, 255), size=320) -> Image.Image:
    im = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    d.ellipse((0, 0, size - 1, size - 1), fill=bg + (255,))
    d.text((size * 0.3, size * 0.3), text, font=T.font(int(size * 0.35)), fill=ink + (255,))
    return im


def test_the_number_is_replaced_at_the_old_height_and_the_outline_is_unchanged():
    sign = number_sign()
    slot = T.Slot((0.22, 0.20, 0.78, 0.80), BLUE, (255, 255, 255), (90,))
    before_box = T.digit_box(sign, slot)
    alpha = np.asarray(sign.getchannel("A")).copy()
    out = sign.copy()
    T.draw_number(out, slot, 90)
    out.putalpha(Image.fromarray(alpha))
    after_box = T.digit_box(out, slot)
    assert abs((after_box[3] - after_box[1]) - (before_box[3] - before_box[1])) <= 3
    assert not np.array_equal(np.asarray(out), np.asarray(sign))
    assert np.array_equal(np.asarray(out.getchannel("A")), alpha)


def test_numbered_is_deterministic_and_boards_keep_their_order(monkeypatch):
    sign = number_sign()
    slot = T.Slot((0.22, 0.20, 0.78, 0.80), BLUE, (255, 255, 255), (30, 40, 50, 60, 70))
    monkeypatch.setitem(T.SPEC, "X.1", T.Template("x.jpg", slots=(slot,)))
    a, va = T.numbered("X.1", sign, random.Random("s:X.1:0"))
    b, vb = T.numbered("X.1", sign, random.Random("s:X.1:0"))
    assert va == vb and np.array_equal(np.asarray(a), np.asarray(b))
    lanes = T.Template("x.jpg", slots=(slot,) * 3, order="lanes")
    vehicles = T.Template("x.jpg", slots=(slot,) * 3, order="vehicles")
    for k in range(200):
        v = T.slot_values(lanes, random.Random(k))
        assert all(10 <= a - b <= 20 for a, b in zip(v, v[1:])) and min(v) >= T.LANE_FLOOR, v
        v = T.slot_values(vehicles, random.Random(k))
        assert all(0 <= a - b <= 20 for a, b in zip(v, v[1:])) and min(v) >= T.VEHICLE_FLOOR, v
        assert len(set(v)) > 1, v
        assert set(v) <= set(T.MAX_SPEEDS)


def test_numbers_are_values_posted_on_real_roads():
    assert 110 not in T.MAX_SPEEDS and 20 not in T.MAX_SPEEDS
    assert max(T.NIGHT_SPEEDS) <= 80                       # QCVN 41 B.27a b)
    for code, t in T.SPEC.items():
        for s in t.slots:
            assert set(s.values) <= set(T.MAX_SPEEDS) | set(T.MIN_SPEEDS), code
    assert T.SPEC["P.127a"].slots[0].values == T.NIGHT_SPEEDS
    assert {s.values for c in ("R.306", "R.307") for s in T.SPEC[c].slots} == {T.MIN_SPEEDS}


def test_dev_frames_are_kept_apart_from_train_frames(fake_yolo):
    tr = T.split_frames("train", fake_yolo / "index.jsonl")
    dv = T.split_frames("dev", fake_yolo / "index.jsonl")
    assert {f["split"] for f in tr} == {"train"} and {f["split"] for f in dv} == {"dev"}
    assert not {f["image"] for f in tr} & {f["image"] for f in dv}
    with pytest.raises(ValueError):
        T.split_frames("test", fake_yolo / "index.jsonl")


def test_keep_red_puts_the_red_line_back():
    sign = number_sign()
    d = ImageDraw.Draw(sign)
    d.line((250, 70, 70, 250), fill=RED + (255,), width=24)
    red_before = np.all(np.asarray(sign)[..., :3] == RED, -1)
    slot = T.Slot((0.22, 0.20, 0.78, 0.80), BLUE, (255, 255, 255), (90,), "keep_red")
    T.draw_number(sign, slot, 90)
    assert np.all(np.asarray(sign)[red_before][:, :3] == RED)


def test_nothing_in_the_module_flips_or_transposes():
    src = (ROOT / "finetune" / "synth_signs.py").read_text(encoding="utf-8")
    code = "\n".join(l for l in src.splitlines() if not l.lstrip().startswith("#"))
    code = re.sub(r'"""[\s\S]*?"""', "", code)
    for word in ("FLIP_LEFT_RIGHT", "FLIP_TOP_BOTTOM", "TRANSPOSE", "TRANSVERSE", "mirror(",
                 "flip(", "fliplr", "flipud", "[:, ::-1]", "[::-1, :]"):
        assert word not in code, word


# ------------------------------------------------------------------ backgrounds and samples
@pytest.fixture
def fake_yolo(tmp_path):
    rows = []
    for split, n in (("train", 3), ("dev", 2)):
        (tmp_path / "images" / split).mkdir(parents=True)
        for i in range(n):
            name = f"images/{split}/v{i}__frame.jpg"
            col = (90 + 40 * i, 120, 160) if split == "train" else (255, 0, 0)
            Image.new("RGB", (1280, 720), col).save(tmp_path / name)
            rows.append({"image": name, "split": split, "kind": "frame", "size": [1280, 720],
                         "boxes": [[300, 100, 340, 140]]})
            rows.append({"image": name.replace("frame", "zoom0"), "split": split, "kind": "zoom",
                         "size": [1280, 720], "boxes": []})
    (tmp_path / "index.jsonl").write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    return tmp_path


def test_backgrounds_are_train_frames_only(fake_yolo):
    frames = T.train_frames(fake_yolo / "index.jsonl")
    assert len(frames) == 3
    assert all(f["split"] == "train" and f["kind"] == "frame" for f in frames)


def test_a_free_spot_stays_clear_of_labelled_signs():
    rng = random.Random(1)
    boxes = [[300, 100, 340, 140]]
    for _ in range(200):
        spot = T.free_spot(rng, (40, 40), (640, 360), boxes)
        if spot is None:
            continue
        x, y = spot
        assert x + 40 < 300 or x > 340 or y + 40 < 100 or y > 140


def jpeg_bytes(im: Image.Image) -> bytes:
    buf = io.BytesIO()
    im.save(buf, "PNG")
    return buf.getvalue()


def test_a_sample_is_deterministic_and_uses_a_train_background(fake_yolo, monkeypatch):
    monkeypatch.setitem(T.SPEC, "X.2", T.Template("x.jpg"))
    frames = T.train_frames(fake_yolo / "index.jsonl")
    tpl = T.cut_signs(drawn_figure())[1]
    a = T.make_sample("X.2", 0, tpl, frames, seed=7, yolo_dir=fake_yolo)
    b = T.make_sample("X.2", 0, tpl, frames, seed=7, yolo_dir=fake_yolo)
    c = T.make_sample("X.2", 1, tpl, frames, seed=7, yolo_dir=fake_yolo)
    assert jpeg_bytes(a.image) == jpeg_bytes(b.image)
    assert jpeg_bytes(a.image) != jpeg_bytes(c.image)
    assert a.background.startswith("images/train/")
    assert abs(a.params["margin"] - T.MARGIN) <= T.MARGIN_JITTER + 1e-9
    assert T.SIZE_RANGE[0] <= a.params["long_side"] <= T.SIZE_RANGE[1]
    assert abs(a.params["angle"]) <= T.ROTATE
    assert max(a.image.size) >= a.params["long_side"]          # the crop holds the sign and its margin


def test_samples_do_not_depend_on_other_codes(fake_yolo, monkeypatch):
    monkeypatch.setitem(T.SPEC, "X.3", T.Template("x.jpg"))
    monkeypatch.setitem(T.SPEC, "X.2", T.Template("x.jpg"))
    frames = T.train_frames(fake_yolo / "index.jsonl")
    tpl = T.cut_signs(drawn_figure())[2]
    first = T.make_sample("X.3", 4, tpl, frames, seed=7, yolo_dir=fake_yolo)
    T.make_sample("X.2", 0, tpl, frames, seed=7, yolo_dir=fake_yolo)
    again = T.make_sample("X.3", 4, tpl, frames, seed=7, yolo_dir=fake_yolo)
    assert jpeg_bytes(first.image) == jpeg_bytes(again.image)


# ------------------------------------------------------------------ the spec
def test_outputs_go_to_ignored_folders():
    assert T.OUT_DIR.relative_to(ROOT).parts[:2] == ("data", "external")
    assert T.PREVIEW_DIR.relative_to(ROOT).parts[0] == "reports"
    ignore = (ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()
    assert "data/external/" in ignore and "reports/" in ignore


def test_spec_codes_are_catalog_codes_outside_the_first_55():
    sys.path.insert(0, str(ROOT / "tools" / "annotate_boxes"))
    import server
    catalog = {c for r in server.catalog_rows() for c in server.row_codes(r)}
    assert set(T.SPEC) <= catalog
    assert not set(T.SPEC) & set(T.NO_TEMPLATE)
    meta = ROOT / "data" / "external" / "roboflow59_crops" / "meta.json"
    if meta.is_file():
        assert not set(T.SPEC) & set(json.loads(meta.read_text(encoding="utf-8"))["codes"])


def test_mirror_pairs_come_from_different_signs_of_their_figure():
    for a, b in (("W.246b", "W.246c"), ("R.301f", "R.301g")):
        ta, tb = T.SPEC[a], T.SPEC[b]
        assert ta.figure == tb.figure and ta.index != tb.index


def test_every_template_cuts_from_law_db_as_the_spec_says():
    try:
        figures = T.figure_dir()
    except Exception:
        pytest.skip("no law_db")
    if not figures.is_dir():
        pytest.skip("no law_db")
    for code, t in T.SPEC.items():
        tpl = T.template_image(code, figures)          # raises when the count differs
        assert tpl.mode == "RGBA" and min(tpl.size) >= 40 * T.UPSCALE / 2, code
        for s in t.slots:
            T.digit_box(tpl, s)                          # raises when no digits are found
