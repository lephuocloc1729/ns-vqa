"""finetune/perception_package/run_perception.py and finetune/build_perception_package.py: the perception package
for the other group's GPU (owner, 2027-01-01). No GPU, no model, no dataset: hand-made inputs, fake ids."""

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "finetune"), str(ROOT / "finetune/perception_package"), str(ROOT / "eval"),
                str(ROOT / "tools/annotate_boxes")]

import run_perception as RP  # noqa: E402


def test_the_chosen_configuration_is_the_default():
    seen = {}                                   # parse a bare run line through main's own parser

    def fake(a):
        seen.update(vars(a))
    old = RP.cmd_run
    RP.cmd_run = fake
    try:
        RP.main(["run", "--images", "x", "--out", "y"])
    finally:
        RP.cmd_run = old
    assert seen["plates_source"] == "adapter" and seen["reader"] == "readft" and seen["schema"] == "theirs"
    assert RP.DEFAULT == {"reader": "readft", "plates_source": "adapter"} and RP.PLATES[0] == "adapter"
    from vqa.perception import direction_b as DB
    assert set(RP.PLATES) == set(DB.PLATES_SOURCES)


def test_crops_are_test3s():
    import vlsp_signcode_test1 as T1
    import vlsp_test3 as T3
    for box in ([10.4, 20.6, 60.2, 90.9], [0, 0, 30, 30], [590.5, 380.2, 640, 480]):
        assert RP.crop_area(box, 640, 480, 0.10) == T1.crop_area(box, 640, 480)
        assert RP.read_area(box, 640, 480, T3.READ_SIDE_MARGIN, T3.READ_UP, T3.READ_DOWN) == T3.read_area(box, 640, 480)


def test_boxes_dedupe_threshold_and_keys():
    cfg = {"detector": {"dedupe_iou": 0.7, "conf": 0.25}}
    preds = [{"box": [10, 10, 50, 50], "score": 0.9}, {"box": [11, 11, 50, 50], "score": 0.8},      # a duplicate
             {"box": [100, 100, 140, 140], "score": 0.2}, {"box": [200, 10, 230, 40], "score": 0.51234}]
    got = RP.boxes_of(preds, cfg)
    assert [(b["k"], b["box"], b["score"]) for b in got] == [(1, [10, 10, 50, 50], 0.9), (2, [200, 10, 230, 40], 0.5123)]
    assert RP.box_key("train_0_1", 2) == "train_0_1/002"
    assert not RP.keep_box([0, 0, 17.9, 40]) and RP.keep_box([0, 0, 18, 40])                       # profile b2


def test_stage_resumes_after_a_cut_line(tmp_path):
    p = tmp_path / "codes.jsonl"
    st = RP.Stage(p)
    st.add({"key": "train_0_1/001", "raw": "P.102", "pred": "P.102"})
    with p.open("a", encoding="utf-8") as f:
        f.write('{"key": "train_0_1/002", "ra')                         # stopped mid-line
    again = RP.Stage(p)
    assert "train_0_1/001" in again and "train_0_1/002" not in again


def test_code_parse_is_round_2s():
    codes = ["P.102", "P.103a", "W.207c"]
    assert RP.parse_code("P.103a", codes, "OTHER") == "P.103a"
    assert RP.parse_code("<think>x</think>\nMã: w207c.", codes, "OTHER") == "W.207c"
    assert RP.parse_code("other, không phải P.102", codes, "OTHER") == "OTHER"
    assert RP.parse_code("P.102 (không phải OTHER)", codes, "OTHER") == "P.102"
    assert RP.parse_code("P.999", codes, "OTHER") is None and RP.parse_code("BROTHER", codes, "OTHER") is None


def test_scene_doc_adapter_plates_and_their_schema():
    from vqa.kb import load_catalog
    cat = load_catalog()
    plate = [{"kind": "text", "text": "CHỢ"}]
    reads = {"train_0_1/001": json.dumps({"kind": "sign", "value": 50, "plates": plate}),
             "train_0_1/002": json.dumps({"kind": "guide_board", "shape": "rectangle", "border": "white", "background": "blue",
                                          "board": {"entries": [{"text": "THÀNH PHỐ A"}]}, "plates": plate}),
             "train_0_1/003": json.dumps({"kind": "sign", "shape": "circle", "border": "red", "background": "white",
                                          "plates": plate})}
    codes = {"train_0_1/001": "P.127", "train_0_1/002": "OTHER", "train_0_1/003": "OTHER"}
    ft = {"train_0_1/001": json.dumps({"value": 60, "unit": "km/h", "plates": []})}
    boxes = [{"k": 1, "box": [10, 10, 50, 50]}, {"k": 2, "box": [60, 10, 200, 100]}, {"k": 3, "box": [210, 10, 250, 50]}]
    ours = RP.scene_doc("train_0_1", (300, 200), boxes, reads, codes, ft, "adapter", "ours", cat)
    signs = {s["id"]: s for s in ours["scene"]["signs"]}
    assert signs["s1"]["value"] == 60 and "plates" not in signs["s1"]
    assert "plates" not in signs["s3"] and signs["s3"]["border"] == "red"      # base model's look kept, plate dropped
    assert signs["s2"]["board_family"] == "I" and ours["scene"]["guide_boards"]
    theirs = RP.scene_doc("train_0_1", (300, 200), boxes, reads, codes, ft, "adapter", "theirs", cat)
    assert "board_family" not in json.dumps(theirs)                          # feat/finetune-perception's Sign refuses it
    from vqa.schemas import SceneGraph
    SceneGraph.model_validate(theirs["scene"])
    every = RP.scene_doc("train_0_1", (300, 200), boxes, reads, codes, ft, "all", "ours", cat)
    assert [p["text"] for p in {s["id"]: s for s in every["scene"]["signs"]}["s3"]["plates"]] == ["CHỢ"]


def test_model_files_are_checked_before_anything_runs(tmp_path):
    (tmp_path / "m").mkdir()
    (tmp_path / "m/a.bin").write_bytes(b"abc")
    good = {"files_sha256": {"m/a.bin": "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"}}
    assert RP.check_models(good, tmp_path)
    with pytest.raises(SystemExit, match="do not match"):
        RP.check_models({"files_sha256": {"m/a.bin": "0" * 64}}, tmp_path)
    with pytest.raises(SystemExit, match="missing"):
        RP.check_models({"files_sha256": {"m/b.bin": "0" * 64}}, tmp_path)


def sample_pair(tmp_path, n=60):
    """A sample and an output that agree on n photos (fake ids), each with one box."""
    sample, out = tmp_path / "sample", tmp_path / "out"
    (sample / "reference").mkdir(parents=True)
    (sample / "scenes").mkdir()
    (out / "scenes").mkdir(parents=True)
    ids = [f"train_0_{i}" for i in range(n)]
    rows = {"boxes": [{"key": i, "size": [300, 200], "boxes": [{"k": 1, "box": [10, 10, 50, 50], "score": 0.9}]} for i in ids],
            "crops": [{"key": f"{i}/001", "code_sha256": "a" * 64, "read_sha256": "b" * 64} for i in ids],
            "reads_base": [{"key": f"{i}/001", "raw": "{}"} for i in ids],
            "codes": [{"key": f"{i}/001", "raw": "P.102", "pred": "P.102"} for i in ids],
            "reads_ft": [{"key": f"{i}/001", "raw": "{}"} for i in ids]}
    for st, rs in rows.items():
        for d in (sample / "reference", out):
            (d / f"{st}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rs), encoding="utf-8")
    for i in ids:
        (sample / f"scenes/{i}.json").write_text(json.dumps(
            {"scene": {"scene_id": i, "signs": [{"id": "s1", "code": "P.102", "board_family": "I"}]}}), encoding="utf-8")
        (out / f"scenes/{i}.json").write_text(json.dumps({"scene": {"scene_id": i, "signs": [{"id": "s1", "code": "P.102"}]}}),
                                              encoding="utf-8")
    (out / "options.json").write_text(json.dumps({"reader": "readft", "plates_source": "adapter", "schema": "theirs"}), encoding="utf-8")
    return sample, out, ids, rows


def test_check_criteria_fixed_before_the_run(tmp_path):
    """YOLO and crops equal on 60/60; the final scene equal on at least 57/60; the differing photos listed."""
    assert RP.CHECK == {"boxes": "all photos equal", "crops": "all photos equal", "scenes_min_equal": 57, "of": 60}
    sample, out, ids, rows = sample_pair(tmp_path)
    res = RP.compare(out, sample)
    assert res["verdict"]["pass"] and res["photos_differ"] == 0              # board_family left out on both sides
    # 3 scenes differ (57/60) and a model reply differs: still a pass; the photos are listed
    for i in ids[:3]:
        (out / f"scenes/{i}.json").write_text(json.dumps({"scene": {"scene_id": i}}), encoding="utf-8")
    (out / "codes.jsonl").write_text("".join(json.dumps({**r, "raw": "OTHER"} if r["key"] == f"{ids[5]}/001" else r) + "\n"
                                             for r in rows["codes"]), encoding="utf-8")
    res = RP.compare(out, sample)
    assert res["verdict"]["pass"] and res["verdict"]["scenes_equal"] == 57
    assert res["differ_at"] == {ids[0]: ["scene"], ids[1]: ["scene"], ids[2]: ["scene"], ids[5]: ["codes"]}
    # a 4th scene: 56/60, stop
    (out / f"scenes/{ids[3]}.json").write_text(json.dumps({"scene": {"scene_id": ids[3]}}), encoding="utf-8")
    assert not RP.compare(out, sample)["verdict"]["pass"]


def test_check_stops_on_one_crop_or_box(tmp_path):
    sample, out, ids, rows = sample_pair(tmp_path)
    (out / "crops.jsonl").write_text("".join(json.dumps({**r, "read_sha256": "c" * 64} if r["key"] == f"{ids[7]}/001" else r) + "\n"
                                             for r in rows["crops"]), encoding="utf-8")
    res = RP.compare(out, sample)
    assert not res["verdict"]["pass"] and not res["verdict"]["crops_all_equal"] and res["differ_at"] == {ids[7]: ["crops"]}
    sample, out, ids, rows = sample_pair(tmp_path / "b")
    (out / "boxes.jsonl").write_text("".join(json.dumps({**r, "boxes": [{"k": 1, "box": [10, 10, 50, 51], "score": 0.9}]}
                                                        if r["key"] == ids[9] else r) + "\n" for r in rows["boxes"]), encoding="utf-8")
    res = RP.compare(out, sample)
    assert not res["verdict"]["pass"] and not res["verdict"]["boxes_all_equal"]


def test_check_writes_the_list_and_refuses_other_configurations(tmp_path, monkeypatch):
    sample, out, ids, rows = sample_pair(tmp_path)
    monkeypatch.setattr(RP, "SAMPLE", sample)
    for i in ids[:2]:
        (out / f"scenes/{i}.json").write_text(json.dumps({"scene": {"scene_id": i}}), encoding="utf-8")
    RP.main(["check", "--out", str(out)])                                  # 58/60: ĐẠT
    assert (out / "check_differ.txt").read_text(encoding="utf-8") == f"{ids[0]}\tscene\n{ids[1]}\tscene\n"
    for i in ids[2:4]:
        (out / f"scenes/{i}.json").write_text(json.dumps({"scene": {"scene_id": i}}), encoding="utf-8")
    with pytest.raises(SystemExit):                                          # 56/60: DỪNG
        RP.main(["check", "--out", str(out)])
    assert len((out / "check_differ.txt").read_text(encoding="utf-8").splitlines()) == 4
    (out / "options.json").write_text(json.dumps({"reader": "readft", "plates_source": "all", "schema": "theirs"}), encoding="utf-8")
    with pytest.raises(SystemExit, match="chosen configuration"):
        RP.compare(out, sample)


def test_gpu_check(monkeypatch):
    import subprocess
    cfg = {"gpu": {"min_vram_gb": 12, "min_driver": 580}}

    def smi(line):
        return lambda *a, **k: subprocess.CompletedProcess(a, 0, stdout=line + "\n", stderr="")
    monkeypatch.setattr(subprocess, "run", smi("Tesla T4, 15360, 580.65.06"))
    assert RP.gpu_check(cfg) == {"gpu": "Tesla T4", "vram_gb": 16.1, "driver": "580.65.06"}
    monkeypatch.setattr(subprocess, "run", smi("NVIDIA GeForce RTX 4050 Laptop GPU, 6141, 590.10"))
    with pytest.raises(SystemExit, match="VRAM"):
        RP.gpu_check(cfg)
    monkeypatch.setattr(subprocess, "run", smi("NVIDIA L4, 23034, 550.54.15"))
    with pytest.raises(SystemExit, match="driver"):
        RP.gpu_check(cfg)


def test_install_script_checks_before_installing():
    sh = (ROOT / "finetune/perception_package/install.sh").read_text(encoding="utf-8")
    assert "\r" not in sh
    sh = sh[sh.index("set -euo pipefail"):]                                  # the commands, not the header
    order = [sh.index(x) for x in ("nvidia-smi --query-gpu", "MIN_DRIVER\" ]", "df -BG", "sha256sum -c", "pip install -q -r",
                                   "run_perception.py verify --download")]
    assert order == sorted(order)                                            # checks first, installs after
    assert "MIN_VRAM_MIB=11444" in sh and "MIN_DRIVER=580" in sh


def test_the_log_never_prints_a_reply():
    src = (ROOT / "finetune/perception_package/run_perception.py").read_text(encoding="utf-8")
    for line in src.splitlines():
        if "print(" in line:
            assert "raw" not in line and "text" not in line.split("print(")[1][:40], line


def test_run_order_routing_and_resume_with_a_fake_model(tmp_path, monkeypatch):
    """The whole `run` with the models replaced: base reading before any adapter, codes with the sign-code
    adapter, the reading adapter only on routed boxes, and a second run that calls no model."""
    from PIL import Image
    photos = tmp_path / "photos"
    photos.mkdir()
    Image.new("RGB", (300, 200), (120, 120, 120)).save(photos / "train_0_1.jpg")
    calls = []

    class FakeQwen:
        def __init__(self, cfg, base_dir):
            self.adapter, self.gpu, self.dtype = None, "fake", "float16"
            import types
            self.torch = types.SimpleNamespace(cuda=types.SimpleNamespace(reset_peak_memory_stats=lambda: None,
                                                                          max_memory_reserved=lambda: 0))
            calls.append("load")

        def use(self, name, folder):
            self.adapter = name
            calls.append(name)

        def resize(self, img, side):
            return img

        def text(self, prompt):
            return prompt

        def generate(self, img, text, max_new):
            calls.append(self.adapter or "base")
            if self.adapter == "signcode":
                return ("P.127" if img.size[0] < 60 else "OTHER"), 2
            if self.adapter == "read_ft":
                return json.dumps({"value": 60, "unit": "km/h", "plates": []}), 10
            return json.dumps({"kind": "sign", "shape": "circle", "border": "red", "background": "white", "value": 50,
                               "plates": [{"kind": "text", "text": "CHỢ"}]}), 20

    def fake_detect(images, stage, cfg, device):
        for i in images:
            if i not in stage:
                stage.add({"key": i, "size": [300, 200], "boxes": [{"k": 1, "box": [10, 10, 50, 50], "score": 0.9},
                                                                  {"k": 2, "box": [100, 10, 200, 100], "score": 0.8},
                                                                  {"k": 3, "box": [250, 10, 260, 20], "score": 0.7}]})
    monkeypatch.setattr(RP, "Qwen", FakeQwen)
    monkeypatch.setattr(RP, "detect", fake_detect)
    monkeypatch.setattr(RP, "check_models", lambda cfg, root=RP.PKG: {})
    monkeypatch.setattr(RP, "check_text_hashes", lambda cfg: None)
    monkeypatch.setattr(RP, "load_config", lambda path=None: {
        "question": "q", "codes": ["P.127"], "other": "OTHER", "img_side": 256, "max_new_tokens": 12, "read_img_side": 768,
        "read_max_new_tokens": 384, "read_ft_max_new_tokens": 320, "adapters": {"signcode": "a", "read_ft": "b"},
        "model": {"id": "m", "revision": "r"}, "pinned": {},
        "crops": {"code_margin": 0.1, "jpeg_quality": 95, "read_side": 0.15, "read_up": 0.1, "read_down": 1.2}})
    out = tmp_path / "out"
    RP.main(["run", "--images", str(photos), "--out", str(out)])
    # box 3 is under 18 px: dropped by b2; box 1 is coded P.127 (routed), box 2 OTHER (base reading only)
    assert calls == ["load", "base", "base", "signcode", "signcode", "signcode", "read_ft", "read_ft"]
    assert [json.loads(l)["key"] for l in (out / "reads_ft.jsonl").read_text(encoding="utf-8").splitlines()] == ["train_0_1/001"]
    scene = json.loads((out / "scenes/train_0_1.json").read_text(encoding="utf-8"))["scene"]
    s = {x["id"]: x for x in scene["signs"]}
    assert s["s1"]["code"] == "P.127" and s["s1"]["value"] == 60 and "plates" not in s["s1"]
    assert s["s2"]["code"] == "UNKNOWN" and "plates" not in s["s2"]        # the base model's plate is dropped (adapter)
    calls.clear()
    RP.main(["run", "--images", str(photos), "--out", str(out)])            # everything is there: no model at all
    assert calls == []
    RP.main(["run", "--images", str(photos), "--out", str(out), "--plates-source", "all"])   # scenes only
    assert calls == []
    s2 = json.loads((out / "scenes/train_0_1.json").read_text(encoding="utf-8"))["scene"]["signs"][1]
    assert [p["text"] for p in s2["plates"]] == ["CHỢ"]
    with pytest.raises(SystemExit, match="other options"):
        RP.main(["run", "--images", str(photos), "--out", str(out), "--reader", "base"])
