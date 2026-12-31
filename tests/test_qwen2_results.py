"""finetune/qwen2_results.py: the round-2 file check, the manifest and the confusion page, on fake files."""

import json
import struct

import pytest
import yaml

from finetune import qwen2_results as Q

ROUND1_SHA = "51577d698aa8236e928bca2a774971f7ca732a4ef560ee2443b7a8ca5a52d007"


def fake_safetensors(path, n_language=496, n_vision=192, extra=()):
    names = [f"base_model.model.model.language_model.layers.{i}.mlp.down_proj.lora_{'AB'[i % 2]}.weight"
             for i in range(n_language)]
    names += [f"base_model.model.model.visual.blocks.{i}.attn.qkv.lora_{'AB'[i % 2]}.weight" for i in range(n_vision)]
    names += list(extra)
    header = {n: {"dtype": "F32", "shape": [0], "data_offsets": [0, 0]} for n in names}
    header["__metadata__"] = {"format": "pt"}
    raw = json.dumps(header).encode()
    path.write_bytes(struct.pack("<Q", len(raw)) + raw)


def fake_run(tmp_path, *, best="checkpoint-834", smoke=False, docs_extra=None):
    model = tmp_path / "models" / "qwen35_4b_signcode_v2_lora"
    docs = tmp_path / "docs" / "stage1b_signcode_v2"
    model.mkdir(parents=True)
    docs.mkdir(parents=True)
    fake_safetensors(model / "adapter_model.safetensors")
    (model / "adapter_config.json").write_text(json.dumps({
        "r": 16, "lora_alpha": 16, "lora_dropout": 0, "bias": "none", "use_rslora": False, "use_dora": False,
        "peft_version": "0.18.1", "task_type": "CAUSAL_LM",
        "base_model_name_or_path": f"/root/.cache/huggingface/hub/models--unsloth--Qwen3.5-4B/snapshots/{Q.MODEL_REVISION}",
        "auto_mapping": {"base_model_class": "Qwen3_5ForConditionalGeneration"}}))
    (model / "trainer_state.json").write_text(json.dumps({"global_step": 834, "max_steps": 834, "save_steps": 278}))
    m = {"r55_exact": 0.9623, "r55_other_rate": 0.004, "synth_exact": 0.9704, "other_recall": 0.975}
    after = {"smoke_test": smoke, "best_checkpoint": best, "eligible_best": best, "verdict": f"chọn {best}",
             "checkpoints": {f"checkpoint-{s}": {"step": s, "train_loss": 0.1, "metrics": m} for s in (278, 556, 834)},
             "selection": {"table": {f"checkpoint-{s}": {"step": s, "score": 0.97, "eligible": True} for s in (278, 556, 834)}},
             "best_sets": {"real_new": {"n": 36, "exact": 32 / 36}},
             "train": {"lora_r": 16, "epochs": 1.5, "checkpoints": 3, "batch": 2, "grad_acc": 4, "lr": 2e-4}}
    (docs / "after.json").write_text(json.dumps(after, ensure_ascii=False))
    (docs / "train_run.json").write_text(json.dumps({"smoke_test": False, "steps": 834, "peak_vram_gb": 11.2,
                                                     "seconds_per_step_median": 32.9, "loss_finite": True}))
    (docs / "versions.json").write_text(json.dumps({"torch": "2.11.0+cu130", "peft": "0.18.1"}))
    (docs / "after_wrong_r55.jsonl").write_text(json.dumps(
        {"id": "a", "image": "/kaggle/input/x/crops/dev/P.127/a.jpg", "code": "P.127", "pred": "DP.134"}) + "\n")
    for name, data in (docs_extra or {}).items():
        (docs / name).write_bytes(data)
    return model, docs


META = {"codes": ["C"] * 82, "question": "q", "counts": {
    "train": {"r55": 2108, "synth": 1620, "rf_board": 403, "rf_rejected": 160, "synth_other": 82},
    "dev": {"r55": 504, "rf_rejected": 87, "rf_board": 113, "synth": 270},
    "vlsp_train": {"vlsp_other": 21, "vlsp_r55": 44}, "vlsp_dev": {"real_new": 36}},
    "other_plan": {"share": 0.1501}, "dev_list": {"ids_sha256": "8047614a"}}


def test_a_complete_run_passes_and_gives_a_manifest_in_round_1s_layout(tmp_path):
    model, docs = fake_run(tmp_path)
    c = Q.check(model, docs)
    assert c["problems"] == []
    assert c["adapter"] == {"tensors": 688, "vision": 192, "language": 496, "dtypes": {"F32": 688},
                            "lora_names_only": True}
    assert c["real_new"] == (32, 36) and c["trainer_state"]["global_step"] == 834
    assert any("output_check.json" in n for n in c["notes"])          # missing files are listed, not fatal
    text = Q.manifest_text(c, META)
    y = yaml.safe_load(text)
    assert y["checkpoint"]["chosen"] == "checkpoint-834"
    assert y["training"]["steps"] == 834 and y["training"]["epochs"] == 1.5
    assert y["data"]["train_crops"] == 4438
    assert set(y["files"]) == {"adapter_model.safetensors", "adapter_config.json", "trainer_state.json"}
    assert y["files"]["adapter_config.json"]["sha256"] == c["files"]["adapter_config.json"]["sha256"]
    assert y["dev_scores"]["real_new"] == "32/36"
    assert "TODO" in y["backup"]                                       # the owner fills in where the copy is


def test_the_check_refuses_a_wrong_or_unsafe_run(tmp_path, monkeypatch):
    model, docs = fake_run(tmp_path, best="checkpoint-556", smoke=True, docs_extra={"x.jpg": b"\xff\xd8"})
    c = Q.check(model, docs)
    joined = " | ".join(c["problems"])
    assert "chose checkpoint-556" in joined and "smoke_test" in joined and "image files in the docs" in joined
    # round 1's adapter by mistake
    monkeypatch.setattr(Q, "round1_adapter_sha", lambda: c["files"]["adapter_model.safetensors"]["sha256"])
    assert any("round 1's" in p for p in Q.check(model, docs)["problems"])


def test_an_adapter_with_other_tensors_is_a_problem(tmp_path):
    model, docs = fake_run(tmp_path)
    fake_safetensors(model / "adapter_model.safetensors", extra=["base_model.model.lm_head.weight"])
    problems = Q.check(model, docs)["problems"]
    assert any("689 tensors" in p for p in problems) and any("not LoRA" in p for p in problems)


def test_missing_folders_are_reported_not_raised(tmp_path):
    c = Q.check(tmp_path / "nope", tmp_path / "nope2")
    assert len(c["problems"]) == 2


def test_round1_manifest_sha_is_read():
    if not Q.ROUND1_MANIFEST.is_file():
        pytest.skip("no round-1 manifest")
    assert Q.round1_adapter_sha() == ROUND1_SHA


def test_kaggle_image_paths_map_to_zip_members():
    assert Q.zip_member("/kaggle/input/vn-signs2/crops/dev/P.127/IMG_1_0042.jpg") == "crops/dev/P.127/IMG_1_0042.jpg"
    assert Q.zip_member("synth/train/DP.134/DP.134_007.jpg") == "synth/train/DP.134/DP.134_007.jpg"
    with pytest.raises(ValueError):
        Q.zip_member("/kaggle/input/x/vlsp/dev/a.jpg")


def test_the_wrong_list_is_found_in_either_place(tmp_path):
    _, docs = fake_run(tmp_path)
    wrong, src = Q.wrong_records(docs, "P.127")
    assert [w["id"] for w in wrong] == ["a"] and src.endswith("after_wrong_r55.jsonl")
    (docs / "after_wrong_r55.jsonl").unlink()
    ck = docs / "results2" / "checkpoints" / "checkpoint-834"
    ck.mkdir(parents=True)
    (ck / "wrong_r55.jsonl").write_text(json.dumps({"id": "b", "image": "crops/dev/P.127/b.jpg", "code": "P.127",
                                                    "pred": "DP.134"}) + "\n")
    assert [w["id"] for w in Q.wrong_records(docs, "P.127")[0]] == ["b"]


def test_the_page_shows_every_wrong_crop_and_labels_nothing():
    wrong = [{"id": f"w{i}", "video": "V1", "pred": "DP.134", "raw": "DP.134", "_img": f"data:img{i}", "_size": (40, 41)}
             for i in range(6)] + [{"id": "w9", "video": "V2", "pred": "I.434a", "raw": "I.434a", "_img": "data:x", "_size": (90, 88)}]
    synth = [{"id": f"synth_train_DP.134_{k:03d}", "_img": f"data:s{k}", "_size": (60, 60),
              "_params": {"long_side": 50, "blur": 0.8, "brightness": 0.6, "saturation": 0.7, "jpeg": 80,
                          "values": [60], "same_bytes": k != 1}} for k in range(3)]
    page = Q.page_html("P.127", ["DP.134"], wrong, "docs/x/after_wrong_r55.jsonl", {"DP.134": synth, "DP.133": []},
                       {}, {"w9"}, {"thin": 2, "dp134_blue": 1.0, "n_dp134": 60, "n_p127": 230, "r1_wrong": 1})
    for w in wrong:
        assert w["id"] in page and w["_img"] in page
    assert "7 ảnh P.127 bị đoán sai" in page
    assert "2 trong 60 ảnh train" in page and "230 ảnh P.127" in page
    assert page.count("THAM SỐ KHÔNG KHỚP") == 1                    # crop 1's parameters are not its own
    assert "không xếp loại hay gán nhãn" in page
    assert page.count(">sai<") == 1                                  # round 1 got only w9 wrong


def test_the_backup_place_goes_into_the_manifest(tmp_path):
    model, docs = fake_run(tmp_path)
    y = yaml.safe_load(Q.manifest_text(Q.check(model, docs), META, "Google Drive (owner's account)"))
    assert y["backup"] == "Google Drive (owner's account)"
