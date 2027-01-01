"""Builds ../perception_gr2_package.zip: our direction-B perception (profile b2) for the other group's GPU machine.

    python finetune/build_perception_package.py            # writes the folder, checks it, zips it

What goes in (owner, 2027-01-01):
- run_perception.py, README.md (Vietnamese), requirements.txt (pinned) from finetune/perception_package/;
- config.json: every constant Test 3 used (models, prompts' sha256, crops, detector, token limits, round 2's
  question and code list), and the sha256 of every model file;
- models/: YOLO v2 weights, the sign-code adapter (checkpoint-834) and the reading adapter (read_ft_v1,
  checkpoint-368): adapter_config.json and adapter_model.safetensors only; their manifests;
- src/: the repo code the assembly needs (vqa/, the catalog files of kb/, prompts/direction_b/);
- sample/: Test 3's own outputs on the 60 train_dev photos (boxes, the three model replies per box, kept by b2)
  and the scenes of the chosen configuration (reader readft, plates_source adapter; owner 2027-01-01), assembled by
  run_perception's own code from those replies and checked here, file by file, equal to Test 3's report for it
  (eval/runs/vlsp_test3/scenes_b2_readft_plates_adapter; the only change is the box names in `unread`,
  d001 -> <photo>/001). The same code also gives back scenes_b2_readft and scenes_b2_no_plates (checked, not packed). No photo, question, answer or label is packed.
"""
from __future__ import annotations

import hashlib
import json
import shutil
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
HERE = ROOT / "finetune/perception_package"
OUT_DIR = ROOT.parent / "perception_gr2_package"
ZIP = ROOT.parent / "perception_gr2_package.zip"
RUN = ROOT / "eval/runs/vlsp_test3"
sys.path[:0] = [str(ROOT), str(ROOT / "eval"), str(ROOT / "tools/annotate_boxes"), str(HERE)]

MODELS = {
    "models/yolo/yolo26m_roboflow_sign_v2_best.pt": "models/yolo/yolo26m_roboflow_sign_v2_best.pt",
    "models/qwen35_4b_signcode_v2_lora/adapter_config.json": "models/qwen35_4b_signcode_v2_lora/adapter_config.json",
    "models/qwen35_4b_signcode_v2_lora/adapter_model.safetensors": "models/qwen35_4b_signcode_v2_lora/adapter_model.safetensors",
    "models/qwen35_4b_read_ft_lora/adapter_config.json": "models/qwen35_4b_read_ft_lora/adapter_config.json",
    "models/qwen35_4b_read_ft_lora/adapter_model.safetensors": "models/qwen35_4b_read_ft_lora/adapter_model.safetensors",
}
MANIFESTS = ["models/yolo26m_roboflow_sign_v2.yaml", "models/qwen35_4b_signcode_v2_lora.yaml", "models/qwen35_4b_read_ft_lora.yaml"]
# the pins: the Kaggle runs of Test 3 (versions.json) plus the YOLO and assembly libraries of the local runs
PINNED = {"torch": "2.11.0", "torchvision": "0.26.0", "xformers": "0.0.36", "triton": "3.6.0",
          "unsloth": "2026.12.13", "unsloth_zoo": "2026.12.10", "transformers": "5.2.0", "trl": "0.22.2",
          "tokenizers": "0.22.2", "peft": "0.18.1", "accelerate": "1.13.0", "datasets": "4.8.5",
          "bitsandbytes": "0.49.2", "torchao": "0.16.0", "huggingface_hub": "1.33.0",
          "ultralytics": "8.4.253", "pillow": "13.0.0", "numpy": "2.4.6", "opencv-python": "5.1.0.95",
          "pydantic": None, "pyyaml": None}
IMAGE_EXT = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".gif", ".tif", ".tiff"}


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def local_versions() -> dict[str, str]:
    """The versions of the pins left open (None): the ones this repo's environment runs with."""
    import importlib.metadata as md
    return {p: md.version(p) for p, v in PINNED.items() if v is None}


def config() -> dict:
    import vlsp_signcode_test1 as T1
    import vlsp_signcode_test1_r2 as T1R2
    import vlsp_test3 as T
    from vqa.perception import direction_b as DB
    meta2 = T1R2.load_meta2()
    manifest_ft = (ROOT / "models/qwen35_4b_read_ft_lora.yaml").read_text(encoding="utf-8")
    assert "max_new_tokens 320" in manifest_ft
    cfg = {
        "what": "SignCite perception, direction B, profile b2 (Test 3's settings)",
        "model": {"id": T1.MODEL_ID, "revision": T1.MODEL_REVISION},
        "lora_r": 16, "adapter_tensors": T1R2.ADAPTER_TENSORS,
        "img_side": T1.IMG_SIDE, "max_new_tokens": T1.MAX_NEW_TOKENS,
        "read_img_side": T.READ_IMG_SIDE, "read_max_new_tokens": T.READ_MAX_NEW_TOKENS, "read_ft_max_new_tokens": 320,
        "question": meta2["question"], "codes": meta2["codes"], "other": T1R2.OTHER,
        "question_sha256": hashlib.sha256(meta2["question"].encode("utf-8")).hexdigest(),
        "read_prompt_sha256": DB.prompt_sha256(),
        "read_ft_template_sha256": hashlib.sha256(DB.read_ft_prompt_template().encode("utf-8")).hexdigest(),
        "detector": {"weights": "models/yolo/yolo26m_roboflow_sign_v2_best.pt", "conf": T.CONF, "predicted_at": 0.05,
                     "dedupe_iou": 0.7, "imgsz": T.IMGSZ},
        "crops": {"code_margin": 0.10, "jpeg_quality": T1.JPEG_QUALITY, "read_side": T.READ_SIDE_MARGIN,
                  "read_up": T.READ_UP, "read_down": T.READ_DOWN},
        "adapters": {"signcode": "models/qwen35_4b_signcode_v2_lora", "read_ft": "models/qwen35_4b_read_ft_lora"},
        "files_sha256": {dst: sha256_file(ROOT / src) for dst, src in MODELS.items()},
        "pinned": {**{p: v for p, v in PINNED.items() if v}, **local_versions()},
        # fixed before the other group runs (owner, 2027-01-01)
        "check": {"boxes": "all photos equal", "crops": "all photos equal", "scenes_min_equal": 57, "of": 60},
        "gpu": {"min_vram_gb": 12, "min_driver": 580},
    }
    # the numbers Test 3 ran with, from its run records
    run3 = json.loads((RUN / "kaggle/run.json").read_text(encoding="utf-8"))
    runft = json.loads((RUN / "results_test3_readft/run.json").read_text(encoding="utf-8"))
    assert cfg["question_sha256"] == run3["question_sha256"] and cfg["read_prompt_sha256"] == run3["read_prompt_sha256"]
    assert (cfg["img_side"], cfg["max_new_tokens"], cfg["read_img_side"], cfg["read_max_new_tokens"]) == \
        (run3["img_side"], run3["max_new_tokens"], run3["read_img_side"], run3["read_max_new_tokens"])
    assert cfg["read_ft_max_new_tokens"] == runft["max_new_tokens"] and cfg["read_img_side"] == runft["read_img_side"]
    assert cfg["files_sha256"]["models/qwen35_4b_signcode_v2_lora/adapter_model.safetensors"] == run3["adapter_sha256"]
    assert cfg["files_sha256"]["models/qwen35_4b_read_ft_lora/adapter_model.safetensors"] == runft["adapter_sha256"]
    assert cfg["files_sha256"]["models/yolo/yolo26m_roboflow_sign_v2_best.pt"] == run3["detector"]["weights_sha256"]
    assert run3["revision"] == runft["revision"] == cfg["model"]["revision"]
    det = json.loads((RUN / "detections.json").read_text(encoding="utf-8"))
    assert (det["conf"], det["predicted_at"], det["dedupe_iou"], det["imgsz"]) == \
        (cfg["detector"]["conf"], cfg["detector"]["predicted_at"], cfg["detector"]["dedupe_iou"], cfg["detector"]["imgsz"])
    return cfg


def jsonl(path: Path) -> list[dict]:
    return [json.loads(l) for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]


def sample_stages(image_sizes: dict[str, tuple[int, int]]) -> tuple[dict[str, dict], dict[str, str]]:
    """Test 3's replies keyed as run_perception keys them; only the boxes b2 keeps carry model replies.
    Returns (stages, d-id -> key)."""
    import run_perception as RP
    rows = json.loads((RUN / "rows.json").read_text(encoding="utf-8"))
    det = json.loads((RUN / "detections.json").read_text(encoding="utf-8"))
    key_of, boxes = {}, {}
    for image_id in det["images"]:
        rs = [r for r in rows if r["image_id"] == image_id]
        assert [r["box"] for r in rs] == [p["box"] for p in det["detections"][image_id]]
        boxes[image_id] = {"key": image_id, "size": list(image_sizes[image_id]),
                           "boxes": [{"k": k, "box": r["box"], "score": r["score"]} for k, r in enumerate(rs, 1)]}
        for k, r in enumerate(rs, 1):
            key_of[r["id"]] = RP.box_key(image_id, k)
    kept = {key_of[r["id"]] for r in rows if RP.keep_box(r["box"])}
    reads = {key_of[r["id"]]: {"key": key_of[r["id"]], "raw": r["raw"], "tokens": r["tokens"], "hit_max": r["hit_max"]}
             for r in jsonl(RUN / "kaggle/reads.jsonl")}
    codes = {key_of[r["id"]]: {"key": key_of[r["id"]], "raw": r["raw"], "pred": r["pred"]}
             for r in jsonl(RUN / "kaggle/predictions.jsonl")}
    ft = {key_of[r["id"]]: {"key": key_of[r["id"]], "code": r["code"], "raw": r["raw"], "tokens": r["tokens"],
                            "hit_max": r["hit_max"]} for r in jsonl(RUN / "results_test3_readft/reads_ft.jsonl")}
    import vlsp_test3 as T
    z = zipfile.ZipFile(T.ZIP)
    pref = next(n for n in z.namelist() if n.endswith("index.json")).rsplit("index.json", 1)[0]
    crops = {key_of[r["id"]]: {"key": key_of[r["id"]],
                               "code_sha256": hashlib.sha256(z.read(f"{pref}crops/{r['id']}.jpg")).hexdigest(),
                               "read_sha256": hashlib.sha256(z.read(f"{pref}reads/{r['id']}.jpg")).hexdigest()}
             for r in rows if key_of[r["id"]] in kept}          # the bytes of Test 3's own crop files
    stages = {"boxes": boxes, "crops": crops, "reads_base": {k: v for k, v in reads.items() if k in kept},
              "codes": {k: v for k, v in codes.items() if k in kept},
              "reads_ft": {k: v for k, v in ft.items() if k in kept}}
    return stages, key_of


def image_sizes() -> dict[str, tuple[int, int]]:
    """train_dev photo sizes as run_perception reads them (PIL), checked equal to the sizes Test 3's report
    assembled with (the label records)."""
    from PIL import Image
    import vlsp_signcode_test1 as T1
    import vlsp_signcode_test1_r2 as T1R2
    import score_detection as SD
    import server
    meta2 = T1R2.load_meta2()
    allowed = set(server.dev_images())
    records = SD.choose_records(server.latest(T1.BOXES), allowed, T1.ANNOTATOR)
    label = {i: tuple(SD.ground_truth(r, set(meta2["codes_55"]))["size"]) for i, r in records.items()}
    out = {}
    for i in sorted(allowed):
        with Image.open(server.image_file(i, allowed)) as im:
            out[i] = tuple(im.size)
    assert out == label, "photo sizes differ from the label records"
    return out


def build_sample(dest: Path) -> dict:
    import run_perception as RP
    from vqa.kb import load_catalog
    catalog = load_catalog()
    sizes = image_sizes()
    stages, key_of = sample_stages(sizes)
    ref = dest / "reference"
    ref.mkdir(parents=True, exist_ok=True)
    for s in RP.STAGES:
        with (ref / f"{s}.jsonl").open("w", encoding="utf-8") as f:
            for k in sorted(stages[s]):
                f.write(json.dumps(stages[s][k], ensure_ascii=False) + "\n")
    ids = sorted(stages["boxes"])
    (dest / "ids.txt").write_text("".join(i + "\n" for i in ids), encoding="utf-8")
    # the sample: the chosen configuration only (reader readft, plates_source adapter)
    RP.build_scenes(dest, {i: sizes[i] for i in ids}, stages, RP.DEFAULT["reader"], RP.DEFAULT["plates_source"], "ours",
                    catalog, folder="scenes")
    # it must be Test 3's report for that configuration, file by file; the same code also gives back Test 3's two
    # earlier scene folders (checked in scratch, not packed)
    same = {}
    tmp = dest.parent / "_check_scenes"
    for reader, plates, test3 in (("readft", "adapter", "scenes_b2_readft_plates_adapter"), ("readft", "all", "scenes_b2_readft"),
                                  ("base", "none", "scenes_b2_no_plates")):
        folder = "scenes" if (reader, plates) == (RP.DEFAULT["reader"], RP.DEFAULT["plates_source"]) else f"{reader}_{plates}"
        base = dest if folder == "scenes" else tmp
        if folder != "scenes":
            RP.build_scenes(tmp, {i: sizes[i] for i in ids}, stages, reader, plates, "ours", catalog, folder=folder)
        # scenes_b2_no_plates took the plates out after assembly (dev_scene_answers strip-plates), so its `dropped`
        # still notes malformed plates that are now never read: there, only the scene itself is compared
        whole = test3 != "scenes_b2_no_plates"
        differ, notes = [], 0
        for i in ids:
            t = json.loads((RUN / test3 / f"{i}.json").read_text(encoding="utf-8"))
            t["unread"] = [key_of[u] for u in t["unread"]]
            mine = json.loads((base / folder / f"{i}.json").read_text(encoding="utf-8"))
            if (mine if whole else mine["scene"]) != (t if whole else t["scene"]):
                differ.append(i)
            notes += mine != t
        assert not differ, f"{reader} x {plates} differs from Test 3's {test3} on {len(differ)} photos"
        same[f"{reader} x {plates}"] = {"equals": f"eval/runs/vlsp_test3/{test3}", "photos": len(ids),
                                        "compared": "whole file" if whole else "scene (dropped notes differ on %d photos)" % notes}
    shutil.rmtree(tmp, ignore_errors=True)
    info = {"configuration": {**RP.DEFAULT, "profile": RP.PROFILE}, "photos": len(ids), "boxes_all": sum(len(b["boxes"]) for b in stages["boxes"].values()),
            "boxes_kept_b2": len(stages["codes"]), "reads_ft": len(stages["reads_ft"]), "test3_equal": same,
            "note": "model outputs only (Test 3 on the 60 train_dev photos); no photo, question, answer or label"}
    (dest / "sample.json").write_text(json.dumps(info, indent=1), encoding="utf-8")
    return info


def copy_src(dest: Path) -> int:
    n = 0
    for pattern, base in (("vqa/**/*.py", ROOT), ("kb/*.yaml", ROOT), ("prompts/direction_b/**/*", ROOT)):
        for p in sorted(base.glob(pattern)):
            if p.is_file() and "__pycache__" not in p.parts:
                out = dest / p.relative_to(ROOT)
                out.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(p, out)
                n += 1
    return n


def check_folder(folder: Path) -> dict:
    """No image file, no VLSP photo's bytes, no question or long answer of train_dev in any text file."""
    files = [p for p in folder.rglob("*") if p.is_file()]
    images = [str(p.relative_to(folder)) for p in files if p.suffix.lower() in IMAGE_EXT]
    import server
    from eval import e2e_dev
    dataset_photos = {sha256_file(p) for p in server.TRAIN_IMAGES.glob("*.jpg")}
    same_bytes = [str(p.relative_to(folder)) for p in files if p.stat().st_size < 30 * 2**20 and sha256_file(p) in dataset_photos]
    qs = e2e_dev.load_questions(ROOT / "data/splits/train_dev.json")
    needles = {q["question"].strip() for q in qs} | {q["answer"].strip() for q in qs if len(q.get("answer") or "") >= 15}
    texts = [p for p in files if p.suffix in {".py", ".md", ".json", ".jsonl", ".txt", ".yaml"}]
    hits = sorted({str(p.relative_to(folder)) for p in texts for t in [p.read_text(encoding="utf-8", errors="ignore")]
                   if any(n in t for n in needles)})
    return {"files": len(files), "image_files": images, "same_bytes_as_a_train_photo": same_bytes,
            "files_with_train_dev_question_or_answer": hits, "train_photos_compared": len(dataset_photos),
            "texts_checked": len(texts), "needles": len(needles)}


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    if OUT_DIR.exists():
        shutil.rmtree(OUT_DIR)
    OUT_DIR.mkdir(parents=True)
    for f in ("run_perception.py", "README.md", "requirements.txt", "install.sh"):
        shutil.copy2(HERE / f, OUT_DIR / f)
    cfg = config()
    (OUT_DIR / "config.json").write_text(json.dumps(cfg, ensure_ascii=False, indent=1), encoding="utf-8")
    for dst, src in MODELS.items():
        (OUT_DIR / dst).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / src, OUT_DIR / dst)
    (OUT_DIR / "models/SHA256SUMS").write_text("".join(f"{h}  {dst.removeprefix('models/')}\n"
                                                        for dst, h in cfg["files_sha256"].items()), encoding="utf-8")
    for m in MANIFESTS:
        (OUT_DIR / m).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / m, OUT_DIR / m)
    n_src = copy_src(OUT_DIR / "src")
    sample = build_sample(OUT_DIR / "sample")
    import run_perception as RP
    RP.check_models(cfg, OUT_DIR)
    assert RP.CHECK == cfg["check"], "run_perception.CHECK differs from config.json"
    check = check_folder(OUT_DIR)
    assert not check["image_files"] and not check["same_bytes_as_a_train_photo"], check
    assert not check["files_with_train_dev_question_or_answer"], check
    (OUT_DIR / "package_check.json").write_text(json.dumps(check, indent=1), encoding="utf-8")
    if ZIP.exists():
        ZIP.unlink()
    with zipfile.ZipFile(ZIP, "w", zipfile.ZIP_DEFLATED) as z:
        for p in sorted(OUT_DIR.rglob("*")):
            if p.is_file():
                z.write(p, Path("perception_gr2_package") / p.relative_to(OUT_DIR))
    sums = {str(p.relative_to(OUT_DIR)).replace("\\", "/"): sha256_file(p) for p in sorted(OUT_DIR.rglob("*")) if p.is_file()}
    print(json.dumps({"zip": str(ZIP), "zip_bytes": ZIP.stat().st_size, "zip_sha256": sha256_file(ZIP),
                      "files": len(sums), "src_files": n_src, "sample": sample, "check": check}, indent=1))


if __name__ == "__main__":
    main()
