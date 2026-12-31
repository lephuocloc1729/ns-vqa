"""Round 2 of the Qwen sign-code model, after training: check the downloaded files, write the manifest,
and build the confusion page the owner looks at.

    python finetune/qwen2_results.py check            # files, sha256, adapter header, after.json (writes nothing)
    python finetune/qwen2_results.py check --write    # ... and models/qwen35_4b_signcode_v2_lora.yaml
    python finetune/qwen2_results.py confusion-page --true P.127 --pred DP.134 --with DP.134 DP.133

Inputs (copied from the Kaggle run by the owner):
- models/qwen35_4b_signcode_v2_lora/: the chosen checkpoint's folder (best_adapter/), gitignored;
- docs/finetune/stage1b_signcode_v2/: results2/ of the run (after.json, after_wrong_<set>.jsonl,
  confusions.json, train_run.json, versions.json, output_check.json, checkpoints/<ck>/...).

The confusion page (reports/, gitignored) shows every wrong dev crop of one code next to the synthetic
TRAIN crops of the codes it was confused with, each resized as the model sees it. It sorts and labels
nothing: the owner looks. Its hypotheses come from how the synthetic crops are made (finetune/
synth_signs.py) and from measurements on the law_db figures and on our own synthetic crops; no
Roboflow or VLSP image is measured or classified. Roboflow crops are read from kaggle_qwen2_signs.zip
(no VLSP file); no VLSP image is read here.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import html
import io
import json
import math
import re
import struct
import sys
import zipfile
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

MODEL_DIR = ROOT / "models/qwen35_4b_signcode_v2_lora"
DOCS = ROOT / "docs/finetune/stage1b_signcode_v2"
MANIFEST = ROOT / "models/qwen35_4b_signcode_v2_lora.yaml"
ROUND1_MANIFEST = ROOT / "models/qwen35_4b_signcode_lora.yaml"
ROUND1_WRONG = ROOT / "docs/finetune/stage1_signcode/after_wrong.jsonl"
ROUND1_VERSIONS = ROOT / "docs/finetune/stage1_signcode/versions.json"
ROUND1_PROCESSOR = ROOT / "models/qwen35_4b_signcode_lora/processor_config.json"
ZIP_MAIN = ROOT / "data/external/kaggle_qwen2_signs.zip"
META = ROOT / "data/external/qwen2_data/meta.json"
PAGES = ROOT / "reports/qwen2_confusions"

MODEL_ID = "unsloth/Qwen3.5-4B"
MODEL_REVISION = "3764fa359b9082ea5a1e4a5e3ac3aaf6e9671636"
EXPECTED_CHECKPOINT = "checkpoint-834"         # the owner, 2026-12-29: the run chose checkpoint-834
EXPECTED_TENSORS = 688                         # LoRA r 16 on vision and language layers, as in round 1
SETS = ("r55", "synth", "other", "real_new")
DOC_FILES = ("after.json", "confusions.json", "train_run.json", "versions.json", "output_check.json",
             *(f"after_wrong_{s}.jsonl" for s in SETS))
IMAGE_EXT = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".gif", ".tif", ".tiff"}
# what the owner reported from the Kaggle run (2026-12-29); `check` compares after.json with it
OWNER_REPORTED = {"r55_exact": 0.962, "synth_exact": 0.970, "other_recall": 0.975, "real_new": (32, 36)}


# ------------------------------------------------------------------ files
def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def inventory(folder: Path) -> dict[str, dict]:
    """Every file under `folder` (relative posix path -> sha256, size), sorted."""
    return {p.relative_to(folder).as_posix(): {"sha256": sha256_file(p), "size_bytes": p.stat().st_size}
            for p in sorted(folder.rglob("*")) if p.is_file()}


def safetensors_header(path: Path) -> dict:
    """The tensor table of a .safetensors file, read without the safetensors library."""
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        if n > 100 * 2**20:
            raise ValueError(f"{path.name}: header of {n} bytes")
        header = json.loads(f.read(n))
    header.pop("__metadata__", None)
    return header


def adapter_info(path: Path) -> dict:
    h = safetensors_header(path)
    vision = sum("visual" in k for k in h)
    return {"tensors": len(h), "vision": vision, "language": len(h) - vision,
            "dtypes": dict(Counter(v["dtype"] for v in h.values())),
            "lora_names_only": all(".lora_A." in k or ".lora_B." in k for k in h)}


def config_info(path: Path) -> dict:
    c = json.loads(path.read_text(encoding="utf-8"))
    base = c.get("base_model_name_or_path") or ""
    return {"r": c.get("r"), "lora_alpha": c.get("lora_alpha"), "lora_dropout": c.get("lora_dropout"),
            "bias": c.get("bias"), "use_rslora": c.get("use_rslora"), "use_dora": c.get("use_dora"),
            "peft_version": c.get("peft_version"), "task_type": c.get("task_type"),
            "base_model_name_or_path": base, "base_revision_in_path": MODEL_REVISION in base,
            "base_class": (c.get("auto_mapping") or {}).get("base_model_class")}


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def read_jsonl(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def find_docs_file(docs: Path, name: str) -> Path | None:
    """`name` in the docs folder, or under a results2/ folder inside it (as Kaggle's output nests it)."""
    for p in (docs / name, docs / "results2" / name):
        if p.is_file():
            return p
    return None


# ------------------------------------------------------------------ check
def check(model_dir: Path = MODEL_DIR, docs: Path = DOCS) -> dict:
    """Everything the manifest needs, and the problems found. Writes nothing."""
    problems, notes = [], []
    out = {"model_dir": str(model_dir), "docs": str(docs), "problems": problems, "notes": notes}
    if not model_dir.is_dir():
        problems.append(f"missing folder {model_dir}")
    if not docs.is_dir():
        problems.append(f"missing folder {docs}")
    if problems:
        return out

    files = inventory(model_dir)
    out["files"] = files
    for need in ("adapter_model.safetensors", "adapter_config.json"):
        if need not in files:
            problems.append(f"{model_dir.name}/{need} missing")
    imgs = [f for f in files if Path(f).suffix.lower() in IMAGE_EXT]
    if imgs:
        problems.append(f"image files in the model folder: {imgs[:5]}")
    if "adapter_model.safetensors" in files:
        a = adapter_info(model_dir / "adapter_model.safetensors")
        out["adapter"] = a
        if a["tensors"] != EXPECTED_TENSORS:
            problems.append(f"adapter has {a['tensors']} tensors, expected {EXPECTED_TENSORS}")
        if not a["lora_names_only"]:
            problems.append("adapter holds tensors that are not LoRA A/B")
        r1 = round1_adapter_sha()
        if r1 and files["adapter_model.safetensors"]["sha256"] == r1:
            problems.append("the adapter is round 1's (same sha256)")
    if "adapter_config.json" in files:
        c = config_info(model_dir / "adapter_config.json")
        out["adapter_config"] = c
        if (c["r"], c["lora_alpha"]) != (16, 16):
            problems.append(f"adapter_config r/alpha {c['r']}/{c['lora_alpha']}, expected 16/16")
        if not c["base_revision_in_path"]:
            notes.append(f"adapter_config base path does not name revision {MODEL_REVISION[:8]}: {c['base_model_name_or_path']}")
    ts = read_json(model_dir / "trainer_state.json")
    if ts is not None:
        out["trainer_state"] = {"global_step": ts.get("global_step"), "max_steps": ts.get("max_steps"),
                                "save_steps": ts.get("save_steps"), "epoch": ts.get("epoch")}
        if ts.get("global_step") != int(EXPECTED_CHECKPOINT.split("-")[1]):
            problems.append(f"trainer_state global_step {ts.get('global_step')}, expected {EXPECTED_CHECKPOINT}")

    dfiles = inventory(docs)
    out["docs_files"] = dfiles
    imgs = [f for f in dfiles if Path(f).suffix.lower() in IMAGE_EXT]
    if imgs:
        problems.append(f"image files in the docs folder: {imgs[:5]}")
    out["docs_missing"] = [n for n in DOC_FILES if not find_docs_file(docs, n)]
    for n in out["docs_missing"]:
        (problems if n == "after.json" else notes).append(f"{docs.name}: {n} not found")

    after = read_json(find_docs_file(docs, "after.json")) if find_docs_file(docs, "after.json") else None
    if after:
        out["after"] = after
        if after.get("smoke_test") is not False:
            problems.append(f"after.json smoke_test = {after.get('smoke_test')!r}")
        if after.get("best_checkpoint") != EXPECTED_CHECKPOINT or after.get("eligible_best") != EXPECTED_CHECKPOINT:
            problems.append(f"after.json chose {after.get('best_checkpoint')} (eligible {after.get('eligible_best')}), "
                            f"expected {EXPECTED_CHECKPOINT}")
        m = (after.get("checkpoints") or {}).get(EXPECTED_CHECKPOINT, {}).get("metrics") or {}
        out["metrics"] = m
        sets = after.get("best_sets") or {}
        rn = sets.get("real_new") or {}
        real = (round((rn.get("exact") or 0) * rn.get("n", 0)), rn.get("n")) if rn else None
        out["real_new"] = real
        for k in ("r55_exact", "synth_exact", "other_recall"):
            if m.get(k) is not None and abs(m[k] - OWNER_REPORTED[k]) > 0.0006:
                notes.append(f"{k}: after.json {m[k]:.4f}, the owner reported {OWNER_REPORTED[k]:.3f}")
        if real and tuple(real) != OWNER_REPORTED["real_new"]:
            notes.append(f"real_new: after.json {real[0]}/{real[1]}, the owner reported 32/36")
        t = after.get("train") or {}
        if (t.get("epochs"), t.get("checkpoints")) != (1.5, 3):
            problems.append(f"after.json train {t}, expected 1.5 epochs and 3 checkpoints")
    run = read_json(find_docs_file(docs, "train_run.json")) if find_docs_file(docs, "train_run.json") else None
    if run:
        out["train_run"] = {k: run.get(k) for k in ("smoke_test", "samples", "steps", "peak_vram_gb",
                                                    "seconds_per_step_median", "loss_finite", "partial")}
        if run.get("partial"):
            notes.append("train_run.json is the partial one written at a checkpoint save (the final cell did not run)")
        if run.get("smoke_test") is not False:
            problems.append(f"train_run.json smoke_test = {run.get('smoke_test')!r}")
    ver = read_json(find_docs_file(docs, "versions.json")) if find_docs_file(docs, "versions.json") else None
    if ver:
        r1 = read_json(ROUND1_VERSIONS) or {}
        out["versions"] = ver
        out["versions_differ_from_round1"] = {k: (r1.get(k), v) for k, v in ver.items() if r1.get(k) != v}
    oc = read_json(find_docs_file(docs, "output_check.json")) if find_docs_file(docs, "output_check.json") else None
    if oc:
        out["output_check"] = {k: oc.get(k) for k in ("files", "under_500", "gb")}
        if oc.get("image_files") or oc.get("same_bytes_as_vlsp_image"):
            problems.append("output_check.json lists image files in the Kaggle output")
    return out


def round1_adapter_sha() -> str | None:
    if not ROUND1_MANIFEST.is_file():
        return None
    m = re.search(r"adapter_model\.safetensors: \{sha256: ([0-9a-f]{64})", ROUND1_MANIFEST.read_text(encoding="utf-8"))
    return m.group(1) if m else None


# ------------------------------------------------------------------ manifest
def _pct(x):
    return "null" if x is None else f"{x:.4f}"


def manifest_text(c: dict, meta: dict, backup: str | None = None) -> str:
    """models/qwen35_4b_signcode_v2_lora.yaml, in round 1's layout."""
    a, cfg, after = c.get("adapter", {}), c.get("adapter_config", {}), c.get("after", {})
    run, ver, m = c.get("train_run") or {}, c.get("versions") or {}, c.get("metrics") or {}
    t = after.get("train") or {}
    sel = after.get("selection") or {}
    table = sel.get("table") or {}
    counts = meta["counts"]
    tr, dv = counts["train"], counts["dev"]
    n_train = sum(tr.values()) + sum(counts.get("vlsp_train", {}).values())
    steps = run.get("steps") or int(EXPECTED_CHECKPOINT.split("-")[1])
    real = c.get("real_new")
    lines = [
        "# Stage 1, round 2 of the fine-tuned perception (owner, 2026-12-26/27; docs/finetune/qwen_stage1_v2_plan.md):",
        "# a LoRA adapter that makes Qwen3.5-4B name the sign code of one cropped sign, out of 82 codes, or",
        "# OTHER. The adapter files are never committed (models/* is gitignored): models/README.md says where",
        "# the copy is and how to check it. Written by finetune/qwen2_results.py check --write.",
        "#",
        "# FIGURES ARE ON ROBOFLOW AND SYNTHETIC CROPS: dev is the list fixed before training (974 crops:",
        "# R55 504 Roboflow, 270 synthetic, 200 Roboflow OTHER) plus 36 real VLSP boxes of the new codes,",
        "# reported only. The synthetic crops paste law_db figures on Roboflow frames (CLAUDE.md, second",
        "# exception). VLSP train crops (44 of the 55 codes, 21 OTHER) were in training, from vlsp_train_clean.",
        "#",
        "# Licences (to name in the thesis):",
        "# - Qwen3.5-4B (unsloth/Qwen3.5-4B, a copy of Qwen/Qwen3.5-4B): Apache-2.0.",
        "# - Roboflow \"Vietnam-Traffic-Sign-Detection\" v1: CC0 1.0 (Public Domain).",
        "# - law_db figures (QCVN 41:2024/BGTVT, a Vietnamese technical regulation) as synthetic training data.",
        "name: qwen35_4b_signcode_v2_lora",
        f"path: {MODEL_DIR.relative_to(ROOT).as_posix()}/",
        f"kind: PEFT LoRA adapter (peft {cfg.get('peft_version')}), task {cfg.get('task_type')}",
        "round: 2                            # round 1: models/qwen35_4b_signcode_lora.yaml",
        "base_model:",
        f"  id: {MODEL_ID}",
        "  original: Qwen/Qwen3.5-4B",
        f"  revision: {MODEL_REVISION}",
        f"  architecture: {cfg.get('base_class')}",
        f"  note: adapter_config.json names the base as {cfg.get('base_model_name_or_path')!r};",
        "    load the base from the id and revision above, then the adapter.",
        "data:",
        "  package: data/external/kaggle_qwen2_signs.zip (no VLSP file) and kaggle_qwen2_vlsp.zip (VLSP train crops),",
        "    private Kaggle datasets, deleted after training (owner, 2026-12-26; dates in docs/status.md)",
        "  sha256:",
        "    kaggle_qwen2_signs.zip: 7b89544847475308c0ca0277233c7aabff787fdfbd5ab9f38eed581a2c832364",
        "    kaggle_qwen2_vlsp.zip: aa84ca7647d67487094c3641bd477c6fc86d9ab1a17278c352d9a1893a778deb",
        f"  codes: {len(meta['codes'])}                         # 55 of round 1 + 27 new; P.110b dropped",
        "  other_label: OTHER",
        f"  train_crops: {n_train}",
        "  train_by_source:",
        *[f"    {k}: {v}" for k, v in tr.items()],
        *[f"    {k}: {v}" for k, v in counts.get("vlsp_train", {}).items()],
        f"  other_share: {meta['other_plan']['share']}",
        "  dev:",
        f"    list_sha256: {meta['dev_list']['ids_sha256']}",
        *[f"    {k}: {v}" for k, v in dv.items()],
        f"    real_new: {counts.get('vlsp_dev', {}).get('real_new')}   # VLSP boxes of the new codes, reported only",
        "task:",
        "  input: one crop, resized once by load_image (long side 256, then smart_resize), plus one fixed",
        "    Vietnamese question listing the 82 codes with their catalog names and OTHER",
        "  question_sha256: " + hashlib.sha256(meta["question"].encode("utf-8")).hexdigest(),
        "  output: one code or OTHER, read by the notebook's parse(); greedy, max_new_tokens 12, enable_thinking False",
        "  notebook: finetune/kaggle_qwen2_signcode.ipynb",
        "training:",
        "  method: 16-bit LoRA (no 4-bit), vision and language layers, attention and MLP modules",
        f"  lora: {{r: {cfg.get('r')}, alpha: {cfg.get('lora_alpha')}, dropout: {cfg.get('lora_dropout')}, "
        f"bias: {cfg.get('bias')}, rslora: {str(cfg.get('use_rslora')).lower()}}}",
        f"  adapter_tensors: {a.get('tensors')} ({a.get('language')} language, {a.get('vision')} vision), "
        f"{', '.join(a.get('dtypes', {}))}",
        f"  epochs: {t.get('epochs')}",
        f"  steps: {steps}",
        f"  checkpoints: {t.get('checkpoints')}",
        f"  batch: {t.get('batch')}",
        f"  grad_accumulation: {t.get('grad_acc')}",
        f"  learning_rate: {t.get('lr')}",
        f"  scheduler: linear, warmup {max(1, steps // 20)} steps",
        "  optimizer: adamw_torch",
        "  weight_decay: 0.001",
        "  seed: 3407",
        "  precision: float32 training (Unsloth's switch for Qwen3.5), base loaded in float16",
        f"  hardware: Kaggle, 1x Tesla T4; peak VRAM {run.get('peak_vram_gb')} GB; "
        f"{run.get('seconds_per_step_median')} s per step (median)",
        f"  loss_finite: {str(run.get('loss_finite')).lower()}",
        "library_versions:",
        *[f"  {k}: {v}" for k, v in ver.items()],
        "checkpoint:",
        f"  chosen: {after.get('best_checkpoint')}",
        "  chosen_by: the rule fixed before training (meta.json selection), the mean of R55, synthetic and",
        "    OTHER dev scores, among checkpoints with R55 >= round 1 - 0.01 and R55 called OTHER <= 2%;",
        "    ties go to fewer steps; real_new and VLSP Test 1 never used",
        f"  verdict: {after.get('verdict')}",
        "  per_checkpoint:",
    ]
    for name, ck in sorted((after.get("checkpoints") or {}).items(), key=lambda kv: kv[1].get("step", 0)):
        mm, tt = ck.get("metrics") or {}, table.get(name) or {}
        lines.append(f"    {name}: {{r55: {_pct(mm.get('r55_exact'))}, r55_called_other: {_pct(mm.get('r55_other_rate'))}, "
                     f"synth: {_pct(mm.get('synth_exact'))}, other_recall: {_pct(mm.get('other_recall'))}, "
                     f"score: {tt.get('score')}, eligible: {str(tt.get('eligible')).lower()}}}")
    lines += [
        "  note: dev chose the checkpoint, so its dev scores are slightly optimistic",
        "dev_scores:                         # the chosen checkpoint; docs/finetune/stage1b_signcode_v2/",
        f"  r55_exact: {_pct(m.get('r55_exact'))}           # 504 Roboflow dev crops; round 1: 0.9702 on the same 504",
        f"  r55_called_other: {_pct(m.get('r55_other_rate'))}",
        f"  synth_exact: {_pct(m.get('synth_exact'))}         # 270 synthetic dev crops (DEV frames, own seed)",
        f"  other_recall: {_pct(m.get('other_recall'))}        # 200 Roboflow OTHER dev crops",
        f"  real_new: {real[0]}/{real[1]}                 # VLSP boxes of the new codes, reported only" if real
        else "  real_new: null",
        "  files: docs/finetune/stage1b_signcode_v2/ (after.json, after_wrong_<set>.jsonl, confusions.json, train_run.json, versions.json)",
        "files:                              # sha256 and size of every file in models/qwen35_4b_signcode_v2_lora/",
        *[f"  {k}: {{sha256: {v['sha256']}, size_bytes: {v['size_bytes']}}}" for k, v in c["files"].items()],
        f"backup: {backup}" if backup else "backup: TODO, where the owner keeps the copy (round 1 is on Google Drive)",
    ]
    return "\n".join(lines) + "\n"


def cmd_check(args) -> dict:
    c = check(Path(args.model_dir), Path(args.docs))
    show = {k: v for k, v in c.items() if k not in ("files", "docs_files", "after")}
    print(json.dumps(show, ensure_ascii=False, indent=1))
    for name, f in c.get("files", {}).items():
        print(f"  {f['sha256']}  {f['size_bytes']:>11}  {name}")
    if args.write:
        if c["problems"]:
            raise SystemExit("not writing the manifest: " + "; ".join(c["problems"]))
        MANIFEST.write_text(manifest_text(c, json.loads(META.read_text(encoding="utf-8")), args.backup), encoding="utf-8")
        print("wrote", MANIFEST.relative_to(ROOT))
    elif c["problems"]:
        print("PROBLEMS:", *c["problems"], sep="\n  ")
    return c


# ------------------------------------------------------------------ the confusion page
def model_size(w: int, h: int) -> tuple[int, int]:
    """The notebook's target_size (long side 256, then smart_resize), as eval/vlsp_signcode_test1 copies it."""
    from eval.vlsp_signcode_test1 import processor_params, target_size
    return target_size(w, h, processor_params(ROUND1_PROCESSOR.parent))


def as_model_sees(data: bytes):
    from PIL import Image
    im = Image.open(io.BytesIO(data)).convert("RGB")
    size = im.size
    return im.resize(model_size(*size), Image.BICUBIC), size


def b64(im) -> str:
    buf = io.BytesIO()
    im.save(buf, "PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def zip_member(rel_image: str) -> str:
    """A record's image path (absolute on Kaggle, e.g. /kaggle/input/x/crops/dev/P.127/a.jpg) as a member
    of kaggle_qwen2_signs.zip."""
    m = re.search(r"((?:crops|synth|other)/.+)$", rel_image.replace("\\", "/"))
    if not m:
        raise ValueError(f"cannot place {rel_image!r} in the zip")
    return m.group(1)


def wrong_records(docs: Path, code: str, checkpoint: str = EXPECTED_CHECKPOINT) -> tuple[list[dict], str]:
    """Every wrong R55 dev answer of `code` for the chosen checkpoint, and the file it came from."""
    for p in (find_docs_file(docs, "after_wrong_r55.jsonl"),
              docs / "checkpoints" / checkpoint / "wrong_r55.jsonl",
              docs / "results2" / "checkpoints" / checkpoint / "wrong_r55.jsonl"):
        if p and p.is_file():
            return [r for r in read_jsonl(p) if r["code"] == code], str(p.relative_to(ROOT) if p.is_relative_to(ROOT) else p)
    raise SystemExit(f"no wrong_r55 list in {docs}: copy results2/ of the run there first")


def synth_params(code: str, k: int, stored: bytes | None = None) -> dict:
    """The generator's own parameters for synthetic TRAIN crop k, made again exactly as
    build_qwen2_data.cmd_synth made it (same backgrounds, seed, and a JPEG q95 save);
    `same_bytes` says whether that gives the stored crop byte for byte, so the parameters are its own."""
    from finetune import build_qwen2_data as BQ
    from finetune import synth_signs as SY
    if not hasattr(synth_params, "_cache"):
        synth_params._cache = {}
    cache = synth_params._cache
    if code not in cache:
        cache[code] = SY.template_image(code)
    if "frames" not in cache:
        cache["frames"] = BQ.frames_with_review("train")
    s = SY.make_sample(code, k, cache[code], cache["frames"], SY.SEED)
    p = dict(s.params)
    if stored is not None:
        buf = io.BytesIO()
        s.image.save(buf, "JPEG", quality=95)
        p["same_bytes"] = buf.getvalue() == stored
    return p


def template_measures(code: str) -> dict:
    """Colour shares of a law_db cut-out by ring (fraction of its half-size from the centre)."""
    import numpy as np
    from finetune import synth_signs as SY
    t = SY.template_image(code)
    a = np.asarray(t.convert("RGBA")).astype(int)
    h, w = a.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w]
    r = np.hypot(xx - w / 2, yy - h / 2) / (min(w, h) / 2)
    al = a[..., 3] > 0
    out = {}
    for lo, hi in ((0.0, 0.70), (0.70, 0.84), (0.84, 1.0)):
        p = a[..., :3][(r >= lo) & (r < hi) & al]
        if not len(p):
            continue
        R, G, B = p[:, 0], p[:, 1], p[:, 2]
        out[f"{lo:.2f}-{hi:.2f}"] = {
            "red": round(float(((R > 150) & (G < 110) & (B < 110)).mean()), 2),
            "blue": round(float(((B > 150) & (R < 110)).mean()), 2),
            "black": round(float((p.max(1) < 90).mean()), 2),
            "white": round(float((p.min(1) > 200).mean()), 2)}
    return {"size": [w, h], "rings": out}


HYPOTHESES = """
<h2>Giả thuyết (từ cách sinh ảnh, chưa kiểm chứng)</h2>
<p class=note>Các giả thuyết dưới đây suy ra từ <code>finetune/synth_signs.py</code> và từ số đo trên hình law_db và trên ảnh
tổng hợp của chính dự án. Chưa ảnh Roboflow hay VLSP nào được đo hay phân loại. Chủ dự án xem ảnh để xác nhận hay bác bỏ.</p>
<ol>
<li><b>Vạch chéo của DP.134 tổng hợp quá mảnh nên mờ mất.</b> Dải vạch được vẽ lại bằng 11 nét, mỗi nét rộng 1,2% bề ngang
biển, cách nhau 2,8%. Cạnh dài của biển trên khung được bốc ngẫu nhiên từ 28 đến 220 px (phân phối log, trung vị khoảng 78 px),
nên ở cỡ trung vị mỗi nét chưa tới 1 px: {thin} trong 60 ảnh train có nét dưới 1 px. Sau khi thu nhỏ (LANCZOS), làm mờ (một nửa
số ảnh, sigma 0,5–2 px), thêm nhiễu và nén JPEG 70–95, dải vạch có thể chỉ còn là một vệt xám nhạt hoặc mất hẳn. Khi đó phần
trong của DP.134 tổng hợp chỉ là đĩa trắng có số đen, giống hệt P.127.
<br><i>Xem:</i> trên các ảnh DP.134 train bên dưới (đúng cỡ model nhìn), có còn thấy dải vạch không, nhất là ở ảnh nhỏ.</li>
<li><b>Số trên DP.134 giống hệt số trên P.127.</b> DP.134 lấy giá trị từ cùng bộ tốc độ tối đa với P.127 (30, 40, 50, 60, 70, 80,
90, 100, 120), vẽ màu đen trên nền trắng. Con số không giúp phân biệt hai biển; chỉ còn viền và dải vạch.</li>
<li><b>Màu viền.</b> Trên hình law_db, viền của DP.134 và DP.133 là màu xanh lam (đo được: vòng ngoài {dp134_blue:.0%} điểm ảnh xanh,
0% đỏ), còn P.127 viền đỏ. Ảnh tổng hợp được chỉnh sáng 0,55–1,3, tương phản 0,7–1,25, độ bão hoà 0,6–1,25, và 40% có vệt sáng
lệch; ở độ bão hoà thấp, viền xanh nhạt dần về xám. Nếu ảnh P.127 bị đoán sai có viền đỏ bị mờ, tối, ngược sáng hoặc ngả màu,
model có thể đã học "đĩa trắng có số, viền không rõ đỏ" là DP.134.
<br><i>Xem:</i> viền đỏ của các ảnh P.127 sai có nhạt hay tối hơn các ảnh P.127 đúng không. Cũng nên đối chiếu biển DP.134 thật
ngoài đường: nếu viền của biển thật không xanh như hình law_db, thì toàn bộ ảnh DP.134 tổng hợp lệch so với biển thật.</li>
<li><b>DP.134 chỉ có ảnh tổng hợp.</b> Train có {n_dp134} ảnh DP.134, tất cả tổng hợp, so với {n_p127} ảnh P.127 thật. Lần 1 (không có
DP.134) chỉ sai {r1_wrong} trong 60 ảnh P.127 dev. Ở lần 2, DP.134 là mã duy nhất trong danh sách có đĩa trắng và số đen mà
không có viền đỏ.</li>
<li><b>Cỡ ảnh và video.</b> Bảng dưới ghi cỡ thật và video của từng ảnh P.127 sai. Nếu các ảnh sai dồn vào vài video, hoặc
đều là ảnh nhỏ, thì nguyên nhân có thể nằm ở điều kiện chụp của các video đó hơn là ở ảnh tổng hợp.</li>
</ol>
<p class=note>Chưa sinh lại ảnh, chưa train lại. Nếu chủ dự án muốn sửa, các hướng có thể là: vẽ dải vạch đậm hơn (nét theo cỡ
ảnh cuối, không theo cỡ hình mẫu), giữ viền đúng màu của biển thật, hoặc thêm ảnh P.127 bị mờ hoặc ngả màu. Chủ dự án quyết định.</p>
"""


def page_html(code: str, preds: list[str], wrong: list[dict], wrong_src: str, compare: dict[str, list[dict]],
              measures: dict, r1_wrong_ids: set[str], counts: dict) -> str:
    css = ("body{font:14px system-ui;margin:16px;background:#f6f6f6;max-width:1500px}h1{font-size:20px}h2{font-size:17px;margin-top:26px}"
           ".grid{display:flex;flex-wrap:wrap;gap:8px}figure{margin:0;background:#fff;border:1px solid #ccc;padding:5px;font-size:11px}"
           "figure.bad{border:2px solid #b42318}figcaption{max-width:260px;color:#333}.note{color:#444;max-width:1100px}"
           "table{border-collapse:collapse}td,th{border:1px solid #ccc;padding:3px 6px;font-size:12px}img{display:block}")
    out = [f"<!DOCTYPE html><html lang=vi><meta charset=utf-8><title>{code} nhầm sang {', '.join(preds)}</title><style>{css}</style>",
           f"<h1>{html.escape(code)} trên dev Roboflow: mọi ảnh sai của {EXPECTED_CHECKPOINT}, và ảnh train tổng hợp "
           f"{', '.join(map(html.escape, compare))}</h1>",
           f"<p class=note>Nguồn câu sai: <code>{html.escape(wrong_src)}</code>. Mỗi ảnh hiện đúng cỡ model nhận (cạnh dài 256, "
           "rồi smart_resize, bicubic, như <code>load_image</code>). Trang không xếp loại hay gán nhãn ảnh nào.</p>",
           f"<h2>{len(wrong)} ảnh {html.escape(code)} bị đoán sai</h2>",
           "<table><tr><th>id</th><th>video</th><th>cỡ thật</th><th>đoán</th><th>câu trả lời thô</th><th>lần 1</th></tr>"]
    for r in wrong:
        out.append(f"<tr><td>{html.escape(r['id'])}</td><td>{html.escape(str(r.get('video')))}</td><td>{r['_size'][0]}×{r['_size'][1]}</td>"
                   f"<td>{html.escape(str(r['pred']))}</td><td>{html.escape(str(r.get('raw')))}</td>"
                   f"<td>{'sai' if r['id'] in r1_wrong_ids else 'đúng'}</td></tr>")
    out.append("</table>")
    if counts.get("per_video"):
        out.append(f"<p class=note>Ảnh {html.escape(code)} trên dev theo video (số sai / tổng):</p><table><tr><th>video</th><th>sai</th><th>tổng</th></tr>")
        out += [f"<tr><td>{html.escape(v)}</td><td>{w}</td><td>{n}</td></tr>" for v, (w, n) in counts["per_video"].items()]
        out.append("</table>")
    out.append("<div class=grid style='margin-top:8px'>")
    for r in wrong:
        out.append(f"<figure class=bad><img src='{r['_img']}'><figcaption><b>{html.escape(r['id'])}</b><br>đoán "
                   f"{html.escape(str(r['pred']))} · {r['_size'][0]}×{r['_size'][1]} px</figcaption></figure>")
    out.append("</div>")
    for c, rows in compare.items():
        out.append(f"<h2>{html.escape(c)}: hình mẫu law_db và {len(rows)} ảnh train tổng hợp</h2>")
        mm = measures.get(c)
        if mm:
            out.append(f"<p class=note>Hình mẫu {mm['size'][0]}×{mm['size'][1]} px; tỉ lệ màu theo vòng (tính từ tâm): "
                       + "; ".join(f"{k}: " + ", ".join(f"{kk} {vv:.0%}" for kk, vv in v.items()) for k, v in mm["rings"].items())
                       + "</p>")
        out.append("<div class=grid>")
        if mm and mm.get("_img"):
            out.append(f"<figure><img src='{mm['_img']}' width=160><figcaption>hình mẫu (cắt từ law_db, nền xám)</figcaption></figure>")
        for r in rows:
            p = r.get("_params") or {}
            bits = [f"{r['_size'][0]}×{r['_size'][1]} px"]
            if p:
                bits += [f"cạnh biển {p.get('long_side')} px (nét vạch ~{0.012 * p.get('long_side', 0):.1f} px)" if c == "DP.134"
                         else f"cạnh biển {p.get('long_side')} px",
                         f"mờ {p.get('blur')}", f"sáng {p.get('brightness')}", f"bão hoà {p.get('saturation')}",
                         f"JPEG {p.get('jpeg')}", *(["che"] if p.get("occluded") else []),
                         *(["số " + "/".join(map(str, p['values']))] if p.get("values") else []),
                         *(["THAM SỐ KHÔNG KHỚP ẢNH ĐÃ LƯU"] if p.get("same_bytes") is False else [])]
            out.append(f"<figure><img src='{r['_img']}'><figcaption>{html.escape(r['id'])}<br>{html.escape(' · '.join(bits))}"
                       "</figcaption></figure>")
        out.append("</div>")
    thin = counts.get("thin", "?")
    out.append(HYPOTHESES.format(thin=thin, dp134_blue=counts.get("dp134_blue", 0.0), n_dp134=counts.get("n_dp134", "?"),
                                 n_p127=counts.get("n_p127", "?"), r1_wrong=counts.get("r1_wrong", "?")))
    return "\n".join(out) + "\n</html>\n"


def cmd_confusion_page(args) -> Path:
    from PIL import Image
    from finetune import synth_signs as SY
    docs = Path(args.docs)
    wrong, src = wrong_records(docs, args.true)
    wrong.sort(key=lambda r: (r["pred"] not in args.pred, str(r["pred"]), r["id"]))
    z = zipfile.ZipFile(ZIP_MAIN)
    for r in wrong:
        im, size = as_model_sees(z.read(zip_member(r["image"])))
        r["_img"], r["_size"] = b64(im), size
    train = [json.loads(l) for l in z.read("train.jsonl").decode("utf-8").splitlines() if l.strip()]
    compare, measures = {}, {}
    for c in args.with_:
        rows = sorted((r for r in train if r["code"] == c and r["set"] == "synth"), key=lambda r: r["id"])
        for r in rows:
            data = z.read(zip_member(r["image"]))
            im, size = as_model_sees(data)
            r["_img"], r["_size"] = b64(im), size
            k = int(r["id"].rsplit("_", 1)[1])
            try:
                r["_params"] = synth_params(c, k, data) if args.params else {}
            except Exception as e:      # the Roboflow frames are needed to regenerate; without them, no params
                print(f"{c} #{k}: no params ({e})")
                r["_params"] = {}
        compare[c] = rows
        if c in SY.SPEC:
            mm = template_measures(c)
            grey = Image.new("RGB", SY.template_image(c).size, (128, 128, 128))
            t = SY.template_image(c)
            grey.paste(t, (0, 0), t)
            mm["_img"] = b64(grey)
            measures[c] = mm
    r1 = {r["id"] for r in read_jsonl(ROUND1_WRONG)}
    dp = compare.get("DP.134", [])
    counts = {"thin": sum(1 for r in dp if (r.get("_params") or {}).get("long_side", 999) * 0.012 < 1.0) if dp else "?",
              "dp134_blue": (measures.get("DP.134", {}).get("rings", {}).get("0.84-1.00", {}) or {}).get("blue", 0.0),
              "n_dp134": sum(r["code"] == "DP.134" for r in train), "n_p127": sum(r["code"] == args.true for r in train),
              "r1_wrong": sum(1 for r in read_jsonl(ROUND1_WRONG) if r["code"] == args.true)}
    dev = [json.loads(l) for l in z.read("dev.jsonl").decode("utf-8").splitlines() if l.strip()]
    tot = Counter(r["video"] for r in dev if r["code"] == args.true and r["set"] == "r55")
    bad = Counter(r.get("video") for r in wrong)
    counts["per_video"] = {v: (bad.get(v, 0), n) for v, n in sorted(tot.items(), key=lambda kv: (-bad.get(kv[0], 0), kv[0]))}
    PAGES.mkdir(parents=True, exist_ok=True)
    out = PAGES / f"{args.true}_{'_'.join(args.pred)}.html"
    out.write_text(page_html(args.true, args.pred, wrong, src, compare, measures, r1, counts), encoding="utf-8")
    print(f"{out.relative_to(ROOT) if out.is_relative_to(ROOT) else out}: {len(wrong)} wrong {args.true} ({dict(Counter(r['pred'] for r in wrong))}), "
          + ", ".join(f"{c} {len(v)}" for c, v in compare.items()))
    by_video = Counter(r.get("video") for r in wrong)
    print("wrong by video:", dict(by_video), "| sizes:", [r["_size"] for r in wrong])
    for c, rows in compare.items():
        if any("same_bytes" in (r.get("_params") or {}) for r in rows):
            print(f"{c}: regenerated crops byte-equal to the stored ones:",
                  sum((r["_params"] or {}).get("same_bytes", False) for r in rows), "/", len(rows))
    return out


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("check")
    c.add_argument("--model-dir", default=str(MODEL_DIR))
    c.add_argument("--docs", default=str(DOCS))
    c.add_argument("--write", action="store_true", help="write the manifest (only if no problem)")
    c.add_argument("--backup", default=None, help="where the owner keeps the copy, for the manifest")
    p = sub.add_parser("confusion-page")
    p.add_argument("--docs", default=str(DOCS))
    p.add_argument("--true", default="P.127")
    p.add_argument("--pred", nargs="+", default=["DP.134"])
    p.add_argument("--with", dest="with_", nargs="+", default=["DP.134", "DP.133"])
    p.add_argument("--no-params", dest="params", action="store_false",
                   help="skip regenerating the synthetic crops' parameters")
    args = ap.parse_args(argv)
    {"check": cmd_check, "confusion-page": cmd_confusion_page}[args.cmd](args)


if __name__ == "__main__":
    main()
