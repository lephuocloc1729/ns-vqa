"""SignCite perception, direction B, profile b2, on a folder of photos: one command, one GPU, no Kaggle.

    python run_perception.py run --images DIR --out OUT            # reader readft, plates_source adapter (the choice)
    python run_perception.py check --out OUT          # the 60 train_dev photos against the packaged sample
    python run_perception.py verify [--download]      # GPU, VRAM, driver, model sha256, prompts (install.sh runs it)

Steps, exactly as Test 3 ran them (eval/vlsp_test3.py and its two Kaggle notebooks):
1. YOLO v2 (conf 0.25 after a 0.05 pass and a class-agnostic dedupe at IoU 0.7, imgsz 640, on the CPU by default
   as in Test 3); profile b2 then drops boxes whose short side is under 18 px.
2. Qwen3.5-4B without an adapter reads every box's reading crop (the read_v1 prompt).
3. The sign-code adapter (checkpoint-834) names every box's code crop.
4. The reading adapter (read_ft_v1, checkpoint-368) reads value, unit and plates of the boxes whose code is a
   catalog code that is neither a guide board nor a lane board (direction_b.uses_read_ft).
5. Code assembles the scene (vqa.perception.direction_b.assemble, profile b2).

Each step appends one line per box to OUT/*.jsonl and skips what is there, so a stopped run goes on where it
stopped. The log holds counts and timings only: no reply, no reading, no sign text.

--plates-source adapter (default, the owner's choice of 2027-01-01): a scene keeps only the plates the reading
adapter read; the boxes the base model reads (OTHER, guide boards, lane boards) keep their text, directions and
lanes but none of their plates. all keeps every plate; none drops every plate. The plates are taken out of the
reply before the sign is built (direction_b.assemble, plates_source). --reader base skips step 4 (values and
plates from step 2, as before the reading adapter); with the default plates_source it then keeps no plate.
The sample (check) holds this default configuration only. --schema theirs (default) leaves out Sign.board_family, a field the branch
feat/finetune-perception does not have (its Sign refuses unknown fields); ours keeps it.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import platform
import re
import sys
import time
from pathlib import Path
from typing import Any, Iterable

PKG = Path(__file__).resolve().parent
SRC = PKG / "src"
if SRC.is_dir() and str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

CONFIG = PKG / "config.json"
SAMPLE = PKG / "sample"
IMAGE_EXT = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
STAGES = ("boxes", "crops", "reads_base", "codes", "reads_ft")
PLATES = ("adapter", "all", "none")      # direction_b.PLATES_SOURCES; adapter chosen by the owner (2027-01-01 12:10)
DEFAULT = {"reader": "readft", "plates_source": "adapter"}
READERS = ("readft", "base")
SCHEMAS = ("theirs", "ours")
PROFILE = "b2"
# fixed before the other group runs (owner, 2027-01-01): YOLO and the crops equal on every sample photo; the final
# scene equal on at least 57 of the 60; below that, stop. config.json carries the same values.
CHECK = {"boxes": "all photos equal", "crops": "all photos equal", "scenes_min_equal": 57, "of": 60}


# ------------------------------------------------------------------ config and model checks
def load_config(path: Path = CONFIG) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def check_models(cfg: dict, root: Path = PKG) -> dict[str, str]:
    """Every model file against its sha256 in config.json; any difference stops the run."""
    bad, seen = [], {}
    for rel, want in cfg["files_sha256"].items():
        p = root / rel
        got = sha256_file(p) if p.is_file() else None
        seen[rel] = got
        if got != want:
            bad.append(f"{rel}: {'missing' if got is None else 'sha256 ' + got[:12] + '…'}, expected {want[:12]}…")
    if bad:
        raise SystemExit("model files do not match config.json, nothing was run:\n  " + "\n  ".join(bad))
    return seen


def check_text_hashes(cfg: dict) -> None:
    from vqa.perception import direction_b as DB
    checks = {"question_sha256": cfg["question"], "read_prompt_sha256": DB.read_prompt(),
              "read_ft_template_sha256": DB.read_ft_prompt_template()}
    for k, text in checks.items():
        if hashlib.sha256(text.encode("utf-8")).hexdigest() != cfg[k]:
            raise SystemExit(f"{k}: the prompt differs from Test 3's; nothing was run")
    if len(cfg["codes"]) != 82 or cfg["other"] in cfg["codes"]:
        raise SystemExit("the code list differs from round 2's")


def gpu_check(cfg: dict) -> dict:
    """GPU 0 through nvidia-smi: name, memory and driver; too little VRAM or an old driver stops the run."""
    import subprocess
    g = cfg["gpu"]
    try:
        line = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader,nounits",
                               "-i", "0"], capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        raise SystemExit("nvidia-smi does not run: no NVIDIA GPU or driver") from None
    name, mib, driver = [x.strip() for x in line.split(",")]
    info = {"gpu": name, "vram_gb": round(float(mib) * 2**20 / 1e9, 1), "driver": driver}
    bad = []
    if info["vram_gb"] < g["min_vram_gb"]:
        bad.append(f"VRAM {info['vram_gb']} GB < {g['min_vram_gb']} GB")
    if int(driver.split(".")[0]) < g["min_driver"]:
        bad.append(f"driver {driver} < {g['min_driver']}")
    if bad:
        raise SystemExit(f"{name}: " + "; ".join(bad) + "; nothing was run")
    return info


# ------------------------------------------------------------------ jsonl stages (resume)
class Stage:
    """One line per key; a stopped run keeps every complete line and redoes the rest."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self.rows: dict[str, dict] = {}
        if self.path.exists():
            for line in self.path.read_text(encoding="utf-8").splitlines():
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue                     # a line cut by the stop
                self.rows[r["key"]] = r

    def __contains__(self, key: str) -> bool:
        return key in self.rows

    def add(self, row: dict) -> None:
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()
        self.rows[row["key"]] = row


# ------------------------------------------------------------------ images, boxes, crops
def list_images(folder: Path, ids_file: Path | None = None) -> dict[str, Path]:
    """image id (file stem) -> path, sorted; with ids_file, exactly those ids (one per line)."""
    found = {p.stem: p for p in sorted(Path(folder).iterdir()) if p.is_file() and p.suffix.lower() in IMAGE_EXT}
    if ids_file is None:
        return found
    ids = [l.strip() for l in Path(ids_file).read_text(encoding="utf-8").splitlines() if l.strip()]
    missing = [i for i in ids if i not in found]
    if missing:
        raise SystemExit(f"{len(missing)} of {len(ids)} listed images are not in {folder}")
    return {i: found[i] for i in sorted(ids)}


def iou(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def dedupe(preds: list[dict], thr: float) -> list[dict]:
    """eval/score_detection.dedupe: drop a detection that overlaps a higher-scored kept one by >= thr."""
    kept = []
    for p in sorted(preds, key=lambda p: -p["score"]):
        if all(iou(p["box"], k["box"]) < thr for k in kept):
            kept.append(p)
    return kept


def boxes_of(preds: list[dict], cfg: dict) -> list[dict]:
    """Test 3's boxes of one image: dedupe, conf >= 0.25, 2 decimals; k counts every kept box (before b2)."""
    d = cfg["detector"]
    kept = [p for p in dedupe(preds, d["dedupe_iou"]) if p["score"] >= d["conf"]]
    return [{"k": k, "box": [round(v, 2) for v in p["box"]], "score": round(p["score"], 4)} for k, p in enumerate(kept, 1)]


def box_key(image_id: str, k: int) -> str:
    return f"{image_id}/{k:03d}"


def crop_area(box, w: int, h: int, margin: float) -> tuple[int, int, int, int]:
    """prepare_crops.crop_box on the box (the code crop: 10% each side)."""
    x0, y0, x1, y1 = box
    bw, bh = x1 - x0, y1 - y0
    mx, my = bw * margin, bh * margin
    return (max(0, int(math.floor(x0 - mx))), max(0, int(math.floor(y0 - my))),
            min(w, int(math.ceil(x1 + mx))), min(h, int(math.ceil(y1 + my))))


def read_area(box, w: int, h: int, side: float, up: float, down: float) -> tuple[int, int, int, int]:
    """vlsp_test3.read_area: the box plus 15% each side, 10% above and 120% of its height below."""
    x0, y0, x1, y1 = box
    bw, bh = x1 - x0, y1 - y0
    return (max(0, math.floor(x0 - side * bw)), max(0, math.floor(y0 - up * bh)),
            min(w, math.ceil(x1 + side * bw)), min(h, math.ceil(y1 + down * bh)))


def jpeg(img, quality: int):
    """Test 3 saved each crop as JPEG and the notebook opened that file: the same bytes, in memory."""
    from PIL import Image
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=quality)
    return Image.open(io.BytesIO(buf.getvalue())).convert("RGB"), buf.getvalue()


def crops(im, box, cfg: dict):
    """(code crop, reading crop) of one box, each through JPEG as in Test 3; im is the RGB photo."""
    c = cfg["crops"]
    code, _ = jpeg(im.crop(crop_area(box, *im.size, c["code_margin"])), c["jpeg_quality"])
    read, _ = jpeg(im.crop(read_area(box, *im.size, c["read_side"], c["read_up"], c["read_down"])), c["jpeg_quality"])
    return code, read


def crop_hashes(im, box, cfg: dict) -> dict[str, str]:
    """sha256 of the two JPEG crops of a box: Test 3's crop files had exactly these bytes."""
    c = cfg["crops"]
    _, code = jpeg(im.crop(crop_area(box, *im.size, c["code_margin"])), c["jpeg_quality"])
    _, read = jpeg(im.crop(read_area(box, *im.size, c["read_side"], c["read_up"], c["read_down"])), c["jpeg_quality"])
    return {"code_sha256": hashlib.sha256(code).hexdigest(), "read_sha256": hashlib.sha256(read).hexdigest()}


def keep_box(box) -> bool:
    from vqa.perception import direction_b as DB
    return DB.keep_box(list(map(float, box)), PROFILE)


# ------------------------------------------------------------------ code parse (round 2's notebook)
CODE_RE = re.compile(r"(?i)(?<![A-Za-z])(DP|[PRWIS])\s*\.?\s*(\d{3})([a-z]?)(?![A-Za-z0-9])")
OTHER_RE = re.compile(r"(?i)(?<![A-Za-z])OTHER(?![A-Za-z])")


def parse_code(text: str, codes: list[str], other: str) -> str | None:
    """The first label of the list (a code or OTHER) in the reply, <think> removed, or None."""
    by_lower = {c.lower(): c for c in codes}
    text = re.sub(r"(?s)<think>.*?</think>", "", text).split("</think>")[-1]
    hits = []
    for m in CODE_RE.finditer(text):
        c = f"{m.group(1)}.{m.group(2)}{m.group(3)}".lower()
        if c in by_lower:
            hits.append((m.start(), by_lower[c]))
            break
    m = OTHER_RE.search(text)
    if m:
        hits.append((m.start(), other))
    return min(hits)[1] if hits else None


# ------------------------------------------------------------------ scene assembly
def routed(code: Any, catalog) -> bool:
    from vqa.perception import direction_b as DB
    return DB.uses_read_ft(code, catalog)


def scene_doc(image_id: str, size: tuple[int, int], boxes: list[dict], reads: dict[str, str], codes: dict[str, Any],
              reads_ft: dict[str, str] | None, plates_source: str, schema: str, catalog) -> dict:
    """The scene of one photo, in Test 3's file format: {"scene", "dropped", "unread", "issues", "raw_codes"}.
    boxes: the image's kept boxes in k order; reads / codes / reads_ft by box key (reads_ft None: --reader base)."""
    from vqa.perception import direction_b as DB
    if plates_source not in PLATES or schema not in SCHEMAS:
        raise ValueError((plates_source, schema))
    items, ft_ids = [], set()
    for b in boxes:
        key = box_key(image_id, b["k"])
        it = {"id": key, "box": b["box"], "code": codes[key], "read": reads.get(key)}
        if reads_ft is not None and routed(codes[key], catalog):
            it["read_ft"] = reads_ft[key]
        items.append(it)
    a = DB.assemble(image_id, items, size, catalog, profile=PROFILE, plates_source=plates_source)
    doc = {"scene": a.scene.model_dump(mode="json", by_alias=True, exclude_defaults=True) if a.scene else
           {"scene_id": image_id}, "dropped": a.dropped, "unread": a.unread, "issues": a.issues, "raw_codes": a.raw_codes}
    if schema == "theirs":
        for s in doc["scene"].get("signs") or []:
            s.pop("board_family", None)
    return doc


def write_json(path: Path, doc: dict) -> None:
    path.write_text(json.dumps(doc, ensure_ascii=False, indent=1), encoding="utf-8")


def build_scenes(out: Path, images: dict[str, tuple[int, int]], stages: dict[str, dict], reader: str,
                 plates_source: str, schema: str, catalog, folder: str = "scenes") -> int:
    """images: id -> (w, h). stages: the four stages' rows by key. Writes OUT/<folder>/<id>.json."""
    d = Path(out) / folder
    d.mkdir(parents=True, exist_ok=True)
    reads = {k: r["raw"] for k, r in stages["reads_base"].items()}
    codes = {k: r["pred"] for k, r in stages["codes"].items()}
    reads_ft = {k: r["raw"] for k, r in stages["reads_ft"].items()} if reader == "readft" else None
    for image_id, size in images.items():
        boxes = [b for b in stages["boxes"][image_id]["boxes"] if keep_box(b["box"])]
        write_json(d / f"{image_id}.json",
                   scene_doc(image_id, size, boxes, reads, codes, reads_ft, plates_source, schema, catalog))
    return len(images)


# ------------------------------------------------------------------ the models (GPU)
class Qwen:
    """Qwen3.5-4B loaded once, as the Test 3 notebooks: fp16, no 4-bit; LoRA r = alpha = 16 on vision and language
    layers, attached by get_peft_model and then filled from an adapter file. Each adapter fills every LoRA tensor."""

    def __init__(self, cfg: dict, base_dir: str | None):
        from unsloth import FastVisionModel                       # unsloth before transformers
        import torch
        from huggingface_hub import snapshot_download
        from transformers import AutoConfig
        from transformers.models.qwen2_vl.image_processing_qwen2_vl import smart_resize
        if not torch.cuda.is_available():
            raise SystemExit("no CUDA GPU")
        self.gpu_info = gpu_check(cfg)
        m = cfg["model"]
        local = Path(base_dir) if base_dir else Path(snapshot_download(m["id"], revision=m["revision"]))
        if local.name != m["revision"]:
            raise SystemExit(f"the base model folder is not revision {m['revision'][:12]}… ({local.name[:12]}…)")
        self.torch, self.FVM, self.smart_resize, self.cfg = torch, FastVisionModel, smart_resize, cfg
        self.model, self.tok = FastVisionModel.from_pretrained(str(local), dtype=torch.float16, load_in_4bit=False,
                                                               use_gradient_checkpointing="unsloth")
        self.tok.tokenizer.padding_side = "left"
        ip = self.tok.image_processor
        self.patch = int(AutoConfig.from_pretrained(str(local)).vision_config.patch_size)
        self.factor = ip.patch_size * ip.merge_size
        self.min_px, self.max_px = ip.size["shortest_edge"], ip.size["longest_edge"]
        self.dtype = str(next(self.model.parameters()).dtype).replace("torch.", "")
        FastVisionModel.for_inference(self.model)              # as predict() / read_all() in the notebooks
        self.adapter = None
        self.gpu = torch.cuda.get_device_properties(0).name

    def resize(self, img, side: int):
        from PIL import Image
        w, h = img.size
        s = side / max(w, h)
        th, tw = self.smart_resize(max(1, round(h * s)), max(1, round(w * s)), factor=self.factor,
                                   min_pixels=self.min_px, max_pixels=self.max_px)
        return img.resize((tw, th), Image.BICUBIC)

    def text(self, prompt: str) -> str:
        return self.tok.apply_chat_template([{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}],
                                            add_generation_prompt=True, enable_thinking=False)

    def generate(self, img, text: str, max_new: int) -> tuple[str, int]:
        with self.torch.inference_mode():
            inputs = self.tok(img, text, add_special_tokens=False, return_tensors="pt").to("cuda")
            out = self.model.generate(**inputs, max_new_tokens=max_new, do_sample=False, use_cache=True)
            new = out[0, inputs["input_ids"].shape[1]:]
            return self.tok.decode(new, skip_special_tokens=True).strip(), int(new.shape[0])

    def use(self, name: str, folder: Path) -> None:
        """Attach the LoRA (first time) and fill it from folder/adapter_model.safetensors."""
        from safetensors.torch import load_file
        from peft import set_peft_model_state_dict
        torch = self.torch
        if self.adapter == name:
            return
        if self.adapter is None:
            self.model = self.FVM.get_peft_model(
                self.model, finetune_vision_layers=True, finetune_language_layers=True,
                finetune_attention_modules=True, finetune_mlp_modules=True,
                r=self.cfg["lora_r"], lora_alpha=self.cfg["lora_r"], lora_dropout=0, bias="none",
                random_state=3407, use_rslora=False, loftq_config=None, use_gradient_checkpointing="unsloth")
        state = load_file(str(Path(folder) / "adapter_model.safetensors"))
        res = set_peft_model_state_dict(self.model, state)
        if list(getattr(res, "unexpected_keys", []) or []):
            raise SystemExit(f"{name}: unexpected adapter keys")
        by_name = {n.replace(".default", ""): p for n, p in self.model.named_parameters() if ".lora_" in n}
        n = self.cfg["adapter_tensors"]
        loaded = sum(1 for k, v in state.items() if k in by_name and
                     torch.allclose(by_name[k].detach().float().cpu(), v.float(), rtol=1e-3, atol=1e-5))
        if not (len(state) == len(by_name) == loaded == n):
            raise SystemExit(f"{name}: {loaded} of {len(state)} adapter tensors loaded, {len(by_name)} LoRA tensors, need {n}")
        self.FVM.for_inference(self.model)
        self.adapter = name


# ------------------------------------------------------------------ run
def detect(images: dict[str, Path], stage: Stage, cfg: dict, device: str) -> None:
    todo = [i for i in images if i not in stage]
    if not todo:
        return
    from ultralytics import YOLO
    from PIL import Image
    d = cfg["detector"]
    yolo = YOLO(str(PKG / d["weights"]))
    t0 = time.perf_counter()
    for n, image_id in enumerate(todo, 1):
        r = yolo.predict(str(images[image_id]), conf=d["predicted_at"], imgsz=d["imgsz"], device=device, verbose=False)[0]
        preds = [{"box": [float(v) for v in b.xyxy[0].tolist()], "score": float(b.conf.item())} for b in r.boxes]
        with Image.open(images[image_id]) as im:
            size = list(im.size)
        stage.add({"key": image_id, "size": size, "boxes": boxes_of(preds, cfg)})
        if n % 25 == 0 or n == len(todo):
            print(f"YOLO: {n}/{len(todo)} photos, {(time.perf_counter() - t0) / n:.2f} s/photo", flush=True)


def jobs(images: dict[str, Path], boxes: Stage) -> list[tuple[str, str, list]]:
    """(image id, box key, box) of every box profile b2 keeps, image then k order."""
    return [(i, box_key(i, b["k"]), b["box"]) for i in images for b in boxes.rows[i]["boxes"] if keep_box(b["box"])]


def model_pass(label: str, todo: list[tuple[str, str, list]], images: dict[str, Path], stage: Stage,
               step) -> float:
    """Runs step(photo, key, box) -> row on every pending box, photo by photo; returns seconds per box."""
    from PIL import Image
    t0, n, by_image = time.perf_counter(), 0, {}
    for i, key, box in todo:
        by_image.setdefault(i, []).append((key, box))
    for i, items in by_image.items():
        with Image.open(images[i]) as im:
            im = im.convert("RGB")
            for key, box in items:
                stage.add(step(im, key, box))
                n += 1
                if n % 25 == 0 or n == len(todo):
                    print(f"{label}: {n}/{len(todo)} boxes, {(time.perf_counter() - t0) / n:.2f} s/box", flush=True)
    return (time.perf_counter() - t0) / n if n else 0.0


def cmd_run(args) -> dict:
    cfg = load_config()
    shas = check_models(cfg)
    check_text_hashes(cfg)
    from vqa.kb import load_catalog
    from vqa.perception import direction_b as DB
    catalog = load_catalog()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    opts = {"reader": args.reader, "plates_source": args.plates_source, "schema": args.schema, "profile": PROFILE,
            "yolo_device": args.yolo_device}
    opts_file = out / "options.json"
    if opts_file.exists():
        old = json.loads(opts_file.read_text(encoding="utf-8"))
        if {k: old.get(k) for k in ("reader", "yolo_device")} != {k: opts[k] for k in ("reader", "yolo_device")}:
            raise SystemExit(f"{out} was started with other options {old}; use a new --out")
    write_json(opts_file, opts)
    images = list_images(Path(args.images), Path(args.ids) if args.ids else None)
    if not images:
        raise SystemExit("no photo in the folder")
    st = {s: Stage(out / f"{s}.jsonl") for s in STAGES}
    print(f"{len(images)} photos | options {opts}", flush=True)
    detect(images, st["boxes"], cfg, args.yolo_device)
    todo = jobs(images, st["boxes"])
    print(f"boxes kept by b2: {len(todo)} (of {sum(len(st['boxes'].rows[i]['boxes']) for i in images)})", flush=True)
    need_crops = [j for j in todo if j[1] not in st["crops"]]
    if need_crops:                                   # the crops' sha256, for check (CPU, before any model)
        model_pass("crops", need_crops, images, st["crops"], lambda im, key, box: {"key": key, **crop_hashes(im, box, cfg)})
    secs, q = {}, None
    need_base = [j for j in todo if j[1] not in st["reads_base"]]
    need_code = [j for j in todo if j[1] not in st["codes"]]

    def ft_todo():
        return [j for j in todo if args.reader == "readft" and j[1] in st["codes"]
                and routed(st["codes"].rows[j[1]]["pred"], catalog) and j[1] not in st["reads_ft"]]

    if need_base or need_code or ft_todo():
        q = Qwen(cfg, args.base_dir)
        q.torch.cuda.reset_peak_memory_stats()
    if need_base:                                    # step 2: the base model, before any adapter is attached
        if q.adapter is not None:
            raise SystemExit("an adapter is attached: the base reading needs a fresh model")
        text = q.text(DB.read_prompt())

        def base_step(im, key, box):
            raw, n = q.generate(q.resize(crops(im, box, cfg)[1], cfg["read_img_side"]), text, cfg["read_max_new_tokens"])
            return {"key": key, "raw": raw, "tokens": n, "hit_max": n >= cfg["read_max_new_tokens"]}
        secs["read_base"] = model_pass("base reading", need_base, images, st["reads_base"], base_step)
    if need_code:                                    # step 3: the sign-code adapter
        q.use("signcode", PKG / cfg["adapters"]["signcode"])
        text = q.text(cfg["question"])

        def code_step(im, key, box):
            raw, _ = q.generate(q.resize(crops(im, box, cfg)[0], cfg["img_side"]), text, cfg["max_new_tokens"])
            return {"key": key, "raw": raw, "pred": parse_code(raw, cfg["codes"], cfg["other"])}
        secs["code"] = model_pass("code", need_code, images, st["codes"], code_step)
    need_ft = ft_todo()
    if need_ft:                                      # step 4: the reading adapter, on the routed boxes
        q.use("read_ft", PKG / cfg["adapters"]["read_ft"])

        def ft_step(im, key, box):
            code = DB.known_code(st["codes"].rows[key]["pred"], catalog)
            raw, n = q.generate(q.resize(crops(im, box, cfg)[1], cfg["read_img_side"]), q.text(DB.read_ft_prompt(code, catalog)),
                                cfg["read_ft_max_new_tokens"])
            return {"key": key, "code": code, "raw": raw, "tokens": n, "hit_max": n >= cfg["read_ft_max_new_tokens"]}
        secs["read_ft"] = model_pass("reading adapter", need_ft, images, st["reads_ft"], ft_step)
    missing = {s: sum(j[1] not in st[s] for j in todo) for s in ("reads_base", "codes")}
    missing["reads_ft"] = len(ft_todo())
    if any(missing.values()):
        raise SystemExit(f"boxes still without a reply: {missing}")
    sizes = {i: tuple(st["boxes"].rows[i]["size"]) for i in images}
    n = build_scenes(out, sizes, {s: (st[s].rows) for s in STAGES}, args.reader, args.plates_source, args.schema, catalog)
    import importlib.metadata as md
    vers = {}
    for p in cfg["pinned"]:
        try:
            vers[p] = md.version(p)
        except md.PackageNotFoundError:
            vers[p] = None
    run = {"options": opts, "photos": len(images), "boxes_kept": len(todo), "models_sha256": shas,
           "base_model": cfg["model"], "gpu": q.gpu if q else None, "weight_dtype": q.dtype if q else None,
           "peak_vram_gb": round(q.torch.cuda.max_memory_reserved() / 2**30, 2) if q else None,
           "seconds_per_box_this_session": {k: round(v, 3) for k, v in secs.items()},
           "hit_max": {s: sum(bool(r.get("hit_max")) for r in st[s].rows.values()) for s in ("reads_base", "reads_ft")},
           "code_unparsed": sum(r["pred"] is None for r in st["codes"].rows.values()),
           "python": platform.python_version(), "versions": vers,
           "pinned_differ": {p: v for p, v in vers.items() if (v or "").split("+")[0] != cfg["pinned"][p]}}
    write_json(out / "run.json", run)
    print(f"scenes: {n} -> {out / 'scenes'} | hit_max {run['hit_max']} | code unparsed {run['code_unparsed']}"
          + (f" | versions differ from the pins: {sorted(run['pinned_differ'])}" if run["pinned_differ"] else ""), flush=True)
    return run


# ------------------------------------------------------------------ check against the sample
def load_stage_rows(path: Path) -> dict[str, dict]:
    return Stage(path).rows


def compare(out: Path, sample: Path | None = None) -> dict:
    """Counts only: per stage, the boxes whose reply differs from the sample's; the photos that differ anywhere;
    the verdict under the criteria fixed before the run (config.json "check", run_perception.CHECK)."""
    sample = Path(sample or SAMPLE)
    opts = json.loads((Path(out) / "options.json").read_text(encoding="utf-8"))
    ref = {s: load_stage_rows(sample / "reference" / f"{s}.jsonl") for s in STAGES}
    got = {s: load_stage_rows(Path(out) / f"{s}.jsonl") for s in STAGES}
    ids = sorted(ref["boxes"])
    bad_images: dict[str, set[str]] = {}
    stats = {}
    # boxes: same count and coordinates per photo
    nb = 0
    for i in ids:
        r, g = ref["boxes"][i], got["boxes"].get(i)
        if g is None or g["size"] != r["size"] or [(b["k"], b["box"]) for b in g["boxes"]] != [(b["k"], b["box"]) for b in r["boxes"]]:
            nb += 1
            bad_images.setdefault(i, set()).add("boxes")
    stats["boxes"] = {"photos": len(ids), "photos_differ": nb}
    crop_keys = sorted(set(ref["crops"]) | set(got["crops"]))
    cdiff = {k.split("/")[0] for k in crop_keys if ref["crops"].get(k, {}).get("code_sha256") != got["crops"].get(k, {}).get("code_sha256")
             or ref["crops"].get(k, {}).get("read_sha256") != got["crops"].get(k, {}).get("read_sha256")}
    for i in cdiff:
        bad_images.setdefault(i, set()).add("crops")
    stats["crops"] = {"boxes": len(ref["crops"]), "photos_differ": len(cdiff)}
    fields = {"reads_base": "raw", "codes": "raw", "reads_ft": "raw"}
    for s, f in fields.items():
        if s == "reads_ft" and opts["reader"] != "readft":
            continue
        keys = sorted(set(ref[s]) | set(got[s]))
        diff = [k for k in keys if (ref[s].get(k) or {}).get(f) != (got[s].get(k) or {}).get(f)]
        stats[s] = {"boxes": len(ref[s]), "differ": len(diff)}
        for k in diff:
            bad_images.setdefault(k.split("/")[0], set()).add(s)
    if {k: opts[k] for k in DEFAULT} != DEFAULT:
        raise SystemExit(f"the sample holds the chosen configuration only ({DEFAULT}); {out} ran with {opts}")
    variant = "scenes"
    nd = 0
    for i in ids:
        r = json.loads((sample / variant / f"{i}.json").read_text(encoding="utf-8"))
        if opts["schema"] == "theirs":
            for s in r["scene"].get("signs") or []:
                s.pop("board_family", None)
        p = Path(out) / "scenes" / f"{i}.json"
        if not p.exists() or json.loads(p.read_text(encoding="utf-8")) != r:
            nd += 1
            bad_images.setdefault(i, set()).add("scene")
    stats["scenes"] = {"compared_with": variant, "photos_differ": nd, "photos_equal": len(ids) - nd}
    crit = load_config(sample.parent / "config.json")["check"] if (sample.parent / "config.json").exists() else CHECK
    verdict = {"boxes_all_equal": nb == 0, "crops_all_equal": not cdiff,
               "scenes_equal_at_least": crit["scenes_min_equal"], "scenes_equal": len(ids) - nd}
    verdict["pass"] = verdict["boxes_all_equal"] and verdict["crops_all_equal"] and len(ids) - nd >= crit["scenes_min_equal"]
    res = {"photos": len(ids), "criteria": crit, "verdict": verdict, "photos_differ": len(bad_images), "by_stage": stats,
           "differ_at": {i: sorted(v) for i, v in sorted(bad_images.items())}}
    return res


def cmd_check(args) -> dict:
    out = Path(args.out)
    res = compare(out)
    write_json(out / "check.json", res)
    (out / "check_differ.txt").write_text("".join(f"{i}\t{','.join(v)}\n" for i, v in res["differ_at"].items()), encoding="utf-8")
    print(json.dumps({k: v for k, v in res.items() if k != "differ_at"}, ensure_ascii=False, indent=1))
    v = res["verdict"]
    line = (f"YOLO {'60/60' if v['boxes_all_equal'] else 'LỆCH'} | ảnh cắt {'khớp hết' if v['crops_all_equal'] else 'LỆCH'} | "
            f"scene khớp {v['scenes_equal']}/{res['photos']} (cần >= {v['scenes_equal_at_least']}) | "
            f"ảnh lệch: {res['photos_differ']} (danh sách: {out / 'check_differ.txt'})")
    if not v["pass"]:
        print("DỪNG: " + line + ". Không chạy ảnh khác; gửi check.json, check_differ.txt và run.json cho nhóm perception.")
        raise SystemExit(1)
    print("ĐẠT: " + line + ". Được chạy ảnh khác.")
    return res


def cmd_verify(args) -> dict:
    """Before any photo: GPU, VRAM, driver, the model files' sha256, the prompts, the libraries; --download also
    fetches the base model at its revision."""
    cfg = load_config()
    info = {"gpu": gpu_check(cfg), "models_sha256": "ok" if check_models(cfg) else None}
    check_text_hashes(cfg)
    info["prompts"] = "ok"
    import importlib.metadata as md
    differ = {}
    for p, want in cfg["pinned"].items():
        try:
            got = md.version(p)
        except md.PackageNotFoundError:
            got = None
        if (got or "").split("+")[0] != want:
            differ[p] = got
    info["pinned_differ"] = differ
    import torch
    if not torch.cuda.is_available():
        raise SystemExit("torch sees no CUDA GPU: check the driver and the torch wheel")
    info["torch_cuda"] = torch.version.cuda
    if args.download:
        from huggingface_hub import snapshot_download
        m = cfg["model"]
        local = Path(snapshot_download(m["id"], revision=m["revision"]))
        if local.name != m["revision"]:
            raise SystemExit(f"the base model snapshot is not revision {m['revision']}")
        info["base_model"] = f"{m['id']}@{m['revision']}"
    print(json.dumps(info, ensure_ascii=False, indent=1))
    if differ:
        raise SystemExit(f"libraries differ from the pins: {sorted(differ)}; install requirements.txt again")
    print("verify: OK")
    return info


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--images", required=True, help="folder of photos; the scene id is the file name without extension")
    r.add_argument("--out", required=True, help="output folder; run again with the same folder to go on after a stop")
    r.add_argument("--plates-source", default=DEFAULT["plates_source"], choices=PLATES)
    r.add_argument("--reader", default=DEFAULT["reader"], choices=READERS)
    r.add_argument("--schema", default="theirs", choices=SCHEMAS)
    r.add_argument("--ids", help="text file, one photo id per line: only those photos")
    r.add_argument("--yolo-device", default="cpu", help="cpu (as Test 3) or a CUDA device such as 0")
    r.add_argument("--base-dir", help="a local snapshot folder of the base model (its name must be the revision)")
    c = sub.add_parser("check")
    c.add_argument("--out", required=True)
    v = sub.add_parser("verify")
    v.add_argument("--download", action="store_true", help="also download the base model at its revision")
    args = ap.parse_args(argv)
    {"run": cmd_run, "check": cmd_check, "verify": cmd_verify}[args.cmd](args)


if __name__ == "__main__":
    main()
