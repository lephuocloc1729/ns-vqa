"""LoRA on Qwen3.5-9B with whole street photos, on the GPU machine (docs/plans/finetune-perception-9b.md).

    python train_signs.py train --data /workspace/signs --rows pilot.jsonl --out /workspace/pilot --epochs 1
    python train_signs.py answer --data /workspace/signs --rows heldout.jsonl set_t.jsonl --out before.jsonl
    python train_signs.py answer --data /workspace/signs --rows heldout.jsonl set_t.jsonl --adapter /workspace/pilot/adapter_epoch1 --out after.jsonl
    python train_signs.py check --data /workspace/signs --rows heldout.jsonl          # does the picture reach the model?

Standalone: copy it next to train_lora.py and the folder that sign_photos.py wrote. The language part gets the
LoRA; the picture part stays frozen. Only the reply is learned, with thinking off.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path
from typing import Any

from PIL import Image

try:
    import train_lora as tl                    # on the GPU machine: the two files side by side
except ImportError:
    from eval.finetune import train_lora as tl

LONG_SIDE = 1280                               # sign_photos.LONG_SIDE (a test keeps them equal)
END = "<|im_end|>"
SKIP = ("visual", "vision")                    # module names of the picture part


def fit(im: Image.Image, long_side: int = LONG_SIDE) -> Image.Image:
    """The same as sign_photos.fit: every model sees photos of this size."""
    f = long_side / max(im.size)
    return im.convert("RGB").resize((max(1, round(im.width * f)), max(1, round(im.height * f))), Image.Resampling.LANCZOS)


def photo(data: Path, row: dict) -> Image.Image:
    with Image.open(data / row["image"]) as im:
        return im.convert("RGB") if max(im.size) == LONG_SIDE else fit(im)


def question(proc: Any, prompt: str) -> str:
    msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}]
    return proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)


def encode(proc: Any, prompt: str, rows: list[dict], pictures: list[Image.Image], device: Any = "cpu") -> dict[str, Any]:
    """A padded batch. Labels are -100 on the prompt, the picture and the padding: only the reply is learned."""
    q = question(proc, prompt)
    proc.tokenizer.padding_side = "right"
    batch = dict(proc(text=[q + r["answer"] + END + "\n" for r in rows], images=pictures, padding=True, return_tensors="pt"))
    labels = batch["input_ids"].clone()
    labels[batch["attention_mask"] == 0] = -100
    for i, (r, im) in enumerate(zip(rows, pictures)):
        reply = proc.tokenizer(r["answer"] + END + "\n", add_special_tokens=False)["input_ids"]
        n = int(batch["attention_mask"][i].sum()) - len(reply)
        if batch["input_ids"][i, n:n + len(reply)].tolist() != reply:
            raise SystemExit(f"{r['id']}: the reply's tokens are not where they should be")
        labels[i, :n] = -100
    batch["labels"] = labels
    return {k: v.to(device) if hasattr(v, "to") else v for k, v in batch.items()}


def reply_loss(model: Any, batch: dict[str, Any]) -> Any:
    """The mean loss over the reply's tokens. The model scores only the end of the sequence, from the first reply
    token on: scoring its 248,000 words at every position would take several GB for nothing."""
    import torch

    batch = dict(batch)
    labels = batch.pop("labels")
    first = int((labels != -100).any(0).nonzero()[0])
    keep = labels.shape[1] - first + 1                      # one before: it predicts the first reply token
    logits = model(**batch, logits_to_keep=keep).logits
    if logits.shape[1] != keep:
        raise SystemExit("the model didn't return the scores of the reply only")
    return torch.nn.functional.cross_entropy(logits[:, :-1].float().flatten(0, 1), labels[:, first:].flatten(), ignore_index=-100)


def language_targets(model: Any) -> list[str]:
    """Full names of the language part's layers to adapt, so that none of the picture part is touched."""
    out = [n for n, _ in model.named_modules()
           if n.rsplit(".", 1)[-1] in tl.TARGETS and not any(s in n.split(".") for s in SKIP)]
    if not out:
        raise SystemExit("no layer to adapt was found: the model's layer names have changed")
    return out


def load_model(a: argparse.Namespace):
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor

    proc = AutoProcessor.from_pretrained(a.base, revision=a.revision)
    gpu = torch.cuda.is_available()
    if gpu and tl.version("flash-linear-attention") is None:
        print("WARNING: flash-linear-attention is not installed: a step takes far longer", flush=True)
    model = AutoModelForImageTextToText.from_pretrained(a.base, revision=a.revision, dtype=torch.bfloat16 if gpu else torch.float32,
                                                        device_map={"": 0} if gpu else None)
    return proc, model


def read(data: Path, names: list[str]) -> list[dict]:
    return [r for n in names for r in tl.load(data / n)]


def generate(proc: Any, model: Any, prompt: str, picture: Image.Image, max_new: int) -> str:
    import torch

    x = proc(text=[question(proc, prompt)], images=[picture], return_tensors="pt").to(model.device)
    end = proc.tokenizer.convert_tokens_to_ids(END)
    with torch.no_grad():
        y = model.generate(**x, max_new_tokens=max_new, do_sample=False, eos_token_id=end,
                           pad_token_id=proc.tokenizer.pad_token_id or end)
    return proc.tokenizer.decode(y[0, x["input_ids"].shape[1]:], skip_special_tokens=True).strip()


def answer(a: argparse.Namespace) -> None:
    if a.out.exists():
        raise SystemExit(f"{a.out} exists: each model reads the photos once")
    proc, model = load_model(a)
    if a.adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, a.adapter)
    model.eval()
    prompt, rows, t0 = (a.data / "prompt.txt").read_text(encoding="utf-8"), read(a.data, a.rows), time.time()
    part = a.out.with_suffix(".part")
    with open(part, "w", encoding="utf-8") as f:
        f.write(json.dumps({"kind": "sign_photos", "base": a.base, "revision": a.revision, "adapter": str(a.adapter or ""),
                            "adapter_sha256": tl.sha256(a.adapter / "adapter_model.safetensors") if a.adapter else None,
                            "rows": a.rows, "prompt_sha256": tl.sha256(a.data / "prompt.txt")}) + "\n")
        for n, r in enumerate(rows, 1):
            f.write(json.dumps({"id": r["id"], "reply": generate(proc, model, prompt, photo(a.data, r), a.max_new)}, ensure_ascii=False) + "\n")
            f.flush()
            if n % 10 == 0 or n == len(rows):
                print(f"{n}/{len(rows)} photos, {time.time() - t0:.0f}s", flush=True)
    part.rename(a.out)


def check(a: argparse.Namespace) -> bool:
    """The loss with the right picture and with a grey one. They must differ, or the picture is ignored."""
    import torch

    proc, model = load_model(a)
    model.eval()
    prompt, row = (a.data / "prompt.txt").read_text(encoding="utf-8"), read(a.data, a.rows)[0]
    im = photo(a.data, row)
    with torch.no_grad():
        right, grey = (reply_loss(model, encode(proc, prompt, [row], [p], model.device)).item()
                       for p in (im, Image.new("RGB", im.size, (128, 128, 128))))
    ok = math.isfinite(right) and abs(right - grey) > 1e-4
    print(f"loss with the photo {right:.4f}, with a grey picture {grey:.4f}: {'the picture is used' if ok else 'STOP, the picture is ignored'}")
    return ok


def train(a: argparse.Namespace) -> None:
    import peft
    import torch
    import transformers
    from peft import LoraConfig, get_peft_model

    if any(a.out.glob("adapter*")):
        raise SystemExit(f"{a.out} already holds adapters: give another --out")
    a.out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(a.seed)
    proc, model = load_model(a)
    prompt, rows = (a.data / "prompt.txt").read_text(encoding="utf-8"), read(a.data, a.rows)
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    model = get_peft_model(model, LoraConfig(r=a.rank, lora_alpha=a.rank, lora_dropout=0.0, bias="none",
                                             target_modules=language_targets(model), task_type="CAUSAL_LM"))
    names = [n for n, p in model.named_parameters() if p.requires_grad]
    if any(s in n.split(".") for n in names for s in SKIP):
        raise SystemExit("the picture part would be trained")
    model.print_trainable_parameters()
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0)
    per_epoch = math.ceil(math.ceil(len(rows) / a.batch) / a.accumulate)
    steps, warm = per_epoch * a.epochs, max(1, per_epoch * a.epochs // 20)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else max(0.0, (steps - s) / max(1, steps - warm)))
    rng, t0, losses, step, epochs = random.Random(a.seed), time.time(), [], 0, []
    gpu = torch.cuda.is_available()

    def record() -> None:
        minutes = (time.time() - t0) / 60
        (a.out / "run.json").write_text(json.dumps({
            "args": {k: str(v) for k, v in vars(a).items()}, "steps": step, "steps_planned": steps, "minutes": round(minutes, 1),
            "seconds_per_photo": round(minutes * 60 / max(1, step * a.batch * a.accumulate), 2),
            "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 2**30, 1) if gpu else None,
            "gpu": torch.cuda.get_device_name(0) if gpu else None, "photos": len(rows), "epochs": epochs, "losses": losses,
            "rows_sha256": {n: tl.sha256(a.data / n) for n in a.rows}, "prompt_sha256": tl.sha256(a.data / "prompt.txt"),
            "torch": torch.__version__, "transformers": transformers.__version__, "peft": peft.__version__,
            "flash_linear_attention": tl.version("flash-linear-attention")}, indent=1), encoding="utf-8")

    model.train()
    for epoch in range(a.epochs):
        todo = list(tl.batches(rows, a.batch, rng))
        for i in range(0, len(todo), a.accumulate):
            if a.max_steps and step >= a.max_steps:
                break
            group, total = todo[i:i + a.accumulate], 0.0
            for b in group:
                loss = reply_loss(model, encode(proc, prompt, b, [photo(a.data, r) for r in b], model.device)) / len(group)
                loss.backward()
                total += loss.item()
            if not math.isfinite(total):
                raise SystemExit(f"the loss is {total} at step {step + 1}: stop here")
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            losses.append(round(total, 4))
            if step <= 3 or step % 10 == 0 or step == steps:
                left = (steps - step) * (time.time() - t0) / step / 60
                print(f"epoch {epoch + 1} step {step}/{steps} loss {total:.4f} {time.time() - t0:.0f}s, about {left:.0f} min left", flush=True)
        else:                                          # a full epoch, not one cut short by --max-steps
            name = f"adapter_epoch{epoch + 1}"
            model.save_pretrained(a.out / name)
            epochs.append({"epoch": epoch + 1, "adapter": name, "step": step,
                           "mean_loss": round(sum(losses[-per_epoch:]) / per_epoch, 4)})
            print(f"saved {a.out / name}", flush=True)
        record()
        if a.max_steps and step >= a.max_steps:
            break


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for cmd in ("train", "answer", "check"):
        x = sub.add_parser(cmd)
        x.add_argument("--data", type=Path, required=True)
        x.add_argument("--rows", nargs="+", required=True)
        x.add_argument("--base", default=tl.BASE)
        x.add_argument("--revision", default=tl.REVISION)
        if cmd != "check":
            x.add_argument("--out", type=Path, required=True)
        if cmd == "answer":
            x.add_argument("--adapter", type=Path)
            x.add_argument("--max-new", type=int, default=1024)
        if cmd == "train":
            x.add_argument("--epochs", type=int, required=True)
            x.add_argument("--batch", type=int, default=2)
            x.add_argument("--accumulate", type=int, default=4)
            x.add_argument("--lr", type=float, default=1e-4)
            x.add_argument("--rank", type=int, default=16)
            x.add_argument("--max-steps", type=int, help="2 is enough to see that training on photos works")
            x.add_argument("--seed", type=int, default=3407)
    a = ap.parse_args(argv)
    if a.cmd == "check":
        raise SystemExit(0 if check(a) else 1)
    {"train": train, "answer": answer}[a.cmd](a)


if __name__ == "__main__":
    main()
