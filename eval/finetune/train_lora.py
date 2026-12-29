"""A small LoRA run on Qwen3.5-9B, on the GPU machine (test 5, docs/runbooks/finetune-checks.md).

    python train_lora.py --train train.jsonl --heldout heldout.jsonl --out /workspace/trial

Standalone: it needs only the two data files (synthetic, no dataset content), torch, transformers
v5, peft and accelerate. It writes:

- `adapter_epoch1/`, `adapter_epoch2/`, ...: the adapter after each full epoch, to choose between
  on parser_dev (`checks.py choose`), and `adapter/`, the last one;
- `run.json`: settings, the data's sha256, versions, losses. Rewritten after every epoch, so a run
  that stops early still has its record;
- `hf_predictions.jsonl`: the last adapter's own answers to the held-out questions, compared later
  with the served model.

- bf16, not 4-bit: Unsloth's guide advises against QLoRA for Qwen3.5.
- LoRA on the ordinary attention and MLP layers only. Qwen3.5's linear-attention layers are
  reordered when converted to GGUF, so the trial leaves them alone.
- Only the reply is learned (the prompt's tokens are masked), with thinking off, as it is served.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import math
import random
import time
from pathlib import Path

BASE = "Qwen/Qwen3.5-9B"
REVISION = "c202236235762e1c871ad0ccb60c8ee5ba337b9a"        # pinned 2026-12-27
TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def load(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def prompt_text(tok, messages: list[dict]) -> str:
    return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)


def encode(tok, messages: list[dict], max_len: int) -> dict[str, list[int]]:
    """Prompt and reply as token ids; the prompt's labels are -100, so only the reply is learned."""
    prompt = tok(prompt_text(tok, messages[:-1]), add_special_tokens=False)["input_ids"]
    reply = tok(messages[-1]["content"] + "<|im_end|>\n", add_special_tokens=False)["input_ids"]
    if len(prompt) + len(reply) > max_len:
        raise ValueError(f"an example has {len(prompt) + len(reply)} tokens, over --max-len {max_len}")
    return {"input_ids": prompt + reply, "labels": [-100] * len(prompt) + reply}


def batches(rows: list[dict], size: int, rng: random.Random):
    order = list(range(len(rows)))
    rng.shuffle(order)
    for i in range(0, len(order), size):
        yield [rows[j] for j in order[i:i + size]]


def collate(batch: list[dict], pad: int, device):
    import torch

    n = max(len(b["input_ids"]) for b in batch)
    fill = lambda xs, v: xs + [v] * (n - len(xs))      # noqa: E731
    return {"input_ids": torch.tensor([fill(b["input_ids"], pad) for b in batch], device=device),
            "attention_mask": torch.tensor([fill([1] * len(b["input_ids"]), 0) for b in batch], device=device),
            "labels": torch.tensor([fill(b["labels"], -100) for b in batch], device=device)}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def version(package: str) -> str | None:
    try:
        return importlib.metadata.version(package)
    except importlib.metadata.PackageNotFoundError:
        return None


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--train", type=Path, required=True)
    ap.add_argument("--heldout", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--base", default=BASE)
    ap.add_argument("--revision", default=REVISION)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--accumulate", type=int, default=4)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--max-len", type=int, default=2048)
    ap.add_argument("--max-steps", type=int, help="stop early: 2 is enough to try the conversion and serving")
    ap.add_argument("--seed", type=int, default=3407)
    a = ap.parse_args()

    import peft
    import torch
    import transformers
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if version("flash-linear-attention") is None:
        print("WARNING: flash-linear-attention is not installed: a step takes about 48 s instead of 2 s", flush=True)
    torch.manual_seed(a.seed)
    if any(a.out.glob("adapter*")):
        raise SystemExit(f"{a.out} already holds adapters: give another --out")
    a.out.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(a.base, revision=a.revision)
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    train = [encode(tok, r["messages"], a.max_len) for r in load(a.train)]
    held = load(a.heldout)
    print(f"{len(train)} training examples, longest {max(len(x['input_ids']) for x in train)} tokens")

    # AutoModelForCausalLM loads the language model alone, without the vision part
    model = AutoModelForCausalLM.from_pretrained(a.base, revision=a.revision, dtype=torch.bfloat16, device_map={"": 0})
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    model = get_peft_model(model, LoraConfig(r=a.rank, lora_alpha=a.rank, lora_dropout=0.0, bias="none",
                                             target_modules=TARGETS, task_type="CAUSAL_LM"))
    model.print_trainable_parameters()
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0)
    per_epoch = math.ceil(math.ceil(len(train) / a.batch) / a.accumulate)
    steps, warm = per_epoch * a.epochs, max(1, per_epoch * a.epochs // 20)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else max(0.0, (steps - s) / max(1, steps - warm)))

    rng, t0, losses, step, epochs = random.Random(a.seed), time.time(), [], 0, []

    def record() -> dict:
        x = {"args": {k: str(v) for k, v in vars(a).items()}, "targets": TARGETS, "steps": step, "steps_planned": steps,
             "minutes": round((time.time() - t0) / 60, 1), "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 2**30, 1),
             "first_loss": losses[0], "last_loss": losses[-1], "epochs": epochs, "losses": losses,
             "train_sha256": sha256(a.train), "heldout_sha256": sha256(a.heldout), "train_examples": len(train),
             "gpu": torch.cuda.get_device_name(0), "torch": torch.__version__,
             "transformers": transformers.__version__, "peft": peft.__version__,
             "flash_linear_attention": version("flash-linear-attention")}
        (a.out / "run.json").write_text(json.dumps(x, indent=1), encoding="utf-8")
        return x

    model.train()
    for epoch in range(a.epochs):
        if a.max_steps and step >= a.max_steps:
            break
        todo = list(batches(train, a.batch, rng))
        for i in range(0, len(todo), a.accumulate):
            if a.max_steps and step >= a.max_steps:
                break
            group, total = todo[i:i + a.accumulate], 0.0
            for b in group:
                loss = model(**collate(b, pad, model.device)).loss / len(group)
                loss.backward()
                total += loss.item()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            losses.append(round(total, 4))
            if not math.isfinite(total):
                raise SystemExit(f"the loss is {total} at step {step}: stop here")
            if step % 10 == 0 or step == steps:
                print(f"epoch {epoch + 1} step {step}/{steps} loss {total:.4f} {time.time() - t0:.0f}s", flush=True)
        else:                                          # a full epoch, not one cut short by --max-steps
            name = f"adapter_epoch{epoch + 1}"
            model.save_pretrained(a.out / name)
            epochs.append({"epoch": epoch + 1, "adapter": name, "step": step,
                           "mean_loss": round(sum(losses[-per_epoch:]) / per_epoch, 4)})
            record()
            print(f"saved {a.out / name}", flush=True)
    model.save_pretrained(a.out / "adapter")
    done = record()

    model.eval()
    model.gradient_checkpointing_disable()
    model.config.use_cache = True
    end = tok.convert_tokens_to_ids("<|im_end|>")
    with torch.no_grad(), open(a.out / "hf_predictions.jsonl", "w", encoding="utf-8") as f:
        for r in held:
            x = tok(prompt_text(tok, r["messages"][:-1]), add_special_tokens=False, return_tensors="pt").to(model.device)
            y = model.generate(**x, max_new_tokens=512, do_sample=False, eos_token_id=end, pad_token_id=pad)
            reply = tok.decode(y[0, x["input_ids"].shape[1]:], skip_special_tokens=True).strip()
            f.write(json.dumps({"id": r["id"], "reply": reply}, ensure_ascii=False) + "\n")
    print(f"done: {done['minutes']} min of training, peak {done['peak_vram_gb']} GB, loss {losses[0]} -> {losses[-1]} -> {a.out}")


if __name__ == "__main__":
    main()
