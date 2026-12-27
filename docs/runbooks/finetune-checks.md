# Checks before fine-tuning (tests 2 to 5)

Goal: decide **which** model to fine-tune before spending time on it. The committee requires at least one fine-tuned model in the pipeline, reported at the resit on 2027-01-20. Test 1 (asking the committee whether a fine-tuned parser counts) needs no script.

Everything runs on local models. **No Claude call, no private data,** and only synthetic questions are trained on. GPU rental is the only cost: the owner approves the hours first.

| Test | Question | Data |
|---|---|---|
| 2 | How well does the untuned 9B parse, next to the 27B, with three prompt sizes? | 83 reviewed gold programs (47 public_dev, 36 train) |
| 3 | Does better parsing change the answers? | train_dev (87), System A's stored scenes, rules only |
| 4 | How well does the untuned 9B read signs, next to the 27B? | set T: 36 hand-checked train photos |
| 5 | Can we train a LoRA, convert it and serve it? | 599 synthetic questions, 57 held out |

Prompt sizes: `full` is today's v18 prompt (55,000 characters), `short` is brief rules plus the sign catalog (18,000), `mini` is brief rules only (2,000). A fine-tuned parser would use `mini` or `short`.

## Before renting (Mac, free)

```bash
.venv/bin/python -m pytest -q tests/test_finetune_checks.py
```
```bash
.venv/bin/python -m eval.finetune.trial_data
```
```bash
.venv/bin/python -m eval.finetune.checks dev-score
```
The last one must print 69 decided for the stored 27B programs and 74 for Claude's: the known figures.

**Write down the decision rules (end of this page) before the first result.**

## On the GPU

RTX 5090 (32 GB), CUDA PyTorch template, 100 GB disk. `docs/runbooks/local-llm.md` has the details.

1. **llama.cpp,** at the commit of the earlier runs:
   ```bash
   git clone https://github.com/ggml-org/llama.cpp.git /workspace/llama.cpp && cd /workspace/llama.cpp && git checkout 441d045 && cmake -B build -DGGML_CUDA=ON -DCMAKE_BUILD_TYPE=Release && cmake --build build --config Release --target llama-server -j 8
   ```
2. **Weights.** Check each sha256 against `docs/status.md`:
   ```bash
   hf download gguf/Qwen3.5-9B-GGUF qwen3.5-9b-Q4_K_M.gguf mmproj-qwen3.5-9b-F16.gguf --local-dir /workspace/models/9b
   ```
   ```bash
   hf download unsloth/Qwen3.5-27B-GGUF Qwen3.5-27B-Q4_K_M.gguf mmproj-F16.gguf --local-dir /workspace/models/27b
   ```
3. **Serve the 9B** (one model at a time; both don't fit):
   ```bash
   /workspace/llama.cpp/build/bin/llama-server --model /workspace/models/9b/qwen3.5-9b-Q4_K_M.gguf --mmproj /workspace/models/9b/mmproj-qwen3.5-9b-F16.gguf --alias qwen3.5-9b-q4_k_m --host 127.0.0.1 --port 18080 --n-gpu-layers 99 --flash-attn on --jinja --reasoning off --parallel 3 --ctx-size 98304
   ```
4. **Tunnel from the Mac:**
   ```bash
   ssh -N -T -i ~/.ssh/vast_gpu_ed25519 -p <port> -L 18080:127.0.0.1:18080 root@<host>
   ```

## Tests 2 to 4 (from the Mac)

Try each command once with `--limit 3` first. A limited run is marked and never scored.

```bash
for P in full short mini; do .venv/bin/python -m eval.finetune.checks parse --model qwen3.5-9b-q4_k_m --prompt $P; done
```
```bash
for P in full short mini; do .venv/bin/python -m eval.finetune.checks dev-parse --model qwen3.5-9b-q4_k_m --prompt $P; done
```
```bash
.venv/bin/python -m eval.finetune.checks signs --model qwen3.5-9b-q4_k_m
```

Stop the 9B and serve the 27B on the same port (`/workspace/models/27b/`, alias `qwen3.5-27b-q4_k_m`, other flags unchanged). Its train_dev programs are already stored, so it needs only:
```bash
.venv/bin/python -m eval.finetune.checks parse --model qwen3.5-27b-q4_k_m --prompt full
```
```bash
.venv/bin/python -m eval.finetune.checks signs --model qwen3.5-27b-q4_k_m
```

Score (no GPU needed). Runs are in `eval/runs/finetune/` (gitignored):
```bash
.venv/bin/python -m eval.finetune.checks parse-score eval/runs/finetune/parse_*.jsonl
```
```bash
.venv/bin/python -m eval.finetune.checks dev-score eval/runs/finetune/dev-parse_*.jsonl
```
```bash
.venv/bin/python -m eval.finetune.checks signs-score eval/runs/finetune/signs_*.jsonl
```
Leave the `--limit` files out: the score commands stop on them, so delete or move them first.

**Reading the scores**
- **Parsing:** gold v3 (2026-12-27) follows the parser rules v18 and is locked. Claude's stored v18 parses score 91.5% on its public_dev half. Read the "wrong" questions before calling them errors.
- **Effect on answers:** an answer System A also gave keeps its grade. New answers are ungraded, so the overall score is a range until the owner grades them.
- **Signs:** the stored Claude rows are Haiku 5.5, single pass, the same prompt. They used the low-confidence re-run where it applied; the local runs don't.

## Stop: is there room to improve? (owner, 2026-12-27)

Score tests 2 to 4 before anything is trained. Test 5 runs only for a part that has room:

| Part | Room to improve when |
|---|---|
| **Parsing** | the 9B is at least 10 points behind the 27B with `full`, **or** it is close with `full` and at least 10 points worse with `short` or `mini` |
| **Perception** | the 9B's sign recall or code F1 is at least 10 points behind the 27B's |

- **Then check that it matters for answers:** in test 3 the 9B's programs should decide clearly fewer questions than the 27B's 69 of 87. If they don't, a better parser is a cost and speed result, not an accuracy one.
- **Both have room:** take the one with the larger gap. The trial below is for the parser; perception needs its own trial with photos, which isn't written yet.
- **Neither has room:** don't run test 5 on the 9B. Repeat tests 2 to 4 with a smaller base model, or look at the embeddings.

## Test 5 (on the GPU, only after the stop above)

A new instance needs only steps 1, 3 and 4 of "On the GPU" and the 9B's weights from step 2; the 27B isn't used here. The base model for training (`Qwen/Qwen3.5-9B`, about 20 GB) downloads by itself on the first training run.

1. **Stop every server** (training needs the memory: Unsloth lists 22 GB for a bf16 LoRA on the 9B) and copy the files from the Mac:
   ```bash
   scp -C -i ~/.ssh/vast_gpu_ed25519 -P <port> eval/finetune/train_lora.py eval/runs/finetune/trial/train.jsonl eval/runs/finetune/trial/heldout.jsonl root@<host>:/workspace/
   ```
2. **Install,** in a new environment that sees the template's torch:
   ```bash
   python -m venv --system-site-packages /workspace/ft && /workspace/ft/bin/pip install transformers==5.27.1 peft==0.22.0 accelerate safetensors sentencepiece && /workspace/ft/bin/pip install /workspace/llama.cpp/gguf-py
   ```
3. **Two training steps first,** to prove conversion before the real trial:
   ```bash
   cd /workspace && ft/bin/python train_lora.py --train train.jsonl --heldout heldout.jsonl --out trial_quick --max-steps 2
   ```
   ```bash
   cd /workspace && ft/bin/python llama.cpp/convert_lora_to_gguf.py trial_quick/adapter --base-model-id Qwen/Qwen3.5-9B --outtype f16 --outfile trial_quick/adapter.gguf
   ```
   Start the 9B server as above plus `--lora /workspace/trial_quick/adapter.gguf`. It must load without an error. Then stop it. (With `--max-steps` only `adapter/` is written; a full run also writes `adapter_epoch1/`, `adapter_epoch2/`, ...)
4. **The trial:** the same three commands with `--out trial`, without `--max-steps`, then serve with `--lora /workspace/trial/adapter.gguf`.
5. **Check it from the Mac:**
   ```bash
   scp -i ~/.ssh/vast_gpu_ed25519 -P <port> root@<host>:/workspace/trial/hf_predictions.jsonl root@<host>:/workspace/trial/run.json eval/runs/finetune/trial/
   ```
   ```bash
   .venv/bin/python -m eval.finetune.checks lora --model qwen3.5-9b-q4_k_m --hf eval/runs/finetune/trial/hf_predictions.jsonl
   ```
   It passes when the adapter answers at least 20% more of the held-out questions than the plain model, and the served model agrees with the trained one on at least 80%.
6. **Destroy the instance.** The trial adapter is a test, never a result: its data is too uniform to train the real parser.

**If test 5 fails**
- **Out of memory:** add `--batch 1 --accumulate 8`.
- **The converter refuses the adapter:** try the newest llama.cpp for the conversion and the server.
- **It loads but disagrees with the trainer:** merge the LoRA into the bf16 model, convert that to GGUF and quantize it, and serve it with no `--lora`.
- **Still failing after 1–2 days:** change the base model or the serving tool, or fine-tune the embeddings.

## The real training (only after test 5 passes)

One run per learning rate, 3 epochs each. The trainer refuses an `--out` folder that already holds adapters.

1. **Copy the data and train:**
   ```bash
   scp -C -i ~/.ssh/vast_gpu_ed25519 -P <port> eval/finetune/train_lora.py eval/runs/finetune/data/train.jsonl eval/runs/finetune/data/heldout_chat.jsonl root@<host>:/workspace/
   ```
   ```bash
   cd /workspace && ft/bin/python train_lora.py --train train.jsonl --heldout heldout_chat.jsonl --out run1 --lr 2e-4
   ```
2. **Convert every epoch** (same for `run2`):
   ```bash
   cd /workspace && for E in 1 2 3; do ft/bin/python llama.cpp/convert_lora_to_gguf.py run1/adapter_epoch$E --base-model-id Qwen/Qwen3.5-9B --outtype f16 --outfile run1/epoch$E.gguf; done
   ```
3. **Serve the 9B with all of them,** separated by commas: the 9B command above plus `--lora /workspace/run1/epoch1.gguf,/workspace/run1/epoch2.gguf,/workspace/run1/epoch3.gguf` (and `run2`'s).
4. **Score them on `parser_dev`** from the Mac. The command switches on one adapter at a time and prints one table; `--untuned` adds the 9B without an adapter:
   ```bash
   .venv/bin/python -m eval.finetune.checks choose --model qwen3.5-9b-q4_k_m --untuned
   ```
   **Rule, fixed before the first result:** the most questions right wins; on a tie, fewer epochs, then the lower learning rate. One question is 1.7 points on 60, so small gaps are chance: this picks a model, it isn't a result to report.
5. **The final model, once.** Serve the 9B with the chosen adapter only. Both commands refuse a second run, and refuse any adapter without `--final`:
   ```bash
   .venv/bin/python -m eval.finetune.checks parse --model qwen3.5-9b-q4_k_m --prompt mini --final
   ```
   ```bash
   .venv/bin/python -m eval.finetune.checks dev-parse --model qwen3.5-9b-q4_k_m --prompt mini --final
   ```
6. **Keep the records:** copy each `run.json` (settings, data hash, versions, losses) and the chosen adapter to private storage before destroying the instance.

## Results (2026-12-27, gold v3)

| | 9B | 27B |
|---|---|---|
| Parsing, `full` | 63.9% | 73.5% |
| Parsing, `short` | 12.0% | 32.5% |
| Parsing, `mini` | 13.3% | not run |
| train_dev decided, `full` | 69/87 | 69/87 (stored) |
| Sign recall / code F1 | 65.8% / 45.2% | 80.0% / 67.3% |

- **First scored with gold v2** (39.8% and 55.4% with `full`), then once with v3.
- **Parser chosen by the owner,** for the same accuracy with a shorter prompt: the 9B is 9.6 points behind with `full` and loses 50.6 without it. Perception had the larger gap but too few photos (`docs/plans/finetune-parser.md`).
- **Slow uploads:** the Mac reached this machine at 40 KB/s, so repeated request parts were sent once through a small relay that rebuilt each request and checked its hash.

## Decision rules (fix them before the first result)

| Result | Choice |
|---|---|
| 9B at least 10 points behind the 27B on parsing (`full`) | **Parser**, for accuracy |
| 9B close with `full`, much worse with `short` or `mini` | **Parser**, for the same accuracy with a shorter prompt |
| 9B close with every prompt, far behind on sign reading | **Vision** |
| 9B close on everything | **Parser**, with a smaller base model |
| Test 5 fails and can't be fixed in 1–2 days | Another base model or serving tool, or the **embeddings** |

One question is about 1.2 points on 83, so gaps under 10 points can be chance.

## Rules for the real training later

- Never train on the 83 gold questions, train_dev, or the validation set. If vision is chosen, set T stays out of training too.
- Keep the untuned 9B's runs: they are the "before" row.
- Don't train on Claude's parses until Anthropic's terms on using outputs for training have been checked.

## Not verified yet

- `train_lora.py` has not run on a GPU or with the real model. Its training loop, per-epoch saving and records are tested with a tiny stand-in model on the Mac. Step 3 is its first real run.
- Commit 441d045's converter has the Qwen3.5 and LoRA code (read on 2026-12-27), but no adapter has been converted with it yet.
