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
   python -m venv --system-site-packages /workspace/ft && /workspace/ft/bin/pip install transformers==5.27.1 peft==0.22.0 flash-linear-attention==0.6.2 accelerate safetensors sentencepiece && /workspace/ft/bin/pip install /workspace/llama.cpp/gguf-py
   ```
   `flash-linear-attention` matters: without it Qwen3.5's linear-attention layers use a slow PyTorch version (48 s a step instead of about 2 s).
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
   cd /workspace && ft/bin/python train_lora.py --train train.jsonl --heldout held60.jsonl --out run1 --lr 2e-4
   ```
   Then the same with `--out run2 --lr 1e-4`. `held60.jsonl` is every tenth held-out question (`awk 'NR%10==1' heldout_chat.jsonl > held60.jsonl`): enough to compare the trained and served models, without an extra half hour of slow answers per run.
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
5. **The final model, once** (setup: "The final test session" below). Serve the 9B with the chosen adapter only. Both commands refuse a second run, any adapter without `--final`, and any model but the one in `eval/finetune/final_model.json`:
   ```bash
   .venv/bin/python -m eval.finetune.checks parse --model qwen3.5-9b-q4_k_m --prompt mini --final
   ```
   ```bash
   .venv/bin/python -m eval.finetune.checks dev-parse --model qwen3.5-9b-q4_k_m --prompt mini --final
   ```
6. **Keep the records:** copy each `run.json` (settings, data hash, versions, losses) and the chosen adapter to private storage before destroying the instance.

## The final test session (short: no training, no 27B)

Commit first, so the run's record names the exact code. Then a new RTX 5090 (the same GPU type as the runs it's compared with):

1. **Set up** llama.cpp (step 1 of "On the GPU") and the 9B's weights only. Copy the approved adapter:
   ```bash
   ssh -i ~/.ssh/vast_gpu_ed25519 -p <port> root@<host> mkdir -p /workspace/round2_b
   ```
   ```bash
   scp -i ~/.ssh/vast_gpu_ed25519 -P <port> eval/runs/finetune/round2_b/epoch3.gguf root@<host>:/workspace/round2_b/
   ```
2. **Check both hashes** on the machine against `eval/finetune/final_model.json`:
   ```bash
   sha256sum /workspace/round2_b/epoch3.gguf /workspace/models/9b/qwen3.5-9b-Q4_K_M.gguf
   ```
3. **Serve the 9B** (the command above without `--mmproj`) plus `--lora /workspace/round2_b/epoch3.gguf`, and open the tunnel.
4. **Prove the setup on made-up questions first.** It must pass, near the 64 of 69 of 2026-12-27:
   ```bash
   .venv/bin/python -m eval.finetune.checks lora --model qwen3.5-9b-q4_k_m --heldout eval/runs/finetune/data/held60.jsonl --hf eval/runs/finetune/round2_b/hf_predictions.jsonl
   ```
   It switches the adapter off and on, and leaves it on.
5. **Run the two final commands** (step 5 above). If the server dies partway, nothing is saved or shown, so the run may be started again; once a file is written, it's final.
6. **Score, then compare** with the stored 9B and 27B runs: `parse-score` and `dev-score` as in "Tests 2 to 4". New train_dev answers go to the owner for blind grading, mixed with the 27B's.
7. **Destroy the machine** after checking that both `*_final_*` files are on the Mac.

## The full self-hosted run with the fine-tuned parser (`system_b_ft`)

The first measurement of the whole self-hosted system with the tuned parser: the 27B reads the photo, the tuned 9B parses, the rules decide, the 27B writes. It runs on train_dev only, needs the owner's go-ahead for the GPU, and makes no Claude call. The private test is not touched.

Before renting: the run refuses a git tree with uncommitted changes, so commit or set aside everything first.

1. **Set up** llama.cpp and the 9B with the adapter, and check both hashes, as in steps 1 and 2 above. Also download the 27B and its mmproj ("On the GPU").
2. **Serve the 27B on port 18080** (about 24 GB with these settings, the ones the stored runs used):
   ```bash
   /workspace/llama.cpp/build/bin/llama-server --model /workspace/models/27b/Qwen3.5-27B-Q4_K_M.gguf --mmproj /workspace/models/27b/mmproj-F16.gguf --alias qwen3.5-27b-q4_k_m --host 127.0.0.1 --port 18080 --n-gpu-layers 99 --flash-attn on --jinja --reasoning off --parallel 3 --ctx-size 98304
   ```
3. **Serve the 9B on port 18081**, without a vision part and with a small context (8,192 tokens for each of 3 questions at once). The alias must be exactly this one: the profile refuses a server that lists another.
   ```bash
   /workspace/llama.cpp/build/bin/llama-server --model /workspace/models/9b/qwen3.5-9b-Q4_K_M.gguf --lora /workspace/round2_b/epoch3.gguf --alias qwen3.5-9b-parser-ft --host 127.0.0.1 --port 18081 --n-gpu-layers 99 --flash-attn on --jinja --reasoning off --parallel 3 --ctx-size 24576
   ```
   The alias is only a label. The adapter's sha256 and the `--lora` flag are what prove it's the tuned model.
4. **Memory check** with both loaded, and again during step 6. Write down both figures:
   ```bash
   nvidia-smi --query-gpu=memory.used,memory.total --format=csv
   ```
   If they don't fit, serve one at a time (below).
5. **Open a tunnel** to both ports and set, on the Mac, in the same terminal as step 6 (with no other `VQA_LOCAL_*` set):
   ```bash
   export VQA_LOCAL_BASE_URL=http://127.0.0.1:18080/v1 VQA_LOCAL_MODEL=qwen3.5-27b-q4_k_m VQA_LOCAL_PARSER_BASE_URL=http://127.0.0.1:18081/v1
   ```
6. **Run both systems** on the same code. B-Qwen uses the 27B's stored programs. Both reuse the 27B's stored readings of the photos (`cache/scenes/system_b_dev`), so the parser is what differs:
   ```bash
   .venv/bin/python eval/compare_perception.py run --system system_b_ft
   ```
   ```bash
   .venv/bin/python eval/compare_perception.py run --system system_b_qwen
   ```
7. **Compare**, then destroy the machine once both files are on the Mac:
   ```bash
   .venv/bin/python eval/compare_perception.py agree --runs eval/runs/perception/system_b_ft_<id>.jsonl eval/runs/perception/system_b_qwen_<id>.jsonl
   ```

**If both models don't fit:** serve only the 9B and parse to a file, stop it, then serve only the 27B and run from that file. The answers are made the same way:
```bash
.venv/bin/python eval/compare_perception.py parse --system system_b_ft --programs eval/runs/perception/programs_ft.jsonl
```
```bash
.venv/bin/python eval/compare_perception.py run --system system_b_ft --programs eval/runs/perception/programs_ft.jsonl
```

- **Not a second final test.** The model stays as approved and nothing is chosen from this run. Its programs should match the final run's on the 87 questions; report any that don't.
- **Grading** (Mac, no GPU, no API). Chosen by the owner before the run (2026-12-28: "ChatGPT grade first, then I will regrade"). Every decided answer of both systems is graded; an answer both gave is one row, and no system is named:
  1. Make the messages for ChatGPT, 50 rows each:
     ```bash
     .venv/bin/python -m eval.finetune.grade_answers sheet --runs eval/runs/perception/system_b_ft_<id>.jsonl eval/runs/perception/system_b_qwen_<id>.jsonl
     ```
  2. The owner sends each `chatgpt_<n>.md` in a new chat and saves all the reply lines in one file. Then make the owner's page, which shows ChatGPT's grade on each row with nothing chosen:
     ```bash
     .venv/bin/python -m eval.finetune.grade_answers regrade chatgpt.txt --runs eval/runs/perception/system_b_ft_<id>.jsonl eval/runs/perception/system_b_qwen_<id>.jsonl
     ```
  3. The owner grades every row; save the page's line and score it:
     ```bash
     .venv/bin/python -m eval.finetune.grade_answers score grades.txt --runs eval/runs/perception/system_b_ft_<id>.jsonl eval/runs/perception/system_b_qwen_<id>.jsonl
     ```
  The owner's grades are the result. ChatGPT's scores and the number of changed grades are printed too. Two runs from different commits or models are refused. Everything stays in `eval/runs/finetune/grading_full/` (gitignored).
- **Say it as it was done:** the owner graded without system names, but after seeing ChatGPT's grade, so it isn't an independent second grading.
- **B-Qwen's older train_dev grades** (ChatGPT's) aren't used, so both systems have the same graders.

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

## Result of test 5 (2026-12-27): passed

RTX 5090, torch 2.14.1+cu130, transformers 5.27.1, peft 0.22.0, flash-linear-attention 0.6.2, llama.cpp `441d045`.

| Check | Result | Needed |
|---|---|---|
| Held-out questions right, adapter off and on | 5/57 and 53/57 | at least 20% of the questions more |
| Served model gives the same program as the trained one | 54/57 | at least 80% |

- **Training:** 225 steps in 6.6 minutes, peak 21.2 GB, loss 1.71 to 0.0002. The 9B with one adapter takes 9.1 GB when served.
- **Three adapters on one server** load and switch one at a time with `checks.py choose` (tried with `--limit 3`, not scored).
- **What went wrong in the 4 questions where an answer was wrong or differed:** three "Từ … tới … lúc nào … cũng bị cấm" questions became `all_of` or `choose`, and one sign key was misspelled (`chi_danh_dia_gioi`). With `mini` the model must know the keys by heart, so check sign keys first when reading `parser_dev` errors.
- These are the uniform trial questions: the scores say the tools work, not how good the parser will be.
- **Estimate for the real training:** 2,223 steps, about 65 minutes per learning rate, plus the held-out answers.

## Run 1 on `parser_dev` (2026-12-27; for choosing, not a result to report)

Learning rate 2e-4, 5,926 questions, 67 minutes, peak 21.5 GB. 60 real train questions:

| Parser | Prompt | Right |
|---|---|---|
| 9B, untuned | `mini` | 3/60 (5.0%) |
| Run 1, epoch 1 | `mini` | 19/60 (31.7%) |
| **Run 1, epochs 2 and 3** | `mini` | **24/60 (40.0%)** |
| Run 1, epoch 3 | `short` | 24/60 (40.0%) |
| 9B, untuned | `full` | 27/60 (45.0%) |

- **Made-up held-out questions (60 of the 594):** 59 right, and the served model gives the trained one's program on all 60. So training and serving work; the gap is between made-up and real questions.
- **The server's reply grammar is not the cause:** first replies without it score 23, with it 24.
- **Why it misses:** the training data lacks what real questions contain. It has no white background, no sign described by three features, no "dừng, đỗ" pair, almost no "chuyên chở" (6) or "có hình" (2), and only 8 out-of-scope reasons. On unseen wording the model also adds slots nobody asked for (`side`, `lane`, `road_divided`).
- **Run 2 (1e-4) was held back:** it would learn from the same data. Rule fixed before the scores: a data fault means fixing the data first.
- **Not measured:** the 27B on `parser_dev`.

## Second round: ChatGPT drafts the real questions

The training data is widened after run 1 (`docs/plans/finetune-parser.md`, part 4): 6,861 made-up questions, plus 145 real train questions whose programs ChatGPT drafts and the owner corrects. Run 1's data is kept in `eval/runs/finetune/data/round1/`. No GPU is needed until the training.

1. **Files for ChatGPT** (local, `eval/runs/finetune/real/`): `rules.md` and three batches of 50. Each batch goes into a new chat with `rules.md` attached:
   ```bash
   .venv/bin/python -m eval.finetune.real_train ask
   ```
2. **Its replies,** saved as `reply_1.txt` to `reply_3.txt` in the same folder. Refused, missing and unsure programs come first in the sheet:
   ```bash
   .venv/bin/python -m eval.finetune.real_train read && .venv/bin/python -m eval.finetune.real_train sheet
   ```
3. **The owner** corrects wrong programs in `review.csv`, then marks every row `y`.
4. **Add them to the training data** (each three times), then train as in "The real training":
   ```bash
   .venv/bin/python -m eval.finetune.real_train import && .venv/bin/python -m eval.finetune.reword assemble
   ```

The first drafts matched 32 of the 36 programs already reviewed (2026-12-27). `real_train again` writes the flagged drafts to `again_1.txt` and `again_2.txt` for a second ChatGPT pass; save its replies as `fixed_1.txt` and `fixed_2.txt`, then run `read` and `sheet` again. The match rate after that pass is not a fair measure, because the pass was told where to look.

The 27B can draft them instead (`real_train draft`). Its `parser_dev` score, still unmeasured, needs `checks choose --model qwen3.5-27b-q4_k_m --untuned --prompt full` on any later GPU session.

### Second round, run 1 on `parser_dev` (2026-12-27; for choosing, not a result to report)

Learning rate 2e-4, 7,296 rows (6,861 made-up questions, 145 real ones three times each), 94 minutes, peak 22.4 GB, RTX 5090:

| Parser | Prompt | Right |
|---|---|---|
| 9B, untuned | `full` | 27/60 (45.0%) |
| 27B, untuned | `full` | 37/60 (61.7%) |
| Epoch 1 | `mini` | 37/60 (61.7%) |
| Epoch 2 | `mini` | 39/60 (65.0%) |
| **Epoch 3** | `mini` | **40/60 (66.7%)** |

- **Epoch 3 minus the 27B:** +5.0 points [-8.3, +18.3], so level with it, not shown to be better. Minus the untuned 9B with `full`: +21.7 [+8.3, +35.0].
- **Optimistic:** the new data was guided by errors on these same 60 questions.
- **Epoch 1 was scored first on the processor while training went on:** 35/60, against 37/60 on the GPU. Scores move by a question or two between machines.
- **Served against trained (epoch 3):** the same program on 66 of 69 held-out questions; 62 and 63 of 69 right.
- **Don't set `HF_HUB_OFFLINE`** for training: transformers fetches a kernel (`kernels-community/fla`) on its first run.

### Second round, run 2 on `parser_dev` (2026-12-27; for choosing, not a result to report)

Learning rate 1e-4, everything else as in run 1, 89 minutes:

| Parser | Prompt | Right |
|---|---|---|
| Epoch 1 | `mini` | 40/60 (66.7%) |
| Epoch 2 | `mini` | 39/60 (65.0%) |
| **Epoch 3** | `mini` | **44/60 (73.3%)** |

- **The choice rule picks run 2, epoch 3** (most questions right). **Approved by the owner on 2026-12-28 as the final model** (`eval/finetune/final_model.json`); the final run accepts no other.
- **Epoch 3 minus run 1's epoch 3:** +6.7 points [-3.3, +16.7]; minus the untuned 27B with `full`: +11.7 [-3.3, +26.7]. Neither gap is shown to be more than chance.
- **Optimistic twice over:** the data was guided by errors on these 60 questions, and this is the best of six versions scored on them.
- **Served against trained:** the same program on 61 of 69 held-out questions (the check asks for 80%); 64 and 61 of 69 right.
- **Files:** `eval/runs/finetune/round2_a/` and `round2_b/` (gitignored): every epoch's GGUF, epoch 3's original adapter, `run.json`, the log, and `round2_b/round2_versions.txt`. Hashes checked before the machine was destroyed.

### The final run (2026-12-28, once; the result to report)

The approved model (run 2, epoch 3) at commit `e80cb8d`, on a new RTX 5090. The setup check passed first (64 of 69 made-up questions, as on 2026-12-27).

| Parser | Prompt | Gold (83) | 95% range | train_dev decided (87) | New answers to grade |
|---|---|---|---|---|---|
| 9B, untuned | `mini` | 11 (13.3%) | 7.6-22.2% | 56 | 43 |
| 9B, untuned | `full` | 53 (63.9%) | 53.1-73.4% | 69 | 16 |
| 27B, untuned | `full` | 61 (73.5%) | 63.1-81.8% | 69 | 12 |
| **9B, fine-tuned** | `mini` | **66 (79.5%)** | 69.6-86.8% | **73** | 18 |

- **Two targets are met:** 57 or more of 83, and 69 or more of 87. No second version is needed (plan, part 6). The third, train_dev accuracy no lower than the 27B's, is missed by 2.9 points (below).
- **Paired differences on the gold:** +66.3 points [+56.6, +75.9] over the untuned 9B with the same prompt; +15.7 [+3.6, +27.7] over the untuned 9B with `full`; +6.0 [-4.8, +18.1] over the 27B, so level with it, not shown to be better.
- **Claude's stored parses** score 91.5% on the gold's 47 public_dev questions, where the fine-tuned 9B scores 78.7%.
- **Decided isn't correct:** see the graded answers below.
- **Runs:** `parse_final_qwen3.5-9b-q4_k_m_mini_65a1c3db0df3.jsonl` and `dev-parse_final_qwen3.5-9b-q4_k_m_mini_eca1936b86fe.jsonl` in `eval/runs/finetune/` (gitignored, read-only).

### Effect on answers: train_dev after the owner's grading (2026-12-28)

The rules on System A's stored scenes, worded by code, no fallback; only the parser differs. The owner graded the 36 new answers without parser names (`eval/finetune/grade_answers.py`); answers System A also gave keep their grade.

| Parser | Prompt | Decided | Right when decided | Overall accuracy |
|---|---|---|---|---|
| 9B, untuned | `full` | 69/87 | 56 (81.2%) | 64.4% |
| **9B, fine-tuned** | `mini` | 73/87 | 58 (79.5%) | **66.7%** |
| 27B, untuned | `full` | 69/87 | 60.5 (87.7%) | 69.5% |

- **Fine-tuned minus the untuned 9B with `full`:** +2.3 points [-6.3, +10.3]; **minus the 27B:** -2.9 [-10.3, +4.6]. Neither gap is shown to be more than chance.
- **The target "no lower than the 27B's" is missed** on the point estimate. The fine-tuned parser decides 4 more questions than either, but not more correctly.
- **Six grades were questioned before scoring** (rows 5, 11, 15, 17, 26, 30 seemed not to match the rubric); the owner kept them. With the rubric's reading of those rows the figures would be 62.6%, 64.4% and 67.8%: the same order.
- **Not the self-hosted system's accuracy:** the scenes are Claude's.

### The full self-hosted run (2026-12-28; graded by the owner)

Both systems at commit `b161ba9` on one RTX 5090, the 87 train_dev questions, no Claude call. The setup check passed first (64 of 69, as before).

| System | Decided by the rules | Right | Overall accuracy |
|---|---|---|---|
| B-Qwen with the fine-tuned 9B parser (`system_b_ft`) | 75/87 | 53 | 60.9% |
| B-Qwen, 27B parser (`system_b_qwen`) | 70/87 | 56 | 64.4% |

- **Only the parser differs:** the photo readings are the same on all 87 questions. The tuned system alone decides 7, B-Qwen alone decides 2.
- **Difference:** -3.4 points, 95% range -9.2 to +2.3. The tuned system is better on 2, worse on 5, the same on 80. No clear difference, but the plan's target (accuracy no lower than the 27B's) is not met.
- **Grading:** ChatGPT first, then the owner, who changed 14 of 93 grades (all 0.5s, to 1 or 0). With ChatGPT's grades: 59.2% and 62.1%.
- **The tuned parser answers when it should hold back:** of the 7 questions only it decided, 2 were right and 5 wrong; on 4 of those 5 the 27B said out of scope. It also chose a wrong valid program on 4 questions the 27B got right (`train_138`, `train_219`, `train_269`, `train_272`). Invalid programs explain none of the 5 it lost.
- **Memory:** both models fit on one 32 GB card. 23.8 GB with the 27B alone, 30.5 GB with both, 30.8 GB at the peak of the two runs.
- **Against the final test's programs:** 85 of 87 are the same. `train_418` was parsed differently this time; `train_462`'s program is not recorded, because its photo couldn't be read.
- **One unreadable photo:** the 27B's reading of `train_462`'s photo runs past the token limit, in both systems (about 4 minutes each) and also in December. It counts as not decided for both.
- **Time:** the tuned parser takes about 1.6 s a question through the tunnel, from about 540 prompt tokens. B-Qwen ran on stored programs, so the two systems' times per question can't be compared.
- **Runs:** `system_b_ft_fb762d3a8490.jsonl` and `system_b_qwen_052ae5b7a558.jsonl` in `eval/runs/perception/` (gitignored, read-only).

### The private runs (2026-12-28; graded by the owner)

`eval/e2e_private_ft.py`, one run per row, 146 questions, B-Qwen's stored photo readings, the 27B as writer, no Claude call. Only the parser differs.

| Parser | Run | Decided | Yes/No right (of 70) | Parser: ok / out of scope / invalid |
|---|---|---|---|---|
| Untuned 9B, full prompt | `private-untuned9b-ee4f67917002` | 101/146 | 35 (50.0%) | 133 / 8 / 5 |
| Fine-tuned 9B, short prompt | `private-ft-c810db73f0e9` | 102/146 | 27 (38.6%) | 126 / 10 / 10 |
| 27B, full prompt (B-Qwen, ablation run 1) | `ablation-qwen-7370e00c7c46` | 104/146 | 31 (44.3%) | 131 / 15 / 0 |

- **On Yes/No, the fine-tuned parser is behind the untuned one:** better on 4 questions, worse on 12 (exact sign test, p = 0.077). Against the 27B it is better on 7 and worse on 11 (p = 0.48).
- **Where the 12 were lost:** 5 had no valid program, 3 had a program the rules left undecided, and 4 were decided wrongly.
- **Grading** (`eval/finetune/grade_private.py`): one page of 44 rows, 27 new answers from both runs and 17 of B-Qwen's mixed in as a check. ChatGPT first, then the owner, who changed 11 of its grades. 39 answers of each new run kept their December grade. All 17 check rows got December's grade again.

Final result, the owner's grades, an undecided question counted as wrong (`private_ft_report_private-ft-c810db73f0e9.json`):

| Parser | Overall (146) | Yes/No (70) | Natural QA (76) |
|---|---|---|---|
| Untuned 9B, full prompt | 71.0 (48.6%) | 35 | 36.0 |
| Fine-tuned 9B, short prompt | 67.5 (46.2%) | 27 | 40.5 |
| 27B, full prompt (B-Qwen, run 1) | 72.0 (49.3%) | 31 | 41.0 |

| Difference | Points | 95% range | Better / worse / same |
|---|---|---|---|
| Fine-tuned minus untuned | -2.4 | -9.9 to +4.8 | 14 / 17 / 115 |
| Fine-tuned minus 27B | -3.1 | -10.3 to +4.1 | 12 / 17 / 117 |
| Untuned minus 27B | -0.7 | -7.5 to +5.8 | 12 / 14 / 120 |

- **No difference is clear:** every range includes zero. Fine-tuning didn't improve final accuracy on the private test, although it improved parsing on the gold set (66/83 against 53/83).
- Both results are reported whatever they are. Nothing is tuned or run again because of them.
- **Right or wrong only, for the thesis** (owner, 2026-12-28): the fine-tuned run's one half point was settled as right on its own page (`grade_private halves`, `score-halves`). The fine-tuned 9B then has 68 (46.6%), Natural QA 41; minus the 27B: -2.7 [-9.6, +4.1], 12 better, 16 worse, 118 the same. The table above keeps the first grades. The other rows' half points, if any, are not settled.

### Why the fine-tuned parser gives invalid programs (2026-12-28)

From the saved outputs of the final model on `parser_dev` (60) and train_dev (87). The private runs were not read for this. 5 of 147 programs were invalid:

- **4 of 5 use a sign name that isn't in the catalog** (`train_116`, `train_152`, `train_292`, `train_380`); one leaves out a required number (`train_231`).
- **The `mini` prompt has no list of names.** The model must remember 233 of them, and training shows each one a median of 5 times in 7,296 examples (6 never).
- **The retry rescued none of the 5.** Its message tells the model to use the name "exactly as written in the sign catalog table", which `mini` doesn't contain; 4 of the 5 second replies repeat the first one.
- **Matching to the nearest name isn't safe:** it finds a plausible name for some, but no right one for others.
- **Not the cause:** too few yes/no questions in training (about half the examples are). On `parser_dev` the fine-tuned parser gets 14 of 19 Yes/No programs right, the untuned one with the full prompt 9 of 19. train_dev has no Yes/No questions, so it can't show a Yes/No problem.
- **Limit:** invalid programs are 4 of the 16 `parser_dev` errors; the other 12 are valid programs with a wrong or extra detail, or a wrong out-of-scope reply.

### The better retry (built 2026-12-28, not tried on the model yet)

`ClaudeParser(names_retry_version="v1")`: when the first try uses a sign name that doesn't exist, the second try gets all the real names (`prompts/parser-retry/v1/names.md`, about 8,900 characters). The first try, other errors and every profile are unchanged; no profile uses it. On the saved failures it applies to 4 of the 5 (not `train_231`).

Trial, with the final adapter alone on the server (8,192 tokens or more per slot):

```bash
.venv/bin/python -m eval.finetune.checks choose --model qwen3.5-9b-q4_k_m --base-url http://127.0.0.1:18081/v1 --names-retry v1
```

**Decision rule, fixed before the trial:** compare with the final model's `parser_dev` run (44 of 60 right). Use it only if at least 2 of the 4 invalid programs become right and none becomes a valid but wrong program. A wrong program can turn an honest "undecided" into a wrong answer. With 4 cases this is a small test, so the thesis would give it as a count, not a percentage. A system that uses it is a new version: the private result stays as reported and isn't run again.

## Version 1 with the full prompt, before any more training (owner, 2026-12-28)

Step 3 of the version 2 plan, done first: a good result could make a second training unnecessary. No training, no 27B; one RTX 5090. Steps 1 to 4 of "The final test session" (9B weights, adapter, hashes, the made-up questions), but serve with room for the long prompt:

```bash
/workspace/llama.cpp/build/bin/llama-server --model /workspace/models/9b/qwen3.5-9b-Q4_K_M.gguf --lora /workspace/round2_b/epoch3.gguf --alias qwen3.5-9b-q4_k_m --host 127.0.0.1 --port 18080 --n-gpu-layers 99 --flash-attn on --jinja --reasoning off --parallel 3 --ctx-size 98304
```

### The private run (owner, 2026-12-28: "run on the private test"), first

It also needs the 27B for the writer, as "The full self-hosted run" serves it (port 18080), with the parser's server above on port 18081, alias `qwen3.5-9b-parser-ft`. If both don't fit in 32 GB, use two slots (`--parallel 2 --ctx-size 65536`) for the parser. Set `VQA_LOCAL_*` as in that section, freeze, commit the record, then run once:

```bash
.venv/bin/python eval/e2e_private_ft.py freeze --row ft_full
.venv/bin/python eval/e2e_private_ft.py run --row ft_full --confirm-frozen
```

Grading: `.venv/bin/python -m eval.finetune.grade_private sheet --page full`, then `regrade --page full` and `score --page full`, run by the owner as before. Answers already graded keep their grade. The run was decided after the scores of the other two rows were known, so it is an extra comparison: it is reported whatever it gives and doesn't replace the 46.2%.

### The checks on `parser_dev`, after it

On the Mac, through the tunnel, the three checks on `parser_dev` (version 1: 44 of 60):

```bash
.venv/bin/python -m eval.finetune.checks choose --model qwen3.5-9b-q4_k_m --prompt full
.venv/bin/python -m eval.finetune.checks choose --model qwen3.5-9b-q4_k_m --names-retry v1
.venv/bin/python -m eval.finetune.checks choose --model qwen3.5-9b-q4_k_m --prompt short
```

Rules, fixed before the run: 49 or more with `full` counts as better; anything less keeps version 1 as it is. The retry has its own rule above. `parser_dev` was used to choose version 1, so none of these is a result to report. A setting that passes becomes a new version and needs the unused test set (48 `public_holdout` questions) before it replaces version 1.

### Results (2026-12-28)

**Private run** `private-ftfull-88c417da9265` (commit `471af24`): 146 answers, 104 decided, Yes/No 33 of 70. Parser: 126 ok, 11 out of scope, 9 invalid. Paired on Yes/No: 10 better and 4 worse than version 1 with the mini prompt (27), 5 better and 7 worse than the untuned 9B with the full prompt (35). Natural QA: 9 new answers graded, 44 kept an earlier grade; all 6 check rows got December's grade again; the owner changed 2 of ChatGPT's 15 grades. The 9B was served with one slot of 32,768 tokens, because three slots didn't fit beside the 27B.

| Parser (private, 146, the owner's grades) | Overall | Yes/No (70) | Natural QA (76) |
|---|---|---|---|
| Fine-tuned 9B, full prompt | 72.0 (49.3%) | 33 | 39.0 |
| Fine-tuned 9B, mini prompt (version 1) | 67.5 (46.2%) | 27 | 40.5 |
| Untuned 9B, full prompt | 71.0 (48.6%) | 35 | 36.0 |
| 27B, full prompt | 72.0 (49.3%) | 31 | 41.0 |

Full prompt minus version 1: +3.1 points [-3.4, +9.2]; minus the untuned 9B: +0.7 [-5.5, +6.8]; minus the 27B: 0.0 [-6.2, +6.2]. No difference is clear. It was decided after the other scores were known, so it is an extra comparison; version 1's 46.2% stays the fine-tuned parser's reported result.

**`parser_dev`** (60; for choosing, not a result to report), version 1's adapter:

| Setting | Right | Invalid | Out-of-scope questions recognised (of 4) |
|---|---|---|---|
| `mini` (version 1) | 44 | 4 | 3 |
| `full` | 44 | 0 | 0 |
| `mini` with the better retry | 46 | 1 | 3 |
| `short` | 43 | 1 | 3 |

- **`full`: no improvement** (8 questions better, 8 worse), under the 49 the rule asks for. It removes the invalid programs and loses the out-of-scope ones.
- **The better retry:** of the 4 invalid programs, 2 became right, 1 stayed invalid and 1 (`train_152`) became a wrong out-of-scope reply. Nothing else changed.

## Version 2, step 2: the data (no GPU; plan `docs/plans/finetune-parser-v2.md`)

Local files are in `eval/runs/finetune/version2/`. Version 1's data is kept in `eval/runs/finetune/data/round2/`.

1. **New question patterns.** `patterns_prompt.txt` goes into a new ChatGPT chat, then "tiếp". Its two CSV replies are saved as `v2_1.csv` and `v2_2.csv` in `eval/runs/finetune/data/patterns/`, and checked:
   ```bash
   .venv/bin/python -m eval.finetune.patterns
   ```
2. **Programs for the 57 real questions** (30 `parser_dev2`, 27 for training, mixed). `batch_1.txt` and `batch_2.txt` each go into a new chat with `rules.md` attached. The replies are saved as `reply_1.txt` and `reply_2.txt`, then:
   ```bash
   .venv/bin/python -m eval.finetune.version2 read && .venv/bin/python -m eval.finetune.version2 sheet
   ```
   The owner corrects `review.csv`, marks every row `y`, then:
   ```bash
   .venv/bin/python -m eval.finetune.version2 import
   ```
3. **The test set.** The owner corrects `test/review.csv` (48 `public_holdout` questions; the drafts are the programs Claude's parser gave in the finished phase52 run) and marks every row `y`. The import locks it, before training:
   ```bash
   .venv/bin/python -m eval.finetune.version2 test-import
   ```
   `public_natural_0059` is left out: version 1 trained on a near copy of its wording. This was decided before any result.
4. **Build the training data** and draw the 200 samples for the owner (more than 10 wrong: fix and repeat):
   ```bash
   .venv/bin/python -m eval.finetune.from_patterns && .venv/bin/python -m eval.finetune.reword assemble && .venv/bin/python -m eval.finetune.reword sample
   ```

New in this data: 18 question forms from version 1's errors (4 of them out of scope), pairs that differ in one detail (the act, this sign or a named sign, with or without a time), and at least 10 questions per sign name (3 before).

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

- Run 2, and the 27B on `parser_dev`.
