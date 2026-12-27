# Plan: a fine-tuned question parser for the resit (approved, 2026-12-27)

Status: **approved by the owner on 2026-12-27** ("Approve, refresh gold"). GPU sessions still need the owner's go-ahead each time. The first defense failed; the committee requires at least one fine-tuned model in the pipeline, reported at the resit on **2027-01-20**. Nothing here touches the benchmark, its records or the private test.

## 1. Goal

**Fine-tune Qwen3.5-9B to parse questions as well as the untuned Qwen3.5-27B, with a much shorter prompt, without lowering the system's final accuracy.**

| Measure | Untuned 9B | Untuned 27B | Target for the tuned 9B |
|---|---|---|---|
| Parsing accuracy, 83 gold questions (gold v3) | 63.9% (`full`), 13.3% (`mini`) | 73.5% (`full`) | within 5 points of the 27B (68.5% or more), **with `mini`** |
| Prompt | 17,000 tokens (`full`) | 17,000 tokens | about 500 tokens (`mini`) |
| train_dev questions decided by the rules (of 87) | 69 (`full`), 56 (`mini`) | 69 | at least 69 |
| train_dev overall accuracy | 52.9–71.3% (16 answers ungraded) | 56.9–70.7% (12 ungraded) | no lower than the 27B's, once graded |

Measured on 2026-12-27 (`docs/runbooks/finetune-checks.md`, runs in `eval/runs/finetune/`). **Gold v3 (owner, 2026-12-27: "Accept all suggestions")** replaced v2 before any training: 24 of the 83 programs changed, 2 more were reviewed and kept. Under v2 the figures were 39.8% / 15.7% (9B `full` / `mini`) and 55.4% (27B). The stored runs were rescored once and v3 is locked by its sha256 in `eval/finetune/checks.py`.

**What the refresh changed.** With `full`, the 9B is now 9.6 points behind the 27B (95% range −1.2 to 20.5), just under the 10-point rule for accuracy. The choice of the parser now rests on the other rule: the 9B loses 50.6 points without the full prompt (39.8 to 61.4). **The main claim is therefore about the prompt: near-27B parsing from 500 tokens instead of 17,000.** An accuracy gain over the untuned 9B with `full` (63.9%) is a bonus to be shown, not assumed.

**What we don't claim**
- **Not a more accurate SignCite.** Claude parses better than both Qwen models (91.5% on the public_dev half; 27B 76.6%, 9B 61.7%).
- **Not that the 9B replaces the 27B.** It replaces the parser only. The 27B still reads signs and writes answers in the self-hosted system.
- **"Within 5 points" is a target, not proof of equality.** On 83 questions the 95% range is about ±10 points. We report the paired difference and its range.

**Why the parser and not perception.** The 9B's gap is larger on naming signs (22 points against 9.6), which our tie-break rule would have picked. We depart from it because only 108 train photos are usable, while question–program pairs can be generated and checked by code. Parsing gains also move the final answers less; the report says so.

## 2. Where it runs

A new profile, **`system_b_ft`**: B-Qwen with the parser changed to the tuned 9B and the `mini` prompt. Perception and the writer stay on the untuned 27B, so one thing changes. `phase54`, `system_b*` and every freeze record stay as they are; a new switch goes in `LATER_SWITCHES`.

- **Memory, to test:** today's settings need about 34 GB for both models and an RTX 5090 has 32 GB. The 9B parser needs no vision part and far less context with `mini`, so both may fit. If not, the evaluation runs one model at a time and the live demo needs a larger GPU.
- **Optional, only if the committee asks:** offer it in the web app's system switch.

## 3. Test data: fixed before any training

1. **Refresh the gold (done, 2026-12-27).** Some of the 83 programs predate newer question types. I list each question whose gold disagrees with the current query language, with no model names or scores shown; the owner decides. The new version is committed, then **all stored runs are rescored once** and the table above is updated. No gold change after training starts.
2. **Add coverage.** The 83 questions use 11 of the 43 question types (plus out-of-scope). A second test set, `synthetic_heldout`, has at least 5 questions for each type, with wordings never trained on. It is reported apart, never mixed with the 83.
3. **A development set for choices.** `parser_dev`: about 60 real train questions outside every other set, programs checked by the owner. **Picked 2026-12-27:** 60 questions on 56 photos (`data/splits/parser_dev.json`, ids only; `eval/finetune/parser_dev.py`), spread over rough question kinds rather than in the dataset's proportions, without near copies of a gold, train_dev or prompt-example question. No training question nearly copies one. Claude drafted the programs from the parser rules, without the tested models' output, and rechecked them against the dataset's answers; the owner accepted them on 2026-12-27 (`data/annotations/parser_dev/parser_dev_v1.jsonl`, locked). Checkpoints, data mix and settings are chosen on this set only.
4. **The 83 gold questions and train_dev are run once, on the final model.**

| Set | Used for | In training? |
|---|---|---|
| 83 gold questions | final parsing score | never |
| train_dev (87) | final effect on answers | never |
| Validation set (110) | not used | never |
| `parser_dev` (about 60) | choosing the model | never |
| `synthetic_heldout` | coverage of all types | never |

## 4. Training data

| Source | Size | How labels are made |
|---|---|---|
| Synthetic, program first | 5,926 | ChatGPT drafts question patterns with blanks; code fills the blanks and writes the program from the same values (see "How the synthetic questions are made") |
| Real train questions | up to about 150 | The 27B proposes a program, the owner corrects it |

- **All 43 types,** plus out-of-scope questions, missing details, some informal wording, and questions typed without a capital letter or question mark. Numbers, times, signs and vehicles vary.
- **Every program passes the parser's own validator.** Patterns are checked by code (the right blanks, no number of their own, the same kind of question), exact and near copies of any test question are dropped, and the owner reads a random 200. If more than 5% of those are wrong, the generator is fixed and the sample repeated.
- **Real questions come from the train split only,** outside the validation set, train_dev, the gold and `parser_dev`. That leaves 297 questions; 160 of them are also outside train_dev2 and the parser prompt's examples, and `parser_dev` is drawn from those 160.
- **No Claude output as training data** unless the owner has checked Anthropic's terms on it. The templates of the 2026-12-27 trial were written by Claude and serve the technical trial only. Since 2026-12-27 no question in the training or test data comes from them.
- **The thesis states how the data was made:** ChatGPT drafted the patterns, code filled them in, Claude wrote the code (which also supplies the words for vehicles, places and signs and openings such as "Theo các biển trong ảnh") and removed clumsy patterns, and the team checked a sample.
- **Two rounds at most:** after the first model, read its `parser_dev` errors, add data for those patterns, train once more.

### How the synthetic questions are made (changed 2026-12-27)

The first plan was plain templates reworded by the 27B. A trial on 50 questions gave stiff wording, and 7 of the 111 rewordings kept by the checks (6%) changed the meaning. The owner chose ChatGPT-drafted patterns instead: a pattern belongs to an item, the item fixes the program, and a person can read every pattern.

1. **Patterns.** 149 items cover the 43 types and out of scope; the last 59 were added for the program forms that only Claude's templates covered. ChatGPT drafted them from our prompts, which held no dataset question; clumsy ones were removed. 1,302 are kept. `eval/finetune/patterns.py` checks them.
2. **Filling.** `eval/finetune/from_patterns.py` draws the vehicles, signs, times and numbers, builds the program from them and has the parser's validator check it. All 227 signs are named at least 3 times.
3. **Style.** The first set was 37% chatty, against 1% of 297 real train questions outside the gold, train_dev and the validation set. The owner asked for a rebalance, and ChatGPT then drafted formal patterns for the 31 items left with few. Now 9% are chatty and 36% mention the photo (real: 43%). Only these shares were taken from the real questions.
4. **`synthetic_heldout`.** 594 questions, from one to four patterns per item that training never uses, chosen as the least like the others. None is chatty, so it doesn't measure chatty wording.
5. **Coverage.** The questions use 170 program forms, including all 64 that only Claude's templates (`gen_data.py`) covered before; those templates are no longer used. The build stops if `synthetic_heldout` tests a form that training lacks.

| | Training | `synthetic_heldout` |
|---|---|---|
| Questions, all from ChatGPT's patterns | 5,926 | 594 |
| Query types (43 and out of scope) | 44 | 44 |

**First check of 200 (assistant, 2026-12-27).** 4 of the 200 should have failed and 4 more were odd, against a limit of 10. Five causes were fixed in the generator, the data was rebuilt and a new sheet of 200 was drawn:

- "{xe} đi làn nào và tốc độ tối đa là bao nhiêu?" now asks the speed limit for that vehicle; before, the program dropped it.
- Three clumsy patterns were removed.
- The place is no longer said twice ("Ở đây … trong ảnh").
- Questions about bans, permission or hours no longer name a warning or information sign.
- "Có phải biển … đây không?" now counts as chatty, so it is drawn less often.

The assistant wrote the generator, so this doesn't replace the team's check.

**Second check, the new 200 (assistant, 2026-12-27, at the owner's request).** 0 wrong, 3 slightly clumsy. The rows are marked "assistant" in the sheet: this is not an independent check.

**Not done yet:** a check of the new 200 (`review_200.csv`) by a person on the team, and the real train questions. Right of way (30 questions) and traffic-light meaning (15) stay thin, because their patterns have almost nothing to vary. The patterns and the data are local files, not in the repo.

## 5. Training

- **Base:** `Qwen/Qwen3.5-9B` (Apache-2.0), revision pinned. LoRA in bf16, rank 16, ordinary attention and MLP layers only, loss on the reply only. Script: `eval/finetune/train_lora.py`.
- **Trial first** (runbook, test 5): train on the 599 trial questions, convert, serve in llama.cpp, compare the served model with the trained one. **Real training starts only after it passes.** If it can't be fixed in 2 days, merge the LoRA into the weights; if that fails too, stop and ask the owner.
- **Few settings:** two learning rates and up to 3 epochs, chosen on `parser_dev`. The adapter is saved after every epoch; `checks.py choose` scores them all (runbook, "The real training").
- **Prompt:** `mini`. If it misses the target on `parser_dev`, try `short` (6,700 tokens) and report both.
- **Served as** the same Q4_K_M base as the "before" row plus the adapter, so only the training differs.
- **Records:** data hash, seed, versions, loss curve, hours and cost. The adapter is kept on private storage, not in the public repo.

## 6. What we report

1. **Parsing:** 9B `full`, 9B `mini`, **tuned 9B `mini`**, 27B `full`, Claude (public_dev half only), with 95% ranges and paired differences.
2. **An ablation:** synthetic data only against synthetic plus real questions, on `parser_dev`.
3. **Per question type** on `synthetic_heldout`, and the errors that remain.
4. **Effect on answers** on train_dev: decided and overall accuracy, same stored scenes. The owner grades new answers blind, 27B and 9B mixed.
5. **Cost:** prompt tokens, time per question, GPU memory.
6. **Limits:** small test set, synthetic data, little expected effect on final accuracy.

**If the target is missed,** the before-and-after result is reported as it is. The requirement is a fine-tuned model in the pipeline, properly evaluated.

**No private test run.** The current rules allow none, and this plan doesn't ask for one.

**Thesis:** Chapter 1 lists fine-tuning as out of scope and must change; add the method to Chapter 3, results to Chapter 4 and the limits to Chapter 6.

## 7. Schedule

| Dates | Work | Owner's part |
|---|---|---|
| Dec 27–29 | Ask the committee; gold refresh; LoRA trial | Committee question, gold decisions, GPU go-ahead |
| Dec 30–Jan 3 | Data generator for all 43 types (done 2026-12-27); `parser_dev` | Check about 60 programs, read the 200 samples |
| Jan 4–6 | Fix what the samples show; label real questions | Correct up to 150 programs |
| Jan 7–9 | Train round 1, read errors, round 2 | GPU go-ahead |
| Jan 10–11 | Final model frozen; one run on the gold and train_dev | Grade new answers |
| Jan 12–16 | Thesis chapters, slides, demo profile | Rewrite and rehearse |
| Jan 17–19 | Spare days | |

**Cut first if late:** round 2, then the ablation, then the web app switch. **Never cut:** the gold refresh before training, or the single final run.

GPU: roughly 10–15 hours of an RTX 5090 in 3 or 4 sessions. This is an estimate; the trial gives the real training speed. The owner approves each session. No Claude API calls are planned.

## 8. Risks

| Risk | What we do |
|---|---|
| The committee wants another kind of fine-tuning | Ask now, before the data work |
| Good on synthetic questions, weak on real ones | Real questions in training; choose on `parser_dev` only |
| The served model differs from the trained one | The trial compares them first |
| Both models don't fit on one GPU | Less context and no vision part for the 9B; otherwise a larger GPU for the demo |
| The owner's checking takes too long | Fewer real questions (at least 60 for `parser_dev`); the synthetic set needs samples only |

## Decisions for the owner

1. The goal and the 5-point margin.
2. The gold refresh, before training.
3. `system_b_ft` as the place it runs (the self-hosted system, not SignCite's Claude parser).
4. The checking work: about 60 + 150 programs and 200 samples.
5. GPU hours for the trial.
6. **Open, before real training:** OpenAI's terms on using ChatGPT's output, for the question patterns. The owner has not checked them yet. (The questions from Claude's templates were replaced on 2026-12-27, owner's choice.)
