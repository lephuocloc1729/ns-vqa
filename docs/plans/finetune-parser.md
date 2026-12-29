# Plan: a fine-tuned question parser for the resit (approved, 2026-12-27)

Status: **approved by the owner on 2026-12-27** ("Approve, refresh gold"). GPU sessions still need the owner's go-ahead each time. The first defense failed; the committee requires at least one fine-tuned model in the pipeline, reported at the resit on **2027-01-20**. Nothing here changes the benchmark or its records; the one private run of the fine-tuned system is in part 6.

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

**Built and run on train_dev on 2026-12-28; the answers are not graded yet. Both models fit on one RTX 5090 (30.8 GB at the peak).** No new switch was needed: the profile sets the existing `parser_model` and `parser_version`. The `mini` prompt is now `prompts/parser/v18-mini/`, the same text the model was trained and tested with. The parser has its own server, and the profile refuses one that serves another model id. GPU steps: `docs/runbooks/finetune-checks.md`, "The full self-hosted run".

- **Memory, to test:** today's settings need about 34 GB for both models and an RTX 5090 has 32 GB. The 9B parser needs no vision part and far less context with `mini`, so both may fit. If not, the evaluation runs one model at a time and the live demo needs a larger GPU.
- **Optional, only if the committee asks:** offer it in the web app's system switch.

## 3. Test data: fixed before any training

1. **Refresh the gold (done, 2026-12-27).** Some of the 83 programs predate newer question types. I list each question whose gold disagrees with the current query language, with no model names or scores shown; the owner decides. The new version is committed, then **all stored runs are rescored once** and the table above is updated. No gold change after training starts.
2. **Add coverage.** The 83 questions use 11 of the 43 question types (plus out-of-scope). A second test set, `synthetic_heldout`, has at least 5 questions for each type, with wordings never trained on. It is reported apart, never mixed with the 83.
3. **A development set for choices.** `parser_dev`: about 60 real train questions outside every other set, programs checked by the owner. **Picked 2026-12-27:** 60 questions on 56 photos (`data/splits/parser_dev.json`, ids only; `eval/finetune/parser_dev.py`), spread over rough question kinds rather than in the dataset's proportions, without near copies of a gold, train_dev or prompt-example question. No training question nearly copies one. Claude drafted the programs from the parser rules, without the tested models' output, and rechecked them against the dataset's answers; the owner accepted them on 2026-12-27 (`data/annotations/parser_dev/parser_dev_v1.jsonl`, locked). Checkpoints, data mix and settings are chosen on this set only.
4. **The 83 gold questions and train_dev are run once, on the final model.** A second version, if part 6 calls for one, gets a new test set instead.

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
| Real train questions | up to about 150 | ChatGPT proposes a program from the parser's rules (owner, 2026-12-27; first planned with the 27B), the owner corrects it |

- **All 43 types,** plus out-of-scope questions, missing details, some informal wording, and questions typed without a capital letter or question mark. Numbers, times, signs and vehicles vary.
- **Every program passes the parser's own validator.** Patterns are checked by code (the right blanks, no number of their own, the same kind of question), exact and near copies of any test question are dropped, and the owner reads a random 200. If more than 5% of those are wrong, the generator is fixed and the sample repeated.
- **Real questions come from the train split only,** outside the validation set, train_dev, the gold and `parser_dev`. That leaves 297 questions; 160 of them are also outside train_dev2 and the parser prompt's examples, and `parser_dev` is drawn from those 160.
- **Second round (from 2026-12-27; the last one unless the final run misses the target, part 6).** Run 1 got 24 of 60 `parser_dev` questions right and 59 of 60 made-up ones, so the data is widened before another training:
  - code now fills the blanks with signs described by shape and colours, loads, sizes and seats, two acts together ("dừng, đỗ") and plain "xe" (`eval/finetune/round2.py`);
  - ChatGPT writes patterns for 24 new question forms (six of them out of scope) and everyday names for 187 signs;
  - 150 real train questions are picked (`data/splits/finetune_real.json`, ids only; `eval/finetune/real_train.py`), none on a `parser_dev` photo; five were left out afterwards (owner, 2026-12-27): one nearly repeats a `parser_dev` question, and the owner removed four while reviewing, so 145 remain; each enters training three times. ChatGPT gets these questions without ids, answers or photos; its rules file has made-up examples only. 36 of them are also examples of the parser prompt, so their reviewed programs show how well it drafts;
  - These changes were guided by `parser_dev` errors, so its score is somewhat optimistic from here on. The gold and train_dev stay unseen until the final run.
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
- **OpenAI's terms:** the owner checked them for training on ChatGPT-drafted patterns and accepted them (2026-12-27, before the real training).
- **Few settings:** two learning rates (2e-4 and 1e-4, fixed before the first result) and up to 3 epochs, chosen on `parser_dev`. The adapter is saved after every epoch; `checks.py choose` scores them all (runbook, "The real training").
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

**What each result means** (owner, 2026-12-28, fixed before the final run). The final model is run 2, epoch 3 (`eval/finetune/final_model.json`).

| Gold questions right | What we do |
|---|---|
| 57 or more of 83 (68.5% or more) | Target met: this version goes into the pipeline |
| 56 or fewer | Report the result as it is, then **train one second version** ("If it's less than 68.5%, improve it with another version") |

- **Parsing meets the target but train_dev decides fewer than 69 of 87:** report both; no second version for this alone.
- **11 or fewer right** (no better than the untuned 9B with `mini`): look for a setup mistake first. Only a proven setup mistake voids the run, and it's reported.
- **Never:** a second final run of the same version, a change to the gold or the target after the result, or another epoch presented as the final model.

**The second version, only if needed:**
1. **A new test set, before training:** the 49 `public_holdout` questions, none used to train or choose a fine-tuned model. Once the gold's mistakes have been read, the gold is no longer a fair test. Claude drafts the programs from the parser rules without any tested model's output, the owner checks them, and the file is locked by its sha256.
2. **New training data** guided by the mistakes on the gold and `parser_dev`. The test questions themselves (gold, train_dev, `parser_dev`, the new set) are still never trained on. The version is chosen on `parser_dev`, with the same choice rule.
3. **One run on the new set,** for the second version, the first version and the untuned 27B with `full`. Target: within 5 points of the 27B on that set.
4. **Both versions are reported,** the first with its gold score. If the second also misses, we stop there and use the one that is better on the new set.
5. **Limits to state:** 49 questions is a small set, and some were read earlier for the Chapter 4 error analysis.

The committee's requirement is a fine-tuned model in the pipeline, properly evaluated; that holds whichever row applies.

**One private test run** (owner, 2026-12-28: "Run private test only"; before this the plan had none). `system_b_ft` runs once on the 146 private questions, on B-Qwen's stored photo readings from the ablation, so only the parser differs.
- **Fixed before the run:** the model, prompt, rules and comparison (B-Qwen's ablation run 1, 49.3%) are frozen in `eval/frozen_private_ft.json`. An undecided question counts as wrong. The result is reported whatever it is, with the paired difference and its range, and nothing is changed after it.
- **Decided after the parser's final test** (66/83) and after seeing that `system_b_ft` decides 75 of 87 train_dev questions, but before any grade of those answers. The thesis says the row was added after the first defense.
- **Checked first, counts only:** today's rules give B-Qwen's December verdict on all 130 questions the rules ran, and no private question or near copy is in the training data (7,104 questions).
- **Grading:** Yes/No by mapping; Natural QA by ChatGPT, then the owner. An answer the owner already graded word for word in the ablation keeps that grade.
- **The public test is not run** (owner's choice).
- **The "before" row** (owner, 2026-12-28: "untuned 9B full prompt on private test only"). The untuned 9B with the full prompt, its best setting, runs once the same way, frozen in `eval/frozen_private_untuned9b.json`. It was added after the fine-tuned run's decided and Yes/No counts were seen and before any Natural QA grade. It is reported whatever it is, even if it beats the fine-tuned parser. Its answers are graded on the same mixed page.

**Thesis:** Chapter 1 lists fine-tuning as out of scope and must change; add the method to Chapter 3, results to Chapter 4 and the limits to Chapter 6.

## 7. Schedule

| Dates | Work | Owner's part |
|---|---|---|
| Dec 27–29 | Ask the committee; gold refresh; LoRA trial | Committee question, gold decisions, GPU go-ahead |
| Dec 30–Jan 3 | Data generator for all 43 types (done 2026-12-27); `parser_dev` | Check about 60 programs, read the 200 samples |
| Jan 4–6 | Fix what the samples show; label real questions | Correct up to 150 programs |
| Jan 7–9 | Train round 1, read errors, round 2 | GPU go-ahead |
| Jan 10–11 | Final model frozen; one run on the gold and train_dev | Grade new answers |
| By Jan 11, only if the target is missed | Second version: new test set, data, training, one run | Check 49 programs, GPU go-ahead |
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
6. **Settled (owner, 2026-12-27):** OpenAI's terms on using ChatGPT's output, for the question patterns. The owner checked and accepted them before the real training. (The questions from Claude's templates were replaced on 2026-12-27, owner's choice.)

## The final parsing test, public questions only (2026-12-29, for the thesis)

The 47 `public_dev` questions of the 83 in the final test (stored runs, nothing run again). Right means the parsed program matches the checked one; this isn't answer accuracy, which wasn't measured on the public test.

| Parser | Right (of 47) | Accuracy (95% CI) |
|---|---|---|
| 27B, full prompt | 36 | 76.6% (62.8-86.4) |
| Untuned 9B, full prompt | 29 | 61.7% (47.4-74.2) |
| Untuned 9B, mini prompt | 10 | 21.3% (12.0-34.9) |
| **Fine-tuned 9B, mini prompt** | **37** | **78.7% (65.1-88.0)** |

Fine-tuned minus: 27B +2.1 [-14.9, +17.0]; untuned 9B full +17.0 [0.0, +34.0]; untuned 9B mini +57.4 [+42.6, +72.3].

## Half points settled (owner, 2026-12-29)

The thesis grades 1 or 0, so the last half points on private were settled (`grade_private last-halves`): the untuned 9B parser's two as wrong (71 to **70 of 146, 47.9%**), and the one in the run with both fine-tuned models as right (66.5 to **67, 45.9%**), the grade the same answer already had. Unchanged: 27B 72, fine-tuned 9B 68 with the mini prompt and 72 with the full one. Fine-tuned (mini) minus untuned: -1.4 points [-8.9, +6.2].
