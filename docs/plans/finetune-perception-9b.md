# Plan: fine-tuning Qwen3.5-9B to find and name signs in whole photos (version 2, 2026-12-28)

Status: **done (2026-12-29). Target 1 is met, target 2 is not; the result is in part 10.** The pilot passed, and the owner approved the full run (2026-12-28: "yes, start the full run"). Version 1 (naming cropped signs) was approved on 2026-12-28 and replaced the same day, before any training: the owner wants the model to read the whole photo. It replaces the sign checker of `finetune-perception.md`; that study's findings still hold.

## 1. Why, and what it can show

**Question:** does fine-tuning the 9B on VTSDB100 make it find and name signs better in our photos, and does it reach the 27B?

- **It is a fair test.** Every result is reported, whichever way it goes.
- **It covers round and triangular signs only.** It doesn't cover numbers on signs, extra plates, lanes, boards or lights, because VTSDB100 has no labels for them.
- **A bad result** means "this training did not help on our photos", not that perception can't be fine-tuned.
- **The fine-tuned model can't replace the 27B's reading.** The system also needs the numbers, plates, lanes and boards. No change to the system is planned.

## 2. The data (checked 2026-12-28, zip read without extracting it)

| VTSDB100 | |
|---|---|
| Photos | 92,514: 39,708 originals and 52,806 altered copies (`_aug`); only originals are used here |
| Labels | box and class for each sign; 100 classes, 97 used: 89 with one of 80 catalog codes, 8 as `other` |
| Usable training photos | 28,932 (no dropped class, every sign at least 12 px) |
| **Chosen for training** | **5,354** (8,167 signs): about 100 photos per code where the dataset has them; **969** of them for the pilot |
| Rarest codes | W.220 7 photos, W.219 16, W.205b 24 |
| Same photo in VLSP (498 photos) | 0 found with the rules of `eval/find_duplicates.py`; 41 of 41 planted copies were found |

- **The dataset's own split leaks:** 110 of 121 sampled val/test originals have a near copy in its training part. We hold out 100 photos of our own, with no near copy among the training photos.
- **Missing labels:** a sign outside the 100 classes has no label, so the model learns to skip it. That is why only the listed round and triangular signs are scored.
- **Small photos:** at most 640 px wide. VLSP photos are often larger.
- **Licence:** the Kaggle page is private and says "Unknown" (seen 2026-12-28). One of its owners matches an author of the dataset's paper, and the owner says the author sent them the link. Before the GPU session, the owner confirms that the author knew it was for training models for the thesis.

## 3. The task and the prompt

Input: the whole photo. Output: a JSON list, one entry per sign, with its code (one of 80, or `other`) and its box. **All models get the same prompt,** with the 80 codes and their Vietnamese names. Signs that share a name get a short note (e.g. "hẹp bên trái").

## 4. The test, fixed before training

The 81 hand-checked photos (gold signs v1) are split by job, because the pilot decides whether we go on:

| Photos | Round and triangular signs in scope | Used for |
|---|---|---|
| Set T (36 train photos) | 75 | the pilot's check, before and after |
| **public_dev (45 photos)** | **92** | **the final test, once** |

- **Score:** each photo's list of codes is compared with the checked list. A code counts once per sign; an extra or wrong code counts against the model. A gold sign that names a family without its letter (W.203, W.205, W.207) accepts any listed letter. The main figure is F1. No boxes are needed, so the owner draws none.
- Predictions of boards or `other` are ignored for every model.
- **Never trained on.** public_dev isn't read by any model before the final test. Both sets guided earlier prompts for Claude, and both models have read set T before.
- The private test, validation set and public_holdout are not used.

**Today, with the full scene prompt, on set T only (stored runs, same scoring):**

| | Signs found and named right (of 75) | F1 |
|---|---|---|
| Untuned 9B | 44 (58.7%) | 61.5% |
| Untuned 27B | 50 (66.7%) | 69.4% |

| Row in the experiment | Why |
|---|---|
| Untuned 9B, new prompt | the "before" row |
| **Fine-tuned 9B, new prompt** | the result |
| Untuned 27B, new prompt | the larger model, same instruction |
| Untuned 27B, today's scene prompt | what the self-hosted system does now |

Differences are paired, with 95% ranges resampled by photo. **Each row reads public_dev once.** With 92 signs, a small gain can't be proven. The 9B rows run in the training software at 16 bits, the 27B in llama.cpp at 4 bits; the report says so.

**Targets, fixed now:**
1. **Fine-tuning helps:** at least 10 points of F1 above the untuned 9B with the same prompt, and the 95% range is above 0.
2. **It beats the 27B on these signs:** at least 5 points of F1 above the better of the two 27B rows, and the range is above 0.

## 5. Steps and stop rules

**Step 1. On the Mac, free.**
- The owner looks over 100 labelled crops (`check.html`, built) and confirms the author's permission.
- Code picks the photos and writes the training, answering and scoring scripts, with tests.
- **Stop if** more than 5 of the 100 labels are wrong, or the author doesn't allow this use.

**Step 2. The pilot (one GPU session, after the owner's OK).**
1. Measure the upload speed first. The pilot's photos are about 100 MB. **Change the machine if the full set would take more than 1 hour.**
2. Two training steps with photos, and a check that the picture changes the model's answer. **Stop if this doesn't work within 2 hours.**
3. The untuned 9B reads the 100 held-out photos and set T.
4. Train on **969 photos, 1 epoch**, then the pilot model reads the same photos.

| Pilot result (F1) | What we do |
|---|---|
| At least 10 points higher on the held-out VTSDB100 photos, **and** not lower on set T | Go on to step 3, after the owner's OK |
| Learns VTSDB100, but lower on set T | **Stop.** Report that it learned the dataset and didn't carry over |
| Less than 10 points higher on the held-out photos | **Stop** |

The rule was fixed on 2026-12-28, before any model was run. Set T has 75 signs, so chance plays a part: the pilot catches a clear failure, and doesn't predict the final result.

**The pilot's result (2026-12-28): it passed, and the owner approved the full run.**

| F1 | Before | After | Difference (95% range) |
|---|---|---|---|
| 100 held-out VTSDB100 photos | 26.8% | 42.0% | +15.1 points (+8.1 to +22.3) |
| Set T (75 signs) | 45.9% | 62.7% | +16.8 points (+6.7 to +26.5) |

- **The "before" row is weak on set T:** with today's scene prompt the untuned 9B has 61.5% there and the 27B 69.4%. So the final test gets a **fifth row: the untuned 9B with today's scene prompt.** It was added before any model read public_dev for this test. The targets don't change.
- **By sign size in the held-out photos, right name and place:** 40 px or more 9 → 20 of 25; 20 to 40 px 30 → 40 of 94; under 20 px 11 → 13 of 80.
- **Speed:** 1.7 s a photo, so 2 epochs take about 5 hours, not 2.5 to 4.

**Step 3. The full run (same session if possible).**
1. Train from the untuned model again: LoRA rank 16 on the language part, learning rate 1e-4, about 5,400 photos, 2 epochs, loss on the answer only. **One training run, no search.** The better epoch on the 100 held-out photos is kept.
2. The untuned 9B, the fine-tuned 9B, then the 27B with both prompts, read public_dev once.
3. Results are copied to the Mac before the owner approves destroying the machine.

**Step 4. Report.** One table and one paragraph for Chapter 4. No second version and no change to the targets afterwards.

## 6. Time and cost (estimates)

| | |
|---|---|
| Owner: 100 crops and the permission | about 0.5 h |
| GPU, pilot: setup 1–1.5 h, training 15–25 min, reading 0.5 h | about 2–2.5 h, roughly $2–3 |
| GPU, full run if the pilot passes: training 2.5–4 h, reading 1–1.5 h | about 4–5.5 h more, roughly $4–6 |
| Claude API | no calls; no Claude output is used as training data |

| Date | Work |
|---|---|
| Dec 29–30 | Parser section read and merged **first**; scripts written |
| Jan 2–3 | GPU session |
| Jan 4 | Verdict |
| **Jan 8** | **Stop date: anything unfinished is dropped** |

## 7. Rules that apply

- VTSDB100 and VLSP photos stay outside the repo and are never published. The repo gets code, ids and counts only.
- Test photos go to the rented GPU, as in earlier sessions. The owner approves the rental and the destruction.
- The Mac has about 12 GB free. The zip isn't extracted.
- Existing profiles, prompts and freeze records don't change.

## 8. Decisions for the owner

1. Whole photos in place of cropped signs.
2. The pilot's rule, the two targets, the 92-sign final test and the single full training run.

## 9. What is built, and label fixes (2026-12-28)

`eval/finetune/sign_naming.py` wrote `~/UNIVERSITY/datasets/sign_naming/` (59 MB, outside the repo). Version 2 uses its class map, fingerprints and `check.html`. The crops and `boxes.html` were for version 1 and aren't needed.

**Checks before renting (2026-12-28):**
- **Labels: passed.** The owner marked none of the 100 crops wrong. The assistant counts one wrong: no. 18 says "ĐI CHẬM" but is labelled R.301a. That photo is in no training or held-out set. The limit was 5.
- **Blue signs:** a colour check on all R.30x signs in the chosen photos found no wrong label.
- **R.307 has little variety:** 56 of its 60 signs are near-identical copies of one web picture, so that sign is hardly learned from real photos.
- **Permission:** the owner confirmed the dataset author's OK to train models for the thesis.

Version 2: `eval/finetune/sign_photos.py` (photos, test set, scores) and `eval/finetune/train_signs.py` (GPU); steps in `docs/runbooks/finetune-signs.md`. Photos in `~/UNIVERSITY/datasets/sign_photos/` (387 MB). Every model sees photos at 1,280 px on the longer side.

Looking at crops of every class against the law_db figures changed these labels, for this experiment only and before any model was run:

| VTSDB100 class | Detector's code | Here | Why |
|---|---|---|---|
| Railway_crossing_with_gates | W.211 | **W.210** | the picture is the fence, the sign with gates (C.10) |
| No_U_turn | P.124a | **P.124b** | nearly every crop also shows a car (B.24) |
| No_turn_left_and_U_turn | P.124c | P.124c, "with or without a car" | mixes P.124c and P.124e; our catalog has no P.124e |
| Pedestrian_overpass | I.424d | left out | bridge and tunnel signs can't be told apart reliably |
| Other_prohibition_signs, Tunnel | none | left out | mixed; they hold signs that are in the list |
| Turn_left_only | R.301e | R.301e, blue crops only | some crops show a "30t" weight limit |

The detector's class map (`vqa/perception/yolo_classes.py`) is frozen with System B and unchanged. Its P.124a and W.211 codes are likely wrong for this data; whether that changed any B-YOLO answer hasn't been checked.

## 10. The result (2026-12-29)

**Training:** 5,354 photos, 2 epochs, 1,340 steps, 5 h 3 min on one RTX 5090. The second epoch was kept: F1 on the 100 held-out VTSDB100 photos was 26.8% before, 74.3% after epoch 1 and 83.2% after epoch 2.

**Final test, public_dev, scored once** (45 photos, 92 round and triangular signs):

| Model | Found and named right | Signs named | F1 |
|---|---|---|---|
| Untuned 9B, new prompt | 33 (35.9%) | 97 | 34.9% |
| **Fine-tuned 9B, new prompt** | **62 (67.4%)** | 81 | **71.7%** |
| Untuned 27B, new prompt | 44 (47.8%) | 119 | 41.7% |
| Untuned 27B, today's scene prompt | 54 (58.7%) | 74 | 65.1% |
| Untuned 9B, today's scene prompt | 38 (41.3%) | 59 | 50.3% |

| Fine-tuned 9B minus | Difference in F1 (95% range) | Target |
|---|---|---|
| Untuned 9B, new prompt | +36.8 points (+24.0 to +49.7) | **1: met** |
| Untuned 9B, today's scene prompt | +21.3 points (+8.0 to +32.1) | none set |
| Untuned 27B, today's scene prompt (the better 27B row) | +6.6 points (-10.4 to +22.5) | **2: not met**, the range includes 0 |

- **What it shows:** fine-tuning clearly helps the 9B find and name these signs. It is not shown to be better than the 27B.
- **What it doesn't show:** better answers. No question was answered with this model. It gives no numbers, plates, lanes, boards or lights, so it can't replace the 27B's reading.
- **Connection failure:** the 27B's reading with today's prompt stopped after 22 photos when the connection to the GPU dropped. Nothing had been saved or scored, so that row was read again from the start.
- **Cut replies:** the untuned 9B with today's prompt ran past the length limit on 3 photos, which count as no sign named. Without those 3 photos the fine-tuned 9B is still 16.0 points above it (+2.6 to +27.9). This check was made after the scoring.
- The untuned models wrapped their lists in a code block; the scorer reads those the same way.
- Results, both adapters and the logs are on the owner's Mac (`eval/runs/finetune/signs_9b/`, gitignored). The GPU machine was destroyed after the copies' hashes matched.

## Addition: the other 45 public photos (owner, 2026-12-29)

Decided after the final test and after the private results; the planned test above stays as it is. The same five rows read the 45 `public_holdout` photos once (rented GPU, 2026-12-29), before any sign list existed. The assistant drafted the lists from the photos only, without opening any model's readings; the owner checked all 45 and changed nothing. 113 signs, 101 of them round or triangular and listed, 14 of those marked hard to read. `sign_photos more-photos`; F1:

| Model | First 45 (planned) | Other 45 | All 90 (193 signs) |
|---|---|---|---|
| Untuned 9B, new prompt | 34.9% | 44.7% | 40.3% |
| **Fine-tuned 9B, new prompt** | **71.7%** | **78.0%** | **75.1%** |
| Untuned 27B, new prompt | 41.7% | 53.5% | 47.6% |
| Untuned 27B, today's scene prompt | 65.1% | 71.1% | 68.2% |
| Untuned 9B, today's scene prompt | 50.3% | 58.0% | 54.4% |

Fine-tuned 9B on all 90, minus: untuned 9B +34.8 [+26.4, +43.4]; untuned 9B with today's prompt +20.7 [+11.5, +29.9]; 27B with today's prompt +6.9 [-3.5, +17.9]. **Better than the untuned 9B; not proven better than the 27B.** On the other 45, the order of the rows is the same without the 14 hard signs (79.6% against 74.7% for the 27B) and without the two sign charts (77.9% against 64.2%).

**YOLO26 on the same photos** (owner, 2026-12-29: "add yolo"): the detector of B-YOLO at its own settings (confidence 0.25, 640 px), on the Mac, scored the same way (`sign_photos yolo`). F1: first 45 59.5%, other 45 60.1%, all 90 **59.8%** (102 of 193 right, 148 named). Fine-tuned 9B minus YOLO26 on all 90: +15.2 [+8.6, +22.9]. YOLO was trained on VTSDB100 with TT100K; two of its classes are mapped to codes outside the 66 (no U-turn to P.124a, crossing with gates to W.211), which can cost it a little.
