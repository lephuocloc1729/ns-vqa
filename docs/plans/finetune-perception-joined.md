# Plan: the fine-tuned sign model joined to the 27B, one GPU rental (2026-12-29)

Status: **approved by the owner (2026-12-29: "Prepare both rows"); both private rows have run once (2026-12-29); the Natural QA answers wait for grading.** It replaces `finetune-perception-small-test.md`: that route needed the model converted for another server, and a second rental if it passed.

## 1. The idea

The 27B reads the photo as today: signs, numbers, plates, lanes, boards. The fine-tuned 9B gives its list of sign names. Code joins them:

1. A sign both models name the same stays as it is.
2. A round or triangular sign they name differently, but with the same shape and colours, takes the 9B's name. Its number, plates and lane stay from the 27B. **If the 27B read a number that doesn't fit the 9B's name, the 27B's name stays** (added while building).
3. A listed sign only the 9B saw is added, without number or plate.
4. Everything else stays from the 27B.

**Tried on the Mac with last night's stored readings (45 public_dev photos, 92 signs, no GPU):**

| | Right | Signs named | F1 |
|---|---|---|---|
| 27B alone | 54 | 74 | 65.1% |
| Fine-tuned 9B alone | 62 | 81 | 71.7% |
| Joined, without step 3 | 58 | 74 | 69.9% |
| Joined, first try | 69 | 96 | 73.4% |
| **Joined, as built** (with the number rule) | **68** | 96 | **72.3%** |

- As built, joined minus 27B: +7.3 points, 95% range -4.6 to +18.0. **Not proven.** The rule was chosen on these same photos, so this figure is a development figure, not a result.
- As built: 8 names changed and 22 signs added, on 16 of the 45 photos. **Expect few changed answers, and possibly no clear gain, on the private test.**

## 2. What the GPU is needed for

| Needed | Where it comes from |
|---|---|
| The 27B's readings and boards, train_dev and private | stored |
| The 27B's parsed questions, train_dev and private | stored |
| The rules | Mac |
| **The 9B's sign names: 60 train_dev and 104 private photos** | GPU, in the training software used last night |
| **The final wording of the answers (27B)** | GPU |

No training, and no conversion of the model.

## 3. What could force a second rental, and what prevents it

| Risk | Prevented by |
|---|---|
| Code fails on the GPU | Before renting, the whole run is rehearsed on the Mac: train and public photos, stored readings, a stand-in for the 27B's server |
| The model doesn't load | Same versions, files and commands as last night, written in one setup script; adapter hash checked |
| A slow or broken machine | Speed and disk are checked in the first 10 minutes; if bad, change it before any work |
| The connection drops | Requests are retried, the tunnel reopens, and every stage is copied to the Mac when it ends |
| A stage is forgotten | All rows below run in the same session; the machine is destroyed only after a checklist passes on the Mac |
| Another comparison is wanted later | The readings are kept, so other joins can be tried without a GPU. **Only new wording by the 27B would need one,** so the rows are decided now (part 5) |

## 4. Steps

**Step 1. On the Mac, free, before renting (assistant).**
1. The join, a profile for it, the private runner's new rows (own freeze record, sentinel, run id, aggregate each), with tests. Code from the replaced small test that isn't needed is removed.
2. The full rehearsal of part 3, including a lost connection.
3. Check that every stored private input is there: counts only, nothing is printed.
4. The owner approves the commit. The private run needs a clean commit.
5. **Only then: "rent now".**

**Step 2. One GPU session** (RTX 5090, CUDA PyTorch template, 100 GB disk), about 1.5 to 2.5 hours, roughly $1.5 to $3:
1. Checks and setup.
2. The 9B reads the 60 train_dev photos, then the server swaps to the 27B and the train_dev run is made. It is a check that everything works, not a score to pass.
3. Freeze. The 9B reads the 104 private photos and each private row runs **once**.
4. Copy, compare hashes, checklist, then the owner approves destroying the machine.

Nothing is changed between the freeze and the private rows. If the train_dev run shows a fault in the code, it is fixed before the freeze.

**Step 3. Grading (no GPU).** Yes/No is graded by code. Natural QA answers that match an already graded answer word for word keep that grade; ChatGPT grades the new ones first, then the owner.

**Reported whatever it gives:** the difference from B-Qwen's run 1 on the 146 private questions, with a 95% range. It counts as an improvement only if the range is above 0. The official private figures don't change.

## 5. Decisions for the owner

1. The joined design, and private runs without a pass mark on train_dev.
2. **Which rows run on private:**

| Row | Perception | Parser | Shows |
|---|---|---|---|
| **1. Signs** | 27B + fine-tuned 9B | 27B | what the sign training adds; compared with B-Qwen |
| **2. Both** (recommended) | 27B + fine-tuned 9B | fine-tuned 9B, stored parses | a pipeline with both fine-tuned models; compared with the fine-tuned parser's run |

Row 2 reuses the stored parses of the fine-tuned parser's private run (step 1 checks they are complete). It adds minutes of GPU time and only the new answers to grade.

## 6. What is built and rehearsed (2026-12-29)

- **The join:** `vqa/perception/sign_names.py`. No profile was added: the rows use the existing `system_b_qwen` and `system_b_ft` profiles on joined scenes, so nothing frozen changes.
- **The rows:** `eval/e2e_private_ft.py --row signs` and `--row both`. A question whose photo the join leaves unchanged has the same scene, program and rules as in the compared run, so it **keeps that run's stored answer**. Only the others are answered again. That leaves less to grade and no wording differences by chance.
- **Stored inputs, counted:** 104 photos, 146 questions, a parse for each of the 145 questions whose photo the 27B could read, for both rows. Today's rules give the compared runs' verdicts on every question they decide.
- **Rehearsed on the Mac:** the whole train_dev run with made-up names and a stand-in 27B that dropped every 7th connection (87 questions, 0 errors); both private rows on made-up questions (tests); both freeze records; the GPU reading stage with a tiny stand-in model, which refuses a wrong adapter and a second reading.
- **Found before renting:** one question of the fine-tuned parser's run has no stored parse, because its photo couldn't be read. It would have stopped row 2; it keeps its stored result.
- **Can't be rehearsed without a GPU:** installing the software and starting the 27B. Both use last night's versions and commands (`eval/finetune/joined_gpu.sh`).

## 7. The GPU session (2026-12-29)

- **Machines:** the first one couldn't reach Hugging Face and had 9.7 GB of its GPU memory in use, so it was dropped after the 2-minute check. The second one did everything.
- **A changed version:** Python packages came at 1.6 MB/s, so the 9B ran on the template's PyTorch 2.14.1 instead of 2.15.0. Checked before use: it reread the 100 held-out photos and gave the same names on 97 (F1 83.8%, 83.2% before).
- **train_dev:** 87 questions, 0 errors, 69 decided, as many as the compared B-Qwen run. Its answers changed for better and worse; nothing was changed afterwards.
- **Freeze:** commit `27a8c11`, before the private photos were exported or read.

**Private, one run each, before grading.** The names changed 39 of the 104 photos (20 names replaced, 43 signs added), and 57 of the 146 questions were answered again.

| | Yes/No right (of 70) | Decided (of 146) |
|---|---|---|
| B-Qwen, run 1 | 31 | 104 |
| **Row signs** (`private-signs-19bfcc1f619f`) | **32** | 102 |
| Fine-tuned parser, one run | 27 | 102 |
| **Row both** (`private-both-8d5588632b42`) | **27** | 99 |

Undecided counts as wrong. The 76 Natural QA questions are graded by ChatGPT first, then the owner; only then is there a result.

## 8. The fine-tuned 9B reading alone (owner, 2026-12-29)

The owner wants the fine-tuned model to read the photos **without the 27B**. Tried first on set T (36 photos) and train_dev (87 questions), same GPU, 9B in llama.cpp with the converted adapter (on the 100 held-out photos: F1 79.7%, 83.2% in the training software):

| Reader | Round and triangular signs, F1 | All signs, F1 | Numbers (of 17) | Plates given (of 16) | train_dev decided (of 87) |
|---|---|---|---|---|---|
| 27B | 69.4% | 67.3% | 16 | 6 | 70 |
| Untuned 9B | 61.5% | 45.2% | 12 | 8 | not tried |
| Fine-tuned 9B, names only | 73.1% | - | 0 | 0 | 42 |
| Fine-tuned 9B, today's full prompt | 61.3% | 51.4% | 12 | 1 | 62 |
| **Fine-tuned 9B, both readings joined** | **69.9%** | 55.3% | 11 | 1 | 59 |

- With the full prompt the 9B loses its gain on sign names and hardly reports plates: its training answers held only names and boxes.
- **Chosen by the owner: both readings joined ("Read twice"),** one private run (`--row alone`), compared with B-Qwen's run 1. The 27B still parses (stored) and writes.
- The sign names of the private photos are the ones read this morning. The full reading is new and is made once, after the freeze.
- **Decided after** the Yes/No and decided counts of rows signs and both were seen.

**The private run** (`private-alone-77a7d46a7cb7`, frozen in `a27cb14`), before the Natural QA answers are graded. The 9B read all 104 photos; every question was answered again:

| Photos read by | Yes/No right (of 70) | Decided (of 146) |
|---|---|---|
| 27B (B-Qwen, run 1) | 31 | 104 |
| 27B with the 9B's sign names (row signs) | 32 | 102 |
| **Fine-tuned 9B alone (row alone)** | **26** | 99 |

**Graded (owner, 2026-12-29), all 146 questions, undecided counts as wrong:**

| Photos read by | Decided | Right | Accuracy |
|---|---|---|---|
| 27B (B-Qwen, run 1) | 104 | 72 | 49.3% |
| **Fine-tuned 9B alone** | 99 | 57 | **39.0%** |

- Difference: -10.3 points (95% range -17.8 to -2.7); 8 questions better, 23 worse, 115 the same. **Clearly below the 27B.**
- The owner changed 6 of ChatGPT's 36 grades; 16 of 17 repeated answers got December's grade.

**The "before" row (owner, 2026-12-29, decided after this accuracy was known):** the untuned 9B reads the private photos alone with today's prompt, once (`--row alone_untuned`), so that the effect of the sign training on the answers can be seen. Also decided the same day: all five rows of the sign test read the other 45 public photos (`public_holdout`, no sign list yet), an addition to the planned 45-photo test.

**The untuned run stopped and was finished later (2026-12-29).** The untuned 9B couldn't read 7 of the 104 private photos (the fine-tuned 9B read all). The runner left out the stored parses of those photos' questions, and the program stopped at the first of them, after 37 of 146 questions (`private-aloneuntuned-85354dc274a2`). The owner allowed finishing the same run ("Yes, finish it"): the 37 answers are kept as they were, only the other 109 questions are answered (`run --row alone_untuned --confirm-frozen --resume`), no photo is read again, and the frozen settings are unchanged. No score of the run had been looked at.

Finished, before the Natural QA answers are graded (the first 37 answers checked unchanged):

| Photos read by | Photos not read | Yes/No right (of 70) | Decided (of 146) |
|---|---|---|---|
| 27B (B-Qwen, run 1) | 1 | 31 | 104 |
| **Untuned 9B alone** | 7 | **31** | 98 |
| Fine-tuned 9B alone | 0 | 26 | 99 |

**Graded (owner, 2026-12-29), all 146 questions, undecided counts as wrong:**

| Photos read by | Decided | Right | Yes/No (70) | Natural QA (76) | Accuracy |
|---|---|---|---|---|---|
| 27B (B-Qwen, run 1) | 104 | 72 | 31 | 41 | 49.3% |
| Untuned 9B alone | 98 | 58 | 31 | 27 | 39.7% |
| Fine-tuned 9B alone | 99 | 57 | 26 | 31 | 39.0% |

- Fine-tuned minus untuned: -0.7 points (95% range -8.2 to +6.8); 16 better, 17 worse, 113 the same. **No difference in the final answers can be shown.**
- Untuned minus 27B: -9.6 points (-17.1 to -2.1).
- The owner changed 7 of ChatGPT's 34 grades; 14 of 15 repeated answers got December's grade.

**The two joined rows, graded (owner, 2026-12-29), all 146 questions, undecided counts as wrong:**

| Photos | Questions parsed by | Decided | Right | Accuracy |
|---|---|---|---|---|
| 27B (B-Qwen, run 1) | 27B | 104 | 72 | 49.3% |
| **27B with the fine-tuned 9B's sign names (signs)** | 27B | 102 | 73 | **50.0%** |
| 27B | fine-tuned 9B | 102 | 67.5 | 46.2% |
| 27B with the fine-tuned 9B's sign names (both) | fine-tuned 9B | 99 | 66.5 | 45.5% |

- signs minus the 27B alone: +0.7 points (95% range -2.1 to +4.1); 3 better, 2 worse, 141 the same. **No real difference.**
- both minus the fine-tuned parser alone: -0.7 points (-3.4 to +1.4); 1 better, 2 worse, 143 the same.
- One recorded half point is in each of the two fine-tuned-parser rows as graded; settled as right, the fine-tuned parser's row is the 68 (46.6%) reported elsewhere.
- The owner changed 2 of ChatGPT's 9 grades; all 4 repeated answers got December's grade.
