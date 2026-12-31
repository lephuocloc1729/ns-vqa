# Qwen sign-code, round 2: more codes and an OTHER class (proposal, 2026-12-25)

Status: **the owner approved the preview and decided the open points (2026-12-26, section 5) and the time, OTHER and upload points (2026-12-27, section 6). Each later section overrides the earlier ones where they differ.** The data is generated and packed. Nothing is trained or uploaded.

Rules followed:
- The law_db figures are used under the second exception in CLAUDE.md (owner, 2026-12-23).
- Codes were chosen from the vlsp_train_clean labels and the catalog only. No train_dev, validation, public or private image or label was used.
- The VLSP question text was not read.
- No model and no Claude call proposed, chose or classified any image.

## 1. Code list

Round 1 has 55 codes (`data/external/roboflow59_crops/meta.json`).

**Correction to an earlier note.** The Roboflow classes that looked like they were outside the 55 are not:
- `prepare_crops.RENAME` maps R.434 to I.434a, R.407a to I.407a, R.409 to I.409, R.425 to I.425, S.509a to W.239b and P.245a to W.245a.
- W.205b and W.235 are relabelled per video.

So Roboflow has no image of any new code. Real photos of the new codes come only from vlsp_train_clean.

### How to read the tables

- **Real** counts the boxes in vlsp_train_clean pass 1 (An) whose both sides are at least 32 px, with plates left out. The number in brackets is all boxes.
- **Figure** says what law_db has:
  - *own*: a figure for that code alone;
  - *family*: one sign cut out of a figure that shows the whole family (the variant order is read from the caption and fixed in `synth_signs.SPEC`);
  - *none*.

### A. The 16 ordinary codes outside the 55 that vlsp_train_clean has

| code | name | real ≥32 px (all) | figure |
|---|---|---|---|
| R.306 | Tốc độ tối thiểu | 6 (8) | own (image306), number replaced |
| P.110a | Cấm xe đạp | 6 (6) | own (image114) |
| P.131c | Cấm đỗ ngày chẵn | 5 (5) | family (image168, 3rd of 3) |
| P.107 | Cấm ô tô khách và ô tô tải | 4 (4) | own (image102) |
| R.403a | Đường dành cho ô tô | 3 (3) | family (image316, 1st of 9) |
| P.107b | Cấm taxi | 2 (2) | own (image106) |
| P.110b | Cấm xe đạp thồ | 2 (2) | **none**; see below |
| P.127c | Biển ghép tốc độ theo phương tiện, làn | 2 (2) | own (image156), 3 numbers replaced |
| DP.134 | Hết tốc độ tối đa | 1 (1) | own (image174), number replaced |
| P.126 | Cấm ô tô tải vượt | 1 (1) | own (image146) |
| P.131b | Cấm đỗ ngày lẻ | 1 (1) | family (image168, 2nd of 3) |
| R.122 | Dừng lại | 1 (1) | own (image292) |
| R.301a | Chỉ được đi thẳng | 1 (1) | family (image294, 1st of 4) |
| R.420 | Bắt đầu khu đông dân cư | 1 (1) | own (image336) |
| W.240 | Đường hầm | 1 (1) | own (image276) |
| W.246a | Chú ý chướng ngại vật | 1 (1) | family (image288, 1st of 3) |

In total these are 38 real boxes of at least 32 px, out of 40 boxes.

### B. Same family or pair, chosen from the catalog (no real box in vlsp_train_clean)

| code | why | figure |
|---|---|---|
| R.307 | pair of R.306 | own (image308), number replaced, red line kept |
| R.421 | pair of R.420 | own (image338) |
| DP.133 | the other "hết" sign drawn like DP.134 | own (image172) |
| R.301b | R.301 family; R.301c, d and e are in the 55 | family (image294, 2nd of 4) |
| R.301f, R.301g, R.301h | R.301 family | family (image296, 2nd, 3rd and 4th of 4) |
| R.403b | R.403 family; the catalog lists only R.403a and R.403b | family (image316, 2nd of 9) |
| P.127a, P.127b | P.127 family; P.127 is in the 55 | own (image152: the disk only, without the time plate; image154), numbers replaced |
| W.246b, W.246c | W.246 family | family (image288, 2nd and 3rd of 3) |

Two pairs are **mirror images** of each other: W.246b and W.246c, and R.301f and R.301g (and R.301b with R.301c from the 55). This is why nothing is ever flipped; `tests/test_synth_signs.py` checks that.

The R.403 figure also holds c, d, e, f, g, h and k. The catalog has no row for them, so they are left out.

**The proposed list is 27 codes with a figure, plus P.110b.** That makes 82 or 83 codes in all.

### P.110b, and any other code without its own figure

law_db B.10 has a single figure (image114), which is the bicycle of P.110a. `server.sign_figures` calls it "exact" for P.110b too, but that is wrong: the caption names no code. The options are:
1. **(Recommended)** Leave P.110b out of round 2. Its 2 real crops are not used as OTHER either, because a sign the model should one day name must not be taught as OTHER. At inference, a P.110b gets whatever the model says, most likely P.110a or OTHER.
2. Train P.110b on its 2 real crops only, with photometric changes but no geometric flip. That is too few to learn from and would mostly teach the model to memorise them.
3. The owner draws or supplies a figure. It would be outside law_db, so it needs its own source note.

Any later code without an own figure is handled the same way. If its family figure shows it, the spec names its index in the figure. If not, option 1 applies.

## 2. Sources for OTHER

Everything below comes from training data only. **Not used: train_dev, validation, public, private.**

| source | what | about how many |
|---|---|---|
| vlsp_train_clean pass 1 | guide boards (I.414a, I.414c, IE.452, …) | 34 boxes |
| vlsp_train_clean pass 1 | lane boards (R.411, R.415a) | 9 |
| vlsp_train_clean pass 1 | NOT_IN_CATALOG boxes | 12 |
| Roboflow TRAIN frames, extra-box review | boards the owner accepted on train frames | so far from 140 of 3879 reviewed train candidates; grows with the review |
| Roboflow TRAIN frames, extra-box review | candidates the owner rejected (not a sign) | the hard "not a sign" negatives |
| law_db figures, synthetic | catalog codes outside the final list (P, R, W, I, IE signs and boards), pasted the same way as the new codes | capped at about 5 per code, so no single code dominates |
| Roboflow TRAIN frames | random patches clear of every box (poles, lamps, windows, sky) | a small share only |

Rules for OTHER:
- The unreadable boxes (2) and the boxes of P.110b are not used.
- A box goes to OTHER only if the owner labelled it so, or it is a synthetic sign of a code outside the list. No model decides what is OTHER.
- **Target share:** OTHER is 15–20% of the training crops. Synthetic signs are at most half of OTHER, so that OTHER does not come to mean "looks synthetic". The new codes are synthetic as well, which also works against that.
- The output label is `OTHER`. In the scene JSON it becomes code `UNKNOWN`; a guide-board crop keeps its board kind from YOLO.

## 3. The synthetic images: `finetune/synth_signs.py`

**Cutting the figures.**
- A law_db figure is cut into its signs: one connected component of non-white pixels each, in reading order.
- Caption text is dropped (small or thin components). A component inside another is dropped unless `nested` is set (P.127a takes the disk without its time plate).
- The alpha mask is the convex hull, so the white parts inside a sign are kept.
- Each sign is upscaled 4×.

**Numbers.** On R.306, R.307, DP.134, P.127a, P.127b and P.127c:
- the old digits are found inside a search box and covered with the sign's own background colour;
- a random value is drawn at the old digits' height;
- maximum speeds are 30–120 and minimum speeds 30–100, in steps of 10;
- on boards with several numbers, the values never rise from left to right;
- R.307 gets its red line back pixel for pixel;
- DP.134 gets its white disk and hatched band drawn again.

**Pasting.**
- Backgrounds are **Roboflow TRAIN frames only** (`split == "train"`, `kind == "frame"`).
- A spot clear of every labelled box is chosen, biased toward the upper part of the frame.
- The sign's long side is log-uniform between 28 and 220 px.
- It is squashed to 0.8–1.0, sheared by up to ±0.12 and rotated by up to ±10°.
- Brightness is 0.55–1.3, contrast 0.7–1.25 and saturation 0.6–1.25, sometimes with a light gradient across the sign. The edge is softened.

**The crop.**
- The margin is 0.10 ± 0.03, as in `prepare_crops.crop_box`, with a small centre jitter.
- With p = 0.3, 10–30% of the sign is covered from one side by a piece of another train frame.
- Then a light blur, sometimes noise, and JPEG quality 70–95.
- **No horizontal or vertical flip.**
- The seed is 20261225, and each sample uses `Random(f"{seed}:{code}:{k}")`.

**Outputs.**
- The preview goes to `reports/qwen2_synth_preview/`, with `manifest.json` holding every sample's background and parameters.
- Bulk data, once approved, goes to `data/external/synth_signs/`.
- Both folders are gitignored.

**Tests.** `tests/test_synth_signs.py` (16 tests) checks:
- the cut and its order, and the hull alpha;
- nested components;
- the number replacement (height and outline kept, red line kept);
- descending values;
- that no flip or transpose appears in the code;
- train-only backgrounds and free spots;
- determinism, and that a sample does not depend on other codes;
- the margin, size and angle ranges;
- that SPEC codes are catalog codes outside the 55;
- that the gitignored output folders are used;
- every template against the real law_db, skipped without it.

**Proposed bulk size (not made yet).**
- About 120 synthetic crops per new code, about 3,200 in all. Round 1 has about 38 real crops per code.
- The real vlsp_train_clean crops: see section 4.
- OTHER at 15–20% of the total.

## 4. How to choose the checkpoint, given that Roboflow dev has none of the new codes

The rule is fixed before any training. train_dev (VLSP Test 1) is **not** used to choose; it stays the final check, run once on the chosen checkpoint.

**Four dev sets, none of them trained on:**
1. **R55-dev**: the round-1 Roboflow dev crops (504), as before.
2. **Synth-dev**: the new codes pasted on **Roboflow DEV** frames, with another seed (for example 20261226) and 20 per code. It shares no background frame with training.
3. **Real-new-dev**: the real vlsp_train_clean crops of the new codes, 36 boxes of at least 32 px (P.110b's 2 are left out with P.110b). They are left out of round-2 training on purpose, because they are the only real photos of these codes and therefore the only measure of the gap between synthetic and real.
4. **OTHER-dev**: from Roboflow DEV frames only: boards the owner accepted in the extra-box review on dev frames, rejected dev candidates, and synthetic outside-list signs on dev frames.

**Score per checkpoint.** The mean of four numbers:
- R55-dev exact;
- Synth-dev exact;
- Real-new-dev exact;
- OTHER recall.

**Two limits.** A checkpoint is not eligible if:
- R55-dev exact is more than 1 point below round 1; or
- more than 2% of R55-dev crops are called OTHER.

The best eligible checkpoint wins. A tie goes to the earlier one.

**Caveat.** With 36 crops, Real-new-dev moves by 2.8 points per crop and covers 15 codes unevenly (R.306 and P.110a have 6 each, eight codes have 1, and the 12 codes of table B have none). It is a check on the gap, not a fine ranking. This is why it has the same weight as the other three numbers and no more.

**After the choice:**
1. VLSP Test 1 (train_dev) is run once, reported in-55 and new-code separately, and nothing is tuned on it.
2. If the owner wants, a round 3 retrains with the real crops of the new codes added, with the epoch count fixed from round 2's choice. Real-new-dev is then no longer independent and is not reported as a dev score.

## 5. Owner's decisions (2026-12-26) and the data as built

### Decisions

1. **Codes.** The 27 codes are approved. P.110b is dropped, and its 2 boxes are used nowhere: not as a code, not as OTHER, and no train crop that touches them is kept.
2. **The 36 real boxes are the real-new dev set.** The VLSP images that hold them, and their near-duplicates, give no train crop. The rest of vlsp_train_clean gives train crops of the 55 codes and of OTHER.
3. **60 synthetic crops per code, not 120.** Only values posted on real roads are used (`synth_signs.py`):
   - **Maximum** (P.127b/c, DP.134): 30–100 in steps of 10, and 120. QCVN 41 B.27 names 120, 100, 90, 80, 60 and 50; the values 30, 40 and 70 are our reading of B.27 g and h. 20 and 110 are left out.
   - **Night maximum** (P.127a): 50–80, because B.27a caps it at 80.
   - **Minimum** (R.306/R.307): 50–100. This is our reading of D.6, "fast roads outside residential areas". The minimum values are the least sure; the owner should check them.
   - **Lanes** (P.127b): values fall from left to right by 10 or 20 per lane, never below 50.
   - **Vehicle groups** (P.127c): values never rise, falling by 0, 10 or 20, never below 40.
4. **Rejected candidates** become OTHER only when two things hold:
   - their crop (with the margin) touches no sign box, either labelled or accepted in the review;
   - the owner said "Dùng" on the second-look page (`build_qwen2_data.py review-rejected`).

   Unseen candidates are not used.
5. **Checkpoint choice.** The score is the mean of R55-dev exact, synth-dev exact and OTHER recall. The two exclusions of section 4 stay. Real-new is reported apart and is never read by `select_checkpoint`; the notebook runs the same function, and a test checks this.
6. **Time.** The estimate is made from round 1's speed, scaled by the longer prompt and including eval time (below). It is over 10 hours, so the owner decides before any training.
7. **Packed with `SMOKE_TEST = True`.** Nothing is trained or uploaded. OTHER is short and is **not topped up**: the shortfall is reported below.

### Counts (2026-12-26, from the review state at packing time)

**VLSP (vlsp_train_clean, 70 images, An pass 1):**
- **Dev side:** 26 images, 36 real-new crops. Nearly all are the 36 boxes of section 4 (P.110a 6, R.306 6, P.131c 5, P.107 4, R.403a 3, P.127c 2, P.107b 2, and 1 each of R.301a, R.420, P.126, W.246a, W.240, R.122, DP.134, P.131b). No near-duplicate added an image.
- **Train side:** 44 images, 44 crops of the 55 codes and 21 OTHER crops.
- **Lost to the dev side:** 42 boxes of the 55 codes and 32 OTHER boxes of at least 32 px sit on dev images, so they are used nowhere.
- **Also skipped:**
  - 15 boxes under 32 px;
  - the 2 P.110b boxes;
  - 2 boxes that are unreadable or have no code;
  - 1 crop that touches a new-code box.

**Roboflow review state at packing time:**
- **Accepted boards of at least 32 px:** 125 on train frames and 493 on dev frames.
- **Rejected candidates usable after the second look:** 363 (69 train, 294 dev). None has been looked at yet, so none is used.

**Main zip** (`kaggle_qwen2_signs.zip`, 80.9 MB, 5393 files; 0 equal to or named after a VLSP file):

| set | train | dev |
|---|---|---|
| R55 (round 1 crops) | 2108 | 504 |
| synthetic, 27 codes | 1620 (60/code, TRAIN frames) | 540 (20/code, DEV frames, seed 20261226) |
| OTHER, Roboflow boards | 125 | 493 |

**VLSP zip** (`kaggle_qwen2_vlsp.zip`, 1.8 MB):
- train: 44 crops of the 55 codes and 21 OTHER crops;
- dev: 36 real-new crops.

**OTHER shortfall (not topped up):**
- **Now:** 146 OTHER crops in a training set of 3918, which is 3.7%.
- **For 15%:** 666 are needed, so **520 are missing**.
- **For 20%:** 944 are needed, so **798 are missing**.
- **Without the VLSP zip:** 533 missing for 15% and 807 for 20%.
- **Where the rest can come from:**
  - the 363 rejected candidates, once confirmed; only the 69 on train frames count towards train, while the 294 on dev frames go to OTHER-dev;
  - accepted boards from the train frames still to review (train: 140 of 3879 at the last count);
  - synthetic outside-list signs, which need their own preview and approval first.

### Time on one T4, estimated from round 1

How the estimate is made:
- Round 1 took 21.0 s per step (batch 8) and 1.22 s per dev image, with a 967-token prompt.
- Round 2's prompt is estimated at about 1,470 tokens, 1.52× round 1. Time is taken as proportional to the tokens, which overstates a little.
- That gives about 32 s per step and 1.85 s per image.
- Setup takes about 0.5 h, and the two image-size checks about 0.3 h.

| case | steps | train | eval | total |
|---|---|---|---|---|
| data as packed (OTHER short), 2 epochs, 4 checkpoints, dev 1573 | 980 | 8.7 h | 3.2 h | **12.8 h** |
| OTHER at 15%, otherwise the same | 1110 | 9.9 h | 3.2 h | **14.0 h** |
| OTHER at 15%, dev trimmed to about 1010 (10 synth/code, 200 OTHER), 3 checkpoints | 1110 | 9.9 h | 1.6 h | **12.3 h** |
| the same at 1.5 epochs | 833 | 7.4 h | 1.6 h | **9.8 h** |

**Every case with 2 epochs is over 10 hours, and over Kaggle's 12-hour session.**
- The notebook continues from its last checkpoint in a second session, as in round 1.
- About 10–14 GPU hours is roughly half the free weekly quota.
- The smoke test prints the measured seconds per step and the estimate it gives.

## 6. Owner's decisions (2026-12-27) and the data as rebuilt

### Decisions

1. **Time:** 1.5 epochs, 3 checkpoints, a short dev list of about 1,010 images, fixed before training.
   - The list uses a fixed seed (20261227) and keeps every measurable code.
   - The "more than 1 point below round 1" exclusion is measured against round 1 on the same R55 images.
   - If the list trims R55, the chosen checkpoint is scored once more on all 504 R55 dev crops, to compare with round 1's 97.0%.
2. **Minimum speeds 50–100:** kept.
3. **Upload:** `kaggle_qwen2_vlsp.zip` and the synthetic crops made from law_db figures may go to Kaggle, as Private datasets deleted after training (owner, 2026-12-26). `docs/status.md` has the table for the dataset names and the upload and deletion dates.
4. **OTHER, target 15%:**
   - **Synthetic part:** crops of codes outside the list, at most 5 per code, never more than half of OTHER, P.110b excluded.
   - **Real part:** the rejected candidates the owner confirmed and the boards the owner accepted on TRAIN frames, at most 3 crops per track.
5. **Notebook:** `SMOKE_TEST = True`. Nothing is trained or uploaded.

### How the decisions are built (`build_qwen2_data.py`)

**The short dev list (`dev_list`):**
- **R55:** all 504 dev crops (`DEV_R55_PER_CODE = None`). It is the list's largest part and holds every measurable code.
  - Round 1's score on these images is computed from round 1's stored wrong answers (`docs/finetune/stage1_signcode/after_wrong.jsonl`, checkpoint-528). It is 0.9702, the same as round 1's figure, because the images are the same.
  - So the chosen checkpoint's R55 score is already on all 504 images, and no extra scoring pass is needed (0 extra hours). The notebook still runs that pass whenever `meta.json` says the R55 part was trimmed.
- **Synthetic:** 10 per new code (270).
- **OTHER:** 200, drawn from the dev OTHER crops after the 3-per-track cap.
- **Real-new:** the 36 real-new crops, reported apart.
- **Total:** 974 + 36 = 1,010. In the final pack, the OTHER part is 113 boards and 87 rejected candidates.
- **How it is fixed:**
  - Each part is drawn with its own `random.Random("20261227:<part>:<code>")`.
  - The list's sha256 is `8047614af80e062c6f0ffe52b8742b86bdbd64f41df427a52d07ee71df8d79df` in the final pack. The first pack's `0b02fc80…` changed because the owner had looked again at more dev rejected candidates before training.
  - It is stored in `meta.json`, and the notebook refuses a `dev.jsonl` that does not match it.
  - The notebook no longer trims dev itself.

**Tracks:**
- A track is a review group: one object followed through a video (`extra_boxes.tracks`).
- The 89 decisions made on the probe page join the group of a grouped candidate on the same frame with IoU ≥ 0.5. The rest are tracked among themselves with the same rule.
- When a track has more than 3 usable crops, the first, middle and last frames are kept.

**Synthetic OTHER (`synth-other`, `review-synth-other`):**
- A code outside the 82 qualifies only when its law_db figure pictures that code alone:
  - the caption names the code exactly, not its family;
  - no other catalog code uses the figure;
  - the figure cuts into one sign.
- Plates and markings are left out.
- This gives **77 codes** (385 crops on Roboflow TRAIN frames, seed 20261227).
- Left out:
  - 70 with only a family figure;
  - 34 whose figure is shared with another code;
  - 10 whose figure cuts into several signs;
  - 6 plates or markings;
  - 3 whose figure is shared with a listed code.
- A code is used only after the owner says "Dùng" on the page, for the same cut-out (its sha256 is checked).
- `pack` adds only as many crops as the 15% target needs:
  - every approved code's first crop, then every code's second, and so on;
  - never more than the real OTHER.

### Counts (2026-12-27)

**Roboflow review progress:**

| part | candidates decided | accepted | groups done / started / untouched |
|---|---|---|---|
| dev boards | 957 / 957 | 559 | 322 / 0 / 0 of 322 |
| dev signs | 122 / 122 | 92 | 84 / 0 / 0 of 84 |
| train boards | 1127 / 3879 | 785 | 285 / 78 / 678 of 1041 |
| train signs | 236 / 449 | 208 | 104 / 1 / 112 of 217 |

**Second look at rejected candidates:**
- **Train:** 220 of 220 seen, 193 used.
- **Dev:** 56 of 294 seen, 54 used.

**Where the 146 OTHER crops of 2026-12-26 came from:**
- 125 accepted boards (≥ 32 px) on Roboflow TRAIN frames, with no per-track cap then.
- 21 VLSP OTHER crops on the 44 VLSP train images:
  - NOT_IN_CATALOG 5, IE.466 3, I.414a 3, IE.465 2;
  - 1 each of I.414b, IE.454, R.415a, R.411, IE.470, IE.473, IE.472a and I.408.

**OTHER now (train):**

| source | crops |
|---|---|
| accepted boards | 403 (642 before the cap, 227 tracks) |
| confirmed rejected candidates | 160 (193 before the cap) |
| VLSP OTHER | 21 |
| **real total** | **584** |
| synthetic outside codes | 0 (none approved yet) |

- **Share:** 584 of 4356, which is 13.4%. 666 are needed for 15%, so **82 are missing**.
- **With synthetic:** approving at least 17 outside codes adds 82 synthetic crops (≤ 584 real), and 15% is reached with no more review.
- **Without synthetic:** 82 more real crops are needed. At 1.09 usable crops per fully reviewed train board group, that is about **75 more train board groups**.

**Main zip:** 79.2 MB, 5268 files, 0 VLSP matches.

### Time on one T4, estimated from round 1 (1.5 epochs, 3 checkpoints, dev 1,010)

| case | steps | train | eval | total |
|---|---|---|---|---|
| as packed now (OTHER 13.4%) | 819 | 7.3 h | 1.6 h | **9.7 h** |
| OTHER at 15% | 834 | 7.4 h | 1.6 h | **9.8 h** |

- **Included:** setup (0.5 h) and the two size checks (0.3 h).
- **Not included:** an extra R55 scoring pass, since the R55 part is complete.
- **Kaggle session:** the run fits in one 12-hour session, with little margin.

### Final pack (2026-12-27, after the owner approved all 77 outside codes)

**Train crops by source** (4438 in all):

| source | crops |
|---|---|
| R55 (Roboflow, 55 codes) | 2108 |
| synthetic, 27 new codes | 1620 |
| VLSP, 55 codes | 44 |
| OTHER: Roboflow boards | 403 |
| OTHER: confirmed rejected candidates | 160 |
| OTHER: VLSP | 21 |
| OTHER: synthetic outside codes | 82 |

- **OTHER share:** 666 crops, 15.0% of training.
- **Synthetic OTHER:** 82 crops, which is all that was missing.
  - They are spread over all 77 approved codes: 72 codes give 1 crop, and 5 codes give 2 (DP.127, I.401, I.402, I.406, I.408, the first five in code order).
  - That is less than half of OTHER.
- **Steps and time:** 834 steps, saved every 278 steps. The estimate is **9.8 h**: 7.4 h of training, 1.6 h of scoring, 0.3 h for the size checks and 0.5 h of setup.
- **The zips:**

  | zip | size | sha256 |
  |---|---|---|
  | `kaggle_qwen2_signs.zip` | 79.7 MB, 5350 files, 0 VLSP matches | `7b89544847475308c0ca0277233c7aabff787fdfbd5ab9f38eed581a2c832364` |
  | `kaggle_qwen2_vlsp.zip` | 1.8 MB | `aa84ca7647d67487094c3641bd477c6fc86d9ab1a17278c352d9a1893a778deb` |

- **`ready_for_full_run`:** true.
  - The notebook's data cell was dry-run on both zips in full mode, and no data check stops it.
  - The remaining checks are round 1's environment checks: GPU, package versions, image sizes and prompt length.
