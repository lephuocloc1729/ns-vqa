# Small test: the fine-tuned 9B with today's scene prompt (2026-12-29)

Status: **replaced on 2026-12-29 by `finetune-perception-joined.md`, before any GPU was rented.** **approved by the owner (2026-12-29: "Approve, start step 1"); step 1 is done, no GPU rented yet.** Follows `finetune-perception-9b.md` (part 10 has its result).

## 1. The question

The fine-tuned 9B learned to answer with sign names and boxes only. **Given today's scene prompt, does it still write a full reading** (names, numbers, plates, lanes), and are its sign names better than the 27B's? If so, it could take the 27B's place in reading photos. If not, this work ends with the result we have.

No training. No private photo, question or answer is used.

## 2. What it is compared with

Set T: 36 hand-checked train photos. The 27B and the untuned 9B already read them with the same prompt and server version, so **only the fine-tuned 9B has to run.** Stored results, scored 2026-12-29:

| On set T, today's scene prompt | Untuned 9B | 27B |
|---|---|---|
| Photos with a complete reading (of 36) | 34 | 35 |
| Round and triangular signs, F1 (75 signs) | 61.5% | 69.4% |
| All signs, F1 (120 signs) | 45.2% | 67.3% |
| Numbers read right (of 17) | 12 | 16 |
| Signs with a plate where a plate was given (of 16) | 8 | 6 |

The last row only counts that a plate was reported, not that its text is right.

## 3. The rule, fixed before the run

**Go on to a private plan only if all five hold:**

| Check | Needed |
|---|---|
| Complete readings | at least 34 of 36 |
| Round and triangular signs, F1 | above 69.4% (the 27B) |
| All signs, F1 | at least 62.3% (at most 5 points below the 27B) |
| Numbers read right | at least 15 of 17 |
| Signs with a plate given | at least 5 of 16 |

**If any fails, we stop:** no second prompt, no new training, no private run. The owner decides anything else.

- The all-signs row matters because this model would replace the whole reading, and its training skipped boards.
- **36 photos are few.** Passing shows the idea is worth a private run, not that the model is better than the 27B. Set T was also used to judge the pilot, so its figures are not reported as a final result.

## 4. Steps

**Step 1. On the Mac, free (assistant).**
1. Convert the kept adapter (`full/adapter_epoch2`) to the server's format. If the Mac can't, do it on the GPU machine.
   - **Done here:** a copy with the parser adapter's layer names (`signs_9b/serve/adapter`). Its 256 names and shapes equal the parser adapter's, which the converter already read, and its numbers are unchanged.
   - **Moved to the GPU machine:** the conversion itself. The converter comes with llama.cpp, which isn't on the Mac and is needed there anyway.
2. Let `sign_photos answer` read the 100 held-out photos too, and add a `small-test` command that prints the table above and the verdict, with tests. **Done.** It gives the same figures for the stored readings as the table in part 2.

**Step 2. The owner rents one GPU:** RTX 5090 (or another card with 24 GB or more), CUDA PyTorch template, 60 GB disk. The assistant checks the network speed first.

**Step 3. On the GPU (assistant).**
1. Build llama.cpp `441d045`, download the 9B and its picture file, compare the 9B's hash with the recorded one, and start the server with the adapter.
2. **Check that the served model is the trained one:** it reads the 100 held-out VTSDB100 photos with the short training prompt. Its F1 must be within 5 points of the 83.2% measured in the training software. If not, merge the adapter into the model and check once more. **If that fails too, stop.**
3. It reads set T once with today's scene prompt, with a connection that reopens by itself.

**Step 4. Score and finish.** Copy the results, compare hashes, print the verdict, record it here. The owner approves destroying the machine.

## 5. Time and cost (estimates)

| | |
|---|---|
| Owner | rent and destroy the machine; no grading |
| GPU | 1 to 2 hours, about $1 to $2 |
| Claude API | no calls |

**Stop if** the server doesn't run with the adapter within 2 hours of renting.

## 6. If it passes

A separate short plan for the owner's approval, before any private photo is read:
- a run on train_dev questions first, against the same system with the 27B reading the photos;
- then one private run with its own freeze record, sentinel and run id, reported whatever it gives;
- the owner grades only the new answers.
