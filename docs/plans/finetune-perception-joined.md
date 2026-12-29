# Plan: the fine-tuned sign model joined to the 27B, one GPU rental (2026-12-29)

Status: **approved by the owner (2026-12-29: "Prepare both rows"); step 1 is built and rehearsed, no GPU rented yet.** It replaces `finetune-perception-small-test.md`: that route needed the model converted for another server, and a second rental if it passed.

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
