# Plan: a second version of the fine-tuned parser (approved, 2026-12-28)

Status: **approved by the owner on 2026-12-28** ("Approve the plan"). GPU sessions still need the owner's go-ahead each time. Version 1 (`docs/plans/finetune-parser.md`) stays frozen and in the thesis whatever happens here. The resit is on 2027-01-20.

## 1. Why, and what can be gained

| Measure | Untuned 9B, `full` | Fine-tuned v1, `mini` | 27B, `full` |
|---|---|---|---|
| Parsing, 83 gold questions | 53 (63.9%) | **66 (79.5%)** | 61 (73.5%) |
| Final answers, train_dev (87), self-hosted system | not run | 60.9% | 64.4% |
| Final answers, private test (146), one run | 48.6% | 46.2% | 49.3% |

v1 parses best on the gold set, but final answers don't improve. None of the gaps in final answers is clear.

**This departs from the approved plan.** That plan trains a second version only if v1 misses 57 of 83; v1 got 66. The reason now is the final answers, seen after grading. The thesis says so.

**Expect a small gain.**
- On train_dev, v1's system misses 34 of 87. In 14 the 27B wrote the same program and also missed, so a better parser alone may not help there. In the other 20 the programs differ; the 27B got only 5 of those right.
- On the private test, SignCite, with Claude as parser, photo reader and writer, scores 54.6%; Claude's photo readings with the 27B as parser and writer score 50.0%. So a much stronger parser and writer together add about 5 points.
- A gain that size can't be proven on sets of 50 to 150 questions. **The aim is a better parser, measured on parsing.** Better final answers would be a bonus.

## 2. What is wrong with v1

From `parser_dev` and train_dev only. The private runs are not used to guide anything.

| Fault | Evidence |
|---|---|
| Valid program, wrong detail: the act (enter for park), which sign is meant, an extra detail nobody asked for | most of the 12 valid but wrong `parser_dev` programs; 4 of the 5 train_dev questions lost to the 27B |
| Answers a question the query language can't express | 5 of the 7 train_dev questions only v1 decided were wrong |
| Invents sign names | 4 of 60 on `parser_dev` |

**Not simply too few out-of-scope examples.** On the 9 out-of-scope questions with checked programs (gold and `parser_dev`), v1 recognises 7 and the 27B 1. The missing examples are questions that look like a known type but aren't, so those are what we add.

## 3. Steps, each with a stop rule

**Step 1. Read the errors (no GPU).** Sort v1's 34 train_dev misses and 16 `parser_dev` errors by cause: parser, photo reading, rules or wording. **Stop if fewer than 8 of the 34 are the parser's fault:** retraining it can't help enough.

**Step 2. Data (no GPU).** Made as before: ChatGPT drafts patterns, code fills them in and writes the programs, the owner reads a random 200 (more than 10 wrong: fix and repeat).
- Pairs that differ in one detail: park or enter, this sign or a named sign, with and without a time.
- Near misses for out of scope: questions that look like a known type but have no program.
- More examples for each sign name (now a median of 5).
- About 27 more real train questions (section 4).

**Step 3. Quick checks at the start of the GPU session, before training.** v1 on the 60 `parser_dev` questions, 44 right to beat:
1. the `full` prompt; 2. the `short` prompt; 3. the better retry (its rule is in the runbook).
A change of 1 or 2 questions counts as no change. If `full` gets 49 or more, stop and ask the owner before training.

**Step 4. Train two candidates** on the same new data, learning rate 1e-4, up to 3 epochs, everything else as in v1:

| Candidate | Prompt | Why |
|---|---|---|
| A | `mini`, with the better retry if it passed step 3 | v1 took 89 minutes this way |
| B | `medium`: `mini`, the list of sign names, and clearer out-of-scope rules | the model can look names up |

B's prompt is several times longer, so its training is too. A 20-step speed test decides: **if B needs more than 8 hours or doesn't fit in 32 GB, drop B.** Not training with `full`: 17,000 tokens per example, and it gives up the short prompt, v1's clearest advantage.

**Step 5. Choose** on `parser_dev` and `parser_dev2` together (about 90 questions), most right wins, a tie goes to the shorter prompt. **Stop if the best isn't at least 5 questions ahead of v1:** keep v1 and leave the new test set unopened.

**Step 6. One final run** on the new test set: v2, v1, the untuned 9B with `full` and the 27B with `full`.
- **v2 replaces v1 in the pipeline only if it gets more right than v1.** Otherwise v1 stays.
- Both versions are reported, with paired differences and ranges. No third version.

**Step 7. Effect on answers** on train_dev, graded by ChatGPT and then the owner, as for v1. Its errors guided v2, so this is a development figure and the thesis labels it so. **No private run and no full-system public run for v2.**

### Step 1 result (2026-12-28): passes, with a small likely gain

Sorted by the assistant from the questions, both systems' programs and the stored photo readings; the photos were not looked at again. This is a judgement, not a measurement.

**train_dev, 34 misses of v1's system**

| Cause | Count | Questions |
|---|---|---|
| **The parser** | **12** | |
| – a better program would likely give the right answer | 6 | `train_138`, `159`, `219`, `269`, `272`, `279` (the 27B got all but `159` right) |
| – probably still not right | 6 | `train_231`, `258`, `325`, `352`, `514`, `515` |
| The writer: right program and right rule result, reversed in the wording | 1 | `train_107`, in both systems |
| Photo reading, rules, or something the query language can't say | 21 | the rest |

- **Stop rule:** 12 is more than 8, so the plan goes on.
- **The likely ceiling is 6 of 87 questions (about 7 points)** if v2 fixed all six and broke nothing. Expect less.

**`parser_dev`, 16 errors:** 4 invented names; 4 with an extra detail nobody asked for; 2 with the wrong sign; 2 of the wrong question type; 2 wrongly called out of scope; 1 out-of-scope question answered; 1 other (`train_480`).

**What this changes in step 2.** Wrongly refusing (3 over both sets) is as common as wrongly answering an out-of-scope question (3). So the new data needs pairs for both sides, not just more out-of-scope questions. Put the most weight on: the act and the sign meant, no added details, and "what does this sign mean / what should the driver do" against the more special question types.

## 4. The question sets

| Set | Size | Used for | Who checks the programs |
|---|---|---|---|
| `parser_dev` | 60 | choosing; already used to guide v1, so optimistic | done |
| `parser_dev2` (new) | 30 real train questions, 12 of them Yes/No | choosing | ChatGPT drafts, the owner corrects |
| More real training questions | about 27 | training | ChatGPT drafts, the owner corrects |
| **`public_holdout` (new test)** | **48 of its 49 questions** (one left out, below) | **the final run, once** | the owner corrects drafts from System A's stored Claude programs |
| Gold (83) and train_dev (87) | | never trained on, no longer a fair test for v2 | done |
| Validation set (110) | | not used | |

- The 57 real train questions are the ones left outside every other set, without near copies of a test question. That is all there are.
- The assistant writes no programs and no question wordings for these sets; it builds the sheets and the checks.
- `public_holdout` was already the approved plan's test set for a second version. It is used for parsing only. Its programs are locked by sha256 before training starts.
- **One test question is left out** (`public_natural_0059`; found 2026-12-28, before any result): version 1 trained on a real question with nearly the same words, so it would be an unfair test.
- 25 of the 27 extra training questions share a photo with a `parser_dev` or `parser_dev2` question. The parser reads only the text, and none shares more than 57% of its words with one of those questions (the limit is 85%).
- **Limits:** 48 questions is a small set (about ±13 points), and some were read for the Chapter 4 error analysis.

## 5. Dates

| Dates | Work | Owner's part |
|---|---|---|
| Dec 28–29 | Step 1, sheets for the new sets | Approve; send prompts to ChatGPT |
| Dec 30–Jan 1 | Step 2 | Check about 106 programs and 200 samples |
| Jan 2–4 | Steps 3–5 | Rent the GPU |
| Jan 5–6 | Steps 6–7 | Grade the new train_dev answers |
| **Jan 8** | **Stop date: whatever isn't finished is dropped and v1 is used** | |
| Jan 8–19 | Thesis, slides, rehearsal | |

**Cut first if late:** candidate B, then step 7. **Never cut:** the locked test set, the single final run.

GPU: one RTX 5090 (32 GB), one or two sessions. A alone needs about 3 hours with setup and checks; B could add up to 8. No Claude API calls.

## 6. Decisions for the owner

1. Train a second version although v1 met its parsing target.
2. Use the 49 `public_holdout` questions as the parsing test set.
3. Check about 106 programs and 200 samples by Jan 1.
4. The stop rules (steps 1, 3 and 5) and the stop date, Jan 8.
5. No private run for v2. (The limit on private runs was lifted on 2026-12-28; version 1 with the full prompt runs there once. A run for v2 would need the owner's word.)
