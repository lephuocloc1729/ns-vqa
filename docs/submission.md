# Submission to the thesis committee

This is the source code of SignCite, as submitted to the committee for the defense, at tag **`v1.2-submission`**
(https://github.com/lephuocloc1729/ns-vqa/tree/v1.2-submission). It is the full system as demoed at
https://signcite.xyz. The code submitted for Review 3 is tag `v1.1-submission` (2026-11-28). The [README](../README.md) is the main guide; this page says how the submitted code relates
to the numbers in the thesis.

## The versions of the code

| Tag | What it is | Use it for |
|---|---|---|
| `v1.2-submission` (this code, `780a721`, 2026-12-08) | The latest system: the benchmarked pipeline plus everything built after the benchmark (below) | Reading the code, the tests, the demo |
| `v1.1-submission` (2026-11-28) | The code submitted for Review 3 | Seeing what changed after Review 3 |
| `v1.0-benchmark` (`4e71a18`, 2026-11-21) | The frozen system of the three private-test runs | Checking the thesis numbers |
| `v1.0-benchmark-repro` (`42a1046`) | `v1.0-benchmark` plus a reproduction mode in `eval/` only | Re-running the private test |

**System A's private-test figures come from `v1.0-benchmark`.** Its configuration is frozen in
`eval/frozen_phase52.json`, and each of the six private runs left a committed record (`eval/private_ran.json`,
`_2`, `_3` for rules only; `eval/private_rag_ran.json`, `_2`, `_3` with the RAG fallback) with the commit it ran
from and the hash of the freeze record. On this code the freeze check no longer matches, by design (see below), so
the private runners refuse to run here; check and re-run the benchmark from the tags:

```bash
git checkout v1.0-benchmark
.venv/bin/python eval/freeze.py check --profile phase52    # prints "matches the freeze record"
```

Re-running the private test is described in the README, "Reproducing the numbers", level 3.

The figures added after Review 3 reuse those stored runs and have records of their own. The ablation's four rows
(3 runs each) are frozen in `eval/frozen_ablation.json` and `eval/frozen_ablation_runs23.json`, with one sentinel
per run (`eval/private_ablation_<row>_ran*.json`). The two baselines and the fallback were re-run once with
Qwen3.5-27B Q4_K_M, outside this code (the baselines' own code and the RAG service); V2 combines System A's stored
rule answers with those fallback answers, with no new Claude call. Every private answer was graded by hand.

## What changed since the benchmark

**In the reasoning code** (`vqa/`, `kb/`, `prompts/`), 11 files, three changes that can change an answer:

1. **A truck's weight on a lane sign is its payload** (`05e4b3b`; `vqa/reasoning/facts.py`, `vqa/kb.py`,
   `kb/sign_catalog.yaml`). On R.412c and R.415a the engine read the number as the gross mass; QCVN 41 D.14 says
   it is the permitted payload. Found in the hand grading of the private test, fixed after it.
2. **"Xe máy" means a two-wheeler** (`f28819f`, `97ee8fa`; `kb/ontology.pl`, catalog). A motorbike with a sidecar
   is no longer in the motorbike class, and P.103a/b/c read "except motorbikes" accordingly. The reading is marked
   as an interpretation, so it shows in proofs but is not counted as a law citation.
3. **The owner's review of the catalog** (`ad87b2c`). All 233 rows were checked by hand against their `law_db`
   article and figure; no row's content changed, only the review fields. The perception check that depends on the
   review state was kept on its old 55 rows, so perception behaves as before.

The other reasoning-code changes add features without changing the benchmarked path: the answer text streams token
by token (`vqa/answer/stream.py`, `vqa/answer/writer.py`, `vqa/llm/client.py`), the RAG fallback is called
from the API (`vqa/answer/rag_fallback.py`), and follow-up questions are rewritten into full questions
(`prompts/followup/v1/`).

**In the product** (`app/`, `web/`, deployment):

- the web app: live streaming of each step, a readable proof view, follow-up questions, a gallery of demo photos;
- the admin site: overview, questions and feedback with CSV export, accounts, live settings, the GPU connection,
  the demo photos;
- deployment: Docker Compose stack with HTTPS, monitoring (Prometheus, Grafana), CI/CD to the demo server, and
  the rented-GPU session modes for the RAG;
- checks: load and stress tests, a red-team pass and user acceptance tests (`docs/results/`).

### After Review 3 (`v1.1-submission` → `v1.2-submission`)

The committee's Review 3 comments led to these changes. Most sit behind switches of the live profile `phase54`
(`app/api/profiles.py`), listed in `LATER_SWITCHES`, so `phase52` and the benchmark are unchanged.

- **No verdict without signs** (#72, always on): with no sign, guide board or signal in the photo, a verdict that
  rests on nothing becomes unknown (`basis: no_signs_in_image`).
- **Road check** (#72, #81–#85, `phase54`): `vqa/perception/scope.py` (`prompts/scope/v6/`) runs on every photo. A
  photo that isn't a road gets one fixed reply; a chart of many signs gets a reply asking for one sign on its own.
- **Rules** (#86, #87, #104, every profile): an entry ban also bans going straight past the sign; R.301a–f ban a
  U-turn; a motorbike or moped of unstated height is taken as at most 2 m (Law 36 art. 33(5)), an interpretation
  the owner reviewed (#110). Interpretations show in proofs and are never counted as law citations.
- **Missing facts** (#103–#108, `phase54`): when a single-claim question is unknown for a missing fact (a time,
  the kind of vehicle), the reply asks for it instead of sending the question to the RAG; a fact the parser found
  missing keeps the rules from answering, and multiple-choice questions go to the RAG (#108); a time plate cut off at
  the photo's edge is completed from its text (#107); a plate the rules can't use leaves its sign's answer unknown
  (#91).
- **Clearer replies** (#88–#90): the fixed texts for out-of-scope questions and missing facts, and sign names with
  their plates in plain words.
- **System B and the system switch** (#73–#80, #100–#102): YOLO26 perception and self-hosted models
  (`vqa/perception/yolo.py`, `vqa/llm/local_client.py`), and, on the live site, a switch to ask the same photo with
  SignCite, B-Qwen or B-YOLO (`app/api/compare.py`).
- **The RAG on Qwen3.5-27B** (#97): one 27B server captions and answers, the model the thesis reports.

## Running it

What each way of running needs (API key, GPU, data, cost) is in the README, "What you need". In short:

- **No key, no data, no cost:** the test suite (`pytest -q`, over 2,600 cases; tests that need the dataset are
  skipped) and the whole stack with a fake pipeline (`docker compose up -d --build`, then http://localhost:8080).
- **The real system:** an Anthropic API key (about $0.01 per question), the dataset for the scene prompt's
  pictograms, and a 24 GB GPU for the RAG fallback only.
- **The live demo:** https://signcite.xyz, until the defense on 2026-12-19.

## The data

The dataset is not in this code. The photos, the legal corpus (`law_db`) and the questions belong to the VLSP 2025
organisers and are distributed under their data agreement; they are sent to the committee separately, for
evaluating the thesis only. How the dataset can be obtained and rebuilt is in
[`docs/data_availability.md`](data_availability.md). Please don't redistribute it, and keep the private test
answers out of any training or tuning, so that the private test stays a clean benchmark.
