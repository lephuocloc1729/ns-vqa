# Plan: the committee's Review 3 comments (proposed, 2026-12-01)

Status: **proposed, not approved.** The defense is on 2026-12-19. Nothing here touches the benchmark: tag `v1.0-benchmark`, the 3 private runs and their numbers stay as reported.

The committee asked for three things:

1. Fix the bug: for a random photo with no road and no signs, the system says a car may go straight.
2. Add YOLO and compare it with the API version.
3. Add a self-hosted LLM and compare it with the API version.

## Owner decisions (2026-12-01)

- **Two separate systems:** A, the Claude API; B, YOLO + self-hosted. No hybrid.
- **A, yes:** the no-signs answer ships directly, without the RAG fallback.
- **B, scope check (owner, 2026-12-01):** SignCite supports road photos only. A non-road photo gets one fixed reply for every question. There's no verdict, no rules and no RAG. See part 1.
- **D, private test:** the owner lifts the 2026-11-25 "no more benchmark runs" rule **for this comparison only**. Runs go through new runners with their own sentinels. The 3 frozen phase52 runs and their numbers stay as reported. The private answers are still read only by the scoring code.
  - **3 runs of System B** (owner, 2026-12-01), reported as mean and spread like System A, never the best run, with nothing tuned between runs. System A keeps its 3 frozen phase52 runs (82.2% mean) as its private figure.
- **System B's numbers and plates:** a local vision model reads them.

## 1. The empty-scene "yes" (fix first)

**Cause (reproduced offline, no API).** When perception returns a scene with no signs, `permitted` is closed-world: nothing forbids the action, so the engine says `yes`. `Engine().answer(scene(), Verify(Permitted(go_straight, car)))` gives `yes` with no basis; turn_left and park give `yes` too. `trigger()` ships a `yes` as it is, so neither the fallback nor the writer stops it.

**The owner's failing case (2026-12-01, signcite.xyz):** a classroom photo with "xe ô tô có thể chạy vào được không?" was answered "Có. Trong ảnh không có biển nào hạn chế xe ô tô đi vào." (rules, 6.9 s, $0.0037). The proof is `clears([], …)` in `kb/query.pl:45`: with no sign group left, it proves `\+ restricting_scene_sign(_)` (negation as failure) and returns `why: no_restricting_sign`. On a scene with no signs at all, that negation is vacuous.

**Fix, in two layers:**

- **Rules (no API, can land first; both systems share it).** In Prolog, so the engine still owns the conclusion: `clears([], …)` applies only when the scene has traffic-control evidence (at least one sign, guide board or signal). Otherwise the claim gets an `unknown` reason `no_traffic_signs_in_image`, citing a `rule_source` with `law_id: interpretation`. If a scene has no signs, guide boards or signals (*no traffic-control evidence*), a closed-world answer is not shipped as a plain yes or no. Verdict `unknown`, `basis: ["no_signs_in_image"]`, and a fixed note: "Không thấy biển báo giao thông nào trong ảnh, nên không thể kết luận theo biển báo." Covers `permitted`, `speed_ok`, `required`, `exists_violation`, `which_vehicles`, `ban_times`. Exact questions like "Có biển cấm đỗ không?" → "no" are kept, because there the empty scene *is* the evidence.
  - The pipeline answers this case directly, without the fallback. The RAG would otherwise get a cat photo and might invent an answer too. *(Decision A.)*
  - Tests: an empty scene for every intent above, and an API test with the fake pipeline.
- **Not a road photo: one fixed reply (decision B).**
  - **When it runs:** a small scope check runs only when perception returns no signs, guide boards or signals. The scene prompt is unchanged: 0 of the 39 cached scene-v5 results on dataset photos were empty, so System A's benchmark behaviour is unaffected.
  - **System A:** one small Claude call, behind the spend guard, about $0.002, asking "road scene or not; if not, what place".
  - **System B:** its local vision model answers the same question.
  - **Output:** `road` or `not_road` plus a short place name. Cached with the scene, so follow-ups cost nothing.
  - **`not_road`:** every question gets one fixed reply, with no parser verdict, no rules and no RAG: "Ảnh này là {place} (không phải cảnh đường giao thông). SignCite chỉ hỗ trợ ảnh có đường giao thông hoặc biển báo; hãy gửi ảnh khác." The answer is marked `answered_by: scope_check` with `basis: ["not_road_image"]`, so the UI and metrics show it apart from the rules' answers.
  - **`road` with no signs:** the rules fix above. The "nothing forbids it, so yes" shortcut is blocked, and general-law rules (e.g. Circular 38 speeds) still run.
  - **If the check fails or is unsure:** treated as `road`, so we never refuse a real road photo because of an error.
  - **Test:** our own photos, none from the dataset: classrooms, offices, food, animals, plus a basement car park, a petrol station and an empty road. The target is every non-road photo refused and no road photo refused. The results table goes in the thesis.

The frozen phase52 profile stays as it was for reproduction. The fix goes into a new profile `phase53`, which the demo server and the API would run.

## 2. YOLO

The dataset has no sign boxes, so YOLO needs labels:

- **Labels:** pseudo-labels from our own Claude scene outputs on **train images only** (cached scenes, model outputs, 256 so far), plus pictograms from law_db pasted onto train backgrounds for rare codes. No public or private images go into training. An external Vietnamese sign-detection set (for example Zalo AI 2020) is possible only with your approval of its licence. *(Decision C.)*
- **Model:** YOLO11n/s (Ultralytics, AGPL-3.0: fine for a thesis, but it's a licence to name), fine-tuned on the rented GPU, about 1 hour.
- **Use:** YOLO is System B's whole sign perception: boxes and codes, with the numbers read locally (part 4).
- **Inference guard:** the weights become a versioned file under `models/` (gitignored, manifest with sha256). No train lookup at inference.

## 3. Self-hosted LLM

The RAG and the baselines already run Qwen3.5-9B locally; `services/rag` also references Qwen3-VL-8B. The new system replaces each Claude call with a local model and keeps the same rules engine:

| Stage | API version (phase52) | Local version |
|---|---|---|
| Perception | Claude (scene v5) | Qwen3-VL-8B (same scene schema, structured output through vLLM / llama.cpp grammar), optionally YOLO boxes first |
| Parser | Claude (parser v18) | Qwen3.5-9B with the same prompt and wire schema |
| Writer | Claude (writer v3) | Qwen3.5-9B, or template answers only |
| Fallback | RAG (local already) | same |

Code: a `vqa/llm/local_client.py` behind the same interface as `client.py`, chosen by a profile setting. The spend guard doesn't apply to local calls. GPU time on vast.ai is the cost (about $0.5–1 an hour on an RTX 5090).

## 4. Comparison

**Two separate systems (owner, 2026-12-01).** There is no hybrid of YOLO and Claude:

| | System A: API | System B: YOLO + self-hosted |
|---|---|---|
| Perception | Claude (scene v5) | YOLO26 (LexiSignVQA checkpoint), with a local VLM or OCR for the numbers and plates |
| Parser | Claude (parser v18) | local LLM (Qwen3.5-9B, llama.cpp) |
| Writer | Claude (writer v3) | local LLM, or template answers |
| Rules | same Prolog KB and engine | same |
| Fallback | RAG (local) | RAG (local), or off |

Both systems get the empty-scene fix from part 1, since it lives in the shared rules. The not-road message in System A can't come from YOLO, so it comes from the rules fix alone, or from the scene v8 field (Decision B).

- **Systems:** A and B, each with the RAG fallback on and off.
- **Metrics:** accuracy (judge plus your hand grade where you want it), rule coverage, perception sign recall/precision against your hand-checked scenes, latency, cost per question, VRAM.
- **Which questions** *(Decision D)*:
  - the **public test** (100 questions; no longer held out since 2026-11-21, so the numbers are comparative, not unbiased);
  - and/or the **train_dev set** (87 questions);
  - the **private test** only if you lift the 2026-11-25 "no more benchmark runs" rule for this comparison. Otherwise the private numbers stay the API version's only.
- **Bug check:** a small set of non-road photos (ours, not from the dataset; for example 20 photos of rooms, food, animals). Every system should answer "no signs / not a road" and never yes.

## Reuse from the earlier project (LexiSignVQA, `~/UNIVERSITY/Capstone/NeuroSymbolic`)

Surveyed on 2026-12-01. LexiSignVQA is the project already reported as a baseline (78.1% on private). Its VTSDB100 dataset folder was deleted. The trained weights and their records are still on disk.

**YOLO: ready to use, no new training needed.**
- **Weights:** YOLO26 checkpoints trained on VTSDB100 + TT100K (92 classes) on an RTX 5090. Each has args, results.csv, a log and sha256 records. Test-split scores (`artifacts/yolo26m_min600_keepall_bs48/test_evaluation/four_models_comparison.csv`):

  | Model | Precision | Recall | mAP50 | mAP50-95 |
  |---|---|---|---|---|
  | yolo26s_original | 0.940 | 0.880 | 0.926 | 0.771 |
  | yolo26m_original | 0.945 | 0.911 | 0.945 | 0.790 |
  | yolo26m_min600 | 0.947 | 0.907 | 0.941 | 0.786 |

  These are VTSDB100 test figures, not VLSP figures.
- **Class map:** `src/deps/detection/yolo26s.py` maps each class to a QCVN code, an article, and attributes such as P.106b at 2.5 t or P.131b on odd days.
  - 79 of the 92 classes map to a code in our catalog (`kb/sign_catalog*.yaml`).
  - 10 map to codes we don't have, such as P.108, P.121, P.129 and I.437, or to the old project's own LOCAL.001/002. These would become unreadable signs of their visual category, which our rules already handle.
  - 3 have no single code: `speed_limit`, `min_speed_limit` and `other_prohibition_signs`. The number on the sign has to come from OCR or a VLM.
- **What YOLO does not give:** plates, text, the value on speed or weight signs, lanes, guide boards. So the useful pipelines are:
  - **YOLO-only scene:** shows what boxes and codes alone achieve.
  - **YOLO boxes + VLM:** YOLO finds and names the signs, then a VLM (Claude or a local one) reads the plates and numbers on the crops.
  - The old project's PaddleOCR association code (`src/core/extract_signs.py`) is an option for the numbers.
- **"No sign found":** an empty YOLO result also feeds part 1 (decision B) at no API cost.
- **Licence and provenance to settle (Decision C):**
  - VTSDB100's source and licence aren't recorded in the old repo.
  - TT100K is CC BY-NC.
  - Ultralytics YOLO26 is AGPL-3.0.
  - We can't check VTSDB100 against VLSP images for duplicates now that the dataset is deleted. The thesis has to state this, or the dataset has to be fetched again to run `eval/find_duplicates.py`-style hashes against it.

**Self-hosted LLM: setup is reusable, glue is new.**
- **Qwen3.5-9B Q4_K_M:**
  - Served with llama.cpp on vast.ai, with schema-constrained JSON and one retry with the validator's feedback.
  - `docs/qwen3_5_9b_q4_public_intent_test.md` is the build and run runbook. Our parser needs exactly this setup: wire schema → JSON schema → llama.cpp `json_schema`.
- **Gemma 3 12B:** behind an OpenAI-compatible endpoint, either Ollama or `scripts/serve_hf_gemma_openai.py` (BF16, HF transformers, vision-capable). It could serve local perception on crops.
- **Not reusable:**
  - its intent schema, Python reasoner and answer prompts, because our DSL, Prolog KB and writer replace them;
  - its few-shot retrieval by question similarity, which our leakage guard forbids inside `vqa/`.

**What this changes in the plan:**
- **Part 2:** no labelling or training. The work becomes `vqa/perception/yolo.py`, which turns YOLO output into our `SceneGraph`, plus copying the chosen checkpoint into `models/` with a manifest. It saves about 2 days and the GPU training cost.
- **Part 3:** one OpenAI-compatible `local_client.py` covers both llama.cpp and Ollama.
- **Framing for the committee:** LexiSignVQA already is a "YOLO + self-hosted LLM" neuro-symbolic system, and the thesis compares it on private (78.1%). The new runs isolate each component inside one system: same rules, with YOLO or Claude perception, and a local or Claude parser and writer.

## Cost estimate (to be confirmed before any spend)

- Part 1, rules layer: $0.
- Part 1, scene v8 warm on 100 public images: about $3–5 of API.
- The API runs for the comparison: about $1–2 a run on 100 questions, already cached for phase52.
- GPU: about 6–10 hours over the work, about $5–10.

## Order

1. Rules fix + tests + the non-road photo set (1 day). PR, deploy to signcite.xyz.
2. Local LLM client and the fully local run (2–3 days).
3. The YOLO adapter (reusing the LexiSignVQA checkpoint and class map) and the two YOLO systems (1 day).
4. Comparison table, thesis section (Chapter 4 / 5) and slides (1–2 days).

## The GPU session for System B's private runs (added 2026-12-01)

All on one rented GPU, in this order. Each step must pass before the next.

1. **Start the servers.** Start llama-server with Qwen3.5-9B Q4_K_M (`--alias` = the parser and writer id) and a vision model (Qwen3-VL-8B or Gemma 3 12B, its own alias), following `docs/runbooks/local-llm.md`. Set `VQA_LOCAL_*`. Copy the YOLO checkpoint to `models/` as `models/README.md` says. Install the extras: `pip install -e '.[dev,yolo]'`.
2. **Smoke test.** Ask a few train or public_dev questions through profile `system_b`. Check that the parser's programs are valid, the reader reads speed numbers, and a non-road photo gets the scope reply. If a role fails, change the model or server setting now, never after the record is written.
3. **Write and commit the record.** Run `eval/freeze.py write --profile system_b`, then commit `eval/frozen_system_b.json` and push. The runner needs a clean tree.
4. **The three runs.** `eval/e2e_private_system_b.py run --run 1 --confirm-frozen --max-spend 1`, then `--run 2` and `--run 3`. Commit each sentinel. Nothing changes between runs.
5. **Report and grade.** Report the mean and spread next to System A's 3 runs. The owner hand-grades from `owner_grading_system_b.csv`.

