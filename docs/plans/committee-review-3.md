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
| Perception | Claude (scene v5) | YOLO26 (the earlier project's checkpoint), with a local VLM or OCR for the numbers and plates |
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

## Reuse from the earlier project (`~/UNIVERSITY/Capstone/NeuroSymbolic`)

Surveyed on 2026-12-01. The earlier project is the owner's own earlier capstone work. Its VTSDB100 dataset folder was deleted. The trained weights and their records are still on disk.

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
- **Framing for the committee:** the new runs isolate each component inside one system: same rules, with YOLO or Claude perception, and a local or Claude parser and writer.

## Cost estimate (to be confirmed before any spend)

- Part 1, rules layer: $0.
- Part 1, scene v8 warm on 100 public images: about $3–5 of API.
- The API runs for the comparison: about $1–2 a run on 100 questions, already cached for phase52.
- GPU: about 6–10 hours over the work, about $5–10.

## Order

1. Rules fix + tests + the non-road photo set (1 day). PR, deploy to signcite.xyz.
2. Local LLM client and the fully local run (2–3 days).
3. The YOLO adapter (reusing the earlier project's checkpoint and class map) and the two YOLO systems (1 day).
4. Comparison table, thesis section (Chapter 4 / 5) and slides (1–2 days).

## The GPU session for System B's private runs (added 2026-12-01)

All on one rented GPU, in this order. Each step must pass before the next.

1. **Start the servers.** Start llama-server with Qwen3.5-9B Q4_K_M (`--alias` = the parser and writer id) and a vision model (Qwen3-VL-8B or Gemma 3 12B, its own alias), following `docs/runbooks/local-llm.md`. Set `VQA_LOCAL_*`. Copy the YOLO checkpoint to `models/` as `models/README.md` says. Install the extras: `pip install -e '.[dev,yolo]'`.
2. **Smoke test.** Ask a few train or public_dev questions through profile `system_b`. Check that the parser's programs are valid, the reader reads speed numbers, and a non-road photo gets the scope reply. If a role fails, change the model or server setting now, never after the record is written.
3. **Write and commit the record.** Run `eval/freeze.py write --profile system_b`, then commit `eval/frozen_system_b.json` and push. The runner needs a clean tree.
4. **The three runs.** `eval/e2e_private_system_b.py run --run 1 --confirm-frozen --max-spend 1`, then `--run 2` and `--run 3`. Commit each sentinel. Nothing changes between runs.
5. **Report and grade.** Report the mean and spread next to System A's 3 runs. The owner hand-grades from `owner_grading_system_b.csv`.


## 5. Perception comparison on train_dev: B-YOLO against B-Qwen (approved, 2026-12-02)

Status: **approved by the owner (2026-12-02: "Approve, start").** It adds no private run: System A's 3 runs and System B v1's and v2's private figures stay the official results. This part explains where the gaps come from.

**Why.** System B v1 against v2 changes two things at once: the perception (YOLO first against the vision model first) and the model size (9B and 8B against 27B). So it doesn't say what YOLO itself is worth. Here only the perception differs.

### The two systems

| | **B-YOLO** | **B-Qwen** |
|---|---|---|
| Sign codes | YOLO alone (its class is final) | Qwen3.5-27B reading the whole photo (scene v5) |
| Numbers and text | the 27B reads crops around YOLO's boxes: the number or text on each sign, and the plates below it | the same full-photo read |
| Guide boards | not read (YOLO has no class for them) | read (guide reading, as in v2) |
| YOLO backup | — | none |
| Parser, writer | the 27B (parser v18, writer v3), the **same programs** for both systems | the same |
| Rules, fallback | the same engine; answer fallback off (rules only) | the same |

System A is the reference, with its existing train_dev figure (69.0%) and its private figure; it isn't run again. The names stay as they are: B-YOLO and B-Qwen here, System A, System B v1 and System B v2 for the private results. The thesis may present them in capability order (B-YOLO, B-Qwen, A); its development section says that A was built first.

### B-YOLO's reader (owner, 2026-12-02: YOLO decides the code; the reader reads only numbers and text)

- **YOLO's class is final.** The reader is never asked for a code and can't change one. `other_prohibition_signs`, which reader v1 named, stays `UNKNOWN` (a red-bordered circle), so the engine's unreadable-sign handling applies to it.
- **One call per detected sign.** The crop is the sign's box widened by about 30% on each side and extended downwards by about 1.5 times the sign's height, where plates are mounted. It stops above the next detected sign below, so it never takes in a second sign.
- **What it returns:**
  - **The sign's number,** kept only when YOLO's catalog row takes one (a `value`, `max_speed` or `min_speed` effect in `kb/sign_catalog.yaml`): for example speed (P.127, R.306), weight (P.106b, P.115, P.116), height (P.117) and width (P.118). The number read replaces the value implied by YOLO's class, as on P.106b.
  - **Each plate's text, verbatim,** and what it says, in the scene schema's plate fields: time windows, days, vehicle words, distance, and `local` for a non-standard plate. Python sets the plate kind from those fields (a plate that gives both vehicles and times becomes a vehicle plate and a time plate; only the first local plate is kept); the reader names no code, and plates get none.
- **Not read** (the limits of the approach, stated in the thesis):
  - plates with pictograms only (a truck or motorbike icon, no words), and lane plates with arrows;
  - signs YOLO missed;
  - guide boards.
- **Engine:** the 27B, with a new prompt version `prompts/yolo-reader/v2/`. Reader v1 and `system_b`'s freeze record are unchanged. No OCR engine: turning raw OCR text into plate fields would need hand-written rules, and an OCR row is out of scope.
- **Where the prompt is developed:** `data/splits/reader_dev.json`, 27 train photos with numbered signs or plates. The pool is the 70 train images outside train_dev and the validation set and in no near-duplicate group with them or with a public or private image (`data/splits/duplicates.json`). 16 were chosen from System A's cached train scenes (model outputs, a reference, not gold) and 11 by eye from the pool images with no cached scene. `eval/compare_perception.py reader-check` writes B-YOLO's scenes for them. train_dev is used once, for the comparison.

### Code (no GPU)

1. **Profiles** in `app/api/profiles.py`, with every new switch in `LATER_SWITCHES` so no freeze record changes:
   - `system_b_yolo`: `system_b` with reader v2 and `read_plates: true`, every role on the 27B;
   - `system_b_qwen`: `system_b2` with `yolo_backup: false`.
2. **The reader** (`vqa/perception/yolo_reader.py`, `vqa/perception/yolo.py`): the plate crop, reader v2's request and reply, numbers only for the catalog rows above, and plates as `Plate` objects. With reader v1, `system_b`'s behaviour is unchanged.
3. **The comparison script** (`eval/compare_perception.py`, eval code only; commands `reader-check`, `parse`, `run`, `estimate`, `judge`, `report`):
   - It parses each train_dev question once with the 27B and stores the programs.
   - For each system it replaces the pipeline's parser with one that returns the stored result, so both systems run the same programs.
   - It writes per-question records to the gitignored `eval/runs/`.
   - B-Qwen reuses the 27B's cached train_dev scenes in `cache/scenes/system_b_dev/`.
4. **Tests** against the fake local server: crop geometry, a code never taken from the reader, numbers kept only for value rows, plates parsed into fields, the unchanged `system_b`, and the stored-program parser.

### GPU session (about 2–3 hours, about $2)

1. Start the 27B as in `docs/runbooks/local-llm.md` 4b, and forward port 18082.
2. Check reader v2 on the 27 development photos (`reader-check`). Fix the prompt only here, before train_dev.
3. Parse the 87 train_dev questions once, then run B-YOLO and B-Qwen.
4. Destroy the instance.

### Scoring and report

- **Judge:** the Claude Opus judge (`eval/judge.py`), the same one as the private runs, for both systems' answers. The cost estimate is about $0.5; the owner approves it before any spend, behind the spend guard.
- **Metrics:**
  - decided, right on decided, and overall (undecided = wrong), as in the private table;
  - the causes of undecided answers;
  - seconds per question.
- **Question by question** (train_dev can be read): every question where the systems differ, with its cause: missed sign, wrong YOLO class, unread plate, misread number, or guide board.
- **Reading it fairly:**
  - Paired differences with confidence intervals; with 87 questions, gaps under about 5 points aren't clear evidence.
  - B-Qwen's perception was developed on train_dev (as v2), so its score there is a little optimistic. B-YOLO's reader isn't.
  - One run per system: the 27B's private runs varied by less than 1.5 points.
- **Results** go in `docs/status.md`, then a thesis section and slides.

### Not done

- A YOLO-only row (no reader): it can't read numbers or plates, so the thesis covers it in one sentence.
- Claude's scenes with the 27B parser, which would split System A's lead into perception and parsing. Proposed as part 7 (2026-12-05).

## 6. phase54: the road check on every photo, with sign charts (approved, 2026-12-04)

Status: **approved by the owner (2026-12-04: "Approve, build it").** Live server only (owner, 2026-12-04: "this road check only for the live server, not on benchmark or dev set"). It changes no recorded figure: System A's benchmark is `phase52`, the dev runs use their own frozen profiles, and System B's private runs (`system_b`, `system_b2`, built on `phase53`) are final.

**Why.** The owner's test photos include a printed chart of the prohibitory signs: about 50 signs on a poster, not a road. Under `phase53` the road check runs only when perception finds nothing, so a chart is answered as a road photo. The engine's `sign_charts` switch (more than 20 signs → closed-world yes/no become unknown) has two gaps: it depends on perception counting more than 20 signs, and its "unknown" goes to the RAG fallback on the live server, which may invent an answer. The dataset itself has chart photos with sign questions ("Biển nào là biển cấm đỗ xe?"), so a chart must not be refused outright.

### What changes (profile `phase54` = `phase53` + `scope_always`, road check prompt `prompts/scope/v2/`, then v3 after the first survey)

1. **The road check runs on every photo,** in parallel with the parser, not only when the scene is empty. Cached per image like v1 (scene cache region record: image hash, model, effort, prompt version), so follow-up questions on the same photo cost nothing. System A: about $0.001 per new photo (Haiku).
2. **Three outcomes** (`scene_kind`): `road`, `sign_chart` (a poster, textbook page, table or sheet of signs, not mounted by a road), or `other` (indoor rooms, people, animals, food, documents, screenshots, nature with no road; from v4, owner 2026-12-04: "this app is only for road photos", also car parks, petrol stations, car showrooms and vehicles off the road, while a road photo with one of them beside the road stays `road`; from v5, drawn road scenes such as driving-test "sa hình" pictures, and maps). As in v1, **when unsure, `road`**, and a failed call is `road`, so a real road photo is never refused because of a doubtful check.
3. **What each outcome does:**
   - `road`: as `phase53` (with an empty scene, the fixed "no signs" text as now).
   - `other`: the existing fixed reply for every question (`answered_by: scope_check`, `basis: ["not_road_image"]`), returned as soon as the parse and the road check are done, without waiting for the scene read (owner, 2026-12-04).
   - `sign_chart` (revised by the owner, 2026-12-04, after a live test: "biển thứ 3 từ trái qua phải hàng trên cùng có ý nghĩa gì?" got a confident wrong answer, because the parser has no grid position and perception reads a dense chart of small signs poorly):
     - **every question gets one fixed reply** (owner, 2026-12-04, after a second live test: "Xe ô tô có được dừng xe trong hầm đường bộ không?" was answered from the chart's P.130, so even general-law questions are not answered on a chart): "Ảnh này là bảng tổng hợp biển báo, không phải cảnh đường thực tế. Hệ thống chưa đọc chính xác được từng biển trên bảng; hãy cắt riêng biển bạn muốn hỏi và gửi lại." `answered_by: scope_check`, `basis: ["sign_chart_image"]`, returned as soon as the parse and the road check are done, without waiting for the chart's scene read.
     - *Earlier on 2026-12-04:* first only driving questions got a chart reply and sign questions were answered from the chart; then questions that don't depend on the photo were still answered.
4. **Not changed:** the engine's `sign_charts` switch stays as a backstop on photos called `road`; on photos called `sign_chart` it is skipped for that call (`Engine.answer(chart_guard=False)`); since every chart question now gets the fixed reply, that path is no longer reached on a chart; the scene prompt, `phase52`, `phase53`, System B's profiles. `scope_always` and the v2 prompt are a new switch and version, so no freeze record changes (`LATER_SWITCHES`).
5. **Tests:** fake clients for each outcome × an intent from each group; v1 behaviour unchanged under `phase53`; a cached outcome makes no second call; a failed call is `road`.

### Before the server switches: two measurements (owner approves each cost first)

1. **The dataset survey (only the road check, no questions answered; `eval/scope_survey.py`).** v2 on the 60 train_dev photos, the 45 public_dev photos and the 27 `reader_dev` train photos, 132 photos, about $0.16, behind the spend guard. Target: **0 photos called `other`**, and `sign_chart` only on real charts (each one listed; these photos may be read). This is what supports "phase54 answers dataset photos as phase52 does". Never on public_holdout question by question, the validation set or private photos.
2. **The non-road check** (`eval/nonroad_check.py`, switched to `phase54`, folders `not_road/`, `chart/` and `road/`, three driving questions and one sign question) on the owner's photos in `~/nonroad_photos/`: about 20 non-road photos, at least one sign chart, the 7 demo road photos, and about 5 road photos with no signs (an empty road, a car park, a petrol station). Target: every `other` photo gets the fixed reply on every question; on a chart, driving questions get the chart reply and a sign question is answered; no road photo is refused. About $0.30.

A prompt fix found by either measurement is a new version (v3) and both are re-run. Then the API and demo server move to `phase54` (a deploy, with the owner's go-ahead), and the results table goes in the thesis.

## 7. The ablation on the private test: YOLO, Qwen and Claude perception with the same self-hosted language side (approved, 2026-12-05)

Status: **approved by the owner (2026-12-05: "Approve, build it").** It is **a new owner exception to "no more private runs"** (owner, 2026-12-05: "Private"), recorded in `CLAUDE.md`. One run per new row, nothing tuned before or between them, and nothing changes on the live server. System A's 3 frozen runs and System B v1's and v2's private figures stay the official results; this table explains them. It replaces part 5's "Not done" item (Claude's scenes with the 27B parser) and, for this table only, the 2026-12-01 decision "no hybrid": the hybrid row is a measurement, never a system run elsewhere.

**Why (owner, 2026-12-05).** The committee asked "YOLO against the Claude API" and "a self-hosted LLM against the Claude API". Today each is answered by systems that differ in several things at once. One table, one change per step, answers both. **Private, not train_dev or public (owner, 2026-12-05):** nothing was tuned on private, while B-Qwen's perception was developed on train_dev and System A was tuned on public_dev; private has the most questions (146); and the table sits next to the official private table.

| # | Perception | Parser + writer | Source of each part |
|---|---|---|---|
| 1 | YOLO (+ the 27B reading numbers and plates, reader v3) | Qwen3.5-27B | YOLO read live; programs stored |
| 2 | Qwen3.5-27B, whole photo, no YOLO backup | Qwen3.5-27B | scenes and programs stored |
| 3 | Claude (System A's scenes) | Qwen3.5-27B | scenes and programs stored |
| 4 | Claude | Claude | System A's run 1 answers, stored |

- **Rows 1 → 2 → 3:** only the perception changes. **Row 3 → 4:** only the parser and writer change, with the same scenes.
- **The same programs for rows 1–3:** the 27B's parses from System B v2's private run 1 (`system-b2-f5d2fdda3b4c`), as part 5 used one parse for both systems.
- **Row 2 is B-Qwen:** B v2 run 1's own vision-model scenes, with the YOLO backup off (B v2's backup ran on 1 of 104 photos, where the 27B's read was cut off, `LLMTruncated`; with no backup that photo keeps its failed read, as B-Qwen does). Its official figure (B v2, 3 runs, 50.6%) stays as reported.
- **Row 3 is new:** System A's run 1 scenes (`a51605785ace`) with the 27B's programs and writer.
- **Row 4 is System A's run 1** as answered (55.1% is the 3-run mean); its answers are graded again with the other rows' (below, by the owner by hand), so the four rows are graded alike.
- The thesis tells it in this order (YOLO, Qwen, Claude); its development section says that System A was built first. Names stay as they are (B-YOLO, B-Qwen, System A); row 3 is "Claude perception + Qwen".

**Free check already made, on train_dev (2026-12-05, engine only, no model call):** with System A's scenes and the 27B's programs the rules decide 69 of 87 questions (System A: 74; the 27B's parser marks 6 out of scope that Claude's parses); with Claude's parses, YOLO's scenes decide 38, Qwen's 75 and Claude's 74. This is the reason for the table, not a result: every train_dev question is Natural QA, so the score needs the writer.

### Reading the stored private records (code only)

- The new runner reads two existing replay folders **in memory, by code only**, as the private runners already read their own: the programs and scene cache of `cache/private_run/system-b2-f5d2fdda3b4c/`, and the scene cache and answers of `cache/private_run/a51605785ace/`. Only model outputs are taken from them (scenes, programs, answer texts). Their owner sheets are never opened, by the code or the assistant.
- The private gold answers are read only by the scoring code, in memory, as before. Nothing is printed per question; the outputs are aggregates.
- **Before any call:** every one of the 146 questions has a stored program (or a stored out-of-scope or failed parse, which stays so), and rows 2 and 3 find every scene in their cache (`cache_only`). A missing one stops the run. Counts only.

### Code (no GPU)

1. **`eval/e2e_private_ablation.py`** (scoring code, built on `eval/e2e_private_system_b.py` and `eval/e2e_private.py`): `run --row yolo|qwen|claude|a --confirm-frozen --max-spend …`, plus `preflight`, `estimate`, `freeze` and `report`.
   - **Rows 1–3:** the `system_b_yolo` or `system_b_qwen` pipeline at the current commit, the stored parser (B v2 run 1's programs), answer fallback off. Row 2 reads B v2 run 1's scenes `cache_only` (no vision call); row 3 replaces perception with System A's run 1 scenes, read `cache_only` with phase52's perception settings, and makes **no Claude call** (a client that refuses every call); row 1 runs YOLO and the reader live.
   - **Row 4:** no pipeline: run 1's stored answer texts are graded again (by the owner, below).
   - **Guards,** as the System B runner: a clean tree, `--confirm-frozen` against a new freeze record `eval/frozen_ablation.json` (written once on the GPU session: the profiles, prompt ids, engine code, YOLO manifest sha256, the local model id and the two source run ids), the local server serving the 27B, and git ignoring the replay folder.
   - **Its own names,** so no benchmark record is touched: sentinels `eval/private_ablation_<row>_ran.json` (one run each, written before the first call), run ids `ablation-<row>-…`, replay folders `cache/private_run/ablation-<row>-<id>/`, owner sheets `owner_grading_ablation_<row>.csv` (the owner's only, as before), aggregates `eval/runs/e2e/private_ablation_aggregate_<row>_<id>.json`.
2. **The paired report** (`report`): the scoring code joins the four rows' grades by question id in memory and writes only aggregates: each row's decided, right on decided and overall; the causes of undecided answers; and paired differences with 95% bootstrap intervals for row 1 vs 2, row 2 vs 3 and row 3 vs 4.
3. **An engine check, counts only:** how many of System A's run 1 questions get a different engine answer from its own scenes and programs at the current commit (the post-benchmark rule fixes and phase53's no-signs rule), so the row 3 → 4 step isn't confounded by engine changes. On train_dev and public the same replay changed none of 287.
4. **Tests** with fake clients and fake private data, as for the System B runner: each guard, the stored parser, `cache_only` misses stopping the run, row 3 never calling Claude, row 4 calling only the judge, and nothing per question in the aggregate.
5. **`CLAUDE.md`:** the exception, its file names and "one run per row".

### GPU session (about 2 hours, about $2)

1. Start the 27B as in `docs/runbooks/local-llm.md` 4b (the part 5 files and sha256) and forward port 18082; YOLO, the runner, the judge and the private data stay on the Mac, as for System B.
2. Write `eval/frozen_ablation.json`.
3. **Rehearsal on train_dev first:** row 3 on the 87 train_dev questions (`eval/compare_perception.py run --system claude_scenes`, the same code path), so the train_dev table has its row 3 too and the owner can grade it.
4. Private: rows 3, 2, 1 (row 1 last: it is the slowest, with the reader's crops).
5. Destroy the instance.

### Grading: the owner, by hand (owner, 2026-12-05, replaces the judge)

The owner: "use chatgpt assistant to judge all of them", "But I will manually grade all of them again, so they are on the same scale". So no row is graded by the Claude judge:

1. Every row runs with `--no-judge`: no Claude call at all. Yes/No answers are graded by mapping, as before; Natural QA answers are left ungraded. Each row's sentinel and automatic aggregate are committed before the next row, so every automatic score on private is recorded before the owner reads private answers (the P6 rule).
2. **`blind-sheet`** (after all four rows): one sheet, `cache/private_run/ablation_blind/blind_sheet.csv` (item, question, gold answer, system answer, grade, note), of every row's decided Natural QA answers. No row label; identical answers to the same question are merged into one item; shuffled with a fixed seed. The key (item to rows and question ids) is a separate `key.json`, read only by code. Undecided answers count as wrong and aren't graded. Only counts are printed.
3. The owner grades each item 1, 0.5 or 0 (with ChatGPT's help, then checked by hand). The assistant never opens the sheet, the key or the grades.
4. **`import-grades`** checks every item has a valid grade, writes each row's `owner_grades.jsonl` and the paired report (`report --grades owner`), aggregates only.

The owner sheets per row (`owner_grading_ablation_<row>.csv`) are still written, as for the other private runs. The train_dev row 3 answers are graded the same way, by the owner.

### Three runs per row (owner, 2026-12-05: "Approve, 3 runs")

The committee prefers three runs. Run 1 (above) is kept; runs 2 and 3 repeat it with run k of every source, so each repeat varies perception and parsing, not only the writer's wording:

| Row | Run 2 | Run 3 |
|---|---|---|
| yolo | B v2 run 2's parses (`system-b2-66e9b25a313b`) | B v2 run 3's (`system-b2-47736314a201`) |
| qwen | B v2 run 2's scenes and parses | B v2 run 3's |
| claude | System A run 2's scenes (`3163188d23b7`) + B v2 run 2's parses | A run 3's (`e243362cb98e`) + B v2 run 3's |
| a | System A run 2's answers | System A run 3's answers |

- **Freeze:** `eval/frozen_ablation_runs23.json`, written once before the first run 2: run 1's configuration (checked equal to `eval/frozen_ablation.json`) with the four source runs' record hashes. It can be written on the Mac with the local model ids set; no GPU is needed for it.
- **Order:** row a runs 2 and 3 first (no GPU), then one GPU session for rows claude, qwen and yolo, runs 2 and 3. Each sentinel is committed before the next run.
- **Grading:** `blind-sheet --runs 2,3` lists only decided Natural QA answers whose text the owner hasn't graded for the same question in run 1; those keep their run-1 grade (by code). Same rules as run 1's sheet: merged, shuffled, no row or run label, key read by code only.
- **Report** (`import-grades --runs 2,3`, or `report --runs 1,2,3`): each row's figures per run, mean and sample sd; the paired steps on each question's mean score over the 3 runs, with bootstrap intervals over questions, and each run's own step difference.
- **Reading it:** three runs show run-to-run stability; the intervals stay wide because they come mostly from the 146 questions.

### Spend

- None: no Claude call in any row (row 3 reads Claude's stored scenes; row 4 regrades stored answers). The GPU time for rows 1 and 2.

### Reading it fairly

- One run per new row: B v2's 3 private runs varied by 1.3 points overall. Row 4's 3-run spread is given next to it.
- 146 questions: a step of 3–5 points has a 95% interval of roughly ±7 points; the thesis claims a step only where its interval excludes 0.
- Row 4 ran at the frozen phase52 commit and rows 1–3 at the current one; the engine check above gives the size of that difference.
- Rows 1–3 run on phase53's base (the road check on an empty scene, with the 27B) and row 4 on phase52; this matters only on photos with no sign, board or signal.
- Results go in `docs/status.md`, then the thesis section and slides. This is the last experiment before the defense.

## 8. The baselines with the same model as the self-hosted rows (approved, 2026-12-05)

**Why (owner, 2026-12-05).** The baselines ran with Qwen3.5-9B (BF16, Transformers), the ablation's self-hosted rows with Qwen3.5-27B (Q4_K_M, llama.cpp). A reviewer could say the baselines had the weaker model. They are re-run with the self-hosted rows' exact model file, so the comparison is on one model. The owner's own Q4_K_M against BF16 check (Table 4.9: 119 of 146 by hand for both) supports Q4.

### What runs

- **The model:** `Qwen3.5-27B-Q4_K_M.gguf` with `mmproj-F16.gguf` (sha256 as in part 5), one llama-server on an RTX 5090, temperature 0, thinking off: the ablation's server.
- **Settings:** each baseline's already-chosen setting only (Table 4.5): LexiSignVQA top-k 1, LowCost 5 few-shot examples. Retrieval, prompts and few-shots are unchanged; only the model calls go to the server.
- **LexiSignVQA:** its saved public and private inputs, detections and sign crops, and its 489-vector Qdrant cache; a drop-in client for the server in place of the Transformers one; runners for top-k 1 only.
- **LowCost:** its feature and embedding cache was not kept, so its own pipeline rebuilds it (Owlv2 boxes, C-RADIOv2-B image features, Jina v3 text embeddings, Qdrant, `build_retrieval5.py`) for train, public and private. **The check:** the rebuilt public top-5 must match the 9B public 5-shot run's saved `fewshot_ids`; only then is the private retrieval trusted (and the 9B private result stands as the same procedure). If it doesn't match, stop and report; the fallback is to re-run the 9B on the rebuild too.

### Order and rule

1. GPU session 1: the server, the LowCost rebuild and its check, then both baselines on public (100 questions each).
2. The owner grades the 200 public answers on the baselines' rubric (1 / 0.5 / 0).
3. **The rule, fixed before any 27B result:** a baseline runs on private only if its 27B public score is at least its 9B public score.
4. GPU session 2: the private runs, once per baseline, sanitized inputs only. The owner grades them.
5. The 27B figures are reported next to the 9B ones.

### Decisions before the runs (owner, 2026-12-05)

- **Blind grading, both models together:** per baseline, one shuffled sheet of its 9B and 27B public answers, identical answers merged, no labels; the owner grades it (1 / 0.5 / 0) and the rule compares the two scores from that sheet. The owner also writes down each baseline's earlier 9B public score before the runs.
- **If LowCost's rebuild check fails (owner, 2026-12-05: option b):** the 9B is re-run on the rebuilt private retrieval too (BF16 Transformers, as its original run, with the server stopped while it runs), so the 9B and 27B private runs use the same examples; both are graded blind together.
- **LowCost keeps its original training examples** (the earlier natural wording) in every run, so only the model changes; a run with the latest dataset's answers would be a separate configuration and is not planned.
- **Table 4.5 shows both rows per baseline** (9B and 27B); every result is reported, a 27B public result that fails the rule and a 27B baseline above V2 included.
- **GPU session 1 is capped at 6 hours;** if LexiSignVQA's environment takes too long, LowCost runs alone first.

### After the public grading (owner, 2026-12-05, before any private result was read)

- **Public, blind-graded by the owner (one sheet per baseline, 9B and 27B mixed):** LowCost 9B 73.0%, 27B 82.0%; LexiSignVQA 9B 87.0%, 27B 89.0%. Both pass the rule, so each runs once on private with the 27B.
- **LowCost's rebuild check:** the saved training wording gave the 9B's exact public top-5 on 92 of 100 questions (top-1 on 100; 492 of the 500 examples in common; each of the 8 differs by one example). The MCQ wording gave 76. The saved wording is the rebuild.
- **The private comparison is 27B only (owner: "we don't need to compare the 9B and 27B on private test, 27B win on public test so we just use it for the report").** The public test chose the baselines' model; only that model runs on private. Option (b) and any 9B private re-run or regrading are dropped, so the gate above no longer bears on any result: LowCost's 27B private run uses `retrieval5_private_saved.json`. Table 4.5 shows the 27B row per baseline only, and the thesis does not mention the 9B runs (owner, 2026-12-05: "just report the 27B for both baselines, don't need to mention 9B"). This replaces "Table 4.5 shows both rows per baseline" above. The 9B runs and their figures stay in the owner's `Baselines` folder and this plan.

### Records and limits

- Fresh output folders in the owner's `Baselines` folder, each with a manifest (model sha256, settings, input hashes, output counts). Nothing in the repo changes but this plan, `CLAUDE.md` and `docs/status.md`.
- The assistant never opens `references.json`, grades or workbooks.
- Image handling differs between Transformers and llama.cpp's projector; that is part of moving to the self-hosted rows' server.
- Cost: about $0.5 an hour of GPU, about 6 hours in all; no Claude call.


## 9. V2's fallback with the 27B (owner, 2026-12-05: "option (a), replace")

### Why

The RAG fallback ran on Qwen3.5-9B Q4_K_M. With only the answer model swapped to `Qwen3.5-27B-Q4_K_M.gguf` (configuration C, same captions, retrieval and few-shots; `natural_qa_runner.py --answer-model qwen3.5-27b-gguf`), the owner's blind public grades (one sheet, 9B and 27B mixed) gave 81.5% (9B) and 89.0% (27B); after the owner resolved the sheet's 15 half grades to 1 or 0 (2026-12-06), 82.0% and 91.0%. The fallback model is chosen on public, as for the baselines (part 8).

### Decided before any private result

- **Replace:** the 27B becomes V2's fallback model. Table 4.5's V2 and RAG-alone rows are the 27B versions. The 9B figures (V2 82.2%, RAG alone 81.5%) stay in `docs/status.md` and the earlier records, unchanged; whether the thesis names them is the owner's call.
- **One private pass, deterministic:** the 27B RAG answers all 146 private questions once (configuration C, `RAG_LLAMA_PARALLEL=1`), with the private questions captioned and embedded live, as the earlier live RAG run. The GPU gets the private images and sanitized questions only (id, image id, question). No other private run.
- **No Claude call:** V2's rule parts are System A's three stored private runs (phase52, unchanged). In each run, V2 = the stored rule answer where the rules decided, the 27B RAG answer where they did not (the same split as the benchmarked V2). Three runs, mean and spread.
- **Grading:** the owner grades the 146 27B RAG answers in one blind sheet, on the same scale as the earlier V2 and RAG-alone hand grading (1 / 0.5 / 0). RAG alone = those grades. V2 = per run, the owner's existing grades for the rule-decided answers plus the new grades for the fallback answers; a script the owner runs combines them and prints the mean and spread only. The assistant never opens the private answers, the owner's sheets or the grades.
- **Thesis:** the fallback model was changed after the benchmark, chosen on public, with one private pass; the Claude parts of V2 are unchanged.

### Results and reporting (owner, 2026-12-06)

- **Private, the owner's hand grades** (`rag_private.py import`, run by the owner; aggregates only): RAG alone (27B) **84.9%**; V2 with the 27B fallback **84.7% (sd 0.8)**, runs 84.2 / 84.2 / 85.6 (rules decided 96 / 99 / 98, fallback 50 / 47 / 48). Check: the same workbook gives the benchmarked 9B V2 as 82.2% (runs 82.9 / 80.1 / 83.6), as recorded.
- **The thesis reports the 27B versions only (owner, 2026-12-06: "Don't report 9B version of both V2 and RAG alone").** The 9B V2 and RAG-alone figures stay in `docs/status.md` and this plan, not in the thesis.
- With the 27B, V2 and RAG alone are tied (84.7% vs 84.9%); the case for V2 is the proof and citations on the rule-decided questions, not a higher score.

## 10. A system switch in the web app: System A, B-Qwen and B-YOLO on the same question (approved, 2026-12-06)

Status: **approved by the owner (2026-12-06: "Approve, build it").** Live server only. It changes no recorded figure: the benchmark (`phase52`), the ablation's three rows and their freeze records stay as they are, and the switch reuses the ablation's profiles unchanged, so no new freeze record and no entry in `LATER_SWITCHES` is needed.

**Why.** The committee asked to compare the perception options live in the demo, not only in the ablation's table (Chapter 4, Tables 4.9–4.10). A visitor picks a system, asks a question about a photo, and can ask the same question again with another system.

### What the visitor can choose

| Choice in the app | Profile | Perception | Parser and writer | Fallback |
|---|---|---|---|---|
| **SignCite (Claude)**, the default | `phase54` (live, unchanged) | Claude Haiku, two-pass, guide boards | Claude Sonnet / Haiku | the 27B RAG, when connected |
| **B-Qwen** | `system_b_qwen` (the ablation's row 2) | the 27B reads the whole photo | the 27B | none: an undecided question says so |
| **B-YOLO** | `system_b_yolo` (the ablation's row 1) | YOLO26 codes + the 27B reading numbers and plates | the 27B | none |

- The B rows run exactly as in the ablation, so what the committee sees is the system that was measured. They do **not** get phase54's live additions (the road check on every photo, the sign-chart reply, the new reply texts, the unusable-plate rule); the app says so in one line under the switch. *Alternative (owner to decide):* give the B rows phase54's switches too; then they are no longer the measured systems, and the road check would run on the 27B with a prompt validated only on Haiku.
- No fallback for the B rows, as in the ablation: the comparison is about the rules side.

### Where things run (no new Docker service)

1. **The 27B for B-Qwen and B-YOLO: the RAG's own llama-server.** One model fits the GPU (about 24 GB of 32), so the B rows share it instead of loading a second copy. The RAG service gets a pass-through route (`/llm/v1/chat/completions`, `/llm/v1/models`) on its existing port, which the SSH tunnel already forwards; the API's local client points there (`VQA_LOCAL_BASE_URL`). The route serves the model under the alias the B profiles expect (`qwen3.5-27b-q4_k_m`). The server already runs `--jinja --reasoning off`, as the B rows did.
   - **Check on the GPU session:** the B rows' parser prompt fits the RAG's per-slot context (65,536 tokens; the B runs used 32,768 per slot), and a B answer from the shared server matches the stored ablation answer for a handful of train_dev questions (same model file and flags, temperature 0).
   - **Queueing:** the server answers one request at a time (`--parallel 1`, kept for the RAG's determinism), so a B question waits behind a RAG answer and vice versa. Expected time per B question: about 20–60 s (parse, photo read, writer; B-YOLO adds one reader call per sign). Measured on the GPU session and shown in the app.
2. **YOLO: in the API process, on the demo server's CPU.** `system_b_yolo` already runs YOLO in-process. The API image gets the `yolo` extra (ultralytics, CPU-only torch) and the YOLO26m weights checked against their manifest (`VQA_YOLO_WEIGHTS`). The model loads only when B-YOLO is first chosen.
   - **Check before deploying:** the API container's memory with YOLO loaded on the 4 GB VPS (target: total use stays under about 3 GB with Postgres and monitoring), and YOLO's time per photo on 2 vCPU (expected about 1 s).
   - *Fallback if memory is too tight:* run YOLO on the GPU machine behind the same pass-through, at the cost of more code in the RAG service.
3. **The B rows need a connected GPU.** Without one, the switch shows them greyed out ("cần kết nối GPU").

### Code (no GPU)

1. **Several pipelines in one API** (`app/api/runner.py`): a pipeline per profile, built on first use and shared by the answer slots, keyed by the choice. They share the one Prolog runtime (janus has one per process); a test checks that the engine options each profile sets are passed per answer, so one profile's switches never leak into another's answers.
2. **The request** (`POST /v1/ask`, `/v1/ask/stream`): an optional `system` field (`signcite` default, `b_qwen`, `b_yolo`); unknown values are refused; B values are refused with a clear error when the comparison is off or no GPU is connected.
3. **Storage:** a `system` column on `turn` (added by the existing column migration), so the history and the admin console show which system answered. Follow-up questions keep the system of the question they follow.
4. **Admin console:** a switch "comparison mode" (`app_setting` key `compare_systems`, off by default), next to the demo-photo switch.
5. **Web app:** when comparison mode is on, a selector above the question box (SignCite · B-Qwen · B-YOLO), a system label on every answer, and an "Ask with …" button under an answer that re-asks the same photo and question with another system, so two answers sit one under the other.
6. **RAG service:** the pass-through route, with a test that it forwards to the warm server and refuses other paths. The RAG's answers, configuration and version are unchanged.
7. **Tests** with the fake local server and a fake YOLO: the field's validation, the per-profile pipelines, the stored `system`, the greyed-out state without a GPU, and phase54 unchanged when `system` is absent.

### GPU session (about 1–2 hours, about $1)

1. Start the RAG service as for the demo (`docs/runbooks/gpu-session.md`).
2. Run the checks above: context size, a few train_dev answers matching the stored ablation answers, time per B question.
3. On the demo server with the new image: memory with YOLO loaded, then one photo asked under all three systems.
4. Destroy the instance.

### Spend

No Claude call for the B rows. The SignCite row costs what it costs today (about $0.009 per question). GPU time only, during the check session and the defense.

### After it ships

- **Thesis:** Section 5.7 gets a paragraph on the switch (what can be chosen, that the B rows are the ablation's systems without the fallback or phase54's additions, and that it is a demonstration, not a measurement); one line in the user-interface section and one in the admin console's list; the `turn` table gains `system` (Table 3.4, Figure 3.8). Chapter 4 is unchanged. Table 3.3 and Figure 3.4 are unchanged, because no service is added.
- **Slides and scripts:** a demo step on slide 19 (one photo under the three systems) and a line on slide 9 pointing to it.

### Not done

- A Claude-scenes-with-the-27B row (the ablation's row 3): it needs Claude's scene and the 27B's parser in one pipeline, which no live profile has.
- Any score from the live switch: the comparison's figures stay the ablation's.
