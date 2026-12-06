# GPU session runbook (RAG service)

**Model (2026-12-06, ns-vqa plan part 9):** the service runs Qwen3.5-27B Q4_K_M (with its projector) for both the captions and the answers, one llama-server, about 24 GB on an RTX 5090. The setup downloads it beside the 9B (about 18 GB more), so allow a few more minutes.

**The system switch (2026-12-06, ns-vqa plan part 10):** the same session also serves B-Qwen and B-YOLO through the RAG's pass-through route (`/llm/v1/models`, `/llm/v1/chat/completions`, alias `qwen3.5-27b-q4_k_m`) on the tunnel's port, so nothing extra starts on the GPU. On the demo server: B-YOLO's weights in `models/yolo/` (models/README.md), then admin console → Cài đặt → Chế độ so sánh. With one RAG worker, a B call and a RAG answer take turns.

Goal: a rented GPU running the RAG service a few minutes after it boots, with nothing to type on the machine and nothing uploaded from the Mac. Measured on 2026-11-21: about 2–3 minutes (see `docs/results/gpu-session-2026-11-21.md`).

## Once

1. **On huggingface.co:**
   - Create the **private** dataset repo `lephuocloc/ns-vqa-rag-assets` (done).
   - Upload the bundle from the Mac with a write token (done; `scripts/make_bundle.py`, then `scripts/upload_bundle.sh`).
2. **Create a read-only token for GPU machines:** Settings → Access Tokens → Create new token.
   - **Fine-grained,** with only *read* access to `lephuocloc/ns-vqa-rag-assets`.
   - **Name:** `vast-gpu`.
3. **Create a vast.ai template:** Templates → New.

   | Field | Value |
   |---|---|
   | Image | `ghcr.io/lephuocloc1729/ns-vqa-rag:latest` (the package is public: code only) |
   | Launch mode | SSH |
   | Docker options | `-p 8100:8100 -e HF_TOKEN=<the read-only token>` |
   | On-start script | `bash /app/scripts/onstart.sh` |
   | Disk | 60 GB (the 27B and the 9B; since 2026-12-06), or 80 GB to also run the 9B BF16 (then add `-e RAG_SETUP_ARGS=--bf16`) |

   - vast.ai can also keep the token as an account-level environment variable (Account → Environment Variables), instead of in the template.
   - The token stays in vast.ai, never in this repo. Revoke it on Hugging Face if it ever leaks.

The image is rebuilt by GitHub Actions on every merge to `main` that touches `services/rag/`.

## Each session

1. **Rent:**
   - Search with the template selected;
   - **RTX 4090/5090** (≥ 24 GB), **Inet down ≥ 500 Mbps**, reliability ≥ 98%.
2. **Wait:** the on-start script runs by itself.
   - It pulls the weights and the bundle (checking every hash), then starts the service.
   - Progress is in `/app/logs/onstart.log`.
3. **Connect from the Mac** with the vast.ai key, forwarding the service:
   ```bash
   ssh -i ~/.ssh/vast_gpu_ed25519 -p <port> root@<host> -L 8100:localhost:8100 -N
   ```
   Then check it:
   ```bash
   curl localhost:8100/health
   ```
   `{"status":"ok"}` means ready.
4. **Use it:** run the ns-vqa API with `VQA_ANSWER_FALLBACK=rag VQA_RAG_URL=http://127.0.0.1:8100`.
5. **After:** **destroy** the instance in vast.ai. Everything on it can be recreated. "Stop" keeps the disk, but a restart waits if someone else has rented that GPU.

**By hand, if the on-start script is not set:** in `/app`, run `bash scripts/gpu_setup.sh`, then start the service:
```bash
uvicorn --factory text_based_rag.service_api:create_app --host 0.0.0.0 --port 8100
```
`gpu_setup.sh` reads `HF_TOKEN` from the container's environment even when the SSH shell lacks it. Without a token it stops with a clear message, and then `hf auth login` on the machine also works.

**Without the image:** use a CUDA PyTorch template, `git clone` the repo, `cd services/rag`, and run the same two commands. Packages then install with `uv` (a few minutes).

## Connect the demo server (signcite.xyz) to the GPU

The server reaches the RAG through the `rag-tunnel` service: one SSH connection from the server to the GPU, forwarding the RAG's port (to `127.0.0.1:8100` on the GPU) to the stack's internal network only. Nothing is published on the server, and the vast.ai key never leaves the Mac.

Since 2026-11-24 the service runs all the time, in standby (`docker/rag-tunnel/tunnel.sh`). It follows a target the API writes into a shared volume (`app/api/gpu.py`), so the API never controls Docker. The admin site and `rag-session.sh` both use that target, so they always agree.

**Once:**
- On the server: `cd /opt/signcite && bash docker/rag-session.sh key`. This makes the server's own key (`secrets/rag_tunnel_ed25519`, root only) and prints its public half.
- Add that public key in vast.ai under **Account › SSH keys**, so every rented machine accepts it.

**Each session, from the admin site:**
1. Rent the GPU as above, and wait until its `curl localhost:8100/health` says ok.
2. On admin.signcite.xyz → **Cài đặt → Máy GPU cho RAG**, paste vast.ai's SSH command (e.g. `ssh -p 41413 root@122.117.118.68 -L 8080:localhost:8080`) and press **Nối**.
3. When it shows **Đã nối · RAG trả lời**, press **Dùng RAG trên GPU này**. This sets the live settings `answer_fallback=rag` and `rag_url=http://rag-tunnel:8100`, which apply from the next question.
4. **Before destroying the GPU:** press **Ngắt GPU**. It switches the fallback off first, then closes the connection.

The same card shows the server's public key, to add to vast.ai once.

**Each session, from the server's shell (the same thing):**
1. Rent the GPU as above, and wait until its `curl localhost:8100/health` says ok.
2. On the server:

   ```bash
   cd /opt/signcite && bash docker/rag-session.sh on <host> <port>
   ```

   Use the GPU's SSH host and port, as vast.ai shows them. The script:
   - gives the tunnel the GPU's address and waits for the RAG to answer through it (if it never does, it disconnects and leaves the fallback as it was);
   - sets the live settings `answer_fallback=rag` and `rag_url=http://rag-tunnel:8100` (app/api/live.py), which apply from the next question with no API restart;
   - prints both `/version`s.

   The admin site (admin.signcite.xyz → Cài đặt) shows the same settings and can switch the fallback on and off.

   The RAG answer cache is on by itself.
3. Check on signcite.xyz:
   - an undecided question gets a RAG answer (the "Trả lời bằng RAG" badge, with laws);
   - the same question again is instant, and its turn has `stages.fallback.cache_hit: true`.

   `bash docker/rag-session.sh status` shows the state.
4. **Before destroying the GPU:** `bash docker/rag-session.sh off`. The fallback goes back to off and the tunnel returns to standby.
   - CD's health check for the tunnel only asks whether it runs, so a forgotten `off` cannot block a deploy.
   - But undecided questions would try a RAG that is gone, until `off` is run (each such question waits for the RAG's timeout, then ships the rules' own answer).

## What a session downloads (2026-11-23)

- **`rag_bundle`, every session:** what the RAG service needs, and **no test-split file**.
  - The law corpus and its index; the train captions, embeddings and images; the law files.
  - The service's caption settings now sit beside its code (`services/rag/src/text_based_rag/caption_settings.json`), so it reads no test file.
- **`rag_eval_bundle`, only on request** (`RAG_SETUP_ARGS=--eval`, or `bash scripts/gpu_setup.sh --eval`): the public-test caches and data. Evaluation runs of the batch runner (`--split public_test`) and the checks below need it.
- **No private-test file** is in either bundle.
- **Rebuild and upload both** after changing the assets:

  ```bash
  python scripts/make_bundle.py && bash scripts/upload_bundle.sh
  ```

  Do it only once the GPU image with the matching scripts is on GHCR (it builds when `services/rag/` changes on `main`).

## Checks a session can run (plan S6-D; done 2026-11-21; these need `--eval`)

- **The service against the batch runner's live pipeline,** on the same public questions. Stage by stage it matches; the only difference is the query-embedding batch size.
- **Streaming against non-streaming:** the same answers.
- **Speed and memory for the thesis:** latency per stage and peak VRAM; Q4 vs BF16.
- **End to end:** undecided questions through the ns-vqa API.
- **The system switch's GPU check (owner, 2026-12-06; plan part 10).** Not a measurement and nothing is graded: it checks that the B systems give the stored train_dev answers through the shared 27B, how long a question takes, and that the demo server holds B-YOLO in memory. No Claude call on the Mac side; a few SignCite questions on signcite.xyz (cents). With the tunnel open (step 3), on the Mac:
  ```bash
  export VQA_LOCAL_BASE_URL=http://127.0.0.1:8100/llm/v1 VQA_LOCAL_MODEL=qwen3.5-27b-q4_k_m
  curl -s localhost:8100/llm/v1/models
  .venv/bin/python eval/compare_perception.py parse-check --limit 20
  .venv/bin/python eval/compare_perception.py run --system system_b_qwen --cache-dir cache/scenes/gpu_check --threads 1
  .venv/bin/python eval/compare_perception.py run --system system_b_yolo --cache-dir cache/scenes/gpu_check --threads 1
  .venv/bin/python eval/compare_perception.py agree --runs eval/runs/perception/system_b_qwen_<new>.jsonl eval/runs/perception/system_b_qwen_6fd47f87acb5.jsonl
  .venv/bin/python eval/compare_perception.py agree --runs eval/runs/perception/system_b_yolo_<new>.jsonl eval/runs/perception/system_b_yolo_cb2b3eda19dd.jsonl
  ```
  `parse-check` parses 20 train_dev questions again and compares them with `programs.jsonl` (an error there usually means the parser prompt doesn't fit the server's context). The stored runs used their own server (llama.cpp b12900, three slots), so expect agreement, not identity. Then on signcite.xyz: B-YOLO's weights in `/opt/signcite/models/yolo/`, connect the GPU, comparison mode on, one demo photo asked with each system, and `docker stats --no-stream` on the API container before and after the first B-YOLO question. Record the results in `docs/status.md`, item 8.
