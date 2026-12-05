# Local LLM runbook (System B)

Goal: the self-hosted models of System B (`docs/plans/committee-review-3.md`, part 3) served on a rented vast.ai GPU, and reached from the Mac through `vqa/llm/local_client.py`:

| Stage | Model | Server | Port |
|---|---|---|---|
| Parser, writer | Qwen3.5-9B Q4_K_M | llama.cpp `llama-server` | 18080 |
| Vision (numbers, plates, scope check) | Qwen3-VL-8B Q4_K_M, or Gemma 3 12B | `llama-server` with `--mmproj`, or Ollama | 18081 |

The setup follows the earlier project's runbook (`~/UNIVERSITY/Capstone/NeuroSymbolic/docs/qwen3_5_9b_q4_public_intent_test.md`): the JSON schema is sent as `response_format`, which llama.cpp turns into a grammar, and the parser retries once with the validator's errors.

**Cost.** Renting the GPU costs money (about $0.5–1 an hour for an RTX 5090). Get the owner's go-ahead on the hours first. Local calls don't count against the spend guard; GPU time is the only cost.

## 1. Rent and build (about 10 minutes)

1. **Rent** an RTX 4090/5090 (≥ 24 GB), with a CUDA devel image (for example `nvidia/cuda:12.8.0-devel-ubuntu24.04`, or vast.ai's PyTorch template), 60 GB disk and Inet down ≥ 500 Mbps. The two models together use about 6 GB + 7 GB of VRAM at Q4_K_M.
2. **Build llama.cpp with CUDA:**
   ```bash
   git clone --depth 1 https://github.com/ggml-org/llama.cpp.git /workspace/llama.cpp
   cd /workspace/llama.cpp
   cmake -B build -DGGML_CUDA=ON -DCMAKE_BUILD_TYPE=Release
   cmake --build build --config Release --target llama-server -j 8
   ```
3. **Download the weights:**
   ```bash
   pip install -U "huggingface_hub[cli]"
   hf download gguf/Qwen3.5-9B-GGUF qwen3.5-9b-Q4_K_M.gguf --local-dir /workspace/models/qwen3.5-9b-q4
   hf download Qwen/Qwen3-VL-8B-Instruct-GGUF --include "*Q4_K_M*" "mmproj*F16*" --local-dir /workspace/models/qwen3-vl-8b
   ```
   Check the exact file names on the model pages before downloading. Record each file's sha256 (`sha256sum`) in the results note.

## 2. Start the servers

Both servers listen on loopback only. `--alias` sets the model id that the server lists under `/v1/models`. The client refuses to call a server that doesn't list the id it was configured with, so outputs are never cached under the wrong model.

**Text model (parser and writer):**
```bash
/workspace/llama.cpp/build/bin/llama-server \
  --model /workspace/models/qwen3.5-9b-q4/qwen3.5-9b-Q4_K_M.gguf --alias qwen3.5-9b-q4_k_m \
  --host 127.0.0.1 --port 18080 --ctx-size 32768 --n-gpu-layers 99 \
  --flash-attn on --jinja --reasoning off
```

**Vision model:**
```bash
/workspace/llama.cpp/build/bin/llama-server \
  --model /workspace/models/qwen3-vl-8b/<Q4_K_M file>.gguf \
  --mmproj /workspace/models/qwen3-vl-8b/<mmproj F16 file>.gguf --alias qwen3-vl-8b-q4_k_m \
  --host 127.0.0.1 --port 18081 --ctx-size 16384 --n-gpu-layers 99 --flash-attn on --jinja
```

Run each in its own `tmux` window. The parser's system prompt is about 20K tokens, so keep the text model's context at 32K. llama-server answers HTTP 503 while it loads; the client retries that twice.

**Gemma 3 12B instead, with Ollama:**
```bash
curl -fsSL https://ollama.com/install.sh | sh
OLLAMA_HOST=127.0.0.1:18081 ollama serve &
OLLAMA_HOST=127.0.0.1:18081 ollama pull gemma3:12b
```
The model id is then `gemma3:12b`. The earlier project's `scripts/serve_hf_gemma_openai.py` (BF16, Hugging Face transformers) serves `gemma-3-12b-it` on port 18989, if the unquantised model is wanted.

## 3. Connect from the Mac

Forward both ports with the vast.ai key:
```bash
ssh -N -T -i ~/.ssh/vast_gpu_ed25519 -p <port> -L 18080:127.0.0.1:18080 -L 18081:127.0.0.1:18081 root@<host>
```
Check that each server lists its id:
```bash
curl -s localhost:18080/v1/models
```
```bash
curl -s localhost:18081/v1/models
```

## 4. Point the pipeline at it

A stage is local when its model setting is `local:<id>` (or `local`, with the id from the environment). `client_for(model, role=...)` in `vqa/llm/local_client.py` builds the right client. The environment says where each role's server is:

```bash
export VQA_LOCAL_PARSER_BASE_URL=http://127.0.0.1:18080/v1 VQA_LOCAL_PARSER_MODEL=qwen3.5-9b-q4_k_m
export VQA_LOCAL_WRITER_BASE_URL=http://127.0.0.1:18080/v1 VQA_LOCAL_WRITER_MODEL=qwen3.5-9b-q4_k_m
export VQA_LOCAL_VISION_BASE_URL=http://127.0.0.1:18081/v1 VQA_LOCAL_VISION_MODEL=qwen3-vl-8b-q4_k_m
export VQA_LOCAL_TIMEOUT=180
```
`VQA_LOCAL_BASE_URL` and `VQA_LOCAL_MODEL` are the fallbacks for any role, and `VQA_LOCAL_API_KEY` is sent as the bearer token (llama-server checks it only when started with `--api-key`).

**Smoke test,** one parse with no API spend:
```bash
.venv/bin/python -c "
from vqa.parsing.claude_parser import ClaudeParser
p = ClaudeParser(model='local', prompt_version='v18', context_year=2025, effort=None)
r = p.parse('Xe ô tô có được rẽ trái không?'); print(r.status, r.attempts, r.query)"
```

**What is logged:** every call goes to `logs/api_calls.jsonl` with `backend: "local"`, the model id, the server's own model name, `latency_s`, the token counts and `cost_usd: 0`.

**Caches:** the model id, with its `local:` prefix, is part of every cache key (the scene cache keys on model id, effort and prompt version), so local and Claude outputs never mix. A different quantisation needs a different `--alias`, so its outputs get their own key too.

## 4b. System B v2: one Qwen3.5-27B server for every role

System B v2 (profile `system_b2`, `docs/status.md`) runs every role on one multimodal Qwen3.5-27B, in place of the two servers above. Its freeze record `eval/frozen_system_b2.json` pins `local:qwen3.5-27b-q4_k_m` for the parser, writer, vision and answer-fallback roles.

```bash
hf download unsloth/Qwen3.5-27B-GGUF Qwen3.5-27B-Q4_K_M.gguf mmproj-F16.gguf --local-dir /workspace/models/qwen3.5-27b-q4
```
```bash
/workspace/llama.cpp/build/bin/llama-server \
  --model /workspace/models/qwen3.5-27b-q4/Qwen3.5-27B-Q4_K_M.gguf \
  --mmproj /workspace/models/qwen3.5-27b-q4/mmproj-F16.gguf --alias qwen3.5-27b-q4_k_m \
  --host 127.0.0.1 --port 18082 --n-gpu-layers 99 --flash-attn on --jinja --reasoning off \
  --parallel 3 --ctx-size 98304
```

The two files' sha256 are in `docs/status.md`. On an RTX 5090 it uses about 24 GB. Forward port 18082 and point every role at it:

```bash
for R in PARSER WRITER VISION ANSWER_FALLBACK; do
  export VQA_LOCAL_${R}_BASE_URL=http://127.0.0.1:18082/v1 VQA_LOCAL_${R}_MODEL=qwen3.5-27b-q4_k_m
done
export VQA_LOCAL_TIMEOUT=300
```

## 5. After

1. Copy back anything the run wrote on the GPU (normally nothing: outputs land on the Mac).
2. Note the GPU type, hours and cost, the model files and their sha256 in the results note.
3. **Destroy** the instance in vast.ai.

## Not verified yet

- The parser's wire schema (`vqa/parsing/wire.py`, `json_schema()`, 48 definitions, about 43 KB) hasn't been compiled by llama.cpp yet. If llama-server rejects it or is slow to build the grammar, check the server log first. The fallback is to register no schema (`json_object` mode); the parser's validator and its one retry still check every reply.
- Image input through llama-server's `--mmproj` and through Ollama is tested only against the fake server in `tests/test_local_client.py`.
