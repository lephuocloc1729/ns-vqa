#!/bin/bash
# The GPU side of docs/plans/finetune-perception-joined.md. Runs on the rented machine, in /workspace, next to
# train_signs.py, train_lora.py, adapter/ and signs/. Each stage writes one line to session.log: "<stage> OK" or "<stage> FAILED".
#   bash joined_gpu.sh check | setup | read NAME | serve
set -u
W=${WORK:-/workspace}; cd "$W" || exit 1
say() { echo "$1 $(date +%T)" >> session.log; }
die() { say "$STAGE FAILED: $1"; exit 1; }
STAGE="$*"
BASE=c202236235762e1c871ad0ccb60c8ee5ba337b9a
LLAMA=441d0459869d534e94919e61c2193b4b7e8ef4a4
SHA_9B=${SHA_9B:-0f90d4797e724f8a10b9b10be84035ef0b87ebdf8d5a77e4122acc39b80a5000}          # adapter_epoch2
SHA_27B=84b5f7f112156d63836a01a69dc3f11a6ba63b10a23b8ca7a7efaf52d5a2d806
SHA_MM=458bc46d8f275866fde5d88c9c554d9d462a6e8e3a028090d9850e17ab6a1217
export HF_HOME=$W/hf HF_HUB_DISABLE_TELEMETRY=1 USE_HUB_KERNELS=0 PYTORCH_ALLOC_CONF=expandable_segments:True
same() { [ "$(sha256sum "$1" | cut -c1-64)" = "$2" ]; }

case "$1" in
check)                                                   # under 2 minutes: is this machine good enough?
  nvidia-smi --query-gpu=name,memory.total,memory.used,driver_version --format=csv,noheader
  free=$(df -BG --output=avail "$W" | tail -1 | tr -dc 0-9); echo "free disk ${free} GB"
  mem=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1)
  for u in "https://huggingface.co/unsloth/Qwen3.5-27B-GGUF/resolve/main/Qwen3.5-27B-Q4_K_M.gguf" \
           "https://codeload.github.com/ggml-org/llama.cpp/tar.gz/$LLAMA" "https://pypi.org/simple/torch/"; do
    curl -sL -m 15 -o /dev/null -w "%{http_code} %{speed_download} B/s ${u:0:60}\n" "$u"
  done | tee net.txt
  speed=$(awk 'NR==1{print int($2)}' net.txt)
  [ "$free" -ge 70 ] || die "needs 70 GB free"
  [ "$mem" -ge 23000 ] || die "needs 24 GB of GPU memory"
  [ "$speed" -ge 15000000 ] || die "download is slower than 15 MB/s"
  grep -vq '^20' net.txt && die "a site can't be reached"
  say "$STAGE OK" ;;
setup)                                                   # the 9B's software and weights, llama.cpp and the 27B, side by side
  ( { [ -d ft ] || uv venv -q --python 3.11 ft; } && VIRTUAL_ENV=$W/ft uv pip install -q torch==2.15.0 torchvision==0.29.2 transformers==5.27.1 \
      peft==0.22.0 flash-linear-attention==0.6.2 accelerate safetensors pillow huggingface_hub &&
    ft/bin/python -c "import torch,transformers,peft,fla;x=torch.randn(500,500,device='cuda');assert float((x@x).sum())!=0" &&
    ft/bin/python -c "from huggingface_hub import snapshot_download as d;d('Qwen/Qwen3.5-9B',revision='$BASE')" &&
    say "setup: 9B OK" || say "setup: 9B FAILED" ) > setup_9b.log 2>&1 &
  ( mkdir -p llama_src && curl -sL --retry 5 "https://codeload.github.com/ggml-org/llama.cpp/tar.gz/$LLAMA" | tar xz --strip-components=1 -C llama_src &&
    cmake -S llama_src -B llama_src/build -DGGML_CUDA=ON -DCMAKE_BUILD_TYPE=Release &&
    cmake --build llama_src/build --config Release --target llama-server -j "$(( $(nproc) > 16 ? 16 : $(nproc) ))" &&
    say "setup: server OK" || say "setup: server FAILED" ) > setup_server.log 2>&1 &
  ( mkdir -p models/27b && for f in Qwen3.5-27B-Q4_K_M.gguf mmproj-F16.gguf; do
      curl -sL --retry 10 --retry-all-errors -C - -o models/27b/$f "https://huggingface.co/unsloth/Qwen3.5-27B-GGUF/resolve/main/$f"; done
    same models/27b/Qwen3.5-27B-Q4_K_M.gguf $SHA_27B && same models/27b/mmproj-F16.gguf $SHA_MM &&
    say "setup: 27B OK" || say "setup: 27B FAILED" ) > setup_27b.log 2>&1 &
  wait
  [ "$(grep -c '^setup: .* OK' session.log)" -ge 3 ] && say "setup OK" || die "see setup_*.log" ;;
read)                                                    # the fine-tuned 9B names the signs of signs/NAME.jsonl, once
  same adapter/adapter_model.safetensors $SHA_9B || die "the adapter isn't the kept one"
  export HF_HUB_OFFLINE=1
  ${PY:-ft/bin/python} train_signs.py answer --data signs --rows "$2.jsonl" --adapter adapter ${BASE_ARGS:-} --out "names_$2.jsonl" > "read_$2.log" 2>&1 || die "see read_$2.log"
  say "$STAGE OK" ;;
serve)                                                   # the 27B, once no reading runs (both don't fit)
  pgrep -f "train_signs.py answer" > /dev/null && die "a reading is still running"
  pgrep -x llama-server > /dev/null && die "a server is already running"
  setsid nohup llama_src/build/bin/llama-server --model models/27b/Qwen3.5-27B-Q4_K_M.gguf --mmproj models/27b/mmproj-F16.gguf \
    --alias qwen3.5-27b-q4_k_m --host 127.0.0.1 --port 18080 --n-gpu-layers 99 --flash-attn on --jinja --reasoning off \
    --parallel 3 --ctx-size 98304 > server.log 2>&1 < /dev/null &
  for _ in $(seq 1 90); do curl -sf http://127.0.0.1:18080/health > /dev/null && { say "serve OK"; exit 0; }; sleep 2; done
  die "see server.log" ;;
*) echo "check | setup | read NAME | serve"; exit 2 ;;
esac
