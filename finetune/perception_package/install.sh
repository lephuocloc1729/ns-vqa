#!/usr/bin/env bash
# SignCite perception package: one-command setup on an empty Linux GPU machine (Ubuntu/Debian).
#   bash install.sh
# Checks BEFORE installing anything: NVIDIA GPU, VRAM >= 12 GB, driver >= 580, 25 GB of free disk, and the
# sha256 of every model file. Then: Python 3.11-3.13 with venv (apt if missing), .venv, the pinned
# requirements, and `run_perception.py verify --download` (the same checks again from Python, the prompts,
# the library versions, and the base model at its revision). Any failed check stops the script.
set -euo pipefail
cd "$(dirname "$0")"

MIN_VRAM_MIB=11444        # 12 GB
MIN_DRIVER=580
MIN_DISK_GB=25

fail() { echo "DỪNG: $*" >&2; exit 1; }

echo "== 1. GPU, VRAM, driver"
command -v nvidia-smi >/dev/null || fail "không thấy nvidia-smi: máy chưa có GPU NVIDIA hoặc driver"
IFS=',' read -r GPU_NAME VRAM_MIB DRIVER < <(nvidia-smi --query-gpu=name,memory.total,driver_version \
    --format=csv,noheader,nounits -i 0 | sed 's/, */,/g')
echo "   GPU: ${GPU_NAME} | VRAM: ${VRAM_MIB} MiB | driver: ${DRIVER}"
[ "${VRAM_MIB%.*}" -ge "$MIN_VRAM_MIB" ] || fail "VRAM ${VRAM_MIB} MiB < 12 GB"
[ "${DRIVER%%.*}" -ge "$MIN_DRIVER" ] || fail "driver ${DRIVER} < ${MIN_DRIVER} (cần cho bánh xe CUDA 13.0)"

echo "== 2. Đĩa trống"
FREE_GB=$(df -BG --output=avail . | tail -1 | tr -dc '0-9')
echo "   còn ${FREE_GB} GB"
[ "$FREE_GB" -ge "$MIN_DISK_GB" ] || fail "đĩa còn ${FREE_GB} GB < ${MIN_DISK_GB} GB"

echo "== 3. sha256 của model"
(cd models && sha256sum -c --quiet SHA256SUMS) || fail "model trong gói không đúng sha256 (models/SHA256SUMS)"
echo "   khớp: $(wc -l < models/SHA256SUMS) file"

echo "== 4. Python 3.11-3.13 và venv"
SUDO=""; [ "$(id -u)" -eq 0 ] || SUDO="sudo"
pick_python() {
  for p in python3.12 python3.13 python3.11 python3; do
    if command -v "$p" >/dev/null && "$p" -c 'import sys; sys.exit(not ((3, 11) <= sys.version_info[:2] <= (3, 13)))'; then
      echo "$p"; return 0
    fi
  done
  return 1
}
PY=$(pick_python || true)
if [ -z "$PY" ] || ! "$PY" -c 'import venv, ensurepip' 2>/dev/null; then
  command -v apt-get >/dev/null || fail "không có Python 3.11-3.13 kèm venv và không có apt-get để cài"
  $SUDO apt-get update -qq
  $SUDO apt-get install -y -qq python3 python3-venv python3-pip >/dev/null
  PY=$(pick_python || true)
  if [ -n "$PY" ] && ! "$PY" -c 'import ensurepip' 2>/dev/null; then
    $SUDO apt-get install -y -qq "$(basename "$PY")-venv" >/dev/null || true
  fi
fi
[ -n "$PY" ] || fail "không có Python 3.11-3.13"
"$PY" -c 'import venv, ensurepip' 2>/dev/null || fail "$PY không có venv/ensurepip"
echo "   $($PY --version)"

echo "== 5. .venv và thư viện đã ghim (requirements.txt)"
[ -d .venv ] || "$PY" -m venv .venv
.venv/bin/python -m pip install -q --upgrade pip
.venv/bin/python -m pip install -q -r requirements.txt

echo "== 6. Kiểm tra lại từ Python và tải model gốc đúng revision"
.venv/bin/python run_perception.py verify --download

echo
echo "Cài xong. Bước tiếp theo (bắt buộc): chạy 60 ảnh mẫu rồi check, xem README.md, mục \"Bước 1\"."
