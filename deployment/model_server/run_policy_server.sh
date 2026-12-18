#!/usr/bin/env bash
set -euo pipefail

ACTEFFECT_ROOT=${ACTEFFECT_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}
: "${CKPT:?Set CKPT to a trained ActEffect .pt checkpoint}"
cd "${ACTEFFECT_ROOT}"
export PYTHONPATH="${ACTEFFECT_ROOT}:${PYTHONPATH:-}"

model_paths=()
if [[ -n "${BASE_VLM:-}" ]]; then model_paths+=(--base-vlm-path "${BASE_VLM}"); fi
if [[ -n "${DINO_MODEL_PATH:-}" ]]; then model_paths+=(--dino-model-path "${DINO_MODEL_PATH}"); fi

"${SERVER_PYTHON:-python}" deployment/model_server/server_policy.py \
  --ckpt_path "${CKPT}" \
  --host "${HOST:-127.0.0.1}" \
  --port "${PORT:-6694}" \
  --use_bf16 \
  "${model_paths[@]}" "$@"
