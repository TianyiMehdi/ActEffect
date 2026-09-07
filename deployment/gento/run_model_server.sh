#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
STARVLA_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
STARVLA_PYTHON="${STARVLA_PYTHON:-python}"
STARVLA_HOST="${STARVLA_HOST:-127.0.0.1}"
STARVLA_PORT="${STARVLA_PORT:-10093}"
STARVLA_GPU="${STARVLA_GPU:-0}"

if [[ $# -lt 1 ]]; then
    echo "Usage: bash deployment/gento/run_model_server.sh <checkpoint.pt>" >&2
    exit 2
fi

CHECKPOINT="$1"
shift
if [[ ! -f "${CHECKPOINT}" ]]; then
    echo "Checkpoint not found: ${CHECKPOINT}" >&2
    exit 2
fi
CHECKPOINT="$(cd "$(dirname "${CHECKPOINT}")" && pwd -P)/$(basename "${CHECKPOINT}")"
case "${CHECKPOINT}" in
    *.pt|*.safetensors) ;;
    *)
        echo "Checkpoint must end in .pt or .safetensors: ${CHECKPOINT}" >&2
        exit 2
        ;;
esac
RUN_ROOT="$(cd "$(dirname "${CHECKPOINT}")/.." && pwd -P)"
if [[ ! -f "${RUN_ROOT}/config.full.yaml" && ! -f "${RUN_ROOT}/config.yaml" ]]; then
    echo "Missing config.full.yaml/config.yaml under ${RUN_ROOT}" >&2
    exit 2
fi
if [[ ! -f "${RUN_ROOT}/dataset_statistics.json" ]]; then
    echo "Missing dataset_statistics.json under ${RUN_ROOT}" >&2
    exit 2
fi

COMMAND=(
    "${STARVLA_PYTHON}"
    -m deployment.model_server.server_policy
    --ckpt_path "${CHECKPOINT}"
    --host "${STARVLA_HOST}"
    --port "${STARVLA_PORT}"
    --use_bf16
    --warmup
)
if [[ -n "${STARVLA_BASE_VLM_PATH:-}" ]]; then
    COMMAND+=(--base-vlm-path "${STARVLA_BASE_VLM_PATH}")
fi
if [[ -n "${STARVLA_DINO_MODEL_PATH:-}" ]]; then
    COMMAND+=(--dino-model-path "${STARVLA_DINO_MODEL_PATH}")
fi

cd "${STARVLA_ROOT}"
exec env -u DEBUG CUDA_VISIBLE_DEVICES="${STARVLA_GPU}" "${COMMAND[@]}" "$@"
