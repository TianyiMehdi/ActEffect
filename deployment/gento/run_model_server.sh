#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
STARVLA_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
STARVLA_PYTHON="${STARVLA_PYTHON:-${STARVLA_ROOT}/.venv/bin/python}"
STARVLA_HOST="${STARVLA_HOST:-127.0.0.1}"
STARVLA_PORT="${STARVLA_PORT:-10093}"
STARVLA_GPU="${STARVLA_GPU:-0}"
STARVLA_BASE_VLM_PATH="${STARVLA_BASE_VLM_PATH:-${STARVLA_ROOT}/playground/Pretrained_models/Qwen3-VL-4B-Instruct-Action}"
STARVLA_DINO_MODEL_PATH="${STARVLA_DINO_MODEL_PATH:-${STARVLA_ROOT}/playground/Pretrained_models/dinov3-vits16-pretrain-lvd1689m}"
DEFAULT_CHECKPOINT="${STARVLA_ROOT}/playground/checkpoints/x1-300/final_model/pytorch_model.pt"

if [[ ! -x "${STARVLA_PYTHON}" ]]; then
    echo "Python environment not found: ${STARVLA_PYTHON}" >&2
    echo "Run: bash deployment/setup_workstation_env.sh" >&2
    exit 2
fi

CHECKPOINT="${1:-${DEFAULT_CHECKPOINT}}"
if [[ $# -gt 0 ]]; then
    shift
fi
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
for MODEL_DIR in "${STARVLA_BASE_VLM_PATH}" "${STARVLA_DINO_MODEL_PATH}"; do
    if [[ ! -d "${MODEL_DIR}" ]]; then
        echo "Pretrained model directory not found: ${MODEL_DIR}" >&2
        exit 2
    fi
done

COMMAND=(
    "${STARVLA_PYTHON}"
    -m deployment.model_server.server_policy
    --ckpt_path "${CHECKPOINT}"
    --host "${STARVLA_HOST}"
    --port "${STARVLA_PORT}"
    --use_bf16
    --warmup
)
COMMAND+=(--base-vlm-path "${STARVLA_BASE_VLM_PATH}")
COMMAND+=(--dino-model-path "${STARVLA_DINO_MODEL_PATH}")

cd "${STARVLA_ROOT}"
exec env -u DEBUG NO_ALBUMENTATIONS_UPDATE=1 CUDA_VISIBLE_DEVICES="${STARVLA_GPU}" "${COMMAND[@]}" "$@"
