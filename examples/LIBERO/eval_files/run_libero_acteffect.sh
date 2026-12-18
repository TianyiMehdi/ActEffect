#!/usr/bin/env bash
set -euo pipefail

ACTEFFECT_ROOT=${ACTEFFECT_ROOT:-${STARVLA_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)}}
: "${CKPT:?Set CKPT to the checkpoint served by run_policy_server.sh}"
cd "${ACTEFFECT_ROOT}"
export PYTHONPATH="${ACTEFFECT_ROOT}:${LIBERO_HOME:-}:${PYTHONPATH:-}"
export MUJOCO_GL=${MUJOCO_GL:-egl}
export PYOPENGL_PLATFORM=${PYOPENGL_PLATFORM:-egl}

"${LIBERO_PYTHON:-python}" examples/LIBERO/eval_files/eval_libero.py \
  --args.pretrained-path "${CKPT}" \
  --args.host "${HOST:-127.0.0.1}" \
  --args.port "${PORT:-6694}" \
  --args.task-suite-name "${TASK_SUITE_NAME:-libero_goal}" \
  --args.num-trials-per-task "${NUM_TRIALS_PER_TASK:-50}" \
  --args.seed "${SEED:-7}" \
  --args.video-out-path "${VIDEO_OUT_PATH:-${ACTEFFECT_ROOT}/results/libero}" \
  "$@"
