#!/usr/bin/env bash
set -euo pipefail

ACTEFFECT_ROOT=${ACTEFFECT_ROOT:-${STARVLA_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)}}
: "${CKPT:?Set CKPT to the checkpoint served by run_policy_server.sh}"
: "${ENV_NAME:?Set ENV_NAME to a RoboCasa-GR1 environment identifier}"
cd "${ACTEFFECT_ROOT}"
export PYTHONPATH="${ACTEFFECT_ROOT}:${PYTHONPATH:-}"
export MUJOCO_GL=${MUJOCO_GL:-egl}
export PYOPENGL_PLATFORM=${PYOPENGL_PLATFORM:-egl}

"${ROBOCASA_PYTHON:-python}" examples/Robocasa_tabletop/eval_files/simulation_env.py \
  --args.pretrained_path "${CKPT}" \
  --args.env_name "${ENV_NAME}" \
  --args.host "${HOST:-127.0.0.1}" \
  --args.port "${PORT:-6694}" \
  --args.n_episodes "${N_EPISODES:-50}" \
  --args.n_envs "${N_ENVS:-1}" \
  --args.n_action_steps "${N_ACTION_STEPS:-12}" \
  --args.max_episode_steps "${MAX_EPISODE_STEPS:-720}" \
  --args.video_out_path "${VIDEO_OUT_PATH:-${ACTEFFECT_ROOT}/results/robocasa}" \
  "$@"
