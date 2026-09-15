#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# Continue the existing run in place. The trainer finds the latest checkpoint
# (currently steps_50000), restores its weights and global step, then runs
# until the total step reaches 150000. Therefore the next checkpoint is 55000.
export run_id=${run_id:-gento_qwenoft_mip_dino_fdm_state15_h50_rel_0831to0908_50k}
export MAX_TRAIN_STEPS=${MAX_TRAIN_STEPS:-150000}
export NUM_WARMUP_STEPS=${NUM_WARMUP_STEPS:-0}
export SAVE_INTERVAL=${SAVE_INTERVAL:-5000}
export RESUME=true

# The resumed optimizer starts below the original peak LR. A fresh 100k-step
# cosine begins at global step 50k and decays each parameter group to 20% of
# its phase-2 LR: 2e-5 -> 4e-6 for action/FDM/projector and
# 2e-6 -> 4e-7 for the Qwen interface.
source "${SCRIPT_DIR}/run_gento_qwenoft_mip_dino_fdm_0831to0908.sh" \
  --trainer.lr_scheduler_start_step 50000 \
  --trainer.learning_rate.base 5e-6 \
  --trainer.learning_rate.qwen_vl_interface 2e-6 \
  --trainer.learning_rate.dino_projector 2e-5 \
  --trainer.learning_rate.fdm_predictor 2e-5 \
  --trainer.learning_rate.action_model 2e-5 \
  "$@"
