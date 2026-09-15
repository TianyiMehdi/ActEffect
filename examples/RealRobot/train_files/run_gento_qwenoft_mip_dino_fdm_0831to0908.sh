#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# The 0831-to-0908 dataset is already a cumulative merge containing the
# original 0831/0901 episodes plus the 0902, 0904, and 0908 collections.
export config_yaml=${config_yaml:-examples/RealRobot/train_files/starvla_qwenoft_mip_dino_fdm_gento_0831to0908.yaml}
export data_root_dir=${data_root_dir:-/root/tianyi/starVLA/playground/Datasets/real_data_0908}
export data_mix=${data_mix:-gento_insert_usb_0831to0908_video_fdm}
export run_id=${run_id:-gento_qwenoft_mip_dino_fdm_state15_h50_rel_0831to0908_50k}

export TMPDIR=${TMPDIR:-/root/tianyi/.cache/tmp/starvla_gento_qwenmip_dino_0831to0908}
export TRITON_CACHE_DIR=${TRITON_CACHE_DIR:-/root/tianyi/.cache/triton/starvla_gento_qwenmip_dino_0831to0908}
export TORCH_EXTENSIONS_DIR=${TORCH_EXTENSIONS_DIR:-/root/tianyi/.cache/torch_extensions/starvla_gento_qwenmip_dino_0831to0908}

# Reuse the model/training launch contract from the original script; the
# exported values above select the cumulative dataset and the new run only.
source "${SCRIPT_DIR}/run_gento_qwenoft_mip_dino_fdm.sh" "$@"
