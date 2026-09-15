#!/usr/bin/env bash
set -euo pipefail

NNODES=${NNODES:-1}
NODE_RANK=${NODE_RANK:-0}
MASTER_ADDR=${MASTER_ADDR:-127.0.0.1}
MASTER_PORT=${MASTER_PORT:-29500}

LDA_VENV=${LDA_VENV:-/root/tianyi/code/LDA-1B/.venv}
STARVLA_ROOT=${STARVLA_ROOT:-/root/tianyi/code/starVLA}
NPROC_PER_NODE=${NPROC_PER_NODE:-${SENSECORE_ACCELERATE_DEVICE_COUNT:-auto}}
if [[ "${NPROC_PER_NODE}" == "auto" ]]; then
  NPROC_PER_NODE=$("${LDA_VENV}/bin/python" -c "import torch; print(torch.cuda.device_count())")
fi
if [[ "${NPROC_PER_NODE}" -le 0 ]]; then
  echo "No CUDA devices detected. Set NPROC_PER_NODE and CUDA_VISIBLE_DEVICES explicitly." >&2
  exit 1
fi

export HF_HOME=${HF_HOME:-/root/tianyi/.cache/huggingface}
export HF_HUB_CACHE=${HF_HUB_CACHE:-/root/tianyi/.cache/huggingface/hub}
export TMPDIR=${TMPDIR:-/root/tianyi/.cache/tmp/starvla_gento_cosmopredict2_gr00t}
export TRITON_CACHE_DIR=${TRITON_CACHE_DIR:-/root/tianyi/.cache/triton/starvla_gento_cosmopredict2_gr00t}
export TORCH_EXTENSIONS_DIR=${TORCH_EXTENSIONS_DIR:-/root/tianyi/.cache/torch_extensions/starvla_gento_cosmopredict2_gr00t}
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}
mkdir -p "${HF_HUB_CACHE}" "${TMPDIR}" "${TRITON_CACHE_DIR}" "${TORCH_EXTENSIONS_DIR}"

export PATH="${LDA_VENV}/bin:${PATH}"
export PYTHONPATH="${STARVLA_ROOT}:${PYTHONPATH:-}"

export NCCL_SOCKET_IFNAME=${NCCL_SOCKET_IFNAME:-eth0}
export NCCL_DEBUG=${NCCL_DEBUG:-WARNING}
export TORCH_NCCL_BLOCKING_WAIT=${TORCH_NCCL_BLOCKING_WAIT:-1}
export TORCH_NCCL_ASYNC_ERROR_HANDLING=${TORCH_NCCL_ASYNC_ERROR_HANDLING:-1}
export NCCL_TIMEOUT=${NCCL_TIMEOUT:-1000}

if [[ -z "${PER_DEVICE_BATCH_SIZE:-}" ]]; then
  if [[ "${NPROC_PER_NODE}" -le 2 ]]; then
    PER_DEVICE_BATCH_SIZE=1
  else
    PER_DEVICE_BATCH_SIZE=16
  fi
fi
LOAD_ALL_DATA_FOR_TRAINING=${LOAD_ALL_DATA_FOR_TRAINING:-true}
MAX_TRAIN_STEPS=${MAX_TRAIN_STEPS:-50000}
NUM_WARMUP_STEPS=${NUM_WARMUP_STEPS:-1000}
SAVE_INTERVAL=${SAVE_INTERVAL:-5000}
LOGGING_FREQUENCY=${LOGGING_FREQUENCY:-100}
EVAL_INTERVAL=${EVAL_INTERVAL:-1000}
RESUME=${RESUME:-false}

Framework_name=${Framework_name:-CosmoPredict2GR00T}
base_wm=${base_wm:-/root/tianyi/starVLA/playground/Pretrained_models/nvidia/Cosmos-Predict2-2B-Video2World}
config_yaml=${config_yaml:-examples/RealRobot/train_files/starvla_cosmopredict2_gr00t_gento.yaml}
accelerate_config=${accelerate_config:-starVLA/config/deepseeds/deepspeed_zero2.yaml}

data_root_dir=${data_root_dir:-/root/tianyi/starVLA/playground/Datasets/real_data}
data_mix=${data_mix:-gento_insert_usb_video_fdm}

action_dim=${action_dim:-8}
state_dim=${state_dim:-15}
action_horizon=${action_horizon:-50}
future_action_window_size=${future_action_window_size:-49}
action_mode=${action_mode:-rel}
repeated_diffusion_steps=${repeated_diffusion_steps:-8}
num_inference_timesteps=${num_inference_timesteps:-4}

freeze_module_list=${freeze_module_list:-''}
run_root_dir=${run_root_dir:-/root/tianyi/starVLA/playground/Checkpoints/real_robot}
run_id=${run_id:-gento_cosmopredict2_gr00t_state15_h50_rel_50k}

TRACKERS=${TRACKERS:-jsonl,tensorboard}
export WANDB_MODE=${WANDB_MODE:-offline}
wandb_entity=${wandb_entity:-mehdizhang2-tsinghua-university}
wandb_project=${wandb_project:-WAM}

echo "=== StarVLA CosmoPredict2GR00T Gento Real Robot ==="
echo "STARVLA_ROOT: ${STARVLA_ROOT}"
echo "LDA_VENV: ${LDA_VENV}"
echo "base_wm: ${base_wm}"
echo "accelerate_config: ${accelerate_config}"
echo "data_root_dir: ${data_root_dir}"
echo "data_mix: ${data_mix}"
echo "PER_DEVICE_BATCH_SIZE: ${PER_DEVICE_BATCH_SIZE}"
echo "MAX_TRAIN_STEPS: ${MAX_TRAIN_STEPS}"
echo "NUM_WARMUP_STEPS: ${NUM_WARMUP_STEPS}"
echo "SAVE_INTERVAL: ${SAVE_INTERVAL}"
echo "ACTION_DIM: ${action_dim}"
echo "STATE_DIM: ${state_dim}"
echo "ACTION_HORIZON: ${action_horizon} (${action_mode} mode)"
echo "REPEATED_DIFFUSION_STEPS: ${repeated_diffusion_steps}"
echo "NUM_INFERENCE_TIMESTEPS: ${num_inference_timesteps}"
echo "NNODES: ${NNODES}"
echo "NPROC_PER_NODE: ${NPROC_PER_NODE}"
echo "MASTER: ${MASTER_ADDR}:${MASTER_PORT}"
echo "RESUME: ${RESUME}"
echo "TRACKERS: ${TRACKERS}"

cd "${STARVLA_ROOT}"

export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-$(seq -s, 0 $((NPROC_PER_NODE - 1)))}
echo "CUDA_VISIBLE_DEVICES: ${CUDA_VISIBLE_DEVICES}"

python - <<PY
import os
import torch

expected = int("${NPROC_PER_NODE}")
visible = os.environ.get("CUDA_VISIBLE_DEVICES")
print(f"CUDA preflight | CUDA_VISIBLE_DEVICES={visible}")
print(f"CUDA preflight | torch={torch.__version__}, cuda={torch.version.cuda}")
available = torch.cuda.is_available()
count = torch.cuda.device_count()
print(f"CUDA preflight | available={available}, device_count={count}, expected_processes={expected}")
if not available or count <= 0:
    raise SystemExit("CUDA preflight failed: no CUDA device is available in this container.")
if count < expected:
    raise SystemExit(
        f"CUDA preflight failed: only {count} visible CUDA device(s), "
        f"but NPROC_PER_NODE={expected}. Set matching NPROC_PER_NODE/CUDA_VISIBLE_DEVICES."
    )
PY

output_dir=${run_root_dir}/${run_id}
mkdir -p "${output_dir}"
cp "$0" "${output_dir}/"
TRAIN_LOG=${TRAIN_LOG:-${output_dir}/train.log}
if [[ "${RESUME}" == "true" ]]; then
  TEE_MODE="-a"
else
  TEE_MODE=""
fi

accelerate launch \
  --config_file "${accelerate_config}" \
  --num_machines "${NNODES}" \
  --num_processes "$((NNODES * NPROC_PER_NODE))" \
  --machine_rank "${NODE_RANK}" \
  --main_process_ip "${MASTER_ADDR}" \
  --main_process_port "${MASTER_PORT}" \
  starVLA/training/train_starvla.py \
  --config_yaml "${config_yaml}" \
  --framework.name "${Framework_name}" \
  --framework.world_model.base_wm "${base_wm}" \
  --framework.qwenvl.base_vlm "${base_wm}" \
  --framework.action_model.action_model_type DiT-B \
  --framework.action_model.action_dim "${action_dim}" \
  --framework.action_model.state_dim "${state_dim}" \
  --framework.action_model.action_horizon "${action_horizon}" \
  --framework.action_model.future_action_window_size "${future_action_window_size}" \
  --framework.action_model.past_action_window_size 0 \
  --framework.action_model.repeated_diffusion_steps "${repeated_diffusion_steps}" \
  --framework.action_model.num_inference_timesteps "${num_inference_timesteps}" \
  --datasets.vla_data.data_root_dir "${data_root_dir}" \
  --datasets.vla_data.data_mix "${data_mix}" \
  --datasets.vla_data.lerobot_version v3.0 \
  --datasets.vla_data.action_mode "${action_mode}" \
  --datasets.vla_data.per_device_batch_size "${PER_DEVICE_BATCH_SIZE}" \
  --datasets.vla_data.load_all_data_for_training "${LOAD_ALL_DATA_FOR_TRAINING}" \
  --datasets.vla_data.include_state true \
  --trainer.freeze_modules "${freeze_module_list}" \
  --trainer.max_train_steps "${MAX_TRAIN_STEPS}" \
  --trainer.num_warmup_steps "${NUM_WARMUP_STEPS}" \
  --trainer.save_interval "${SAVE_INTERVAL}" \
  --trainer.logging_frequency "${LOGGING_FREQUENCY}" \
  --trainer.eval_interval "${EVAL_INTERVAL}" \
  --trainer.is_resume "${RESUME}" \
  --trainer.learning_rate.base 2.5e-5 \
  --trainer.learning_rate.backbone 1e-5 \
  --trainer.learning_rate.action_model 1e-4 \
  --run_root_dir "${run_root_dir}" \
  --run_id "${run_id}" \
  --trackers "${TRACKERS}" \
  --wandb_project "${wandb_project}" \
  --wandb_entity "${wandb_entity}" \
  --is_debug False \
  "$@" 2>&1 | tee ${TEE_MODE} "${TRAIN_LOG}"
