# StarVLA on Gento from a GPU workstation

This deployment keeps the trained StarVLA model unchanged. A GPU process owns
the checkpoint and normalization; a small ROS2 process owns camera/feedback
subscriptions, the 50 Hz command loop, and safety checks. The two processes
communicate through the existing StarVLA WebSocket protocol.

## Trained contract

The real-robot checkpoint was trained with this exact interface:

- views, in order: `overhead`, `waist`, `wrist_right`;
- state: seven right-arm joint positions, right gripper, then seven right-arm
  efforts (`15` values total);
- action horizon: `50` samples at `50 Hz`;
- action dimensions: seven right-arm joint targets plus right gripper;
- the seven joint values are relative to the *same current state at the time of
  the inference request*: `a_rel[t] = q_target[t] - q_request`;
- gripper is not relative. It remains an absolute/binary value in `[0, 1]`.

Consequently, every predicted joint row is converted with
`q_target[t] = a_rel[t] + q_request`. The rows must not be cumulatively summed,
and the gripper must not have the current gripper state added to it.

Do not copy `enable_velocity_state: true` from the SmolVLA YAML into this model
input. That setting belongs to the Smol checkpoint. This StarVLA checkpoint's
saved modality metadata requires the 15 values above and no velocities.

The validated Gento ROS interface has no gripper-position feedback. Just like
the gx-vla adapter, this client initializes `gripper_R` from the YAML (`0.0`
for this task) and then tracks its own last command. Put the physical gripper
in the matching reset state before enabling the policy.

## Files that must be copied to the workstation

Copy the whole checkpoint run directory, not only `pytorch_model.pt`, because
the server also reads `config.full.yaml` and `dataset_statistics.json`:

```text
gento_qwenoft_mip_dino_fdm_state15_h50_rel_50k/
├── config.full.yaml
├── dataset_statistics.json
└── final_model/pytorch_model.pt
```

The saved config contains absolute paths from the training machine. Copy the
Qwen base model and DINOv3 model too, then set their new workstation paths with
`STARVLA_BASE_VLM_PATH` and `STARVLA_DINO_MODEL_PATH`.

The current development tree contains many unrelated experiments. Do not use
`git add .` for this deployment commit. At minimum, the clean workstation
checkout must contain these source changes:

- `deployment/gento/`;
- the state-normalizing policy-server changes under `deployment/model_server/`;
- `examples/RealRobot/deploy_files/gento_action_adapter.py` and the real-robot
  data registry under `examples/RealRobot/train_files/data_registry/`;
- `QwenOFTMIPDINOFDM.py`, `DINOFeatureDynamics.py`, the DINOv3 ViT module, and
  the `GR00TMIPActionHead` implementation;
- the portable checkpoint/config changes in `base_framework.py` and
  `share_tools.py`.

Generated `__pycache__` files and the repository-root `core` dump are not
source files and must not be committed.

## Workstation preflight

The current Gento workstation has a reproducible uv setup and Chinese runbook
in `deployment/WORKSTATION_DEPLOYMENT_ZH.md`. Create/update the environment with:

```bash
bash deployment/setup_workstation_env.sh
```

`nvidia-smi`'s CUDA version describes driver capability; verify the CUDA build
actually used by PyTorch and run a real model load:

```bash
python - <<'PY'
import torch
print("torch:", torch.__version__)
print("torch CUDA:", torch.version.cuda)
print("CUDA available:", torch.cuda.is_available())
print("GPU:", torch.cuda.get_device_name(0))
print("bf16:", torch.cuda.is_bf16_supported())
PY
```

The ROS2-side Python needs `rclpy`, `marvin_msgs`, `sensor_msgs`, OpenCV,
NumPy, PyYAML, msgpack, and a recent `websockets` package. Pinocchio and the
Gento URDF are optional but required for the configured Cartesian reset jitter;
without them reset falls back to the fixed, validated home joint targets.

Before running the policy, verify that the workstation sees the robot through
the Ethernet ROS2 network:

```bash
ros2 topic hz /info/joint_feedback
ros2 topic hz /overhead/color/image_raw/compressed
ros2 topic hz /waist/color/image_raw/compressed
ros2 topic hz /wrist_right/color/image_raw/compressed
```

`ROS_DOMAIN_ID`, the DDS/RMW implementation, multicast/unicast discovery, host
firewall rules, and robot control-mode/calibration are site settings and cannot
be inferred from the repository. Reuse the values used by the working gx-vla
terminal. `auto_enable` intentionally remains `false`; the client will not
silently call the robot enable/mode services.

## Start the model server

In the StarVLA GPU environment:

```bash
bash deployment/gento/run_model_server.sh
```

On this workstation the launcher defaults to `.venv`, GPU 0, the local Qwen
and DINO directories, and
`playground/checkpoints/x1-300/final_model/pytorch_model.pt`. The corresponding
`STARVLA_*` environment variables and an explicit checkpoint argument remain
available as overrides.

The launcher performs one discarded synthetic inference before opening the
WebSocket port. This is required because the first CUDA inference is much
slower than steady state; the robot client must never pay that cold-start cost.
Wait for `Policy warmup complete` and `server running` before starting the ROS
client.

The default bind address is localhost. Set `STARVLA_HOST=0.0.0.0` only if the
ROS bridge runs on another machine, and protect the port with the workstation
firewall.

## Start the ROS2 client

In another terminal, source the robot's ROS and custom-message workspaces:

```bash
bash deployment/gento/run_robot_client.sh \
  --start-enabled \
  --snapshot-dir /tmp/gento_starvla_snapshot
```

The command above is shadow mode: it subscribes to the real sensors and runs
the real model, but never publishes robot commands. `--start-enabled` is only
allowed in shadow mode.
Inspect `overhead.png`, `waist.png`, `wrist_right.png`, and `state.json` in the
snapshot directory before allowing commands.

After reviewing the logs and recorded action ranges, allow command publication:

```bash
bash deployment/gento/run_robot_client.sh \
  --enable-commanding \
  --expected-checkpoint \
  /home/vla/workspaces/phi_x1_teleop/ActEffect/playground/checkpoints/x1-300/final_model/pytorch_model.pt
```

Commanding mode always starts with the policy OFF, but—matching gx-vla—it first
executes the configured home reset. Press `S` to enable/disable policy inference.
Right Arrow ends the episode with save semantics and resets home; Left Arrow
uses discard semantics and resets home. `R` is an additional reset alias. `Q`
or Escape exits. The configured 12000-second episode timeout also stops the
policy and resets home. When policy inference is disabled, pending, stale, or
fails, the bridge publishes feedback-hold commands for both arms, waist, and
head; the right gripper holds its last commanded value. The left gripper is not
given a fabricated hold command because this interface has no gripper feedback.
Each non-gripper joint is
additionally limited to `0.1` per 50 Hz command (`rad` for revolute joints,
meters for waist lift).

VR intervention is connected to `/teleop/unified_cmd`, with immediate takeover
and a 10-step release debounce. Active right-arm intervention invalidates the
old StarVLA chunk and forces a fresh plan after release. As in gx-vla, unreliable
gripper active flags are excluded. `/teleop/episode_event` accepts `save` and
`discard` and triggers the corresponding end/reset behavior.

Action smoothing is configured exactly like gx-vla and remains disabled by
default. Set `action_smoothing.enabled: true` in the YAML to enable both the
8-step `smoothstep` chunk-boundary blend and EMA with `alpha=0.15`. Grippers are
excluded from smoothing. Reset/toggle/intervention transitions clear smoother
history so actions cannot leak across episodes.

The client starts a new inference after 35 executed steps instead of waiting
for all 50 steps to be exhausted. When the result arrives, it skips the number
of predicted rows that elapsed during inference and replaces the old tail. A
result older than 0.9 seconds is rejected. Measure stable inference latency on
the workstation before changing these values.

## Parity boundary with gx-vla `gento_eval.py`

The active behavior of the supplied insert-usb command is covered: home reset,
optional reset IK jitter, keyboard/VR episode events, VR arm/body/head takeover,
optional action smoothing, the 12000-second timeout, camera ROI, 50 Hz control,
and joint delta limiting. The generic gx evaluator's `DatasetRecordConfig` is a
reference dataset used to infer SmolVLA feature layout; StarVLA gets its exact
layout and normalization from the server/checkpoint instead.

The supplied gx YAML does not contain `NewDatasetRecordConfig` or
`SuccessHeadConfig`, so it does not actively save eval rollouts or use automatic
success detection. Those two facilities are therefore not claimed here. This
checkpoint has no success head. Chassis command is also omitted because the gx
robot config has `include_chassis: false`. Automatic robot enabling remains off,
matching the gx default.

One pre-existing data detail is deliberately not hidden: the configured
overhead ROI is `285x265`, while H.264/yuv420 encoding padded the training video
to `286x266`. Both the original gx-vla runtime and this runtime crop the true
`285x265` ROI before the model's `224x224` resize. Changing the ROI would no
longer match the validated robot configuration, so it is not changed here.
