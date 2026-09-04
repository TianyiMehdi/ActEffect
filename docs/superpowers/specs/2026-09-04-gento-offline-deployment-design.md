# Gento StarVLA Offline Deployment Design

## Goal

Provide a runnable, non-actuating deployment smoke test for the trained Gento
checkpoint. The test must exercise the same client/server boundary that will
later be used on the robot:

1. Start the existing StarVLA WebSocket policy server on a GPU host.
2. Replay one observation from the recorded LeRobot v3 dataset.
3. Run the two-stage MIP policy.
4. Invert the training-time state/action normalization.
5. Convert relative right-arm predictions to absolute joint targets.
6. Validate and save the result without importing a robot SDK or sending a
   command to hardware.

The default checkpoint is:

`/root/tianyi/starVLA/playground/Checkpoints/real_robot/gento_qwenoft_mip_dino_fdm_state15_h50_rel_50k/final_model/pytorch_model.pt`

## Non-goals

- Connecting to or commanding the Gento robot.
- Reimplementing the colleague's pi0.5 robot control loop.
- Making the StarVLA server fully OpenPi-observation compatible.
- Adding action smoothing, temporal ensembling, emergency stop handling, or
  robot-specific joint limits before the Gento control entry point is
  available.

## Current Interfaces

The checkpoint expects:

- Images in order: `overhead`, `waist`, `wrist_right`.
- One current frame from each camera, represented as RGB `uint8`.
- Raw state with shape `(15,)`: seven right-arm joints, one binary gripper
  state, and seven right-joint efforts.
- One language instruction string.
- Output shape `(1, 50, 8)`.

The existing `PolicyServerWrapper` normalizes the raw state and inverses the
action transform. Because training used `action_mode=rel` only for
`action.right_joints`, its returned action has mixed semantics:

- `actions[..., :7]`: unnormalized joint offsets relative to the state at the
  inference instant.
- `actions[..., 7]`: absolute binary gripper target.

The absolute joint target for every step in the chunk is therefore:

`q_target[t] = q0 + actions[t, :7]`

The gripper channel must never have `q0` added to it.

## Components

### Server launcher

Add `examples/RealRobot/deploy_files/run_gento_policy_server.sh`.

It launches `deployment/model_server/server_policy.py` with the default
checkpoint, port `10093`, BF16 enabled by default, and no idle timeout. All
values remain overridable through environment variables or command-line
arguments. It performs file and CUDA preflight checks before model loading.

### Replay client

Add `examples/RealRobot/deploy_files/replay_gento_policy_client.py`.

The client:

1. Loads the configured Gento `DataConfig` and exact LeRobot v3 dataset.
2. Selects a deterministic single-dataset sample by flat sample index and logs
   its episode and frame index.
3. Uses raw, pre-normalization modality data so the server applies state
   normalization exactly once.
4. Converts the three current video frames to contiguous RGB `uint8` arrays.
5. Sends an explicit WebSocket request:

   ```text
   {
     "type": "infer",
     "request_id": "...",
     "payload": {
       "examples": [{
         "image": [overhead, waist, wrist_right],
         "state": raw_state,
         "lang": instruction
       }]
     }
   }
   ```

6. Unwraps `response["data"]["actions"]`.
7. Converts relative joints to absolute targets while leaving the gripper
   absolute.
8. Compares predictions with the replay sample's raw targets.
9. Prints validation and error metrics and saves an NPZ artifact.

The client contains no robot imports and no command publication function.

### Metadata tightening

Extend `PolicyServerWrapper.metadata` with fields needed to reject incompatible
clients before inference:

- `action_mode`
- `action_dim`
- `state_dim`
- `video_keys`

The existing fields `action_chunk_size`, `action_keys`, `state_keys`, and
`uses_state` remain unchanged. The replay client requires `action_mode=rel`,
`action_chunk_size=50`, `action_dim=8`, and `state_dim=15`.

### Pure action adapter

Keep relative-to-absolute conversion and response validation in importable pure
functions, separate from WebSocket and dataset I/O. This makes the safety
semantics directly testable and reusable by the future robot client.

## Validation and Error Handling

The client fails closed on:

- Metadata mismatch.
- Missing response fields or server-side error status.
- Action shape other than `(1, 50, 8)`.
- NaN or infinite state/action values.
- Non-RGB images or unsupported image dtype.
- Gripper values outside the expected post-inversion range.

It reports:

- Joint RMSE in radians and degrees.
- Per-joint RMSE.
- Gripper agreement rate.
- Maximum absolute relative joint offset.
- Maximum adjacent absolute-target jump.
- Request latency.

The NPZ includes raw state, current images, predicted relative actions,
predicted absolute actions, target relative actions, target absolute actions,
episode/frame identity, and instruction.

## Testing

Implementation follows test-first development.

Unit tests cover:

- Relative joint offsets are added to the same current `q0` across all 50
  steps.
- The gripper channel remains unchanged.
- Invalid shapes and non-finite values are rejected.
- Valid and error WebSocket response envelopes are decoded correctly.
- Metadata mismatch is rejected.

An integration smoke test then:

1. Starts the real policy server with the 50k checkpoint.
2. Replays one dataset sample.
3. Confirms successful handshake and inference.
4. Confirms finite `(1, 50, 8)` output and a valid NPZ artifact.

Numerical prediction accuracy is reported but is not a pass/fail condition for
the deployment plumbing.

## Future Robot Integration

Robot execution is a separate implementation stage. It begins only after the
actual Gento/pi0.5 client entry point is available. That design must reuse the
pure action adapter and additionally require explicit robot joint limits,
per-control-step velocity limits, watchdog timeout, emergency stop behavior,
low-speed first-run mode, and a defined chunk replanning schedule.

