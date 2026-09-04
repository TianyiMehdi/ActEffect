# Gento Offline Deployment Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a runnable StarVLA WebSocket server launcher and a non-actuating LeRobot replay client for the trained Gento 50-step relative-action checkpoint.

**Architecture:** Reuse the existing `PolicyServerWrapper` for checkpoint loading and training-consistent normalization. Add explicit model semantics to the server handshake, keep relative-to-absolute conversion in a small pure adapter, and use a separate replay client to load one raw LeRobot observation and validate the complete network inference path.

**Tech Stack:** Python 3.10, NumPy, PyTorch, pytest, WebSocket/msgpack, LeRobot v3 dataset utilities, Bash.

## Global Constraints

- The default checkpoint is `/root/tianyi/starVLA/playground/Checkpoints/real_robot/gento_qwenoft_mip_dino_fdm_state15_h50_rel_50k/final_model/pytorch_model.pt`.
- Camera order is exactly `overhead`, `waist`, `wrist_right`.
- Raw state layout is seven joints, one gripper value, and seven efforts.
- The model output is 50×8; the first seven values are offsets from the inference-time joints and the last value is an absolute binary gripper target.
- The client must not import a robot SDK or expose an action-publication function.
- Every response must fail closed on metadata, shape, or finite-value mismatch.
- Production code is written only after its corresponding test has failed for the expected reason.

---

### Task 1: Pure Gento Action Adapter

**Files:**
- Create: `examples/RealRobot/deploy_files/__init__.py`
- Create: `examples/RealRobot/deploy_files/gento_action_adapter.py`
- Test: `tests/deployment/test_gento_action_adapter.py`

**Interfaces:**
- Produces: `validate_server_metadata(metadata: Mapping[str, Any]) -> None`
- Produces: `decode_action_response(response: Mapping[str, Any]) -> np.ndarray`
- Produces: `relative_to_absolute_actions(actions: np.ndarray, raw_state: np.ndarray) -> np.ndarray`
- Produces: `compute_replay_metrics(pred_rel, target_rel, pred_abs) -> dict[str, Any]`

- [ ] **Step 1: Write failing tests for conversion and validation**

```python
def test_relative_to_absolute_adds_q0_only_to_joints():
    state = np.r_[np.arange(7), 1.0, np.zeros(7)].astype(np.float32)
    rel = np.zeros((50, 8), dtype=np.float32)
    rel[:, :7] = 0.25
    rel[:, 7] = 1.0
    absolute = relative_to_absolute_actions(rel, state)
    np.testing.assert_allclose(absolute[:, :7], state[:7] + 0.25)
    np.testing.assert_array_equal(absolute[:, 7], 1.0)

def test_non_finite_relative_action_is_rejected():
    rel = np.zeros((50, 8), dtype=np.float32)
    rel[0, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        relative_to_absolute_actions(rel, np.zeros(15, dtype=np.float32))
```

- [ ] **Step 2: Run tests and verify RED**

Run: `pytest -q tests/deployment/test_gento_action_adapter.py`

Expected: collection fails because `gento_action_adapter` does not exist.

- [ ] **Step 3: Implement strict adapter functions**

```python
EXPECTED_CHUNK_SIZE = 50
EXPECTED_ACTION_DIM = 8
EXPECTED_STATE_DIM = 15
EXPECTED_ACTION_KEYS = ["action.right_joints", "action.right_gripper"]

def relative_to_absolute_actions(actions, raw_state):
    actions = np.asarray(actions, dtype=np.float32)
    raw_state = np.asarray(raw_state, dtype=np.float32)
    if actions.shape != (EXPECTED_CHUNK_SIZE, EXPECTED_ACTION_DIM):
        raise ValueError(f"expected action shape (50, 8), got {actions.shape}")
    if raw_state.shape != (EXPECTED_STATE_DIM,):
        raise ValueError(f"expected state shape (15,), got {raw_state.shape}")
    if not np.isfinite(actions).all() or not np.isfinite(raw_state).all():
        raise ValueError("actions and state must be finite")
    absolute = actions.copy()
    absolute[:, :7] += raw_state[None, :7]
    return absolute
```

`decode_action_response` must require `status == "ok"`, read
`response["data"]["actions"]`, require shape `(1, 50, 8)`, remove only the
batch axis, require finite values, and require gripper values in `[0, 1]`.

`validate_server_metadata` must require `action_mode="rel"`,
`action_chunk_size=50`, `action_dim=8`, `state_dim=15`, `uses_state=True`,
the two expected action keys, and the three expected video keys in order.

- [ ] **Step 4: Run adapter tests and verify GREEN**

Run: `pytest -q tests/deployment/test_gento_action_adapter.py`

Expected: all adapter tests pass.

- [ ] **Step 5: Commit**

```bash
git add examples/RealRobot/deploy_files tests/deployment/test_gento_action_adapter.py
git commit -m "feat: add safe gento action adapter"
```

---

### Task 2: Policy Handshake Metadata

**Files:**
- Modify: `deployment/model_server/policy_norm_processor.py`
- Modify: `deployment/model_server/policy_wrapper.py`
- Test: `tests/deployment/test_policy_wrapper_metadata.py`

**Interfaces:**
- Consumes: the checkpoint `datasets.vla_data` and `framework.action_model` configuration.
- Produces: handshake fields `action_mode`, `action_dim`, `state_dim`, and `video_keys`.
- Produces: `PolicyNormProcessor.video_keys -> list[str]`.

- [ ] **Step 1: Write a failing metadata test**

```python
def test_metadata_exposes_gento_action_semantics():
    wrapper = PolicyServerWrapper.__new__(PolicyServerWrapper)
    wrapper._ckpt_path = "/tmp/model.pt"
    wrapper._action_chunk_size = 50
    wrapper._available_unnorm_keys = ["new_embodiment"]
    wrapper._default_unnorm_key = None
    wrapper._multiview_pack = "none"
    wrapper._policy_image_history = 1
    wrapper._uses_state = True
    wrapper._action_mode = "rel"
    wrapper._action_dim = 8
    wrapper._state_dim = 15
    wrapper._video_keys = ["video.overhead", "video.waist", "video.wrist_right"]
    assert wrapper.metadata["action_mode"] == "rel"
    assert wrapper.metadata["video_keys"] == wrapper._video_keys
```

- [ ] **Step 2: Run the test and verify RED**

Run: `pytest -q tests/deployment/test_policy_wrapper_metadata.py`

Expected: failure because the metadata property does not expose the new fields.

- [ ] **Step 3: Add metadata fields**

During wrapper initialization:

```python
self._action_mode = str(vla_data_cfg.get("action_mode", "abs"))
self._action_dim = int(action_model_cfg.get("action_dim", 0))
self._state_dim = int(action_model_cfg.get("state_dim", 0))
self._video_keys = default_proc.video_keys if a default processor exists else []
```

The metadata property adds:

```python
"action_mode": self._action_mode,
"action_dim": self._action_dim,
"state_dim": self._state_dim,
"video_keys": self._video_keys,
```

`PolicyNormProcessor.video_keys` returns the ordered
`data_config.video_keys`.

- [ ] **Step 4: Run metadata and adapter tests**

Run: `pytest -q tests/deployment/test_policy_wrapper_metadata.py tests/deployment/test_gento_action_adapter.py`

Expected: all tests pass.

- [ ] **Step 5: Commit**

```bash
git add deployment/model_server/policy_wrapper.py deployment/model_server/policy_norm_processor.py tests/deployment/test_policy_wrapper_metadata.py
git commit -m "feat: expose policy action semantics in metadata"
```

---

### Task 3: Deterministic LeRobot Replay Client

**Files:**
- Create: `examples/RealRobot/deploy_files/replay_gento_policy_client.py`
- Test: `tests/deployment/test_gento_replay_client.py`

**Interfaces:**
- Consumes: `gento_action_adapter` functions from Task 1.
- Produces: `build_raw_replay_sample(dataset, sample_index) -> ReplaySample`.
- Produces: CLI arguments `--host`, `--port`, `--sample-index`,
  `--dataset-root`, `--dataset-name`, `--instruction`, and `--output`.

- [ ] **Step 1: Write failing tests for raw sample packing**

Use a small fake dataset object whose raw modality arrays match the real
contract. Verify:

```python
assert sample.raw_state.shape == (15,)
assert [image.shape[-1] for image in sample.images] == [3, 3, 3]
assert all(image.dtype == np.uint8 for image in sample.images)
assert sample.target_rel.shape == (50, 8)
```

Also verify the order is overhead, waist, wrist and that differing image
resolutions are retained.

- [ ] **Step 2: Run replay tests and verify RED**

Run: `pytest -q tests/deployment/test_gento_replay_client.py`

Expected: collection fails because the replay client module does not exist.

- [ ] **Step 3: Implement the replay client**

Use `make_LeRobotSingleDataset` with robot type
`gento_right_arm_video_fdm`. Resolve:

```python
trajectory_id, base_index = dataset.all_steps[sample_index]
raw = dataset.get_step_data(trajectory_id, base_index)
images = [np.ascontiguousarray(raw[key][0], dtype=np.uint8) for key in VIDEO_KEYS]
raw_state = np.concatenate([np.asarray(raw[key][0]) for key in STATE_KEYS]).astype(np.float32)
target_rel = np.concatenate([np.asarray(raw[key]) for key in ACTION_KEYS], axis=-1).astype(np.float32)
```

Connect through
`deployment.model_server.tools.websocket_policy_client.WebsocketClientPolicy`.
Validate handshake metadata, send an explicit `type="infer"` envelope, decode
the result, convert it to absolute joints, print metrics, and save separate NPZ
keys for each differently sized camera image.

- [ ] **Step 4: Run replay and adapter tests**

Run: `pytest -q tests/deployment/test_gento_replay_client.py tests/deployment/test_gento_action_adapter.py`

Expected: all tests pass without a GPU or external dataset.

- [ ] **Step 5: Commit**

```bash
git add examples/RealRobot/deploy_files/replay_gento_policy_client.py tests/deployment/test_gento_replay_client.py
git commit -m "feat: add gento lerobot replay client"
```

---

### Task 4: GPU Server Launcher

**Files:**
- Create: `examples/RealRobot/deploy_files/run_gento_policy_server.sh`
- Test: `tests/deployment/test_gento_server_launcher.py`

**Interfaces:**
- Produces: environment overrides `CKPT_PATH`, `PORT`, `GPU_ID`,
  `STARVLA_ROOT`, `LDA_VENV`, `USE_BF16`, and `IDLE_TIMEOUT`.

- [ ] **Step 1: Write launcher contract tests**

The test reads the script and asserts strict shell mode, the expected default
checkpoint, checkpoint preflight, CUDA visibility, server entry point, BF16
default, and `exec` use.

- [ ] **Step 2: Run launcher test and verify RED**

Run: `pytest -q tests/deployment/test_gento_server_launcher.py`

Expected: failure because the launcher does not exist.

- [ ] **Step 3: Implement the launcher**

The launcher uses `set -euo pipefail`, validates the checkpoint and adjacent
run config/statistics, exports `PYTHONPATH`, sets `CUDA_VISIBLE_DEVICES`, and
executes:

```bash
"${LDA_VENV}/bin/python" deployment/model_server/server_policy.py \
  --ckpt_path "${CKPT_PATH}" \
  --port "${PORT}" \
  --idle_timeout "${IDLE_TIMEOUT}" \
  --use_bf16
```

`--use_bf16` is omitted only when `USE_BF16=0`.

- [ ] **Step 4: Verify launcher and all unit tests**

Run:

```bash
bash -n examples/RealRobot/deploy_files/run_gento_policy_server.sh
pytest -q tests/deployment
```

Expected: shell syntax succeeds and all tests pass.

- [ ] **Step 5: Commit**

```bash
git add examples/RealRobot/deploy_files/run_gento_policy_server.sh tests/deployment/test_gento_server_launcher.py
git commit -m "feat: add gento policy server launcher"
```

---

### Task 5: Real Checkpoint Integration Smoke

**Files:**
- Modify only if the smoke exposes a tested defect in Tasks 1–4.
- Produce runtime artifact outside git:
  `/tmp/gento_starvla_replay_smoke.npz`.

**Interfaces:**
- Consumes: all components from Tasks 1–4.
- Produces: a successful real-checkpoint inference report and NPZ.

- [ ] **Step 1: Start the policy server**

Run:

```bash
CUDA_VISIBLE_DEVICES=0 \
  bash examples/RealRobot/deploy_files/run_gento_policy_server.sh
```

Expected: model loads, metadata logs include `action_mode=rel`,
`action_chunk_size=50`, `action_dim=8`, `state_dim=15`, and the three video
keys.

- [ ] **Step 2: Run one deterministic replay request**

In another shell:

```bash
/root/tianyi/code/LDA-1B/.venv/bin/python \
  examples/RealRobot/deploy_files/replay_gento_policy_client.py \
  --host 127.0.0.1 \
  --port 10093 \
  --sample-index 0 \
  --output /tmp/gento_starvla_replay_smoke.npz
```

Expected: status OK, action shape `(50, 8)`, finite outputs, metrics printed,
and the NPZ file created. No robot process is imported or contacted.

- [ ] **Step 3: Inspect the NPZ contract**

Run:

```bash
/root/tianyi/code/LDA-1B/.venv/bin/python - <<'PY'
import numpy as np
p = np.load("/tmp/gento_starvla_replay_smoke.npz")
print(sorted(p.files))
print(p["predicted_relative_actions"].shape)
print(p["predicted_absolute_actions"].shape)
assert p["predicted_relative_actions"].shape == (50, 8)
assert p["predicted_absolute_actions"].shape == (50, 8)
PY
```

Expected: both action arrays are `(50, 8)`.

- [ ] **Step 4: Run final verification**

Run:

```bash
pytest -q tests/deployment
python -m compileall -q deployment/model_server examples/RealRobot/deploy_files
git status --short
```

Expected: all deployment tests pass, compilation succeeds, and only intended
files are changed.

