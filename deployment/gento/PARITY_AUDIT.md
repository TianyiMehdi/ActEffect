# Gento deployment parity audit

Reference entry point:

```text
python src/lerobot/src/lerobot/gento_usage/gento_eval.py \
  -c scripts/gento/config/gento_sky_eval_smol_insert_usb.yaml
```

The model-specific comparison also uses gx-vla's
`gento_sky_starvla_insert_usb.yaml` and `gento_starvla_eval.py`.

| Capability | Effective gx behavior | Standalone StarVLA |
|---|---|---|
| Policy starts OFF; `S` toggles | Enabled | Matched |
| Initial home reset | `ResetConfig` present | Matched in commanding mode |
| Right/Left episode end | Save/discard semantics, then home | Matched; no file is saved because eval recording is off |
| Manual reset alias | No `R` in gx | Added `R` alias |
| Episode timeout | 12000 seconds | Matched; policy is also forced OFF |
| Fixed reset pose | Arms, waist, head, both grippers | Values match exactly |
| Cartesian reset jitter | Right EE, optional Pinocchio/URDF | Matched with fixed-home fallback |
| Action smoothing | Configured, `enabled: false` | Config and default match exactly |
| VR intervention | Arms/body/head; gripper flags excluded | Matched, plus stale-message rejection |
| VR release debounce | 10 control steps | Matched |
| Camera order/ROI/topics | overhead, waist, wrist_right | Matched exactly |
| State/action contract | Model-dependent in generic eval | Strictly validates StarVLA 15D state / 8D relative action |
| Non-policy joints | Feedback-hold left arm, waist, and head | Matched; left gripper remains uncommanded |
| Per-step clamp | 0.1 | Conservative workstation first-run override: 0.02; restore 0.1 only after validation |
| Chassis | Robot has `include_chassis: false` | Not commanded |
| Auto-enable | Defaults false | Not invoked |
| Eval rollout recording | Off: no `NewDatasetRecordConfig` | Not implemented/claimed |
| Success-head reset | Off: no `SuccessHeadConfig` | Not available in this checkpoint |
| Smol reference dataset | Required to build Smol feature schema | Replaced by checkpoint metadata/statistics |
| Compile flag | Not used in supplied launch command | Not enabled |

Standalone-only safety/correctness additions are explicit checkpoint handshake,
shadow mode with no publishers, sensor freshness checks, source-resolution
validation, request timeout/stale-result rejection, and inference-latency-aware
action skipping. These do not change the trained observation/action meaning.

## Configuration that is intentionally not fabricated

- The StarVLA state is right positions + right gripper + right efforts. Smol's
  velocity-state switch is not applicable to this checkpoint.
- `auto_enable` and action smoothing are both configured but off, as in gx-vla.
- The checked gx-vla workstation setup uses `ROS_DOMAIN_ID=27`; the StarVLA
  launchers now use the same default while allowing an environment override.
  DDS discovery/RMW settings, firewall rules, and robot calibration remain
  site configuration.
- Pinocchio plus the Gento URDF are needed for Cartesian reset jitter. If either
  is unavailable, the runtime logs the reason and uses the fixed copied home pose.
- The supplied gx eval config has no active eval-output dataset section and no
  success head, so save/discard are episode semantics only and automatic
  success-triggered reset is unavailable.

The training videos expose one codec-padding quirk: overhead is stored as
`286x266`, although the source ROI and gx runtime crop are `285x265`. The
standalone client keeps the gx ROI; it does not invent an extra source pixel.
