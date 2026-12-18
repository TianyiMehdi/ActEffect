# ActEffect on LIBERO

Train one policy on Spatial, Object, Goal and Long, with equal sampling across the four suites. Use the [state-conditioned training command](../../README.md#training) or [run_libero_acteffect.sh](train_files/run_libero_acteffect.sh) for the variant without proprioception.

## Dataset layout

The [download script](data_preparation.sh) prepares this layout under `$DEST/libero`. Each dataset needs its own [modality.json](train_files/modality.json) inside `meta/`.

```text
$DATA_ROOT_DIR/
├── libero_10_no_noops_1.0.0_lerobot/
├── libero_goal_no_noops_1.0.0_lerobot/
├── libero_object_no_noops_1.0.0_lerobot/
└── libero_spatial_no_noops_1.0.0_lerobot/
```

The [registry](train_files/data_registry/data_config.py) defines `libero_all_video_fdm`. Each sample pairs current primary and wrist images with the corresponding views eight steps later. The policy predicts eight 7-D actions.

## Evaluate

Start the [policy server](../../deployment/model_server/README.md) with a LIBERO checkpoint. In a separate Python 3.10 environment, install [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO) and its simulator dependencies. Run from the ActEffect repository root.

```bash
python -m pip install tyro matplotlib imageio imageio-ffmpeg tqdm websockets==15.0.1 msgpack
export LIBERO_HOME=/path/to/LIBERO
export CKPT="$PWD/runs/libero/libero_acteffect_state_ccr/checkpoints/steps_60000_pytorch_model.pt"

for suite in libero_spatial libero_object libero_goal libero_10; do
  TASK_SUITE_NAME="$suite" NUM_TRIALS_PER_TASK=50 VIDEO_OUT_PATH="$PWD/results/libero/$suite" \
    bash examples/LIBERO/eval_files/run_libero_acteffect.sh
done
```

On first import, LIBERO may prompt for a dataset location. Complete that initialization before launching unattended jobs. `libero_10` is the Long suite. Each suite has 10 tasks. The paper reports the mean of the four suite success rates.

## Inspect predicted consequences

Run the [analysis script](eval_files/analyze_fdm_checkpoint.py) in the training environment with the model paths and dataset in the saved configuration available. Start with a small sample.

```bash
python examples/LIBERO/eval_files/analyze_fdm_checkpoint.py \
  --checkpoint "$CKPT" --episodes-per-suite 3 --steps-per-episode 4 \
  --output-dir results/libero/consequences
```

Add `--include-policy-action` to load the full policy and compare its actions with the interventions.
