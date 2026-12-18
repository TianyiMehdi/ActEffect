# Zero-shot evaluation on LIBERO-Plus

Use the [policy server](../../deployment/model_server/README.md) with a policy trained on the four original LIBERO suites. The paper reports **80.3%** overall success across camera, robot, language, lighting, background, noise and layout perturbations.

Install [LIBERO-Plus](https://github.com/sylvestf/LIBERO-plus) in its own environment. Set `LIBERO_HOME` to the checkout containing `libero/libero/benchmark/task_classification.json`. Keep its configuration separate from the original LIBERO simulator. Only use trusted benchmark initialization files, since the evaluation script loads them with PyTorch's full deserializer.

Run the following from the ActEffect repository root in the LIBERO-Plus environment.

```bash
export LIBERO_HOME=/path/to/LIBERO-plus
export LIBERO_CONFIG_PATH="$HOME/.libero-plus"
export PYTHONPATH="$PWD:$LIBERO_HOME:${PYTHONPATH:-}"
export CKPT="$PWD/runs/libero/libero_acteffect_state_ccr/checkpoints/steps_60000_pytorch_model.pt"
export MUJOCO_GL=egl
for suite in libero_spatial libero_object libero_goal libero_10; do
  python examples/LIBERO-plus/eval_files/eval_libero.py \
    --args.pretrained-path "$CKPT" --args.host 127.0.0.1 --args.port 6694 \
    --args.task-suite-name "$suite" --args.num-trials-per-task 1 \
    --args.output-dir results/libero-plus
done
python examples/LIBERO-plus/eval_files/parallel_eval/aggregate_results.py \
  --root_path results/libero-plus
```

The [aggregator](eval_files/parallel_eval/aggregate_results.py) sums the success and trial counts in each suite's log directory and writes `overall_results.json`. Use a fresh output directory for each evaluation to avoid counting overlapping slices twice.
