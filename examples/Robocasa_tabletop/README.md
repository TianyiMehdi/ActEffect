# ActEffect on RoboCasa-GR1

The [training recipe](../../README.md#training) uses 24 tabletop tasks with 1,000 demonstrations each. The [downloader](train_files/download_gr00t_ft_data.py) places the task directories directly under `playground/Datasets/nvidia/PhysicalAI-Robotics-GR00T-X-Embodiment-Sim`.

The [data registry](train_files/data_registry/data_config.py) encodes the 29 joint coordinates as 58 sine–cosine features. The action chunk contains 16 steps in the original 29-D space. The default rollout mixture loads future images at offsets 4, 8, 12 and 16. The single-horizon model selects the last image.

## Evaluate a task

Start the [policy server](../../deployment/model_server/README.md) with a GR1 checkpoint. In a separate environment, follow the [RoboCasa-GR1 setup](https://github.com/robocasa/robocasa-gr1-tabletop-tasks) and install the simulator assets. Run from the ActEffect repository root.

```bash
python -m pip install tyro websockets==15.0.1 msgpack matplotlib opencv-python av
export CKPT="$PWD/runs/robocasa/robocasa_acteffect_ccr/checkpoints/steps_120000_pytorch_model.pt"
export ENV_NAME=gr1_unified/PnPMilkToMicrowaveClose_GR1ArmsAndWaistFourierHands_Env
N_EPISODES=50 bash examples/Robocasa_tabletop/eval_files/run_robocasa_acteffect.sh
```

Set `N_EPISODES=1` for a quick check. The client executes 12 actions before requesting the next chunk and caps each episode at 720 steps. Use `VIDEO_OUT_PATH` for a separate output directory per task. The paper averages success over all 24 tasks.
