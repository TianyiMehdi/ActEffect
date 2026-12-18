# [ICLR 2027] ActEffect

This is the official implementation of **ActEffect: From Predictive Foresight to Consequence Feedback in Robot Learning**.

We introduce ActEffect, a robot policy that shifts world modeling from foresight for action generation to training-time consequence feedback for refining its own action proposals, thereby internalizing awareness of action outcomes.

![Model Architecture of ActEffect.](assets/architecture.png)

## Installation

```bash
conda create -n acteffect python=3.10 -y
conda activate acteffect
pip install -r requirements.txt
pip install -e .
```

Download [Qwen3-VL-4B-Instruct-Action](https://huggingface.co/StarVLA/Qwen3-VL-4B-Instruct-Action) and [DINOv3 ViT-S/16](https://huggingface.co/facebook/dinov3-vits16-pretrain-lvd1689m) before training.

## Training

```bash
export BASE_VLM=/path/to/Qwen3-VL-4B-Instruct-Action
export DINO_MODEL_PATH=/path/to/dinov3-vits16-pretrain-lvd1689m

# LIBERO
DATA_ROOT_DIR=/path/to/libero MAX_TRAIN_STEPS=60000 bash examples/LIBERO/train_files/run_libero_acteffect_state.sh

# RoboCasa-GR1
DATA_ROOT_DIR=/path/to/robocasa MAX_TRAIN_STEPS=120000 bash examples/Robocasa_tabletop/train_files/run_robocasa_acteffect.sh
```

The launchers default to 8 GPUs. Set `NPROC_PER_NODE` to change the GPU count. Checkpoints are saved under `runs/`.

## Evaluation

Start the [policy server](deployment/model_server/README.md) and run the simulator in a separate terminal.

```bash
# Terminal 1
CKPT=/path/to/checkpoint.pt bash deployment/model_server/run_policy_server.sh

# Terminal 2 (LIBERO)
CKPT=/path/to/checkpoint.pt TASK_SUITE_NAME=libero_goal bash examples/LIBERO/eval_files/run_libero_acteffect.sh
```

## Tasks

| Simulation | Real World |
| --- | --- |
| [LIBERO](examples/LIBERO/README.md) | [USB manipulation](deployment/WORKSTATION_DEPLOYMENT_ZH.md) |
| [LIBERO-Plus](examples/LIBERO-plus/README.md) | SPS sorting |
| [RoboCasa-GR1](examples/Robocasa_tabletop/README.md) | |

## Results

Since the world model is removed at deployment, ActEffect combines state-of-the-art control performance with efficient inference, reaching 99.0% on LIBERO, 67.5% on RoboCasa-GR1, and 91.5% on real-world USB manipulation and 78.0% grasping success on SPS sorting.

![Effect of consequence feedback on corrective behavior.](assets/usb.png)

After a slight misalignment during USB insertion, ActEffect adjusts the insertion pose and succeeds, whereas the variant without consequence feedback continues without correction and fails.

## Citation

```bibtex
@inproceedings{zhang2027acteffect,
  title={{ActEffect}: From Predictive Foresight to Consequence Feedback in Robot Learning},
  author={Tianyi Zhang and Yao Lyu and Zilong Zheng and Ziyu Liu and Zian Deng and Tianze Zhu and Feihong Zhang and Tao Zhang and Shengbo Eben Li},
  booktitle={International Conference on Learning Representations (ICLR)},
  year={2027}
}
```

## Acknowledgments

This implementation builds on [StarVLA](https://github.com/starVLA/starVLA).
