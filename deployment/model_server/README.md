# ActEffect policy server

Run the server in the training environment from the repository root. Use a trusted checkpoint and keep the saved training configuration and dataset statistics in their original layout.

```text
runs/libero/libero_acteffect_state_ccr/
├── config.full.yaml
├── dataset_statistics.json
└── checkpoints/
    └── steps_60000_pytorch_model.pt
```

```bash
export CKPT="$PWD/runs/libero/libero_acteffect_state_ccr/checkpoints/steps_60000_pytorch_model.pt"
bash deployment/model_server/run_policy_server.sh
```

The [launcher](run_policy_server.sh) starts a BF16 CUDA server on `127.0.0.1:6694`. It uses `config.yaml` if `config.full.yaml` is absent. Set `BASE_VLM` and `DINO_MODEL_PATH` to override the backbone locations when moving a run to another machine. The server and client accept `HOST` and `PORT` overrides.

The [wrapper](policy_wrapper.py) advertises the action chunk size, state requirements and normalization keys during the WebSocket handshake. The [normalization processor](policy_norm_processor.py) converts the policy output back to the dataset's action space. Simulator clients consume `response["data"]["actions"]` directly.

Choose a client for [LIBERO](../../examples/LIBERO/README.md), [LIBERO-Plus](../../examples/LIBERO-plus/README.md) or [RoboCasa-GR1](../../examples/Robocasa_tabletop/README.md). For hardware, follow the [workstation guide](../WORKSTATION_DEPLOYMENT_ZH.md).
