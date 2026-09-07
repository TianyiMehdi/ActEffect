# ActEffect / StarVLA Gento 工作站部署手册

本文只针对当前工作站目录：

```text
/home/vla/workspaces/phi_x1_teleop/ActEffect
```

当前验证模型：

```text
playground/checkpoints/x1-300/final_model/pytorch_model.pt
```

模型加载时还会读取 checkpoint 上两级目录中的
`config.full.yaml`（没有时回退 `config.yaml`）和
`dataset_statistics.json`，所以不要只移动 `pytorch_model.pt`。

## 1. 已确认的模型接口

- 相机顺序固定为 `overhead`、`waist`、`wrist_right`；
- state 固定为 15 维：右臂 7 关节角、右夹爪、右臂 7 关节力矩；
- 输出固定为 `(50, 8)`：右臂 7 关节 + 右夹爪，控制频率 50 Hz；
- 关节动作是相对于同一次推理请求时刻 `q_request` 的相对量，转换为
  `q_target[t] = a_rel[t] + q_request`，不能累计求和；
- 夹爪是 `[0, 1]` 内的绝对值，不加当前夹爪状态；
- checkpoint 的 `unnorm_key` 是 `new_embodiment`；
- 当前 Gento 接口没有夹爪位置反馈，启动时必须保证物理右夹爪与 YAML 中
  `initial_right_gripper: 0.0` 的复位状态一致。

不要把 gx-vla SmolVLA 配置中的 `enable_velocity_state: true` 搬到此模型。
该 checkpoint 的 `state_dim=15` 不包含速度。

## 2. 环境

当前环境已经建立在 `.venv`，Python 3.12 复用系统 ROS 2 Jazzy 包：

```bash
cd /home/vla/workspaces/phi_x1_teleop/ActEffect
bash deployment/setup_workstation_env.sh
```

安装脚本固定 CUDA 12.8 的 `torch 2.7.1` / `torchvision 0.22.1`，并固定
NumPy 1.26.4 与 OpenCV 4.10，避免 ROS/OpenCV ABI 漂移。ROS 和
`marvin_msgs` 不通过 pip 安装，分别来自：

```text
/opt/ros/jazzy/setup.bash
/home/vla/workspaces/phi_x1_teleop/gento_ros2_packages/install/setup.bash
```

GPU 自检：

```bash
source .venv/bin/activate
python - <<'PY'
import torch
print(torch.__version__, torch.version.cuda)
print(torch.cuda.is_available(), torch.cuda.get_device_name(0))
print("bf16:", torch.cuda.is_bf16_supported())
PY
```

## 3. 只读 ROS 预检（不会发动作）

启动脚本与 gx-vla 的 `scripts/gento/env.sh` 一致，默认
`ROS_DOMAIN_ID=27`，仍可由已有环境变量覆盖。仅查看 topic：

```bash
source /opt/ros/jazzy/setup.bash
source /home/vla/workspaces/phi_x1_teleop/gento_ros2_packages/install/setup.bash
export ROS_DOMAIN_ID=27
ros2 topic hz /info/joint_feedback
ros2 topic hz /overhead/color/image_raw/compressed
ros2 topic hz /waist/color/image_raw/compressed
ros2 topic hz /wrist_right/color/image_raw/compressed
```

相机源分辨率必须分别为 480×640、720×1280、720×1280。ROI 已在
`deployment/gento/config/gento_insert_usb.yaml` 中固定并与 gx-vla 一致。

## 4. 启动模型服务（不连接机器人）

终端 A：

```bash
cd /home/vla/workspaces/phi_x1_teleop/ActEffect
bash deployment/gento/run_model_server.sh
```

脚本默认使用当前 `.venv`、`x1-300` checkpoint、项目内 Qwen 和 DINO
目录。等待日志同时出现：

```text
Policy warmup complete
server running
```

默认只绑定 `127.0.0.1:10093`。不要在没有防火墙隔离时改成
`0.0.0.0`。

## 5. 推荐的第一次真数据验证：只推理一次

终端 B：

```bash
cd /home/vla/workspaces/phi_x1_teleop/ActEffect
bash deployment/gento/run_shadow_infer.sh \
  --output-dir /tmp/gento_starvla_shadow_once
```

这个入口在代码中固定 `commanding=False`，不会创建任何 `/control/*`
publisher，不执行 reset、hold 或 send action。它只订阅反馈和三路相机，向
本机模型请求一次动作，然后退出。结果包括：

```text
/tmp/gento_starvla_shadow_once/overhead.png
/tmp/gento_starvla_shadow_once/waist.png
/tmp/gento_starvla_shadow_once/wrist_right.png
/tmp/gento_starvla_shadow_once/state.json
/tmp/gento_starvla_shadow_once/inference.json
```

必须人工检查三张裁剪图方向、视野和时刻是否合理，并检查
`inference.json` 中 checkpoint、shape、NaN/Inf（脚本发现非有限数会直接
失败）、相对关节范围、chunk 内最大相邻跳变和夹爪范围。

如需连续观察推理但仍禁止发动作：

```bash
bash deployment/gento/run_robot_client.sh \
  --start-enabled \
  --snapshot-dir /tmp/gento_starvla_snapshot
```

不带 `--enable-commanding` 就是 shadow mode。

## 6. 真机控制前的人工门槛

以下事项必须全部由现场人员确认：

1. 急停、控制模式、标定、机器人周围净空和现场监护已就绪；
2. ROS domain/DDS 与 gx-vla 已验证配置一致，四个输入 topic 稳定；
3. 三张 shadow crop 图与训练数据视角一致；
4. 右夹爪物理状态与 `initial_right_gripper=0.0` 一致；
5. `inference.json` 的 checkpoint 是当前 `x1-300/final_model`，动作范围合理；
6. 实测推理延迟稳定低于 YAML 中 `max_inference_latency_s: 0.9`；
7. reset home 已由现场人员单独低速验证。首次配置已将每 50 Hz 步的目标
   增量限制为 `0.02`（rad；waist lift 为 m）；确认完整流程安全后，才考虑
   恢复 gx-vla 的 `0.1`。

只有确认以上条件后，才可由现场人员显式运行控制模式：

```bash
bash deployment/gento/run_robot_client.sh \
  --enable-commanding \
  --expected-checkpoint \
  /home/vla/workspaces/phi_x1_teleop/ActEffect/playground/checkpoints/x1-300/final_model/pytorch_model.pt
```

控制模式仍然以 policy OFF 启动，但会执行配置的 home reset；按 `S` 才会
启用策略。`Q`/Esc 退出，左右方向键和 `R` 涉及 reset。首次控制实验必须由
熟悉机器人安全流程的现场人员操作。本次自动验证不会执行此命令。

## 6.1 首次真机实验建议流程

**以下步骤会实际移动机器人。** 保证急停可触达、机械臂工作空间无人、左右
夹爪和桌面无碰撞风险后，按以下顺序执行。

1. 首次运行先使用固定 home。当前 `reset.ee_position_randomize` 对右臂启用
   了最多 5 cm 的随机末端偏移；首次上机时，建议在
   `deployment/gento/config/gento_insert_usb.yaml` 中临时改为：

   ```yaml
   reset:
     ee_position_randomize: null
   ```

   这样启动、`R` 和方向键 reset 都只会回到 YAML 的固定关节 home。确认固定
   home 安全后，才考虑恢复随机扰动配置。

2. 终端 A 启动模型服务，等待 `Policy warmup complete` 和 `server running`：

   ```bash
   cd /home/vla/workspaces/phi_x1_teleop/ActEffect
   bash deployment/gento/run_model_server.sh
   ```

3. 终端 B 再跑一次只读验证，人工查看本次现场截图和 `inference.json`：

   ```bash
   cd /home/vla/workspaces/phi_x1_teleop/ActEffect
   bash deployment/gento/run_shadow_infer.sh \
     --output-dir /tmp/gento_starvla_before_command
   ```

4. 现场确认右夹爪处于张开状态（本模型运行时 state 中的初始夹爪值是 `0.0`），
   然后启动控制客户端。此命令启动时会执行一次 home reset，但 policy 仍为 OFF：

   ```bash
   bash deployment/gento/run_robot_client.sh \
     --enable-commanding \
     --expected-checkpoint \
     /home/vla/workspaces/phi_x1_teleop/ActEffect/playground/checkpoints/x1-300/final_model/pytorch_model.pt
   ```

5. 只观察固定 home reset。若姿态、夹爪、相机画面和人机距离均正常，按一次
   `S` 才启用 policy。开始时保持手在急停旁，建议先观察数秒。

6. 紧急停止 policy：按 `S` 关闭推理；退出客户端按 `Q` 或 Escape。注意
   `R`、左方向键、右方向键都会触发 home reset；其中右方向键的 episode
   语义是 save，左方向键是 discard。

7. 第一次任务结束后，先保存 `/tmp/gento_starvla_before_command` 的输入与
   日志，再评估是否恢复 `ee_position_randomize` 或启用 action smoothing。

## 7. 测试与排障

部署单测：

```bash
cd /home/vla/workspaces/phi_x1_teleop/ActEffect
source /opt/ros/jazzy/setup.bash
source ../gento_ros2_packages/install/setup.bash
source .venv/bin/activate
PYTHONPATH="$PWD" NO_ALBUMENTATIONS_UPDATE=1 pytest -q tests/deployment
```

工作站 requirements 将 pytest 固定为 7.4.4，与 ROS Jazzy 系统
`launch_testing` 插件兼容。

常见失败含义：

- checkpoint mismatch：客户端连接的不是本次模型，禁止继续；
- missing camera / stale feedback：ROS domain、DDS、topic 或相机发布异常；
- source image shape mismatch：相机分辨率与训练/配置不一致；
- inference stale：推理延迟超过 0.9 秒，旧动作会被拒绝；
- gripper outside `[0,1]` 或非有限动作：模型响应被拒绝；
- 找不到 Qwen/DINO：检查 `playground/Pretrained_models`，也可用
  `STARVLA_BASE_VLM_PATH`、`STARVLA_DINO_MODEL_PATH` 覆盖。

## 8. 本次工作站验证记录（2026-09-07）

- GPU：NVIDIA RTX PRO 6000 Blackwell Workstation Edition；
- checkpoint 严格加载成功，Qwen 两个权重分片、DINO 和 action head 匹配；
- 合成三视图 warmup 成功，输出 shape 为 `(1, 50, 8)`，warmup 约
  0.6--1.0 秒；
- 部署单测：42 项通过（加入只读单次推理测试后为 43 项）；
- `ROS_DOMAIN_ID=27` 下确认 `/info/joint_feedback` 与三路相机 topic 可见；
- 真实 ROS 观测到模型动作的一次只读推理成功，未创建控制 publisher；
- 实际 crop shape：overhead `(285,265,3)`、waist `(560,580,3)`、
  wrist_right `(480,750,3)`；
- 修复 msgpack 只读 NumPy state 后再次真实推理成功，没有再出现 PyTorch
  writable-array 警告；第二次输出最大相对关节量 `0.06401 rad`，chunk 内最大
  相邻绝对目标跳变 `0.002124 rad`，夹爪范围 `[0.0, 0.0]`，无 NaN/Inf；
- 第二次三路截图任务区域清晰，USB 设备、插座和右夹爪可见，视角方向合理；
- `pytorch_model.pt` SHA-256：
  `b266f6e3cbb9e464d46b16925b9caffd0e4c7342068058aee30dc9830223375c`。

本次验证没有运行 `--enable-commanding`，没有调用 robot enable/mode、reset、
hold 或 action publish，机器人未被本流程驱动。
