# ACT 训练、推理服务与实机部署手册

本目录整合原 `act/`（服务端与客户端）与 `act_training/`（训练）两套代码，基于论文官方 [ACT](https://github.com/tonyzhaozh/act)（固定提交 `742c753c0d4a5d87076c8f69e5628c79a8cc5488`，ResNet18 + CVAE + Transformer），输入三路 `320×240` RGB 与 14 维状态，输出 `(50, 14)` 30 FPS 绝对关节/夹爪动作块。

---

## 一、数据准备与训练（`policies/act/training/`）

在独立 PyTorch CUDA `.venv` 中运行：

```bash
cd modules/SongLing_Arm/policies/act/training

# 1. 从 OpenPI 数据准备产出的 manifest 生成 ACT 训练缓存（要求 action_source=future_feedback）
.venv/bin/python -u prepare_data.py \
  --manifest ../../openpi/data/<dataset_name>/manifest.json

# 2. 启动训练（默认参数见 config.json：30k steps、batch 8、BF16）
bash train.sh

# 3. 断点续训
bash train.sh --resume models/act_piper_30k/last.pt
```

产物输出在 `policies/act/training/models/act_piper_30k/`，其中 `best.pt` 按验证集零潜变量 L1 选优，内置归一化统计。

---

## 二、启动 ACT WebSocket 推理服务（`policies/act/serving/`，默认端口 8002）

```bash
cd modules/SongLing_Arm
# 直接启动服务（指向实际训练产物 best.pt，或已复制到根目录 models/act_piper_30k/best.pt 的发布副本）
python policies/act/serving/serve_act.py \
  --checkpoint policies/act/training/models/act_piper_30k/best.pt \
  --host 0.0.0.0 --port 8002

# 或只读网络往返延迟测试（不连接机械臂）
python policies/act/serving/test_server.py --host 127.0.0.1 --port 8002
```

服务端握手 metadata 包含 `model_type: "act"`、`action_horizon: 50`、`joint_unit: "radian"`、`gripper_unit: "meter"`、`action_mode: "absolute_joint"`、`observation_format: "act"`、`image_size: [240, 320]`。

---

## 三、实机与 Robonix 部署

### 1. Windows 独立部署（Partner A）

在 `modules/SongLing_Arm` 根目录使用 `songling` 环境：

```powershell
# 只读预览（不发机械臂控制指令，建议每次先跑）
python deploy_act.py --preview --headless --duration 15

# 实机执行（带同步 PCHIP 轨迹平滑，Esc 停止输出，Ctrl+H 回零）
python deploy_act.py
```

底层实机脚本位于 `deploy/windows/live_inference_act.py`（原 `act/live_inference_windows.py` 保留薄转发垫片）。

### 2. 经由 Robonix 统一 VLA 插件调用（支持 Windows 或 Linux 正交组合）

- **工位 A（Windows + ACT）**：使用 `configs/robots/station_a_windows.yaml`（`runtime: windows` + `policy_mode: act`）。
- **在 Linux/Thor 或 Mock 上运行 ACT**：无需新建适配器，只需在角色配置中设置 `adapter: auto`、`runtime: linux`（或 `mock`）、`policy_mode: act`、`policy_port: 8002`、`observation_format: act`，自动复用统一客户端 [client.py](client.py)（自动映射 `cam_high`/`cam_left_wrist`/`cam_right_wrist` 并按 `INTER_AREA` 缩放到 `320×240`）。
