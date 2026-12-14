# Robonix VLA Skill 集成（`integration/robonix`）

本目录将 `SongLing_Arm` 的双臂 PiPER VLA 策略闭环以**纯 Robonix `skill` 包**形式接入 `Pilot → Executor`，对 `third_party/robonix` 零修改，暂不接入导航 `service`。

## 架构边界

- **包私有契约**（`skills/piper_vla/capabilities/`）：
  - `robonix/skill/piper_vla/run`：启动异步 VLA rollout，返回 `accepted` / `run_id` / `detail`
  - `robonix/skill/piper_vla/run/status`：供 Executor 每 2 秒轮询任务状态（`PENDING|RUNNING|SUCCEEDED|FAILED|CANCELED|TIMEOUT`）
  - `robonix/skill/piper_vla/run/cancel`：供 Executor 在 RTDL 取消时触发平滑停机
- **代码复用**：`piper_vla/runner.py` 直接复用 `data-collecting/piperx_toolkit` 的 `DualPiperXEnv`、`OpenPIRemotePolicy` 与 `BimanualActionSmoother`。
- **硬件安全锁**：默认 `allow_execute=false`（仅 dry-run），必须显式设置 `PIPER_VLA_ALLOW_EXECUTE=true` 且调用参数 `execute=true` 才会向机械臂下发动作。

## Thor 端快速运行

### 1. Mock / Dry-Run 端到端闭环验证（无需外部 VLM、无需上电）

```bash
# 纯 Mock（离线校验 Pilot -> Executor -> piper_vla 全链路与 cancel）
python3 integration/robonix/scripts/smoke_e2e_mock.py --policy-mode mock

# 真实连 Thor APXinf-robo (:8000) 推理 + Mock 硬件（不碰物理臂）
python3 integration/robonix/scripts/smoke_e2e_mock.py --policy-mode openpi --policy-host 127.0.0.1 --policy-port 8000
```

### 2. 使用真实 VLM 启动完整 Robonix Agent（Thor 当 Pilot）

```bash
export VLM_BASE_URL="<你的 OpenAI 兼容接口>"
export VLM_API_KEY="<你的 API Key>"
export VLM_MODEL="<你的模型名>"

# 先用 APXinf (:8000) + 真机相机/CAN 做 dry-run（不下发动作）
export PIPER_VLA_POLICY_MODE=openpi
export PIPER_VLA_BACKEND=sdk
export PIPER_VLA_CAMERA_BACKEND=realsense
export PIPER_VLA_LEFT_CAN=can4
export PIPER_VLA_RIGHT_CAN=can5
export PIPER_VLA_ALLOW_EXECUTE=false

cd integration/robonix
rbnx build
rbnx boot
```

确认干跑一切正常、现场清空且断开主臂 CAN 后，再将 `PIPER_VLA_ALLOW_EXECUTE=true` 切到真机执行。
