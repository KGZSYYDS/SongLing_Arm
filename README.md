# SongLing_Arm — 松灵 PiPER 双臂研发与部署工具库

本仓库是 `Robonix_Integrated` 的机械臂底层能力与策略研发子模块，覆盖 **双臂硬件驱动（Linux SocketCAN / Windows candle CAN）、桌面数据采集、端到端策略训练/推理（π0.5 OpenPI/APXinf、ACT 与新策略模板）及独立安全部署**。

> 若从总控/多机系统侧启动（Robonix Skill 编排、工位 A/B/移动车角色配置），请先看主仓总入口 [../../integration/README.md](../../integration/README.md)。

---

## 一、目录结构（按职责域划分）

```text
SongLing_Arm/
├── README.md                    # 【你在这里】子模块唯一总导航
├── piper_sdk/                   # 松灵官方 Python SDK（0.7.0a1，含 V3）
├── piperx_toolkit/              # 共享机械臂能力库（硬件 Env、跨平台 CAN、安全预检、平滑/插值、采集）
│   ├── runtime/                 #   路径解析、desktop.json 设备映射、Windows CandleBus 底层
│   ├── env/                     #   DualPiperXEnv、PiperArm、RealSense/OpenCV/Mock 相机
│   ├── deploy/                  #   preflight、BimanualActionSmoother、150 Hz 微步插值、OpenPI 客户端
│   └── collect/ & teleop/ & convert/
├── policies/                    # 所有端到端策略（一策略一目录：训练 + 导出 + 推理服务 + 客户端）
│   ├── openpi/                  #   π0.5（OpenPI JAX 训练 + APXinf/JAX WebSocket 推理服务）
│   ├── act/                     #   ACT（PyTorch 训练 + WebSocket 推理服务 + 统一客户端）
│   └── _template/               #   新增策略模板（如 RUA / WAM，复制即接）
├── deploy/                      # 独立实机部署入口（与 data-collecting 彻底解耦）
│   ├── configs/                 #   dual_piperx.yaml、相机预设 JSON
│   ├── linux/                   #   deploy_openpi_bimanual.py、deploy_openpi_bimanual_step.py 等
│   └── windows/                 #   live_inference_windows.py、live_inference_act.py
├── tools/                       # 采集、质检、回放、硬件诊断与调试 UI
│   ├── collect/                 #   check_episodes.py、replay_*.py、teleop_*.py、convert_*.py
│   ├── diagnostics/             #   probe_can_arms.py、probe_cameras.py、set_motion/teaching_mode.py、windows/
│   ├── ui/                      #   PiPER V3 Windows 图形调试台
│   └── archive/                 #   历史/上游无关脚本归档
├── tests/                       # 集中自动化回归测试
├── third_party/                 # APXinf-robo 推理引擎、Thor gs_usb 驱动源码
└── docs/                        # 专题文档（hardware / collection / dataset）与历史归档（archive/）
```

> **向后兼容说明**：历史路径（`data-collecting/scripts/deploy_openpi_bimanual.py`、`vla/scripts/serve_policy_apxinf.py`、`act/live_inference_windows.py`、`ui/`、`data_collect.py`、`deploy_act.py`、`deploy_policy.py`、`piper_debug.py`）均保留薄转发垫片，避免破坏既有命令与 Partner A Windows 环境；新开发一律使用上方规范路径。

---

## 二、我要做什么？按任务直达

| 你想做的事 | 唯一参考文档 | 常用入口命令 |
| --- | --- | --- |
| 接线、主从同构、拉起 Linux CAN 或调试 Windows CAN | [docs/hardware.md](docs/hardware.md) | `tools/diagnostics/probe_can_arms.py` / `python piper_debug.py` |
| 桌面录制双臂数据、质检 SQLite、回放检查 | [docs/collection.md](docs/collection.md) | `.venv/bin/python data_collect.py` / `tools/collect/check_episodes.py` |
| 核对 14 维状态顺序、物理单位与 SQLite 数据格式 | [docs/dataset.md](docs/dataset.md) | 示例见 [examples/dataset-format/README.md](examples/dataset-format/README.md) |
| 训练 π0.5（全参/LoRA）、导出 APXinf 权重、启动推理服务 | [policies/openpi/README.md](policies/openpi/README.md) | `policies/openpi/scripts/serve_policy_apxinf.py` |
| 训练 ACT、启动 ACT 服务或在 Windows 部署 | [policies/act/README.md](policies/act/README.md) | `policies/act/serving/serve_act.py` / `python deploy_act.py` |
| **接入新端到端策略（如 RUA / WAM）** | [policies/README.md](policies/README.md) · [policies/_template/README.md](policies/_template/README.md) | `cp -r policies/_template policies/<name>` |
| 在 Jetson AGX Thor 上双臂实机部署与丝滑调参 | [../../plugins/vla/README.md](../../plugins/vla/README.md) | `deploy/linux/deploy_openpi_bimanual.py` |

---

## 三、快速运行离线回归测试

```bash
# 在 modules/SongLing_Arm 根目录执行（Python 3.10 .venv）
PYTHONPATH=.:piper_sdk:policies/openpi/packages/openpi-client/src \
  .venv/bin/python -B -m unittest \
  tests.test_act_client tests.test_audit_fixes tests.test_camera_process \
  tests.test_can_input tests.test_check_episodes_and_vla tests.test_compat_shims \
  tests.test_deploy_openpi tests.test_deploy_safety tests.test_deployment_artifacts \
  tests.test_sync_monitor -v
```

> 历史交接笔记与早期文档已统一移至 [docs/archive/](docs/archive/)，不再作为当前操作依据。
