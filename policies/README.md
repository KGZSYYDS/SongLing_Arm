# 策略模型目录总览（System 1 Policies）

本目录按 **「一策略一自洽子目录」** 组织，每个策略内部独立管理自己的训练、权重导出、推理服务端与 WebSocket 客户端，且与硬件执行端（Linux SocketCAN / Windows candle CAN）彻底解耦。

| 目录 | 策略模型 | 支持的推理引擎 | 默认端口 | 文档 |
| --- | --- | --- | --- | --- |
| `policies/openpi/` | **π0.5（OpenPI）** | APXinf-robo（Thor BF16/FP8 推荐） / OpenPI JAX | `8000` | [openpi/README.md](openpi/README.md) |
| `policies/act/` | **ACT（ResNet18 + CVAE + Transformer）** | PyTorch CUDA | `8002` | [act/README.md](act/README.md) |
| `policies/_template/` | **新策略标准脚手架**（例如接入 **RUA** / **WAM** / DP） | 自定义 | `8003` | [_template/README.md](_template/README.md) |

> **分类说明**：`APXinf-robo`（位于 `third_party/APXinf-robo`）是加速 π0.5 等模型的高性能**推理引擎**，并非独立的策略模型目录；无论服务端用 JAX 还是 APXinf，只要满足 [../docs/dataset.md](../docs/dataset.md) 的统一 WebSocket 物理契约，客户端和机械臂执行端无需任何改动。

## 环境隔离原则

策略目录统一归口 **不等于** 合并 Python 环境：
- 控制端：Linux `.venv-ctrl` / Windows `songling`（仅需轻量 `openpi-client` + 硬件驱动）；
- OpenPI 训练：Python 3.11 + JAX/Flax；
- APXinf 推理：`third_party/APXinf-robo/.venv`；
- ACT 训练与服务：独立 PyTorch CUDA `.venv`；
- 未来新策略（如 RUA / WAM）：在 `policies/<name>/.venv` 独立建环境，完全不互相污染依赖。
