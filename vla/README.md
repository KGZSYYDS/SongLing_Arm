# PiPER π0.5 训练

[桌面采集](../README.md)生成的 SQLite 可直接交给 `vla/scripts/prepare_data.py`。以下命令从机械臂子模块根目录运行。训练用 Linux 环境，依赖见 [pyproject.toml](pyproject.toml) 和 [uv.lock](uv.lock)。只采集数据无需安装训练依赖。

## 准备数据

先完成[批量质检](../data-collecting/scripts/check_episodes.py)。把任务指令写入录制目录的 `tasks.json`，键为去掉 `.sqlite3` 后的文件名。显式指定的 `--tasks` 优先。两者都未提供时脚本会读取 `vla/configs/tasks.json` 中的示例，正式训练前请核对指令。

```json
{
  "episode-example-001": "将积木放进收纳盒",
  "episode-example-002": [
    {"start_frame": 0, "task": "打开收纳盒"},
    {"start_frame": 120, "task": "将积木放进收纳盒"}
  ]
}
```

分段时，`start_frame` 是新指令生效的原始帧索引，从 0 开始并严格递增。每段生成独立的 NPZ，50 帧动作块在段尾补齐。上传时保留 SQLite 与训练目录之间的相对路径。已有 `manifest.json` 时可直接将 `PIPER_DATASET` 指向它所在的目录。

下面沿用[采集示例](../README.md#保存与质检)的 `data/trial` 目录。`--source` 只读取该目录下的 SQLite 文件，不扫描子目录。若使用默认录制目录，改为 `--source data`。

```bash
export PIPER_DATASET="$PWD/vla/data/trial"
python vla/scripts/prepare_data.py --source data/trial --output "$PIPER_DATASET" \
  --report vla/reports/data_validation.local.json
```

- 默认 `--action-source future_feedback` 使用下一帧从臂反馈作为动作标签。每段末帧只提供监督值。
- 若录制了完整的主臂目标，可以单独准备 `--action-source targets` 数据，默认使用同帧目标。切换标签来源时选择新的输出目录，并重新计算统计。
- 只用于检查格式的占位指令可通过 `--allow-placeholder` 生成。正式训练会拒绝包含占位指令的数据。
- 同一批数据要使用一致的标签定义、单位和相机顺序。若使用 `PIPER_TASK_ID` 隔离多个任务，数据准备和训练时应保持该值一致。

采集状态按左臂六关节、左夹爪、右臂六关节、右夹爪排列。转换时将关节角从度换成弧度，夹爪宽度从毫米换成米。三路 RGB 映射为 `base_0_rgb`、`left_wrist_0_rgb`、`right_wrist_0_rgb`。模型适配层将状态和动作补齐到 32 维，动作块长 50 帧，末尾不跨演示片段。

## 训练与续训

`train_cloud.sh` 读取 `PIPER_DATASET/manifest.json`，自动检查预训练权重和 tokenizer。默认目录为 `vla/pretrained/`。也可以先单独运行 `python vla/scripts/fetch_pretrained.py` 准备权重。下载器支持分块续传和校验。

下列两种配置按需选一种。使用上一步导出的 `PIPER_DATASET`，在 GPU 训练环境运行。

```bash
# LoRA
bash vla/scripts/train_cloud.sh pi05_piper_lora --exp-name trial_lora --num-train-steps 30000 --batch-size 1

# 全参数
bash vla/scripts/train_cloud.sh pi05_piper_full --exp-name trial_full --num-train-steps 30000 --batch-size 1
```

同一实验续训时保留原实验名并添加 `--resume`。新实验使用不同的 `--exp-name`。旧的 `train_lora_cloud.sh` 引用了本分支未注册的 `pi05_piper_lora_30k`，请用上述入口。

## 检查训练环境

| 命令 | 用途 |
| --- | --- |
| `python vla/scripts/validate_pipeline.py --tiny-step` | 在缩小模型上检查输入、损失和一次更新。 |
| `python vla/scripts/check_model_shapes.py` | 比对完整模型参数形状和预训练权重元数据。 |
| `python vla/scripts/budget_full_training.py` | 估算全参数训练状态占用，实际峰值还取决于激活与编译开销。 |

已有云端镜像可通过 `source /root/vla/scripts/activate_image.sh` 激活，或用 `VLA_PYTHON` 指向训练解释器。环境检查脚本为 `vla/scripts/audit_image.py`。使用 `vla/scripts/smoke_pretrained_gpu.py --random-tiny` 可在没有预训练权重时检查 GPU 环境。

[Windows 服务与部署](DEPLOYMENT.md) · [旧版 LeRobot 微调流程](../docs/archive/openpi_pi05_finetune_zh.md) · [旧版本地 OpenPI 部署](../docs/archive/local_openpi_deploy_runbook_zh.md)
