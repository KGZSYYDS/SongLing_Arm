# π0.5（OpenPI）训练、权重导出与推理服务手册

本目录承载松灵双臂 **π0.5** 的全链路：SQLite 数据准备、全参/LoRA 云端微调（JAX/Flax）、SafeTensors 权重合并导出，以及 **APXinf-robo（Thor 推荐）** 与 **OpenPI JAX** 两套 WebSocket 推理服务端。

> 数据格式与 14 维单位规范见 [../../docs/dataset.md](../../docs/dataset.md)；Thor 实机部署与 150 Hz 微步调参命令见 [../../../../plugins/vla/README.md](../../../../plugins/vla/README.md)。

---

## 一、可用训练配置

| 配置名 | 微调方式 | 推荐显存 | 说明 |
| --- | --- | --- | --- |
| `pi05_piper_full` | 全参数（`freeze_filter=nnx.Nothing`） | 80 GB 级（A100/H100 或多卡 FSDP） | 完整 Gemma 2B + Action Expert 300M + SigLIP，30 Hz / 50 帧动作块 |
| `pi05_piper_lora` | LoRA 冻结基座（关闭 EMA） | 24 GB 级（RTX 4090） | 适合单卡轻量微调 |

---

## 二、数据准备与本地冒烟检查（Python 3.11 OpenPI 环境）

1. 在 `policies/openpi/configs/tasks_*.json` 中配置任务指令（同任务批量可用 `"_default"` 字段）。
2. 准备数据并运行 CPU 缩小版冒烟验证：

```bash
cd modules/SongLing_Arm
python policies/openpi/scripts/prepare_data.py \
  --source data \
  --tasks policies/openpi/configs/tasks_plate_transfer.json \
  --output policies/openpi/data/plate_transfer_v1
python policies/openpi/scripts/validate_pipeline.py --tiny-step
```

3. 下载并校验官方基础权重 `pi05_base`（约 12.44 GB）与 PaliGemma tokenizer：

```bash
python policies/openpi/scripts/fetch_pretrained.py
```

---

## 三、云端微调（多卡 FSDP / 单卡 LoRA）

```bash
# 先指定已准备好的训练数据目录（train_cloud.sh 必需）
export PIPER_DATASET="$PWD/policies/openpi/data/plate_transfer_v1"

# 全参数训练示例（多卡用 --fsdp-devices 分片，batch 需整除卡数）
bash policies/openpi/scripts/train_cloud.sh pi05_piper_full \
  --exp-name plate_transfer_v1_full --num-train-steps 5000 --batch-size 32

# LoRA 训练示例
bash policies/openpi/scripts/train_cloud.sh pi05_piper_lora \
  --exp-name plate_transfer_v1_lora --num-train-steps 30000 --batch-size 8
```

---

## 四、导出为 APXinf-robo SafeTensors（Thor 100 ms 级推理推荐）

将训练产出的 JAX Orbax checkpoint（支持全参或 LoRA 自动合并）导出为 APXinf 目录（包含 `model.safetensors`、`config.json`、`norm_stats.json` 与 `paligemma_tokenizer.model`）：

```bash
python policies/openpi/scripts/export_apxinf_safetensors.py \
  --checkpoint /path/to/checkpoint/4999 \
  --config pi05_piper_full \
  --output policies/openpi/checkpoints/plate_transfer_v1_full_step4999_bf16
```

---

## 五、启动 WebSocket 推理服务端（端口 8000）

### 方式 A（Thor / 本地推荐）：APXinf-robo BF16 引擎

```bash
cd modules/SongLing_Arm/policies/openpi
../../third_party/APXinf-robo/.venv/bin/python scripts/serve_policy_apxinf.py \
  --model-dir checkpoints/plate_transfer_v1_full_step4999_bf16 \
  --host 127.0.0.1 --port 8000 --precision bf16 \
  --default-prompt "Pick up the plate from the rack with the left arm and place it flat on the table, then pick up the plate with the right arm and move it to the target area."
```

> 启动前会自动强校验权重、14 维有限分位数 `norm_stats.json`、tokenizer，并断言加载后未退化为 Identity 归一化。

### 方式 B（云端 GPU / JAX 原生回退）：OpenPI JAX 引擎

```bash
cd modules/SongLing_Arm/policies/openpi
python scripts/serve_policy.py \
  --config pi05_piper_full \
  --checkpoint /path/to/checkpoint/4999 \
  --host 127.0.0.1 --port 8000
```
