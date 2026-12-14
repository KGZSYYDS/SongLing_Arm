# 松灵双臂 ACT 训练

服务器目录：`/home/iml/YK/songling_training_20261207/songling_training_act_30000steps`。

使用 [ACT 论文作者代码](https://github.com/tonyzhaozh/act)，固定提交 `742c753c0d4a5d87076c8f69e5628c79a8cc5488`，上游代码不修改。模型为 ImageNet 预训练 ResNet18 + CVAE + Transformer，完整训练 ACT 参数，不使用 LoRA。输入三路 RGB 图像和 14 维状态，输出 50 帧同步的双臂关节及夹爪绝对位置。

示例配置见 `config.json`：30,000 个 optimizer steps，batch 8，30 FPS，240×320 保持图像宽高比，hidden 512，encoder 4 层、decoder 7 层，KL 权重 10，AdamW 学习率 1e-5，BF16。首次 100 steps 和每 1,000 steps 验证；每 5,000 steps 保存权重。

准备好本地 SQLite 数据和配套 NPZ 后，动作语义保持 `action[t] = feedback[t+1]`，关节为弧度、夹爪为米。顺序为左臂 6 关节、左夹爪、右臂 6 关节、右夹爪。以 34 段演示为例，按整段划分 30 段训练、4 段验证，随机种子 42；归一化统计只取训练集。图像与原状态帧严格对齐，不改变时间采样，动作块末尾使用 padding mask。

## 启动和查看（服务器示例）

```bash
cd /home/iml/YK/songling_training_20261207/songling_training_act_30000steps
nohup bash train.sh > logs/train.log 2>&1 < /dev/null &
echo $! > logs/train.pid
tail -f logs/train.log
cat models/act_piper_30k/status.json
```

同一输出目录使用进程锁防止重复开训。只有进程退出后才能用该目录再次启动。

恢复训练：

```bash
nohup bash train.sh --resume models/act_piper_30k/last.pt > logs/resume.log 2>&1 < /dev/null &
echo $! > logs/train.pid
```

结果位于 `models/act_piper_30k/`：`best.pt` 根据验证集零潜变量推理 L1 选优；`last.pt` 包括优化器，可续训；`step_*.pt` 为定期模型权重；`run_config.json` 包含模型配置、训练数据划分和统计；`metrics.jsonl`、`status.json` 记录损失、验证误差、速度与预计完成时间。验证固定均匀抽取 256 个帧起点，不代表完整闭环任务成功率。

准备数据：

```bash
.venv/bin/python -u prepare_data.py \
  --manifest ../songling_training_lora_30000steps/vla/data/piper_20261202/manifest.json
```

`.venv` 使用服务器现有 PyTorch 2.7.1 CUDA 12.6、torchvision 0.22.1 等依赖的只读路径，不修改原 VLA 环境。`upstream_act/` 从作者仓库独立克隆。ImageNet ResNet18 权重首次构建时由 torchvision 从官方源下载。

`act_policy.ACTInference` 提供从 checkpoint 加载并输出物理单位动作块的接口。训练和离线验证不会向机械臂发送控制指令。之后接入实际部署时需要使用该权重自带的归一化统计及一致的 RGB 图像预处理。
