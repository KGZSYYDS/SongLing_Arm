# Piper π0.5 训练

以下命令从项目根目录执行。`vla/` 包含 openpi 训练代码、SQLite 数据适配和 Piper 配置，原始文件哈希见 `vla/SOURCE_MANIFEST.json`。数据、权重和运行输出需单独准备。服务器部署路径及启动方式见 [项目说明](../README.md) 和 [部署说明](DEPLOYMENT.txt)。

## LoRA 训练示例

以“把盘子放入栏中”为例，将录制的 `episode-*.sqlite3` 放入项目根目录的 `songling-arm_datasets-20261202/`。这是 `train_lora_cloud.sh` 默认读取的目录。将 `vla/configs/tasks.json` 的键替换为各段录制的文件名（去掉 `.sqlite3`），值填写对应的真实指令。例如：

```json
{
  "episode-example-001": "把盘子放入栏中",
  "episode-example-002": "把盘子放入栏中"
}
```

在训练服务器执行：

```bash
bash vla/scripts/train_lora_cloud.sh --exp-name piper_lora_example
```

该入口使用 `pi05_piper_lora_30k`，固定训练 30,000 步。PaliGemma 使用 `gemma_2b_lora`（rank 16），action expert 使用 `gemma_300m_lora`（rank 32）。仅更新 LoRA 参数，冻结基础模型、视觉编码器和普通投影层，关闭 EMA，默认 batch size 为 1。续训时使用原实验名并加 `--resume`。

脚本优先使用 `VLA_PYTHON` 指定的解释器，其次使用 `/root/.conda/envs/vla/bin/python`，否则用 `uv sync --frozen` 安装锁定环境。脚本检查 `models/pretrained/` 中的基础权重和 tokenizer，缺少清单或 tokenizer 时会启动下载。训练前会校验数据和权重，重新计算归一化统计。服务器现有部署模型位于 `models/pi05_piper_lora_30k/piper_20261202_lora_30k_run_20261207/29999/`。

## 数据与动作定义

常规准备脚本和全参数训练默认读取项目根目录的 `data/`。每段录制的最后一帧只提供监督标签。例如，含 101 帧的片段可生成 100 个训练样本。`action[t] = feedback[t+1]` 表示下一帧双臂关节和夹爪的绝对位置。若改用主从控制指令监督，应单独转换并重新计算统计，避免混用两种标签。

状态和动作依次为左臂六关节、左夹爪、右臂六关节、右夹爪。关节从度转换为弧度，夹爪宽度从毫米转换为米，保留原始测量值。正式采集前请检查夹爪零位、相机朝向以及目标物和夹爪的可见性。

图像按 front / left_wrist / right_wrist 映射到 base_0_rgb / left_wrist_0_rgb / right_wrist_0_rgb，经 BGR→RGB、CHW→HWC、等比例缩放补边到 224×224。按数据集的分位数归一化后使用 π0.5 离散状态 tokenizer，再将状态和动作补零到 32 维。50 帧动作块末尾重复当前片段的最后一个动作，不跨片段。

## 本地复查

激活已安装训练依赖的 Python 环境，在项目根目录运行以下命令。`--allow-placeholder` 仅供检查数据流程，正式训练会拒绝占位指令。

```powershell
python vla/scripts/prepare_data.py --allow-placeholder
python vla/scripts/validate_pipeline.py --tiny-step
```

`prepare_data.py` 检查整个源数据：SQLite 完整性、连续样本序号、元数据帧数、同步与时间戳、关节/夹爪单位和有限值、所有引用 JPEG 的存在性/可解码性/分辨率、帧间断点。遇到缺帧、非法值或 >100 ms 间隔直接失败，不静默填充或删除。准备文件保留源数据相对路径和 SHA256。

`validate_pipeline.py` 计算覆盖所有训练帧与补齐动作块的统计，验证各 episode 边界，并通过真实上游 DataLoader 生成 Observation。`--tiny-step` 使用相同 π0.5 类、离散状态输入、adaRMSNorm 和 flow matching loss，缩小 Gemma 与 SigLIP，在 CPU 上运行前向、反向、Adam 更新并检查有限 loss、非零梯度和参数变化。**它使用随机初始化，不能证明完整预训练模型在 GPU 上训练通过或任务收敛。**

检查结果写入 `vla/reports/data_validation.json` 和 `vla/reports/pipeline_validation.json`。

`scripts/check_model_shapes.py` 还可在 CPU 上用抽象张量构建**完整**模型，与官方 checkpoint 元数据逐个比对参数路径和形状；结果见 `reports/model_shapes.json`。它不分配完整权重，也不代替 GPU 训练验收。

## 预训练权重

`models/pretrained/pi05_base/` 对应官方 `gs://openpi-assets/checkpoints/pi05_base`，JAX 格式，约 12.44 GB。`models/pretrained/paligemma_tokenizer.model` 是官方 PaliGemma tokenizer。下载入口：

```powershell
python vla/scripts/fetch_pretrained.py
```

下载器支持分块断点续传，完成后按官方 MD5 或 CRC32C 验证；`download_manifest.json` 记录官方大小及校验码。`.partial` / `.chunks` 是尚未完成的下载，不能作为完整权重。云端入口会重新确认权重完整性，不允许随机初始化代替基础模型。

校验结果见 `vla/reports/pretrained_validation.json`。

## 云平台全参数训练

上传整个 `vla/`，同时上传原始 `data/`，保持两者在同一项目根目录下。若单独上传原始数据到其他位置，执行 prepare 时用 `--source` 指定；准备结果引用源 SQLite，因此不能只上传 NPZ。大文件被 `.gitignore` 忽略，不能仅依靠 git 推送迁移模型/数据。

推荐 Ubuntu 22.04、Python 3.11、CUDA 12。官方给出的全参数微调显存参考是 >70 GB（A100/H100 80 GB）；实际峰值随 batch、图像和版本变化，需在云端测量。来源：[openpi 官方要求](https://github.com/Physical-Intelligence/openpi#requirements)。多 GPU 用 JAX FSDP `--fsdp-devices` 分片，batch 必须能被设备数整除。

在云端项目根目录，先用少量带任务描述的录制片段进行测试：

```bash
bash vla/scripts/train_cloud.sh --exp-name piper_smoke_gpu --num-train-steps 2 --batch-size 1 --save-interval 1 --log-interval 1
```

这先用**完整预训练模型、全参数、真实数据**做两步 GPU 验收，保存真实训练 checkpoint。资源确认后再启动正式实验：

```bash
bash vla/scripts/train_cloud.sh --exp-name piper_full_run1 --num-train-steps 30000 --batch-size 1
```

已有实验可用相同命令加 `--resume` 恢复；不同实验使用不同 `--exp-name`，不默认覆盖 checkpoint。训练先重新准备数据、核验权重、重新计算 Piper 统计，随后调用原训练循环。`PIPER_DATASET` 环境变量可切换准备目录。后续新增 episode 或改变标签定义时需重新准备数据；统计会自动重算。真实任务训练需要更多演示与独立验证集。

许可证沿用 `LICENSE` 和 `LICENSE_GEMMA.txt`；云端依赖版本沿用来源项目的 `pyproject.toml` 与 `uv.lock`。

## 深大云镜像环境

示例环境使用 RTX 4090 24 GB、Python 3.11 和 conda 环境 `/root/.conda/envs/vla`。服务器上的项目目录是 `/root/vla`。环境审计结果与依赖清单见 `reports/image_environment.json`、`reports/image-requirements.freeze.txt`、`reports/conda-vla.yaml` 和 `reports/conda-vla.explicit.txt`。

镜像内入口：

```bash
source /root/vla/scripts/activate_image.sh
# 等价的手动激活方式：
# source /opt/conda/etc/profile.d/conda.sh
# conda activate vla
python -m pip check
python /root/vla/scripts/audit_image.py
python /root/vla/scripts/smoke_pretrained_gpu.py --random-tiny
```

新的交互式 shell 自动激活 conda `vla`，原 `.bashrc` 备份为 `/root/vla/reports/bashrc.before-piper`。训练入口优先使用 `/root/.conda/envs/vla/bin/python`；可用 `VLA_PYTHON` 指定其他独立环境。原 `/root/openpi-venv` 保留用于回退，不再作为默认入口，新环境不依赖该目录。

如需使用 `/share` 提供的外部测试权重，可在测试命令中显式指定路径。保存镜像时保留 `/root/vla`、`/root/.conda` 和 `/opt/conda`。正式训练需单独提供数据和权重。

外部预训练测试命令使用显式参数：

```bash
python /root/vla/scripts/smoke_pretrained_gpu.py --checkpoint /path/to/pi05_base/params
```

该测试加载完整 π0.5，执行两步去噪推理、flow matching loss 和最终动作投影层的反向更新，结果写入 `reports/cloud_pretrained_smoke.json`。它不修改输入 checkpoint，也不保存更新后的权重；**仅最终投影层更新，不代表 24 GB 显存支持全参数训练**。不带共享挂载时可用 `--random-tiny` 复测缩小模型的全参数更新。

### 全参数训练显存

`pi05_piper_full` 的 3,353,433,872 个参数全部可训练，未启用 LoRA。此前约 16 GiB 的显存池峰值属于 BF16 完整模型推理及 **32,800 个输出层参数**更新，不能视为全参训练峰值；它也不是由 episode 数量少导致的。

`scripts/budget_full_training.py` 使用真实初始化器与 AdamW 的抽象张量计算当前配置（FP32 参数、AdamW、EMA）的状态大小，不在 GPU 上盲目分配超量内存。结果见 `reports/full_training_memory_budget.json`。

| 项目 | 大小（GiB） |
|---|---:|
| 全部参数 | 12.49 |
| Adam 优化器状态 | 24.99 |
| EMA 副本（开启时） | 12.49 |
| 梯度参考大小 | 12.49 |

仅参数和 Adam 状态就约 37.48 GiB，超过此卡物理显存；加 EMA 后约 49.97 GiB，梯度、激活和编译临时空间还需额外预算。这是状态大小分析，不是实测完整训练峰值；缓冲区复用会影响同时存活的张量。示例中的 24 GB 显卡不进行全参训练，保留全参配置供 80 GB 级 GPU 或多卡 FSDP 使用。数据集总 episode 数主要改变训练时长；每步显存主要取决于模型、batch、图像/文本与动作块长度。
