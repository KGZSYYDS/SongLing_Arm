# Piper π0.5 全参数训练

本目录从 `C:/Users/yukang/Desktop/科研/pi0.5` 提取 openpi 训练代码与必要依赖源码，保留 JAX/Flax π0.5、官方训练循环、优化器、checkpoint、输入变换和基础模型。没有复制采集程序、机械臂驱动、研究资料、ACT 权重或其他数据集。`SOURCE_MANIFEST.json` 记录来源与原始文件哈希；本项目修改集中于 SQLite 数据入口、Piper 配置、本地 tokenizer 和 Windows 路径兼容。

注册 `pi05_piper_full`（全参数）和 `pi05_piper_lora`（LoRA）两个配置。两者共用完整 Gemma 2B + action expert 300M + SigLIP 结构、32 维动作、50 帧动作块、200 文本 token：`pi05_piper_full` 使用 `freeze_filter=nnx.Nothing` 训练全部参数（适合 80 GB 级 GPU 或多卡 FSDP）；`pi05_piper_lora` 启用 `gemma_2b_lora` / `gemma_300m_lora` 冻结基座并关闭 EMA（适合 24 GB 级 GPU，如 RTX 4090）。默认 batch=1、30000 步只是可启动参数，正式训练按云平台资源和数据量调整。

## 当前数据及动作定义

原始数据位于项目根目录的 `data/`，保持只读。实际格式是 SQLite，并非早期采集工具的 Zarr/LeRobot；本目录通过 openpi 原有数据加载接口直接适配，不依赖格式猜测或伪造 LeRobot 元数据。

| episode | 原始帧 | 训练帧 | 完整双臂控制目标帧 |
|---|---:|---:|---:|
| 20261127-080417 | 241 | 240 | 0 |
| 20261127-081717 | 2744 | 2743 | 994 |

每个 episode 最后一帧只提供监督标签，因此总计 2983 个训练样本。统一使用 `action[t] = feedback[t+1]`，表示下一帧双臂绝对关节/夹爪位置；**不是已经完整记录的控制目标，也不是速度或 delta action**。不在同一数据集里混用不完整的 targets。此定义可用于拖动示教的行为克隆和当前冒烟测试；后续若要用主从控制指令监督，应单独转换并重新计算统计，不能直接混合。

已回看第二段第 1800 帧的三路原始 JPEG：图像是真实相机画面，但抽样时 front 主要拍到操作者与机械臂，腕部画面倾斜且部分受桌面/设备遮挡。当前通过的是数据和训练接口兼容性；不能据此认定视野足以学习具体任务。正式采集前需按任务检查目标物与夹爪的可见性、机位和朝向。

状态/动作顺序：左臂六关节、左夹爪、右臂六关节、右夹爪。关节 `degree → radian`，夹爪宽度 `mm → meter`。当前反馈包含最低 -3.4 mm 的夹爪宽度，保留原始测量值，不擅自截断；正式部署时需核对夹爪零位和限位。禁用 Aloha 的关节翻转及夹爪连杆换算。

图像按 front / left_wrist / right_wrist 映射到 base_0_rgb / left_wrist_0_rgb / right_wrist_0_rgb；JPEG 经 BGR→RGB、CHW→上游 HWC、等比例缩放补边到 224×224。按本数据集的分位数归一化后使用官方 π0.5 离散状态 tokenizer，再将状态/动作补零到 32 维。动作块末尾重复本 episode 最后一个动作，绝不跨 episode。

按用户确认，这两个 episode 没有实际任务内容，仅检查数据格式；统一使用通用指令 `Perform the demonstrated motion.`，并在准备清单与报告中标记 `smoke_only=true`。不再要求补充任务描述。后续正式任务数据应在 `configs/tasks.json` 填写对应真实指令（同任务批量采集时可在 `tasks.json` 中写 `"_default"` 字段，或在命令行传 `--default-task "..."`）；入口仍会拒绝既无单条指令也无默认指令的新增 episode。

## 本地复查

在 Linux 的 VLA 环境中使用 Python 3.11 和本目录的依赖。从项目根目录运行：

```bash
python vla/scripts/prepare_data.py --allow-placeholder
python vla/scripts/validate_pipeline.py --tiny-step
```

`prepare_data.py` 检查整个源数据：SQLite 完整性、连续样本序号、元数据帧数、同步与时间戳、关节/夹爪单位和有限值、所有引用 JPEG 的存在性/可解码性/分辨率、帧间断点。遇到缺帧、非法值或 >100 ms 间隔直接失败，不静默填充或删除。准备文件保留源数据相对路径和 SHA256。

`validate_pipeline.py` 计算覆盖所有训练帧与补齐动作块的统计，验证两个 episode 边界，并通过真实上游 DataLoader 生成 Observation。`--tiny-step` 使用相同 π0.5 类、离散状态输入、adaRMSNorm 和 flow matching loss，缩小 Gemma 与 SigLIP，在 CPU 上运行前向、反向、Adam 更新并检查有限 loss、非零梯度和参数变化。**它使用随机初始化，不能证明完整预训练模型在 GPU 上训练通过或任务收敛。**

机器可读结果保存在 `reports/data_validation.json` 和 `reports/pipeline_validation.json`。两个 episode 全部参与冒烟，不划分训练/验证集，不报告泛化指标。

本次实际验收：2985 帧、8769 张被引用的唯一 JPEG 全部通过检查，最大同步偏差 33.43 ms；通用指令下 CPU 缩小版 π0.5 单步 Adam 更新的 loss 从 2.545374 降至 2.543357，梯度与参数变化均有效。

`scripts/check_model_shapes.py` 还可在 CPU 上用抽象张量构建**完整**模型，与官方 checkpoint 元数据逐个比对参数路径和形状；结果见 `reports/model_shapes.json`。它不分配完整权重，也不代替 GPU 训练验收。

## 预训练权重

`pretrained/pi05_base/` 对应官方 `gs://openpi-assets/checkpoints/pi05_base`，JAX 格式，约 12.44 GB。`pretrained/paligemma_tokenizer.model` 是官方 PaliGemma tokenizer。下载入口：

```bash
python vla/scripts/fetch_pretrained.py
```

下载器支持分块断点续传，完成后按官方 MD5 或 CRC32C 验证；`download_manifest.json` 记录官方大小及校验码。`.partial` / `.chunks` 是尚未完成的下载，不能作为完整权重。云端入口会重新确认权重完整性，不允许随机初始化代替基础模型。

本次已完整下载并校验全部 29 个 checkpoint 文件（12,441,749,581 字节）以及 tokenizer（4,264,023 字节），目录中没有未完成分块。结果见 `reports/pretrained_validation.json`。

## 云平台全参数训练

上传整个 `vla/`，同时上传原始 `data/`，保持两者在同一项目根目录下。若单独上传原始数据到其他位置，执行 prepare 时用 `--source` 指定；准备结果引用源 SQLite，因此不能只上传 NPZ。大文件被 `.gitignore` 忽略，不能仅依靠 git 推送迁移模型/数据。

推荐 Ubuntu 22.04、Python 3.11、CUDA 12。官方给出的全参数微调显存参考是 >70 GB（A100/H100 80 GB）；实际峰值随 batch、图像和版本变化，需在云端测量。来源：[openpi 官方要求](https://github.com/Physical-Intelligence/openpi#requirements)。多 GPU 用 JAX FSDP `--fsdp-devices` 分片，batch 必须能被设备数整除。

在云端项目根目录，先用当前两段格式测试数据：

```bash
bash vla/scripts/train_cloud.sh --exp-name piper_smoke_gpu --num-train-steps 2 --batch-size 1 --save-interval 1 --log-interval 1
```

这先用**完整预训练模型、全参数、真实数据**做两步 GPU 验收，保存真实训练 checkpoint。资源确认后再启动正式实验：

```bash
bash vla/scripts/train_cloud.sh --exp-name piper_full_run1 --num-train-steps 30000 --batch-size 1
# 24 GB 级 GPU 可改用 LoRA 配置：
bash vla/scripts/train_cloud.sh pi05_piper_lora --exp-name piper_lora_run1 --num-train-steps 30000 --batch-size 1
```

> **后续真机部署注意（待训练完成后补齐）**：本目录仅包含训练与 `openpi-client`，尚未提供 `serve_policy.py` 推理服务端；此外本目录训练时夹爪采用物理宽度米（`0` 闭合、`~0.062 m` 张开），而 `data-collecting/piperx_toolkit/env/piper_arm.py` 控制端目前采用归一化 `[0, 1]`（`0` 全开、`1` 全闭），真机闭环部署前需补齐服务端并显式对齐夹爪单位与方向。

已有实验可用相同命令加 `--resume` 恢复；不同实验使用不同 `--exp-name`，不默认覆盖 checkpoint。训练先重新准备数据、核验权重、重新计算 Piper 统计，随后调用原训练循环。`PIPER_DATASET` 环境变量可切换准备目录。后续新增 episode 或改变标签定义时需重新准备数据；统计会自动重算。真实任务训练需要更多演示与独立验证集，这两段目前仅用于链路检查。

许可证沿用 `LICENSE` 和 `LICENSE_GEMMA.txt`；云端依赖版本沿用来源项目的 `pyproject.toml` 与 `uv.lock`。

## 深大云镜像环境

本次配置的任务为 `a22021541043105792797405`，RTX 4090 24 GB。训练环境已迁移为 **conda `vla`：`/root/.conda/envs/vla`，Python 3.11**。Python 及运行库由 conda 创建，已验证的兼容 cp311 训练依赖从原环境迁移并重新验证 CUDA；base 不安装训练包。本项目部署到 `/root/vla`，openpi 与 openpi-client 的可编辑安装均在 `/root` 下，依赖检查及路径审计结果在 `reports/image_environment.json`，完整安装版本在 `reports/image-requirements.freeze.txt`，conda 导出记录为 `reports/conda-vla.yaml` 和 `reports/conda-vla.explicit.txt`。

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

本次 `/share` **仅提供外部测试用预训练权重**，没有读取其训练数据，也没有将权重或数据复制到镜像。新镜像的训练环境、框架源码及 tokenizer 均在 `/root`，不依赖共享挂载。保存镜像时保留 `/root/vla`、`/root/.conda`，以及基础镜像已有的 conda 管理器 `/opt/conda`。未来正式训练单独提供本项目的数据和权重。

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

仅参数和 Adam 状态就约 37.48 GiB，超过此卡物理显存；加 EMA 后约 49.97 GiB，梯度、激活和编译临时空间还需额外预算。这是状态大小分析，不是实测完整训练峰值；缓冲区复用会影响同时存活的张量。当前卡不进行全参训练，保留全参配置供 80 GB 级 GPU 或多卡 FSDP 使用。数据集总 episode 数主要改变训练时长；每步显存主要取决于模型、batch、图像/文本与动作块长度。
