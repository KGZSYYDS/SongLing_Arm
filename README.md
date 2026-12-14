## 启动 PiPER 调试台

以下命令均从项目根目录运行。调试、采集和部署入口优先使用 `.work/songling/python.exe`，找不到时使用当前 Python。使用已有 Conda 环境时，可在本机 `.work/songling-env.txt` 中填写环境目录，支持相对项目根目录的路径。该文件不会提交。

```sh
python piper_debug.py
```

## 启动数据采集

在项目根目录运行。

```powershell
python data_collect.py
```

录制数据保存在项目根目录的 `data/` 中，每段录制对应一个 `episode-*.sqlite3` 文件，包含相机图像、机械臂状态和时间戳；录制中的临时文件以 `.partial` 结尾。

设备区左右臂分行显示，各有连接状态、回零按钮和回零进度；绿色表示已连接，红色表示未连接或连接异常。

录制操作：

- **录制**：开始新的 episode。
- **保存**：结束录制并保存数据。
- **删除**（红底白字）：发现录错时直接丢弃本次 episode；录制中、保存中或刚保存后均可操作，无需进入回放。删除完成后可立即重录，之前保存的其他 episode 不受影响。

## 启动 VLA 部署

关闭占用相机、USB-CAN 的调试台和采集窗口，在项目根目录运行：

```powershell
python deploy_policy.py
```

默认连接 `172.28.150.213:8001`，沿用 `.work/data-collecting/desktop.json` 的双从臂与三相机映射，默认任务示例为“把盘子放入栏中”。当前执行方式为**完整双臂与夹爪轨迹的同步平滑**，不再使用方案二的逐关节方向选点。

左右臂和两个夹爪的 14 个通道使用同一组时间节点与执行相位，按模型给出的连续行顺序执行。每次提交连续 25 行，执行过程中后台预取新预测；新结果只替换待接替缓存，不打断当前已提交段。因此不会把较晚的收回姿态与较早的夹爪指令拼在一起。首次推理期间没有执行过动作时，从第 0 行开始；接段时按观测后实际执行的模型行数对齐，不按墙钟等待时长盲跳动作。

段内采用形状保持的三次 PCHIP 插值，并对整段统一重定时；关节轨迹速度约 10°/s，夹爪插补速度不超过 0.1 m/s。所有通道共同放慢，保留模型的先后关系；块间从上一块末值连续接续。两路 CAN 消费同一采样点后轨迹才推进，默认约 50 Hz 下发。

模型执行使用 SDK CAN / MOVE J **高跟随模式 `0xAD`**，避免反复启动位置规划。高跟随下 SDK 速度比例无效，运动速度由上述上位机轨迹时标控制，界面显示的是轨迹速度。夹爪宽度与关节同相位下发，扭矩沿用参考程序的 **1 N·m**。固件限位与零位不修改，目标范围按 SDK 方式处理；没有额外的当前姿态范围拦截。

默认先以位置速度模式、5% 回零速度回零双从臂六关节；两臂均在零位 ±0.5° 内持续 0.5 秒后才开始推理。回零不重新标定编码器、不发送夹爪回零指令。**回零（双从臂 / Ctrl+H）** 按钮先停模型再回零，完成后点击 **恢复模型动作输出** 继续。Esc、停止按钮或关窗会停发并清空当前段、待接替段及迟到结果，不额外发送保持、失能、复位或模式切换指令。

显式设置默认参数：

```powershell
python deploy_policy.py --trajectory-speed-deg-s 10 --execution-rows 25 --output-hz 50
```

`--no-auto-home` 跳过启动回零；`--home-speed-ratio 5` 设置回零速度。只查看相机与预测、不控制从臂时使用 `python deploy_policy.py --preview`。

推理与诊断保存分离：PNG 和压缩快照由后台最多每秒保存一次，推理循环没有额外 100 ms 等待。模型输出按原有 radian/meter 合约使用，旧的方向选点与换块目标混合不再参与执行。

CAN 接收由独立线程持续读取，USB 初始化依次进行，调度使用高分辨率 QPC。部署不要求主臂在线；收到外部控制指令只在窗口和日志提示。

每次运行的日志为 `logs/deployment/日期时间-PID.log`，同名 `.actions.jsonl` 记录原始预测、轨迹激活、共同源行、共享采样编号、实际目标和反馈。最新日志路径在 `.work/live-inference/latest_log.txt`，状态在 `.work/live-inference/control_status.json`。分析命令：

```powershell
python data-collecting/scripts/analyze_policy_trace.py
```

报告写入 `vla/reports/action_timing_latest.json`。详细接口见 [实时部署说明](data-collecting/LIVE_INFERENCE_CONTROL.txt)，额外依赖见 `data-collecting/requirements-deployment-windows.txt`。部署入口只允许单个实例运行。

## 模型目录与服务器

模型文件统一使用项目根目录的 `models/`。本机预训练权重与 tokenizer 位于 `models/pretrained/`；实际推理在服务器执行，已训练模型位于服务器项目下的 `models/pi05_piper_lora_30k/piper_20261202_lora_30k_run_20261207/29999/`，本机清单为 `models/remote_checkpoint.json`。原始训练 checkpoint 仍保留在服务器训练输出目录。

如需启动或重启模型服务，可通过 `ssh iml` 登录并执行：

```bash
cd /home/iml/YK/songling_training_20261207/songling_training_lora_30000steps
vla/.venv-infer/bin/python scripts/restart_policy_server.py
```

等待 `vla/reports/piper_server.log` 出现 `READY` 后，再在本机启动部署。

## ACT 部署与训练示例

独立 ACT 实机部署入口为 `python deploy_act.py`，连接服务器 `8002` 端口，默认先回零再执行模型动作。部署代码与 `vla/` 同级，见 [act/README.md](act/README.md)。只读预览使用 `python deploy_act.py --preview`。窗口支持停止、恢复、回零，关窗立即停发动作。

以服务器目录 `/home/iml/YK/songling_training_20261207/songling_training_act_30000steps` 为例，训练配置为 30,000 步。使用论文作者的官方 ACT 实现、三路相机和 14 维双臂状态，输出 50 帧同步动作块。训练配置、日志查看及续训命令见 [ACT 训练说明](act_training/README.md)。模型保存到该项目的 `models/act_piper_30k/`，部署使用验证集表现最好的 `best.pt`，具体步数由验证结果决定。

如果训练 ACT 时暂停了 VLA 推理服务以释放显存，训练结束后可用上面的 `restart_policy_server.py` 命令恢复服务。

## π0.5 训练

训练框架、数据检查、预训练权重和云端入口见 [vla/README.md](vla/README.md)。可先用少量 SQLite 录制片段检查训练流程，正式训练时请为每个片段填写对应的任务指令。

## 从 GitHub 获取后需要补充的内容

仓库提供调试、采集、SDK 和训练源码，复用各目录原有许可证；不包含本机旧仓库的 Git 历史。真实数据、预训练权重、训练输出、环境、缓存和二进制工具已通过根目录 `.gitignore` 排除。本地报告记录的是此前验证结果，克隆仓库后仍需使用自己的硬件、数据和环境重新验证。

| 内容 | 准备方式 |
| --- | --- |
| 真实采集数据 `data/` | 用 `python data_collect.py` 自行录制，或自行复制已有的 `episode-*.sqlite3` 文件。 |
| 派生训练数据 `vla/data/` | 在 `vla/configs/tasks.json` 填写自己录制的 episode 与任务描述，再运行 `vla/scripts/prepare_data.py`；它会生成训练数组和引用原始 SQLite 的清单。 |
| π0.5 权重和 tokenizer `models/pretrained/` | 按 [训练说明](vla/README.md) 配置环境后运行 `python vla/scripts/fetch_pretrained.py` 下载。 |
| Python 环境和硬件驱动 | 安装 `windows-can-test/songling-requirements-lock.txt` 中的采集依赖，并在所用 Python 环境安装 `pyrealsense2`；另行准备 USB-CAN 驱动和 RealSense 运行环境。训练依赖见 `vla/pyproject.toml`。 |
| 本机设备映射和参数 | 在程序中选择并核对自己的相机、USB-CAN、机械臂 ID 和零位；`.work/` 中的本机配置不会上传。 |
| 可选参考工程和厂家工具 | `APXinf-robo/`、`robonix/`、`librealsense/` 源码副本及 `ArmRobotUA.exe` 未上传。当前采集可使用环境中安装的 `pyrealsense2`；厂家调试工具请自行获取。 |

数据格式见 [examples/dataset-format](examples/dataset-format/README.md)。示例仅含合成 JSON 和 SQL 表结构，总大小小于 1 MB，不含真实录制画面，也不能用于训练。
