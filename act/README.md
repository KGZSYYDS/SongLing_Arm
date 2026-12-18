# ACT 服务器推理与双从臂部署

## 实机执行

直接打开机械臂子模块根目录的 [deploy_act.py](../deploy_act.py)。**启动后双从臂会自动回零并执行模型动作。** 窗口顶部显示当前模型服务。

每次启动优先连接 IML（`172.28.150.213:8003`）。服务启动时优先使用 GPU，CUDA 不可用时使用服务器 CPU。窗口按服务实际返回的设备显示「IML GPU」或「IML CPU」。连接失败、推理报错、超时或模型不匹配时，程序会自动连接本机 CPU（`127.0.0.1:8004`），需要时在后台启动服务。两端均使用 10,000 步 ACT。切换时清空旧轨迹，等待新观测，不重新回零。本机推理正常时保持连接，下次启动再优先尝试 IML。手动指定服务地址或端口时固定使用指定服务。

入口自动选择本机 `songling` Python 环境。相机序列号与 CAN 配置复用采集程序的[设备配置](../vla/DEPLOYMENT.md#启动前)。主臂无需在线，仍需配置两侧目标 ID。主臂抢控时仅提示。ACT 与 VLA 共用一个控制进程锁，先关闭原部署窗口再启动 ACT。

窗口提供停止输出（Esc）、恢复模型动作输出、双从臂回零（Ctrl+H）。手动回零后保持停止，点击恢复才继续推理。关窗先阻断所有后续动作发送，再释放设备；不发送失能、模式切换或替代位置指令，沿用机械臂现有的停发行为。

本地推理依赖 `models/act_piper_10k/best.pt`、`act_training/upstream_act/` 中的[训练版 ACT](../act_training/README.md) 和 `local/act-cpu/` 环境（PyTorch 2.7.1 CPU、torchvision 0.22.1、IPython 8、NumPy、OpenCV、msgpack、websockets）。关闭部署窗口、部署进程意外退出或切回 IML 时，程序自动启动的 CPU 服务会退出。手动启动的服务保持运行。

## 控制方式

ACT 输入三路 RGB 与 14 维关节/夹爪反馈，一次输出 50 帧、30 FPS 的同步绝对动作；关节单位弧度，夹爪单位米。图像按训练时相同的 OpenCV INTER_AREA 缩放为 320×240，不使用 VLA 的 224×224 补边预处理。归一化统计从 ACT checkpoint 加载。

直接打开 `deploy_act.py` 时，ACT 按模型的 30 FPS 规划关节轨迹，启动日志应显示 `trajectory_speed_deg_s=0.0`。IML 和本机 CPU 共用这个设置，均不额外限制关节速度。低速回零、关节范围和夹爪限速仍然生效。

双臂与夹爪共用时间轴，控制端使用 PCHIP 插值，以 50 Hz 下发。默认每段执行 25 帧。若末 5 帧持续收爪、净收窄至少 1.5 mm，后续还能收窄至少 2 mm，且整段净收窄至少 6 mm，则顺着同一份预测最多多走 12 帧。开度趋平或反向时结束延长。若延长会使另一只夹爪张开超过 2 mm，或规划总时长超过 1.5 秒，则保留原长度。手动指定执行帧数时使用固定长度。

换段时按各关节的累计运动量消化起点偏差。若夹爪预测基本单向，但直接接入会让夹爪先往回走，则从上段末值按预测进度衔接，保留本段最终开度。夹爪限速先局部调整相关帧间隔，再校验整条曲线。反馈中断导致双臂错过同一帧，或最新观测超时时，控制端清空旧轨迹，等待新观测。程序不会凭开度认定抓取失败，也不会自行抬臂、强制夹紧或松爪。

请求频率上限 30 Hz。复盘时按 `generation` 对照 `.actions.jsonl` 里的 `chunk_received`（原始预测）、`trajectory_activated`（起始行、实际帧数、延长帧数 `extended_rows` 和规划时长）与 `command`（下发目标及当时反馈）。

## 旧版 30,000 步服务与日志

```bash
cd ~/YK/songling_training_20261207/songling_training_lora_30000steps
../songling_training_act_30000steps/.venv/bin/python act/start_server.py
tail -f act/reports/server.log
```

看到 `READY ACT` 后可连接。

部署权重为该项目 `models/act_piper_30k/best.pt`，由启动脚本从训练输出复制并校验 SHA256；原始训练权重保留在 `../songling_training_act_30000steps/models/act_piper_30k/`。ACT 服务使用独立训练环境加载 PyTorch 和论文作者官方架构，GPU 运行。旧 VLA 服务端口为 8001，ACT 为 8002。

本机日志位于 `logs/deployment-act/`，动作轨迹为同名 `.actions.jsonl`。最新运行状态、相机图像和动作保存在 `.work/live-act-inference/`；服务元数据、PID 与日志在服务器 `act/reports/`。

使用自行准备的观测文件测试网络与模型，不连接硬件、不发动作。将示例路径换成实际的 NPZ 文件。

```powershell
python act/test_server.py --observation path/to/observation.npz
```
