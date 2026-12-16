# ACT 服务器推理与双从臂部署

此目录与 `vla/` 同级，ACT 服务独立运行在 `172.28.150.213:8002`。以训练 30,000 步为例，部署使用验证集表现最好的 `best.pt`。

## 本机启动

在项目根目录执行：

```powershell
python deploy_act.py
```

入口自动选择本机 `songling` Python 环境。默认连接 ACT 服务、打开双从臂和三相机、先回零，再持续输出模型动作。相机序列号与 CAN 配置复用采集程序的已保存设置。主臂无需在线；主臂抢控时仅提示。ACT 与 VLA 共用一个控制进程锁，先关闭原部署窗口再启动 ACT。

窗口提供停止输出（Esc）、恢复模型动作输出、双从臂回零（Ctrl+H）。手动回零后保持停止，点击恢复才继续推理。关窗先阻断所有后续动作发送，再释放设备；不发送失能、模式切换或替代位置指令，沿用机械臂现有的停发行为。

只看预测而不发动作：

```powershell
python deploy_act.py --preview
```

使用现有初始姿态、跳过启动回零：

```powershell
python deploy_act.py --no-auto-home
```

## 控制方式

ACT 输入三路 RGB 与 14 维关节/夹爪反馈，一次输出 50 帧、30 FPS 的同步绝对动作；关节单位弧度，夹爪单位米。图像按训练时相同的 OpenCV INTER_AREA 缩放为 320×240，不使用 VLA 的 224×224 补边预处理。归一化统计从 ACT checkpoint 加载。

执行端复用已调通的 `WindowsPolicyControl` 与同步轨迹平滑：双臂与夹爪共用同一个轨迹时间，连续提交 25 帧，在下个轨迹块交接时使用最近一次预测；PCHIP 在 50 Hz 下输出，关节轨迹默认按 10°/s 统一重定时。下发方式仍为已验证的 SDK CAN 高跟随控制。窗口参数可用 `python deploy_act.py --help` 查看。

请求频率上限 30 Hz，服务器始终只处理当前请求。网络与模型耗时、输入时间差、实际下发动作均有日志。此版本沿用 VLA 部署的平滑执行方式，便于先比较模型效果。

## 服务器启动与日志

```bash
cd /home/iml/YK/songling_training_20261207/songling_training_lora_30000steps
../songling_training_act_30000steps/.venv/bin/python act/start_server.py
tail -f act/reports/server.log
```

看到 `READY ACT` 后可连接。

部署权重为该项目 `models/act_piper_30k/best.pt`，由启动脚本从训练输出复制并校验 SHA256；原始训练权重保留在 `../songling_training_act_30000steps/models/act_piper_30k/`。ACT 服务使用独立训练环境加载 PyTorch 和论文作者官方架构，GPU 运行。旧 VLA 服务端口为 8001，ACT 为 8002。

本机日志位于 `logs/deployment-act/`，动作轨迹为同名 `.actions.jsonl`。最新运行状态、相机图像和动作保存在 `.work/live-act-inference/`；服务元数据、PID 与日志在服务器 `act/reports/`。

使用已有的本机观测文件测试网络与模型，不连接硬件、不发动作：

```powershell
python act/test_server.py
```

只读实时硬件测试：

```powershell
python deploy_act.py --preview --headless --duration 15
```

该命令需要双从臂反馈及三相机都在线；成功后应返回真实观测对应的 `(50,14)` 预测动作。离线和网络测试通过不代表已完成实机夹盘，需要看现场运行结果。
