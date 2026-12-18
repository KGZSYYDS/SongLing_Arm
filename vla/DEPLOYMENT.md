# Windows 双臂 VLA 部署

本页用于已有推理服务的工位。录制演示时只需运行[采集程序](../README.md)。ACT 使用[独立入口](../act/README.md)。

## 启动前

从机械臂子模块根目录运行命令。安装[部署依赖](../data-collecting/requirements-deployment-windows.txt)，核对 `local/device/desktop.json` 的三路相机、两条从臂和左右对应关系。「仅反馈」采集配置可以复用。实机执行时，即使主臂离线，也要保留 `left_target` 和 `right_target` 两个主臂目标 ID。关闭占用相机或 USB-CAN 的采集和调试窗口。

默认服务为 `172.28.150.213:8001`。`python deploy_policy.py --preview` 复用采集程序的 Windows USB-CAN 监听，只读取反馈，不下发动作。

**直接运行 `python deploy_policy.py` 会启动实机控制。** 不要用执行模式替代预览。默认先以 5% 速度比例回零双臂六关节。两臂均在零位 ±0.5° 内持续 0.5 秒后开始推理。回零不重新标定编码器，也不发送夹爪回零指令。

| 控件或参数 | 行为 |
| --- | --- |
| `Ctrl+H` | 停止模型输出后回零，完成后需手动恢复输出。 |
| Esc、停止按钮、关窗 | 停发并清空待执行轨迹和迟到的结果，不额外下发保持、失能或复位指令。 |
| `--no-auto-home` | 跳过启动回零。 |
| `--home-speed-ratio` | 设置回零速度比例，默认 5。 |

## 轨迹与日志

模型以弧度和米输出两条臂和夹爪的 14 维动作。各通道使用同一时间轴，连续提交 25 行并后台预取下一段。下一段按已执行行数衔接，预取结果不会打断当前段。PCHIP 插值和统一重定时保持通道同步，两个 CAN 通道消费同一采样点后才推进。

默认 `--trajectory-speed-deg-s 10`、`--execution-rows 25`、`--output-hz 50`。高跟随模式 `0xAD` 下速度由上位机轨迹时标决定。夹爪插补速度上限为 0.1 m/s，扭矩为 1 N·m。检测到外部控制时仅提示。

日志和动作轨迹分别写入 `logs/deployment/*.log` 和同名 `.actions.jsonl`。`.work/live-inference/` 只存放当前状态和最近一次预览缓存。运行以下命令分析最近的轨迹，结果写入 `vla/reports/action_timing_latest.json`。

```powershell
python data-collecting/scripts/analyze_policy_trace.py
```

## 服务器

以下命令仅用于需要重启模型服务时。先确认没有同伴正在使用它。

```bash
ssh iml
cd ~/YK/songling_training_20261207/songling_training_lora_30000steps
vla/.venv-infer/bin/python scripts/restart_policy_server.py
```

服务器部署目录为 `models/pi05_piper_lora_30k/piper_20261202_lora_30k_run_20261207/29999/`，原训练输出在服务器 `vla/checkpoints/`。确认服务就绪后再连接。这个部署环境使用旧配置名，本分支的训练配置见[训练说明](README.md)。
