# 松灵 PiPER 双臂数据采集

桌面入口是 [data_collect.py](data_collect.py)。它同时预览前视、左腕和右腕相机，记录两条从臂的关节及夹爪反馈，并支持回放和批量质检。采集无需模型权重或推理服务器。

在整合仓库中，先进入 `modules/SongLing_Arm/`。下文命令均以该目录为起点。

## Windows 采集

在 PowerShell 中运行以下命令。启动器会读取 `local/device/songling-env.txt`，自动使用已配置的 [songling 环境](windows-can-test/songling使用说明.md)。`data_collect.py` 和 `data-collect.py` 启动同一程序。

```powershell
python data-collect.py
```

Windows 通过 USB-CAN 只读监听。先关闭占用设备的[调试台](ui/README.md)。更换 USB 插口后，如果原配置显示连接异常，选择 `new`，按实际收到的反馈 ID 重新分配左右臂。重选从臂后默认「仅反馈」，需要主臂目标时重新选择目标 ID 再保存。

只采双从臂时，确认两侧均显示「仅反馈」、三路画面持续刷新、两侧关节和夹爪都有反馈，且「已配对」持续增加。录完第一段后，在已安装 OpenCV 和 NumPy 的 Python 环境中检查保存的文件。

```powershell
python data-collecting/scripts/check_episodes.py --source data
```

## Linux 采集

桌面程序使用 SocketCAN。先按[双臂接口与 Linux 排查](docs/piper-hardware.md#5-linux-实机验证与故障定位)检查接口，首次使用时安装 Tk、相机运行库和以下 Python 依赖。再次启动只需运行最后一行。

```bash
uv venv --python 3.10 .venv
uv pip install --python .venv/bin/python -r requirements-linux.txt
.venv/bin/python data_collect.py
```

## 第一次录制

1. 关闭占用相机或 USB-CAN 的调试程序。在「配置」中选择 `new`，按序列号分配前视、左腕、右腕相机。分别遮挡镜头，确认画面与位置一致。
2. 按实物接线选择左、右从臂，核对关节顺序、方向、零位及夹爪开合。只采从臂时选择「仅反馈」。需要主臂指令时，为每侧选择实际收到的「主臂目标」。
3. 点击「保存配置」。确认要观察的物体和夹爪在画面内，检查图像帧率、关节曲线和配对计数。
4. 点击「录制」，先录一段短动作，再点击「保存」。写盘完成后，从回放列表打开刚录制的片段，用进度条和方向键检查图像与关节反馈是否同步。
5. 回放后点「实时」再继续录制。**红色「删除」只丢弃本次会话正在录制、保存或刚保存的那一段**，与回放列表选中项无关。回放时该按钮禁用。

采集和部署共用一份配置时，可在 `local/device/desktop.json` 中设置 `"feedback_only": true`。采集程序会保留部署所需的目标 ID，录制时只读取从臂，并等待三台相机和两条从臂的关节、夹爪反馈全部就绪。

只录从臂反馈时，确认 `PIPER_REQUIRE_TARGETS` 未设置或为 `0`。需要额外采集双侧主臂目标时，启动和质检均加 `--require-targets`。此选项优先于 `feedback_only`，需要已配置两侧目标 ID。

```bash
.venv/bin/python data_collect.py --require-targets
.venv/bin/python data-collecting/scripts/check_episodes.py --source data --require-targets
```

## 夹爪闭合时的负读数

2026-12-15 本机空载闭合测试中，左从臂夹爪在使能时报告 −3.40 mm，失能后变为 +1.10 mm。操作员反馈曾手动晃动夹爪，随后复测为 −0.50 mm。右侧三次均为 +0.30 mm。两侧均未写入新零点。

复测时，两条从臂各自的六个关节都在使能，两只夹爪驱动均已失能，监听期间未收到主臂控制帧。[采集程序](data-collecting/piperx_toolkit/sync_monitor.py)读取从臂的实际行程反馈，即使没有新指令，外力改变夹爪位置也会改变读数。夹爪失能后仍会反馈位置。

左侧失能前后相差 4.50 mm，可能与夹紧受力解除后的回弹有关。未同步测量实际指尖间距，无法据此确认固定零偏或机械松动。检查时要单独核对夹爪使能位，勿在机械臂使能时用手晃动夹爪。

保留原始反馈，不要给所有样本统一加 3.40 mm 或把负值截成零。再次标定前，先确认夹爪空载、失能、指尖刚好接触且读数稳定。标定后分别复核空载闭合和已知开度，再开始下一批录制。训练时区分标定前后的数据。

## 保存与质检

默认保存到 `data/`。可以用 `--episode-root` 指定其他目录，也可以设置环境变量 `PIPER_EPISODE_ROOT`。命令行参数优先。质检时把 `--source` 指向同一目录。

```bash
.venv/bin/python data_collect.py --episode-root data/trial
.venv/bin/python data-collecting/scripts/check_episodes.py --source data/trial
```

- 每段写入一个 `episode-*.sqlite3`。写入中的文件以 `.partial` 结尾。异常退出后保留的半成品不要当作完整记录使用。
- 当前桌面程序默认采集 640×480、30 FPS 的 RGB 图像，以前视帧为基准配对腕部图像、关节与夹爪反馈。默认配对容差为 35 ms。查看[合成样例与表结构](examples/dataset-format/README.md)了解现有格式。
- 质检默认检查相邻帧间隔是否超过 70 ms，以及各相机的唯一有效帧率是否低于 25 FPS。若某一路持续掉帧，先检查对应相机和 USB 连接，再重录。
- 录制前程序默认要求至少 2 GiB 可用空间。使用外接盘时先确认挂载位置和可用空间。

## 本机文件

| 路径 | 用途 |
| --- | --- |
| `local/device/desktop.json` | 当前相机与 CAN 映射。命名配置放在同目录的 `profiles/` 中。 |
| `local/device/aliases.json`、`local/device/profiles.json` | 调试台设备别名和参数。 |
| `local/device/songling-env.txt` | 可选的 Windows Conda 环境目录，供采集、调试和部署入口读取。 |
| `data/`、`logs/` | 录制和运行日志。 |
| `.work/` | 临时状态、锁和预览缓存。不要在这里保留设备配置、数据集或权重。 |

从旧目录升级时，将 `.work/data-collecting/desktop.json` 和同级 `profiles/`、`.work/piper-debug/` 中的别名和参数文件、`.work/songling-env.txt` 移至表中的位置。已有配置请先比对再迁移。换机时重新核对设备，避免沿用其他工位的映射。

## 其他入口

[命令行采集与遥操作](data-collecting/README.md) 使用独立的工具链。桌面采集的 SQLite 和命令行工作流中的 Zarr、LeRobot 不能直接互换。

| 任务 | 说明 |
| --- | --- |
| ACT | [训练](act_training/README.md) · [Windows 部署](act/README.md) |
| π0.5 | [数据准备与训练](vla/README.md) · [Windows 部署](vla/DEPLOYMENT.md) |
| 硬件与上游资料 | [双臂接口手册](docs/piper-hardware.md) · [松灵双臂配置](https://github.com/agilexrobotics/piper_sdk/blob/master/assets/double_piper.MD) · [PiperX ToolKit](https://github.com/mamengyiyi/PiperX-ToolKit) |
