# SongLing_Arm Linux 开发交接

2026-12-03 更新（北京时间）

## 1. 项目与当前进度

当前开发目录为 `/home/mikasa/项目/科研/agent_ws/SongLing_Arm`。项目在同事的 PiPER 采集界面上接入了 Linux SocketCAN，用于三路 RealSense RGB、两条从臂反馈的同步录制和回放，后续用仓库内的 π₀.₅ 训练入口做抓取策略。

| 范围 | 当前状态 |
| --- | --- |
| Linux 采集 UI | 保留原桌面布局。支持三路预览、两组各 7 轴曲线、录制、保存和回放。设备区支持「仅反馈」，显示帧率和配对计数。 |
| Windows 旧工具 | 已清理独立调试台、旧测试目录、Windows CAN 后端和原界面中禁用的回零流程。当前使用 Linux 采集入口。 |
| 软件验证 | 本次复核通过 24 项采集单测。此前已验证 Linux 桌面启动、三相机与 14 轴模拟录制及逐帧回放。 |
| 实机验证 | 旧监看程序实测三台 D435 共用 Hub，在 640×480 RGB 下约 30 FPS；一条从臂约 200 Hz。接过两只 USB-CAN 时，仅其中一路有反馈。新桌面入口的三相机、两从臂同时配对待实机验收。 |
| Git 交接 | 本地 `main` 基于 `50a680b`，Linux 适配和清理位于本地工作区。交接代码时用 `git status --short` 同时检查已修改和新增文件，只克隆远程对应的是基础版本。 |

目录旁的 `PiperX-ToolKit` 是前期监看和诊断来源。`agent_ws/robonix` 负责以后的任务调度和 Skill 调用。当前阶段先验收采集链路，再做策略微调和 Skill 接入。

## 2. 启动和选择设备

本机已经有采集用的 Python 3.10 `.venv`。在桌面终端启动应用。

```bash
cd "/home/mikasa/项目/科研/agent_ws/SongLing_Arm"
.venv/bin/python data_collect.py
```

新电脑从仓库根目录运行 `uv venv --python 3.10 .venv`，再运行 `uv pip install --python .venv/bin/python -r requirements-linux.txt`。桌面系统需有 Tk，CAN 接口由 Linux SocketCAN 提供，RealSense 需可被本机 SDK 枚举。详细连接步骤见 [Linux 实机验证与故障定位](READ.md#5-linux-实机验证与故障定位)。

1. 接上前视、左腕和右腕相机，按相机序列号标记安装位置。在采集界面的「配置」选择 `new`，将三台相机分别选到对应位置。
2. 识别从臂适配器，按实际接口名启用 CAN。可先用 `ip -brief link show type can` 看接口，若接口为 `DOWN`，将下例中的 `can0` 换成实际接口名。

   ```bash
   sudo ip link set dev can0 up type can bitrate 1000000
   candump can0
   ```

3. 根据收到的反馈 ID 和实物接线选择左、右从臂。`0x2A5–0x2A8` 对应偏移 `0x00`，`0x2B5–0x2B8` 对应偏移 `0x10`。每组前三个 ID 是六轴关节反馈，最后一个是夹爪反馈。两对主从遥操时，采集 UI 仍以两条从臂的 14 个反馈值作为状态。若能从同一条总线读到主臂目标，可在「主臂目标」选相应 ID；只验收从臂时选「仅反馈」。
4. 配置按本机实物核对。`can0`、`can1` 是 Linux 的接口名，重插后可能对调或恢复为 `DOWN`。有唯一 USB 序列号的适配器支持按序列号绑定。界面读取的本机配置文件是 `.work/data-collecting/desktop.json`，命名配置可放在同目录下的 `profiles/`。使用 `new` 时在当前界面选择设备，重启后需要持久配置时应准备上述本机文件。

当 `candump` 一帧也没有时，先查接口是否上线、从臂通电及 CAN 端接线。有帧后再根据实际 ID 核对反馈偏移。采集界面的 SocketCAN 路径只接收数据。

## 3. 同步、录制与回放

- 默认每台相机采集 640×480、30 FPS 的 RGB。每张前视帧触发一次配对，在缓存中给左右腕图像、两条从臂的关节组和夹爪分别找时间最接近的样本。CAN 用内核接收时间戳，相机优先使用可比较的时间戳。配置的来源缺测时会标记缺失。
- 当前默认配对容差是腕部图像和关节组 ±35 ms、夹爪 ±35 ms。实时窗口分别预览图像和关节曲线，可以用它排查取流与接线；检查实际写入的逐帧配对要以保存后的回放为准。
- 点「录制」开始 episode，点「保存」后在 `data/` 生成 `episode-*.sqlite3`。录制中的临时文件以 `.partial` 结尾。SQLite 保存时间戳、配对状态、RGB JPEG、两条从臂的实际状态，以及能读到的目标数据。用回放列表、进度条和方向键检查相邻帧。
- `data/diagnostics/` 下的旧记录也能被界面发现，训练转换默认扫描 `data/` 根目录。2026-12-03 核对时，原来的 368 帧单相机、单从臂实录仍在旧工具包的 `datasets/sync_episodes/`，新仓库的 `data/diagnostics/` 为空。需要回放时，可从仓库根目录复制这一个文件。

  ```bash
  mkdir -p data/diagnostics
  cp -n -- ../PiperX-ToolKit/datasets/sync_episodes/episode-20261125-040203-3d7ed225.sqlite3 data/diagnostics/
  ```

## 4. 训练入口和数据约定

`vla/` 内已有 OpenPI 的 π₀.₅ 代码、Piper 数据读取器和训练脚本。训练使用独立的 Python 3.11 环境，依赖和权重准备见 [VLA 说明](vla/README.md)。

1. 先用新 UI 录一条有明确抓取任务的完整演示。检查三路画面、双臂 14 轴、连续帧及标签。给每段正式 episode 在 [`vla/configs/tasks.json`](vla/configs/tasks.json) 填真实任务描述。
2. 在训练环境中从仓库根目录运行 `python vla/scripts/prepare_data.py`。它会校验 SQLite、图像可解码性、帧间隔、配对状态和机器人数据，再生成训练数组及引用源 SQLite 的清单。迁移训练数据时一起保留生成文件和原始 SQLite。
3. 当前动作监督定义是 `action[t] = feedback[t+1]`，即下一帧的双臂绝对位置。状态及动作顺序为左臂 J1–J6、左夹爪、右臂 J1–J6、右夹爪，训练转换将关节角由度换算为弧度、夹爪宽度由毫米换算为米。若改用实测主臂目标作动作标签，需要另行验证 `targets` 的完整性、调整转换并重算归一化统计。

## 5. 代码入口与复测

| 入口 | 用途 |
| --- | --- |
| [`data_collect.py`](data_collect.py) | 加载仓库内的 SDK 和采集代码，启动桌面 UI |
| [`desktop.py`](data-collecting/piperx_toolkit/desktop.py) | 设备分配、实时展示、录制和回放 |
| [`can_input.py`](data-collecting/piperx_toolkit/can_input.py) | CAN 枚举、USB 序列号绑定、只读接收 |
| [`capture.py`](data-collecting/piperx_toolkit/capture.py) 与 [`sync_monitor.py`](data-collecting/piperx_toolkit/sync_monitor.py) | 相机和 CAN 工作线程、时间戳配对 |
| [`sync_episode.py`](data-collecting/piperx_toolkit/sync_episode.py) | SQLite 写入、保存和逐帧读取 |
| [`prepare_data.py`](vla/scripts/prepare_data.py) | 训练数据校验、动作标签与数据清单 |

采集单测从仓库根目录运行。

```bash
PYTHONPATH=.:piper_sdk:data-collecting .venv/bin/python -B -m unittest discover -s data-collecting/tests -q
```

**首个实机验收任务**是确认两条从臂都能收到完整反馈，再接齐三路相机。先看三路画面稳定更新、左右两组 7 轴与实物对应，随后录十几秒逐帧回看，核对缺测、图像和关节时间差。验收通过后再采正式演示。

`.venv/`、`.work/`、实机 SQLite、模型权重及训练产物由 Git 忽略。交接到另一台机器时分别准备环境、设备配置和要复用的数据。
