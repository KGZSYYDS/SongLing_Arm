# 双臂数据采集、质检与回放指南

本文档说明如何使用桌面采集程序同步录制 **三路 RealSense RGB（640×480 @ 30 FPS）+ 双从臂 14 维状态（200 Hz CAN）** 并执行入训前批量质检。

---

## 一、环境准备（Linux 采集机）

在 `modules/SongLing_Arm/` 根目录创建独立 Python 3.10 采集环境：

```bash
uv venv --python 3.10 .venv
uv pip install --python .venv/bin/python -r requirements-linux.txt
```

系统侧需具备 Tk（桌面 UI）、SocketCAN（1 Mbps）与 RealSense 设备访问权限（`pyrealsense2`）。

---

## 二、启动采集界面与设备绑定

```bash
.venv/bin/python data_collect.py
```

1. **绑定设备**：在顶部「配置」选择 `new`，按序列号分配 `front`、`left_wrist`、`right_wrist` 三台 D435，再选择左右从臂（按 USB-CAN 序列号绑定，若只录从臂反馈则主臂目标选「仅反馈」）。
2. **保存本机映射**：点击「保存配置」原子写入 `.work/data-collecting/desktop.json`（该文件被 `.gitignore` 忽略，重启与部署自动复用）。
3. **录制操作**：
   - **录制**：开启新 episode（写入中临时文件以 `.partial` 结尾）；
   - **保存**：落盘为 `data/episode-*.sqlite3`；
   - **删除**：发现录错时可立刻丢弃当前 episode，不影响已保存的其它演示。
4. **回放检查**：可在界面回放列表使用进度条与方向键逐帧核对三路画面、关节曲线与同步时间差（默认容差 ±35 ms）。

---

## 三、入训前批量质检（必跑）

录制完一批数据后，在采集机环境中执行一键质检（口径与 `policies/openpi/scripts/prepare_data.py` 一致，检查 SQLite 完整性、JPEG 可解码性、同步偏差、局部掉帧与关节/夹爪有限值）：

```bash
.venv/bin/python tools/collect/check_episodes.py
# 指定自定义数据目录
.venv/bin/python tools/collect/check_episodes.py --source /path/to/episodes
```

---

## 四、其他采集与回放 CLI 工具

均位于 `tools/collect/`：
- `tools/collect/replay_bimanual.py` / `replay_single_arm.py`：双臂/单臂轨迹回放；
- `tools/collect/teleop_bimanual.py` / `teleop_single_arm.py`：软件转发主从遥操作；
- `tools/collect/collect_openpi_intervention_bimanual.py`：带人工接管的闭环数据收集；
- `tools/collect/convert_to_lerobot_v3.py`：可选 LeRobot v3 格式转换。
