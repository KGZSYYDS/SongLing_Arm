# 硬件接线、主从同构与跨平台 CAN 排错指南

本文档整合原 `READ.md`、Windows 调试台与单臂诊断手册的核心实操规范，作为 **Linux SocketCAN** 与 **Windows candleLight CAN** 的唯一硬件参考。

---

## 一、核心硬件与协议事实

- **SDK 与固件**：全仓统一复用主仓子模块 `modules/piper_sdk`（松灵官方 `0.7.0a1`，含 V2/V3，代码自动查找 `../piper_sdk`；如脱离主仓单独使用可执行 `pip install git+https://github.com/agilexrobotics/piper_sdk.git@0.7.0a1`）。实机固件 `S-V1.9-1` 使用 `C_PiperInterface_V3`（固件 `>= 1.8-8` 推荐 V3）。
- **CAN 波特率**：固定 **1 Mbps（1,000,000 bps）**。
- **默认 CAN ID 分组**：
  - 关节反馈：`0x2A5`（J1/J2）、`0x2A6`（J3/J4）、`0x2A7`（J5/J6）；夹爪反馈：`0x2A8`；状态：`0x2A1`。
  - 偏移 `0x10` 时对应 `0x2B5–0x2B8`。
  - 主从角色配置 `MasterSlaveConfig(linkage_config, feedback_offset, ctrl_offset, linkage_offset)`：`0xFA` = 示教主臂，`0xFC` = 运动从臂。
- **主从同构核对**：首次上电必须先逐轴核对 J1–J6 顺序、正负方向、零位偏差、工作区限位及夹爪开合行程；**切回电脑主动控制从臂前，必须先断开或断电隔离主臂，避免主臂持续抢控总线**。

---

## 二、Linux（Ubuntu / Jetson AGX Thor）SocketCAN 实操

### 1. 拉起 USB-CAN 接口（1 Mbps）

```bash
# 查看所有 CAN 接口及对应 USB 适配器序列号
ip -brief link show type can
for c in /sys/class/net/can*; do
  dev=$(readlink -f "$c/device")
  echo "$(basename "$c") -> $(cat "$dev/../serial" 2>/dev/null || echo unknown)"
done

# 拉起目标接口（将 canX 替换为实际接口名）
sudo ip link set dev canX down || true
sudo ip link set dev canX up type can bitrate 1000000
candump canX | head -n 20
```

> Linux 下 `can0`/`can1`/`can4`/`can5` 接口名在重插 USB 后可能变化；采集与部署均通过 `.work/data-collecting/desktop.json` 中的 **USB 适配器序列号**自动绑定左右从臂，不受接口号漂移影响。

### 2. 常用诊断工具（均位于 `tools/diagnostics/`）

```bash
# 检查环境依赖
.venv/bin/python tools/diagnostics/test_env.py
# 探查双臂 CAN 反馈与模式（只读，不发运动指令）
.venv/bin/python tools/diagnostics/probe_can_arms.py
# 探查三路 RealSense 相机序列号与帧率
.venv/bin/python tools/diagnostics/probe_cameras.py
# 切换运动模式 / 示教模式
.venv/bin/python tools/diagnostics/set_motion_mode.py --help
.venv/bin/python tools/diagnostics/set_teaching_mode.py --help
```

> Thor 实机 CAN 映射示例、常驻 APXinf 服务与丝滑部署命令见 [../../../plugins/vla/README.md](../../../plugins/vla/README.md)。

---

## 三、Windows（Partner A）candleLight USB-CAN 调试

### 1. 环境准备

使用 Python 3.10 的 `songling` Conda 环境（依赖锁定见 [../tools/diagnostics/windows/songling-requirements-lock.txt](../tools/diagnostics/windows/songling-requirements-lock.txt)）：

```bat
conda activate songling
python -m pip install -r tools\diagnostics\windows\songling-requirements-lock.txt
```

> 使用 `gs_usb` / candleLight USB-CAN 时，需关闭 ArmRobotUA 等占用同一适配器的程序，避免总线冲突。

### 2. 图形调试台（PiPER V3）

```bat
python piper_debug.py
```

会话日志自动写入 `.work/piper-debug/logs/`，底层驱动位于 `piperx_toolkit/runtime/windows_candle.py`，界面代码位于 `tools/ui/piper_debug_ui.py`。

### 3. 命令行单臂安全诊断

```bat
# 默认只读接收 CAN 反馈
python tools\diagnostics\windows\songling_control.py
# 进入受限手动控制模式（单步最大 1°，5% 速度，需确认工作区清空）
python tools\diagnostics\windows\songling_control.py --control
```

> 原完整厂家接线图与历史主从同构长文保留在 [archive/READ.md](archive/READ.md)。
