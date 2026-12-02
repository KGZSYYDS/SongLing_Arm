# 松灵 PiPER 机械臂接口与主从同构阅读手册

本项目的目标是用一台臂示教，让另一台臂稳定复现抓取动作，再用 D435 记录图像、从臂实际状态和控制目标。当前先完成 [CURRENT.md](CURRENT.md) 的第 1 步。两台臂的铭牌型号、固件和末端附件需要现场填写。本手册把松灵的标准 PiPER 双臂示例和本项目的电脑转发代码分别讲解。

## 阅读顺序

1. [什么叫同构](#1-什么叫同构) 和 [CAN 怎么通信](#2-can-怎么通信) 解释要验证什么、为什么要看到两类报文。
2. [官方原生主从](#3-官方原生主从) 有官方接线图、ArmRobotUA 界面和现场顺序，适合先读。
3. [CAN 报文与 SDK 接口](#4-can-报文与-sdk-接口) 解释每个接口的方向、作用和单位。
4. [Windows 实机验证与故障定位](#5-windows-实机验证与故障定位) 对应手头的单臂脚本和双臂验收。
5. [电脑转发与关节映射](#6-电脑转发与关节映射) 和 [同构通过后怎么采集](#7-同构通过后怎么采集) 说明 ToolKit 在什么时候用得上。

## 1. 什么叫同构

这里的「同构」指**关节空间的一一对应**。把手拖动的臂记为主臂，把执行动作的臂记为从臂。先确认主臂 J1 对应从臂 J1，依此到 J6，再单独验证夹爪。J1–J6 是六个旋转关节，编号从底座往末端排。夹爪是独立执行器。在 ToolKit 的数组里它占第七维。

| 要核对的项目 | 现场怎么看 |
| --- | --- |
| 关节顺序 | 主臂只动 J6 时，从臂应主要改变 J6 的关节角。J6 上安装的夹爪会随腕部移动，夹爪开口值应维持原指令。 |
| 正负方向 | 以各自机械臂的底座和关节坐标作为基准，分别记录正向和反向的读数变化。两台臂面对面摆放时，从相机画面看可能向相反方向移动。 |
| 零位和偏差 | 把两台臂分别摆到同一个机械参考姿态，记录反馈角。再换一个参考姿态，检查差值是否固定。固件零位、映射偏差和总线 ID 偏移各有独立含义。 |
| 可用范围 | 读取从臂当前限位，给工作区留余量。桌面、底座、线缆和夹爪长度也会约束能使用的姿态。 |
| 夹爪 | 分别测开、半开、合三个位置，确认跟随方向、实际行程和读数单位。示教器行程和从臂夹爪行程可以不同。 |

两台臂的关节角一致时，两个末端在各自底座下的姿态应符合对应关系。相对桌面或 D435 的位置还取决于底座安装和相机外参。当前阶段先验证关节坐标和抓取工作区，底座到相机的坐标变换属于之后的视觉标定。

## 2. CAN 怎么通信

### 从硬件到 Python

```text
机械臂控制器
   │ CAN_H / CAN_L
USB-CAN 适配器
   │ USB
电脑上的 SocketCAN 或 gs_usb
   │ python-can
piper_sdk 解码和封装报文
   ├─ Windows 单臂调试脚本
   └─ data-collecting 遥操作、采集和回放
```

- **CAN 总线**是一条让控制器收发报文的通信线路。项目单臂脚本使用 **1 Mbit/s**。设置角色和确认型号时，还要按对应手册核对线束、引脚和终端电阻配置。
- **CAN ID**标明一组数据的用途。`0x` 是十六进制前缀。六轴实际角度被分到三个 ID，每个报文携带两个有符号关节角。CAN ID 里的偏移用于分组和区分设备，关节角的零位差另行记录。
- **USB-CAN 后端**决定程序怎样找到适配器。Linux 的 SocketCAN 常用 `can0`、`can1`。本项目 Windows 脚本使用 candleLight 兼容的 `gs_usb`，用 `--index` 选择适配器。Windows 的索引和 Linux 的接口名来自不同系统。每次换插口或重插适配器后，先用读数确认选中了哪台臂。
- **SDK 版本、固件版本和协议版本分别确认。** 工作区 SDK 版本为 `0.7.0a1`。实测当前接上的机械臂固件为 `S-V1.9-1`，项目入口使用 `C_PiperInterface_V3`。另一台臂的版本要单独查询。松灵要求固件 `1.8-8` 及以上使用 V3。

[官方 SDK 中文入口](<piper_sdk/README(ZH).MD>) · [V3 接口](piper_sdk/assets/V3/INTERFACE_V3.MD) · [V3 报文变更](piper_sdk/assets/V3/CHANGELOG-V3.MD) · [松灵产品手册入口](https://global.agilex.ai/pages/agilex-robotics-document-center)

### 项目里两个 Piper 文件夹

| 目录 | 建议从哪开始看 |
| --- | --- |
| `piper_sdk/` | `assets/` 有厂家说明和示例图。`piper_sdk/interface/` 提供 Python API。`piper_sdk/hardware_port/` 打开 CAN 通道。`piper_sdk/protocol/` 编解码，`piper_sdk/piper_msgs/` 定义报文类和 ID。阅读示例从 `piper_sdk/demo/V3/` 开始。 |
| `data-collecting/` | 根目录的 `data_collect.py` 启动 Windows 采集与回放。`scripts/` 还保留工具包原有的遥操作和录制脚本，`piperx_toolkit/env/piper_arm.py` 调用 SDK 并做单位换算，`teleop/` 算从臂目标，`collect/` 和 `convert/` 组织训练数据，`deploy/` 调用模型执行。 |

当前 `songling` 环境对松灵 SDK 和 ToolKit 都使用可编辑安装，运行时直接加载工作区源码。要确认 Python 实际从哪里加载，在 `songling` 环境执行下面这条命令。

```powershell
python -c "import piper_sdk, piperx_toolkit; print(piper_sdk.__file__); print(piperx_toolkit.__file__)"
```

## 3. 官方原生主从

原生主从由主臂固件产生关节和夹爪目标，从臂固件接收并执行。先用这条路径核对匹配型号的关节与夹爪。工程上的「主臂」是人手操作的那台，固件角色则由联动配置决定。两台独立调试时都可以先设成可读反馈的 `0xFC`，联动时再分角色。

### 图 1　官方双臂接线示意

![松灵官方双臂接线图。上方主臂和下方从臂分别接电源，两台臂的 CAN_H 和 CAN_L 接入同一条 CAN 总线，USB-CAN 模块接电脑。](piper_sdk/assets/pictures/wire_connection.PNG)

图里红、黑线分别是供电正、负极。黄、蓝线是图示线束的 CAN_H、CAN_L。按实际线束和对应型号手册核验定义后断电接线。标准 PiPER 双臂 SDK 示例使用一条共享 CAN 总线，一只 USB-CAN 适配器可以在电脑端观察总线。**PiPER-X 产品手册 `3.2 给出的是两台臂各自通过 USB-CAN 接同一台电脑的说明。** 以铭牌对应手册确认现场拓扑。该章节没有给出标准 PiPER 示例的共享总线上电流程，接线和上电按适用手册执行。

[官方双臂 SDK 原文](piper_sdk/assets/double_piper.MD) · [标准 PiPER 用户手册](https://cdn.shopify.com/s/files/1/0551/0630/6141/files/PIPER_Product_User_Manual_EN_1.pdf?v=1794214904) · [PiPER-X 手册 `3.2](https://cdn.shopify.com/s/files/1/0551/0630/6141/files/PIPER_X_USER_MANUAL.pdf?v=1791861496#page=26)

### 图 2　ArmRobotUA 官方联动设置界面

![松灵官方 ArmRobotUA 主从设置界面。先进入联动控制，从下拉框选主臂或从臂，核对三个偏移值，再点击确认。](piper_sdk/assets/pictures/host_computer_set_ms.png)

1. **分开配置。** 每次只连接要配置的那台臂。打开 ArmRobotUA 的「联动控制」，示教端选「主臂」，执行端选「从臂」。
2. **看清三个偏移。** 标准 PiPER 的官方一主一从示例三个值都是 `0x00`。若设备用在多臂网络里，先记录现有配置，并按对应拓扑核对再改。
3. **点击确认后按适用手册上电验证。** 对上图的标准 PiPER 共享总线示例，两台配置完成后断电接线，先上电从臂，再上电主臂，等几秒。联动前在同一个安全参考位附近匹配两臂姿态，留出可运动空间。
4. **检查总线和跟随。** 电脑观察到主臂的控制帧、从臂的反馈帧后，再按第 5 节做逐轴验证。标准 PiPER 原生示例用高跟随，单臂点动里的 5% 速度对这条原生链路不起作用。

| 界面概念 | SDK 参数 | 用途 |
| --- | --- | --- |
| 主臂／从臂 | `linkage_config` | `0xFA` 是示教输入臂，`0xFC` 是运动输出臂。 |
| 反馈指令偏移值 | `feedback_offset` | 使反馈 ID 从 `0x2Ax` 移到 `0x2Bx` 或 `0x2Cx`。单臂脚本当前只认默认反馈 ID。 |
| 控制指令偏移值 | `ctrl_offset` | 配置控制指令的 ID 组，默认 `0x15x`，可按文档偏移到 `0x16x` 或 `0x17x`。 |
| 地址偏移值 | `linkage_offset` | 配置联动发送到目标臂的控制 ID 组。 |

图形界面的对应接口是 `MasterSlaveConfig(linkage_config, feedback_offset, ctrl_offset, linkage_offset)`，CAN ID 为 `0x470`。把源码中的 `MasterSlaveConfig(0xFA, 0, 0, 0)` 和 `MasterSlaveConfig(0xFC, 0, 0, 0)` 读成「分别把这条通道接的设备配置为主臂、从臂」。执行端同一时刻只接受一套运动指令来源。需要改用电脑主动控制从臂时，先停止原生联动，断电隔开主臂的控制链路，再按厂家流程切回电脑控制。

[官方联动说明与示例图来源](https://github.com/agilexrobotics/piper_sdk/blob/master/assets/double_piper.MD) · [角色和偏移的 SDK 实现](piper_sdk/piper_sdk/interface/piper_interface_v2.py)

## 4. CAN 报文与 SDK 接口

### 先记住这张表

以下为默认 CAN ID。`Get...` 从 SDK 的接收缓存读取，`Ctrl`、`Config` 和查询类的发送方法会向总线发报文。

| 默认 CAN ID | 内容和方向 | 读取或发送的方法 |
| --- | --- | --- |
| `0x151` | 控制源、运动方式和速度等设置。原生联动由主臂发。 | `GetArmCtrlCode151()` 观测，`MotionCtrl_2(...)` 发送 |
| `0x155 / 0x156 / 0x157` | 目标角度，依次是 J1/J2、J3/J4、J5/J6。 | `GetArmJointCtrl().joint_ctrl` 读到目标，`JointCtrl(...)` 由电脑发六轴目标 |
| `0x159` | 夹爪目标、力矩值和控制状态。 | `GetArmGripperCtrl()` 或 V3 的 `GetArmGripperCtrl_V3()` 观测，`GripperCtrl(...)` 或 `GripperCtrl_V3(...)` 发送 |
| `0x2A1` | 机械臂状态反馈，包括模式、运动状态和错误信息。 | `GetArmStatus()` |
| `0x2A2 / 0x2A3 / 0x2A4` | 末端位置与姿态反馈。当前逐轴同构以六轴关节角为主。 | `GetArmEndPoseMsgs()` |
| `0x2A5 / 0x2A6 / 0x2A7` | 实际角度，依次是 J1/J2、J3/J4、J5/J6。 | `GetArmJointMsgs().joint_state` |
| `0x2A8` | 夹爪实际反馈。 | `GetArmGripperMsgs()` 或 V3 的 `GetArmGripperMsgs_V3()` |
| `0x470 / 0x471` | 角色和偏移配置／电机使能配置。 | `MasterSlaveConfig(...)`／`EnableArm(...)`、`DisableArm(...)`，用 `GetArmEnableStatus()` 查六轴反馈 |
| `0x472 / 0x473` | 查询关节角度和速度限位时的请求／反馈。 | `SearchMotorMaxAngleSpdAccLimit(...)`／`GetCurrentMotorAngleLimitMaxVel()`，也可在 ArmRobotUA 里查看 |

在原生主臂模式，`GetArmJointMsgs()` 读不到主臂普通关节反馈是预期现象。此时 `GetArmJointCtrl()` 给出主臂发往从臂的目标。要回答「从臂到底动到了哪里」，要看 `GetArmJointMsgs()` 和 `GetArmGripperMsgs()` 的从臂反馈。在共享总线上，上面两组 ID 可以同时出现。两台都用 `0xFC` 且反馈 ID 相同的时候，如果又接在同一条总线上，电脑无法单凭这些 ID 判断反馈来自哪台，应使用分开的 CAN 通道或正确配置地址方案。

SDK 的关节对象会把三帧合并成六轴，任一分组更新都能刷新这个对象的时间戳。**六个字段都有数值，或者整组时间戳在变，仍需检查三个分组是否都持续到达。** 起步验证看每个 ID 的最近接收时间，采集时还要记录接收时间和掉帧。Windows 单臂脚本的 `last_seen` 就是按 ID 记录的。它允许读取的本地规则是三组反馈都须在最近 0.5 秒内到达。闭环跟随的超时条件应按实际控制周期另外确定。

[官方 V3 CAN ID 定义](piper_sdk/piper_sdk/piper_msgs/msg_v3/can_id.py) · [官方 V3 主臂目标读取示例](piper_sdk/piper_sdk/demo/V3/piper_read_joint_ctrl.py) · [官方 V3 从臂反馈读取示例](piper_sdk/piper_sdk/demo/V3/piper_read_joint_state.py)

### 关节角、夹爪和速度的单位

| 数据 | 在 SDK 里怎么读 | 例子 |
| --- | --- | --- |
| 关节角 | 原始整数单位是 `0.001°`，读数除以 `1000` 得度。换成弧度再乘 `π/180`。 | `5000 → 5° ≈ 0.0873 rad`。`-1500 → -1.5°`。 |
| 夹爪宽度 | 原始整数单位是 `0.001 mm`，也就是 `µm`。普通宽度接口的 `grippers_angle` 表示行程。 | `50000 → 50 mm`。 |
| V3 夹爪角度 | V3 专用接口有宽度和角度两种模式。先读 `mode`，再解释 `grippers_val`。角度模式的单位是 `0.001°`。 | 同一个整数 `50000` 在角度模式表示 `50°`。 |
| 夹爪力矩 | 单位是 `0.001 N·m`。 | `1000 → 1 N·m`。这是单位演算，实机按夹爪型号、工况和现场设置取值。 |
| ToolKit 的夹爪值 | 第七维是 `0–1`，当前约定 `0` 全开、`1` 全合。默认原始开位 `70000`、合位 `0`。 | 若实测端点和默认值一致，`35000 → 0.5`。换夹爪后先核对开合端点。 |

`JointCtrl(q1, q2, q3, q4, q5, q6)` 接受六个**绝对目标角**。例如主动控制时只想让 J6 增加 `0.5°`，应先读从臂的六轴当前值，在第六个原始值上加 `500`，其他五个目标保留为当前值。官方示例里的零角度是绝对目标，实机逐轴点动用这个仓库的 `jog`，它从当前反馈构造目标。夹爪位置由 `GripperCtrl` 单独发送，普通宽度接口的 `set_zero=0x00` 表示本次不写零位。

[夹爪和 MOVE 模式的 V3 说明](piper_sdk/assets/V3/INTERFACE_V3.MD) · [ToolKit 单位转换](data-collecting/piperx_toolkit/env/units.py)

### 区分角色、运动模式和使能

- **角色配置**决定这台臂作为示教端发目标，还是作为执行端输出反馈。由 `MasterSlaveConfig` 设置。
- **运动模式**决定如何解释目标。电脑主动控制时，`MotionCtrl_2(ctrl_mode=0x01, move_mode=0x01, move_spd_rate_ctrl=5, is_mit_mode=0x00)` 表示 CAN 指令控制、MOVE J 关节模式、5% 速度、位置速度控制。`MOVE P/L/C` 是点位、直线、圆弧控制，可留到末端轨迹阶段阅读。
- **高跟随**在官方双臂示例里用 `is_mit_mode=0xAD`，该模式下速度百分比无效。V3 文档还用这个字段表示 MIT 开关。关节目标跟随看 `MOVE J` 的例子，逐电机 MIT 力矩和增益控制对应 `MOVE M`，编码为 `0x06`。
- **使能**决定电机是否可以执行目标。发送 `EnableArm(7)` 后，查看六个实际使能反馈。`DisableArm(7)` 会释放保持力，臂可能下落。`DisconnectPort()` 或关闭 USB 通信只结束软件连接。厂家对从原生联动切回位置速度控制给了重置流程，SDK 的 `ResetPiper()` 说明也明确写到重置会释放保持力。按设备手册在确保机械臂有适当支撑的状态下切换。

[松灵主从与切回位置速度模式说明](piper_sdk/assets/double_piper.MD) · [V3 运动模式](piper_sdk/assets/V3/INTERFACE_V3.MD)

## 5. Windows 实机验证与故障定位

### A. 分别验证两台臂

1. 记录两台铭牌型号、固件、夹爪或示教器型号、适配器编号和底座安装方向。把底座固定好，清空运动区域，确认现场可用的急停方式。
2. 一次接一台臂。使用 Python 时关闭占用同一个适配器的 ArmRobotUA。从项目根目录先跑 V3 只读检测。

   ```powershell
   conda activate songling
   python .\windows-can-test\songling_control.py
   ```

3. 查固件或点动时，在适用的命令末尾加 `--control`。脚本启动仍只接收。用 `status` 检查三组关节帧，用 `firmware` 发固件查询，得到的是机械臂固件版本。
4. 先确认从臂处在可动且远离限位的姿态。用 `enable` 时脚本读取当前六轴角并将其设为起始目标，然后使能。只有六轴均报告使能后才做点动。`jog 6 0.5` 和 `jog 6 -0.5` 的含义分别是从**各次当前反馈**向正、反方向走半度。其他轴同理，工具使用 5% 并限制单步最多 1°。遇到错误先停并查反馈。
5. 用 ArmRobotUA 的「关节设置」查看设备限位，在「夹爪控制」确认开合与反馈。先退出占用同一适配器的 Python。记录两台臂在相同机械参考位的反馈，按第 1 节核对。保留厂家零位，确实需要重新标定时走对应型号流程。

Windows 脚本用 `CreateCanBus(..., bustype="gs_usb")` 打开 CAN，再调用 `ParseCANFrame()` 解码。SDK 的 `ConnectPort()` 默认还会走初始化查询，官方用 `can0` 的演示一般针对 Linux SocketCAN。阅读示例时可以对照真实的 Windows 入口。

[本项目 Windows 单臂脚本](windows-can-test/songling_control.py) · [SDK 的连接与初始化实现](piper_sdk/piper_sdk/interface/piper_interface_v2.py)

### B. 按第 3 节配置后做原生联动

1. 先验证启动是否平稳。主臂静止在参考位时，从臂应稳定在对应姿态附近。发现启动跳动，立即停止联动，核对起点差、控制来源和方向。
2. 从 J1 到 J6 分别做正向、反向和回位，每次只做小幅动作，观察从臂对应轴及其他轴的变化。先空载张合夹爪，再组合两个关节。
3. 空载走一遍抓取动线「接近 → 闭爪 → 抬起 → 移动 → 张爪 → 退出」。覆盖之后要采集的工作区，检查线缆、底座和桌面间隙。动作能够重复、无跳动、反向、干涉和限位报警，再开始少量试录。
4. 能读到目标和实际反馈时，把同一时刻的六轴误差记成 `目标角 − 实际角`。分开记录静止偏差、移动期间最大偏差和可见延迟。夹爪用毫米或统一的归一化行程单独记录。验收阈值根据目标物尺寸、抓取余量和实测重复性确定。

**本项目当前的观测入口。** 单臂脚本的 `Received CAN IDs` 能列出收到的帧及数量。读标准 PiPER 共享总线上的原生联动时，可以先用它确认 `0x155–0x157` 和 `0x2A5–0x2A7` 两组 ID 都出现。现有命令行只打印从臂的实际关节角。要同时看主臂目标，可以在现有接收循环之后，通过同一个 SDK 实例读取下面这些对象。手动检查三组帧已经到齐且持续更新后再打印，三组目标和三组反馈分别查时间。该示例只演示如何从接收缓存取值。

```python
def joint_degrees(joint_data):
    return [getattr(joint_data, f"joint_{i}") / 1000 for i in range(1, 7)]

# piper 是已经接收并解析了 CAN 帧的 SDK 实例
leader_target_deg = joint_degrees(piper.GetArmJointCtrl().joint_ctrl)
follower_actual_deg = joint_degrees(piper.GetArmJointMsgs().joint_state)
print("主臂目标（度）", leader_target_deg)
print("从臂反馈（度）", follower_actual_deg)
```

| 现象 | 先检查什么 |
| --- | --- |
| USB-CAN 已识别，收不到 CAN 帧 | 单台是否上电，适配器索引、H/L 接线、终端配置是否正确，同一个 USB 适配器是否已被另一程序占用。 |
| 主臂有 `0x155–0x157`，脚本说没有完整反馈 | 已处于原生主臂角色。读控制目标用 `GetArmJointCtrl()`。单独读取本体实际状态时，按手册切回输出角色。 |
| 三组关节反馈只出现一两组 | 观察三个 ID 的接收间隔，检查布线、接收过滤和反馈 ID 偏移。确认都更新再使用六轴值。 |
| 主臂在发目标，从臂不动 | 看从臂 `0x2A1`、实际使能反馈和限位状态。检查联动角色、目标 ID 与接线拓扑是否匹配。 |
| 从臂会跟随，静止后总有固定偏差 | 用两组机械参考姿态核对安装方向和零位。电脑映射时用测得的偏移补偿。 |
| 单轴反向或动错关节 | 对照关节编号与底座坐标复核；先停止整段动作，再逐轴定位。 |
| 六轴同构正常，夹爪闭合方向、行程或数值不符 | 先查是否为宽度／角度模式，核对示教器行程、夹爪型号和实际开合端点。 |
| 从臂跳动、抖动或突然追得很快 | 立即用现场急停流程停止。查两臂初始姿态差、是否有两个指令源、是否误用了高跟随，以及每组反馈是否新鲜。 |

可直接抄用的验收记录如下。方向、偏差和限位都以现场为准。

| 关节/夹爪 | 主臂变化 | 从臂实际变化 | 回位偏差 | 限位或开合范围 | 结果 |
| --- | --- | --- | --- | --- | --- |
| J1 |  |  |  |  |  |
| J2 |  |  |  |  |  |
| J3 |  |  |  |  |  |
| J4 |  |  |  |  |  |
| J5 |  |  |  |  |  |
| J6 |  |  |  |  |  |
| 夹爪 |  |  |  |  |  |

## 6. 电脑转发与关节映射

ToolKit 的方案是让两台臂都保留 `0xFC` 运动输出角色，各接独立 CAN 通道。软件里仍把人手拖动的那台叫主臂。电脑只读它的关节反馈，执行臂接收电脑算出的目标。这个方案允许在电脑端处理映射、单步变化、平滑和采集。原生主臂用 `0xFA`，读的是控制帧，两条路径需要分别配置。

```text
主臂实际反馈 → 轴方向与零位映射 → 限制每次目标变化 → 从臂目标
                                            ↑
                                      从臂实际反馈
```

源码里的默认关节顺序是 J1–J6 加夹爪，前六维用弧度。对每个同序关节，映射可以写成：

```text
从臂目标角 = s × 主臂角 + b
b = 从臂参考角 − s × 主臂参考角
```

先用正反小幅运动求方向 `s`，同方向取 `+1`，反方向取 `-1`。再用两台臂处于相同机械参考姿态时的数据求 `b`，并用第二个姿态复核。例如某轴主臂参考值为 `0.20 rad`，从臂为 `0.30 rad`，方向相同，则 `b=0.10 rad`。主臂到 `0.25 rad` 时，映射结果是 `0.35 rad`。ToolKit 的 `--joint-signs` 和 `--joint-offsets` 正好对应这两个量。当前实现按数组位置对应，不提供轴序重排参数。夹爪行程先归一化再映射。

### 按这个顺序读源码

1. `teleop_single_arm.py` 的 `make_pair()` 组装两台设备配置，`run()` 做初始误差检查和循环。默认不带 `--execute` 时不会发送运动目标。**该脚本默认仍会发送运动角色配置**，因为 `--set-motion-output-role` 默认为真。读数前要理解 `--no-set-motion-output-role` 的作用。
2. `leader_follower.py` 的 `JointMapping.apply()` 做符号和偏移，`limit_joint_step()` 对前六轴按从臂当前反馈限制单步变化，`lowpass()` 平滑。`max_err` 是前六轴中「映射目标与从臂反馈」的最大绝对差，单位弧度，夹爪要单独看。
3. `piper_arm.py` 的 `read_state()` 从 SDK 缓存提取数据，`send_joint_target()` 把弧度还原成 SDK 的整数发送。当前实机后端用 `C_PiperInterface_V3`，走 Linux SocketCAN。Windows 实机单臂调试用 `songling_control.py` 的 `gs_usb` 后端。
4. 实机联动前，还需验证两路反馈的新鲜度、从臂的机械和软件限位、夹爪首帧位置、掉线停止策略和起步姿态。当前 ToolKit 的单步限幅主要针对六轴。第七维直接使用裁剪到 `0–1` 的夹爪目标，启动误差检查也只比较六轴。SDK 软件关节限位默认开关为关闭，单步限幅只限制一次目标变化。首次验证使用接近的起点、明确的控制模式与现场限位。`--no-high-follow` 切到对应的普通位置速度设置，此时再结合 `--speed-ratio` 和单步限幅检查运动。

想先理解脚本的输出，可以在已安装 ToolKit 的环境运行这个模拟示例。它使用两套模拟设备。

```powershell
python .\data-collecting\scripts\teleop_single_arm.py --leader-backend mock --follower-backend mock --max-steps 5 --print-every 1
```

输出中 `leader` 是主臂状态，`follower` 是从臂状态，`command` 是限步与平滑后算出的待发目标。数组前六位为弧度，第七位为夹爪值。先理解这三个量，再对照 `StepResult.target_joint_pos` 看映射之后、限步之前的目标。

[遥操作入口](data-collecting/scripts/teleop_single_arm.py) · [关节映射与跟随循环](data-collecting/piperx_toolkit/teleop/leader_follower.py) · [单臂 SDK 封装](data-collecting/piperx_toolkit/env/piper_arm.py) · [ToolKit README](data-collecting/README.md)

## 7. 同构通过后怎么采集

先把一次抓取演示想成「同一时间线上一组图像、实际状态和动作」。每个采样时刻至少需要下面几类数据。

| 数据 | 从哪里取 |
| --- | --- |
| 从臂实际关节和夹爪 | 从臂反馈 `0x2A5–0x2A8`，保存六轴角和实际夹爪值。 |
| 发给从臂的动作 | 原生联动记录总线上的主臂关节和夹爪控制帧。电脑转发记录实际下发的 `command_joint_pos`。有需要可额外保留映射后的 `target_joint_pos`。 |
| RGB、原始深度 | D435 的颜色帧和原始深度帧。对齐像素坐标和配对采集时刻是两项检查。保存深度比例以及对齐状态，采集时记录图像与机械臂数据的时间戳来源。 |

现有 ToolKit 的单臂主从采集脚本已经把从臂状态写入 `joint_pos`，把准备下发的 `command_joint_pos` 写入 `action`。它的 RealSense 相机后端目前采集的是 RGB。项目里的 D435 预览可以同时显示两路流，深度窗口显示的是着色后的画面，原始深度保存和 RGB 对齐还要在采集阶段验证。后续录制时按项目要求使用统一时间基准或建立时钟映射，先通过短演示核对时间差、掉帧和画面位置。

[单臂采集脚本](data-collecting/scripts/collect_leader_follower_single_arm.py) · [ToolKit 相机后端](data-collecting/piperx_toolkit/env/cameras.py) · [D435 预览实现](librealsense/tools/realsense-preview/preview.py)
