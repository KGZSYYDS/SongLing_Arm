# songling 环境

环境位置：`D:\conda\envs\songling`，Python 3.10。
该环境直接加载工作区的松灵 SDK 源码和 PiperX-ToolKit。SDK 版本为 `0.7.0a1`，项目调用 `C_PiperInterface_V3`。
如果要恢复环境，从项目根目录运行 `python -m pip install -r windows-can-test/songling-requirements-lock.txt`。两套源码在清单中均采用可编辑安装。

图形调试台从项目根目录运行 `python piper_debug.py`。操作步骤见 [PiPER V3 调试台说明](../ui/README.md)。

## Windows 单臂调试

1. 将 candleLight USB-CAN 接到本机，给机械臂上电。关闭 ArmRobotUA 等占用同一适配器的程序。
2. 在项目根目录运行 `python windows-can-test/songling_control.py`，只接收 CAN 数据，检查完整关节反馈。
3. 加上 `--control` 进入手动命令行。启动时也仅接收。
4. 输入 `status` 查看反馈，`firmware` 查询固件版本。
5. 清空运动区域后输入 `enable`；确认六个电机反馈均为 True，再输入例如 `jog 6 0.5`，令第六关节相对当前反馈位置增加 0.5 度。单步最大 1 度，速度设置为 5%。
6. `disable` 失能后机械臂可能下落，先托稳。`quit` 关闭通信，不改变电机使能状态。

本工具固定使用 V3，已连接机械臂的实测固件为 `S-V1.9-1`。第一次接另一台臂时，先确认它也支持 V3。
进行单臂测试时，只连接目标机械臂。运动前工具会检查完整的近期关节反馈。

## 手动启动

在 Anaconda Prompt 中执行：

```bat
conda activate songling
cd /d C:\Users\yukang\Desktop\多智能体松灵机械臂
python windows-can-test\songling_control.py
python windows-can-test\songling_control.py --control
```

使用虚拟 CAN 总线运行本工具的单元测试。`python -B -m unittest discover -s windows-can-test`
检查 ToolKit 环境：`python PiperX-ToolKit/scripts/test_env.py`。

原仓库的硬件脚本默认使用 Linux SocketCAN；仅安装依赖不能使它们在 Windows 自动运行。
本工具通过 SDK 的 `CreateCanBus` 接入 `gs_usb`。
后续使用 ToolKit 的采集、遥操作脚本，仍需另行接入 Windows 后端或在 Ubuntu 配置。
