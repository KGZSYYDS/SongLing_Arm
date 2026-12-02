## 启动 PiPER 调试台

在项目根目录的终端运行：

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

## π0.5 训练

训练框架、数据检查、预训练权重和云端入口见 [vla/README.md](vla/README.md)。当前两个 SQLite episode 使用通用指令，仅用于数据格式和训练链路冒烟测试。

## 从 GitHub 获取后需要补充的内容

仓库提供调试、采集、SDK 和训练源码，复用各目录原有许可证；不包含本机旧仓库的 Git 历史。真实数据、预训练权重、训练输出、环境、缓存和二进制工具已通过根目录 `.gitignore` 排除。本地报告记录的是此前验证结果，克隆仓库后仍需使用自己的硬件、数据和环境重新验证。

| 内容 | 准备方式 |
| --- | --- |
| 真实采集数据 `data/` | 用 `python data_collect.py` 自行录制，或自行复制已有的 `episode-*.sqlite3` 文件。 |
| 派生训练数据 `vla/data/` | 在 `vla/configs/tasks.json` 填写自己录制的 episode 与任务描述，再运行 `vla/scripts/prepare_data.py`；它会生成训练数组和引用原始 SQLite 的清单。 |
| π0.5 权重和 tokenizer `vla/pretrained/` | 按 [训练说明](vla/README.md) 配置环境后运行 `python vla/scripts/fetch_pretrained.py` 下载。 |
| Python 环境和硬件驱动 | 安装 `windows-can-test/songling-requirements-lock.txt` 中的采集依赖，并在所用 Python 环境安装 `pyrealsense2`；另行准备 USB-CAN 驱动和 RealSense 运行环境。训练依赖见 `vla/pyproject.toml`。入口中的本机 `D:/conda/envs/songling/` 仅在存在时使用，否则使用当前 Python。 |
| 本机设备映射和参数 | 在程序中选择并核对自己的相机、USB-CAN、机械臂 ID 和零位；`.work/` 中的本机配置不会上传。 |
| 可选参考工程和厂家工具 | `APXinf-robo/`、`robonix/`、`librealsense/` 源码副本及 `ArmRobotUA.exe` 未上传。当前采集可使用环境中安装的 `pyrealsense2`；厂家调试工具请自行获取。 |

数据格式见 [examples/dataset-format](examples/dataset-format/README.md)。示例仅含合成 JSON 和 SQL 表结构，总大小小于 1 MB，不含真实录制画面，也不能用于训练。
