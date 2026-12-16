# 桌面采集数据格式示例

此目录只提供合成数据，用于说明格式，不是实际机械臂演示，不包含 JPEG，不可作为训练数据。整个目录小于 1 MB。

正式录制位于根目录 `data/episode-YYYYMMDD-HHMMSS-xxxxxxxx.sqlite3`。每个文件是独立的 SQLite 数据库，表结构见 [schema.sql](schema.sql)。

- `metadata.value`：整段录制的 JSON 元数据，示例见 [metadata.json](metadata.json)。
- `samples`：每行包含连续帧号 `idx`、秒单位的 `timestamp` 和 JSON 字符串 `value`；该 JSON 的示例见 [sample.json](sample.json)。
- `images`：以 `(camera, seq)` 唯一定位 JPEG 字节；`samples.value.cameras` 中的相机名和 `number` 引用这里的记录。示例目录省略图像字节。

`arms.left/right.axes` 的前六维是角度（度），第七维是夹爪值，其单位由 `gripper_unit` 指定。时间戳单位为秒，`*_delta_ms` 和 `joint_span_ms` 单位为毫秒。`paired`、`missing` 表示图像与反馈的同步是否完整；`targets` 是监听到的主臂目标，可能缺失，不可假定为有效动作标签。

当前训练适配器把关节角转换为弧度、夹爪宽度由毫米转换为米，以后一帧从臂反馈作为动作标签，生成 14 维状态/动作：`左臂六关节、左夹爪、右臂六关节、右夹爪`。JSON 示例中的零值和时间戳均为人为构造。`metadata.mock=true` 用来明确禁止该示例进入真实训练数据准备流程。

权威实现见 `piperx_toolkit/sync_episode.py`、`piperx_toolkit/sync_monitor.py` 和 `policies/openpi/src/openpi/training/piper_sqlite.py`。真实采集不会使用这里的固定时间戳或虚构帧号。
