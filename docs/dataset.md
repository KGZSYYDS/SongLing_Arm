# 数据格式与统一物理契约规范

本规范是采集、训练（π0.5 / ACT / 新策略）与实机部署三端共用的**唯一数据与物理单位事实来源**。

---

## 一、14 维状态与动作向量顺序

所有策略服务端与客户端一律遵守同一 14 维排列与物理单位：

| 索引 | 含义 | 物理单位 |
| --- | --- | --- |
| `0..5` | 左臂 J1 – J6 关节角 | **弧度（rad）** |
| `6` | 左夹爪开口宽度 | **米（m）**（`0` = 闭合，`~0.062–0.070 m` = 张开） |
| `7..12` | 右臂 J1 – J6 关节角 | **弧度（rad）** |
| `13` | 右夹爪开口宽度 | **米（m）** |

- 原始 SQLite 采集记录以 `degree`（关节）与 `mm`（夹爪）保存，数据准备脚本统一换算为 `rad` 与 `m`；
- 保留真实夹爪反馈测量值（如零点微负值），不做静默截断，禁用 Aloha 关节翻转与连杆公式；
- 实机控制端必须将 `--gripper-unit meter` 与服务端 metadata `gripper_unit: "meter"` 严格对齐。

---

## 二、三路相机标准视角

| 规范视角名（`piperx_toolkit` 内部） | OpenPI / ALOHA / ACT 服务端键名 | 原始采集分辨率 |
| --- | --- | --- |
| `front` | `cam_high`（OpenPI 内部映射 `base_0_rgb`） | `640×480` RGB uint8 @ 30 FPS |
| `left_wrist` | `cam_left_wrist`（`left_wrist_0_rgb`） | `640×480` RGB uint8 @ 30 FPS |
| `right_wrist` | `cam_right_wrist`（`right_wrist_0_rgb`） | `640×480` RGB uint8 @ 30 FPS |

> **图像预处理差异保留在各策略客户端内部**：OpenPI (π0.5) 使用 `224×224` 等比缩放补边；ACT 使用 OpenCV `INTER_AREA` 缩放到 `320×240` CHW RGB。

---

## 三、SQLite 数据与动作监督定义

- 每条演示对应单个 `data/episode-*.sqlite3` 文件，包含元数据、时间戳、配对状态、三路 RGB JPEG、双从臂实际反馈（`feedback`）及可选主臂目标（`targets`）。合成结构示例见 [../examples/dataset-format/README.md](../examples/dataset-format/README.md)。
- **动作监督语义**（同一数据集严禁混用不同标签定义）：
  - `future_feedback`（当前主线默认）：`action[t] = feedback[t+1]`，即下一帧双臂绝对关节/夹爪位置（动作块末尾重复末帧，绝不跨 episode）；
  - `targets`（可选）：仅当全批演示均完整采集到主臂控制目标且通过覆盖率校验时启用，需单独重算归一化统计。

---

## 四、WebSocket 推理服务端严格握手契约

统一 Linux 实机预检（`piperx_toolkit/deploy/preflight.py` 与 Robonix `VlaRunManager`）要求策略服务端在 WebSocket 建连握手时返回以下 **6 项必需 metadata**，缺失或任一不匹配即拒绝使能机械臂（注：Partner A 的 Windows 独立脚本 `deploy/windows/live_inference_act.py` 沿用其自身子集校验 `model_type`/`action_horizon`/`joint_unit`/`gripper_unit`/`image_size`）：

```json
{
  "gripper_unit": "meter",
  "joint_unit": "radian",
  "action_dim": 14,
  "action_mode": "absolute_joint",
  "observation_format": "aloha",
  "action_horizon": 50
}
```
