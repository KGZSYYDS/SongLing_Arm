# 新策略接入模板（例如 RUA / WAM / Diffusion Policy）

本目录是向 `SongLing_Arm` 与 `Robonix_Integrated` 接入新端到端策略模型（System 1）的标准模板。**接入新模型无需改动 Linux/Windows 硬件驱动、安全预检、平滑插值或 Robonix Skill 契约。**

## 4 步接入新策略（以 `rua` 为例）

1. **复制模板目录**：
   ```bash
   cp -r policies/_template policies/rua
   ```
   在 `policies/rua/` 内按需补齐：
   - `training/`：你的数据转换与训练脚本（使用独立的 Python 虚拟环境，与控制环境 `.venv-ctrl` 隔离）；
   - `serving/serve_policy.py`：加载训练好的权重，通过 WebSocket + `msgpack_numpy` 暴露推理服务，**握手 metadata 必须包含全部 6 个严格安全校验字段**：
     - `gripper_unit`: `"meter"`
     - `joint_unit`: `"radian"`
     - `action_dim`: `14`
     - `action_mode`: `"absolute_joint"`
     - `observation_format`: `"aloha"`（或自定义并同步到 `client.py`）
     - `action_horizon`: 如 `50`
   - `client.py`：实现观测打包（将标准 `front`/`left_wrist`/`right_wrist` RGB 图像与 14 维弧度/米状态转为模型输入）与动作块出队。

2. **在主仓注册 PolicyClient**：
   在 `Robonix_Integrated/plugins/vla/vla_skill/policies/` 新增 `rua.py` 并在 `__init__.py` 与 `config.py`（`VALID_POLICY_MODES`）注册 `"rua"`。

3. **在顶层角色 YAML 切换策略（零改硬件代码）**：
   ```yaml
   skill_config:
     vla:
       runtime: linux          # 或 windows / mock
       policy_mode: rua        # 只需改这一行和端口！
       policy_host: 127.0.0.1
       policy_port: 8003
       allow_execute: false
   ```

4. **跑通离线矩阵验证**：
   用 `runtime: mock` + `policy_mode: rua` 连你的回环服务端，验证 metadata 契约、图像形状与 14 维有限动作输出后，再按标准安全门禁（Dry-run → 低速实机）上真机。
