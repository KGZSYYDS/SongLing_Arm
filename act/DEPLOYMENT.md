# Check station A from Ubuntu

Run these commands from the integrated repository on `feat/partner-a-windows-deploy`.
The Ubuntu machine needs a route to IML on the private network. The ACT WebSocket
returns predictions only. It does not relay camera streams or control the robot.

```bash
git submodule update --init modules/SongLing_Arm
cd modules/SongLing_Arm
python3 -m venv .venv
.venv/bin/python -m pip install numpy msgpack websockets==15.0.1
.venv/bin/python act/test_server.py --host 172.28.150.213 --port 8003 --synthetic --count 3
```

Check for `passed: true`, `config: act_piper_10k`, `checkpoint_step: 10000`,
`action_shape: [50, 14]` and `robot_commands_sent: 0`. The probe sends zero
arrays and needs no weights, recorded data, CAN interfaces or cameras. Keep
port 8003 explicit. Port 8002 serves a different deployment and 8004 is
loopback on the Windows host. Do not run `deploy_act.py` for this test.
It homes and drives the arms by default.

For a client implementation, connect to `ws://172.28.150.213:8003`, read the
metadata first and use the bundled `openpi_client.msgpack_numpy` codec.
Send `state` as float32[14] with six joint angles in radians and one gripper
opening in meters per arm, left first. The three `images` values are RGB
uint8[3,240,320]. Each response contains 50 absolute actions at 30 Hz in the
same order as the state.

## Station A devices

| Position | RealSense serial | ACT image key | Follower feedback | Leader target | Windows USB port |
| --- | --- | --- | --- | --- | --- |
| Front | 152222073747 | cam_high | | | |
| Left wrist | 948122073564 | cam_left_wrist | B从 0x2A5 | B主 0x155 | 2:1 |
| Right wrist | 242522070231 | cam_right_wrist | A从 0x2B5 | A主 0x165 | 2:2.4 |

[desktop.json](../configs/station_a_windows/desktop.json) and
[aliases.json](../configs/station_a_windows/aliases.json) mirror the
`data-collect.py` mapping. Capture uses follower feedback only. Keep both
target IDs for deployment. On the original Windows station these files go
in `local/device/`. Preserve an existing mapping. If the devices move to
Ubuntu, match each SocketCAN interface by its observed feedback ID before
assigning sides. The Windows USB paths depend on the physical hub layout.
