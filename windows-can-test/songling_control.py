"""Windows candleLight connection and manual joint testing for Piper V3."""
from __future__ import annotations

import argparse
from collections import Counter
import math
import time

import libusb_package
from gs_usb.gs_usb import GsUsb
from piper_sdk import C_PiperInterface_V3


class Connection:
    def __init__(self, index=0):
        if libusb_package.get_libusb1_backend() is None:
            raise RuntimeError("libusb backend unavailable")
        devices = GsUsb.scan()
        if not 0 <= index < len(devices):
            raise RuntimeError(f"USB-CAN not found (devices={len(devices)}). Reconnect candleLight USB.")
        self.arm = C_PiperInterface_V3(f"songling_{index}", judge_flag=False, can_auto_init=False)
        self.ids = Counter()
        self.last_seen = {}
        # CreateCanBus opens the transport only. Do not call PiperInit/ConnectPort:
        # ConnectPort defaults to sending configuration queries on connection.
        self.arm.CreateCanBus(index, bustype="gs_usb", expected_bitrate=1_000_000, judge_flag=False)
        self.transport = self.arm.GetCanBus()
        if self.transport.recv_bus is None:
            raise RuntimeError("Cannot open USB-CAN. Close other CAN applications and retry.")

    def receive(self, seconds=1.0):
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            msg = self.transport.recv_bus.recv(timeout=min(0.02, max(0, end-time.monotonic())))
            if msg is not None and not (msg.is_error_frame or msg.is_remote_frame or msg.is_extended_id):
                self.ids[msg.arbitration_id] += 1
                self.last_seen[msg.arbitration_id] = time.monotonic()
                self.arm.ParseCANFrame(msg)

    def joints(self):
        self.receive(0.15)
        if any(time.monotonic()-self.last_seen.get(i, -math.inf) > 0.5 for i in (0x2A5, 0x2A6, 0x2A7)):
            raise RuntimeError("No fresh complete joint feedback; motion refused.")
        state = self.arm.GetArmJointMsgs().joint_state
        return [getattr(state, f"joint_{i}") for i in range(1, 7)]

    def status(self):
        self.receive(0.5)
        print("Received CAN IDs:", {hex(k): v for k, v in sorted(self.ids.items())})
        try:
            print("Joint degrees:", [round(v/1000, 3) for v in self.joints()])
        except RuntimeError as exc:
            print(exc)
        if time.monotonic() - self.last_seen.get(0x2A1, -math.inf) < 1:
            print(self.arm.GetArmStatus())
        else:
            print("No fresh arm status frame received; SDK default values are not real feedback.")

    def jog(self, joint, degrees):
        if not 1 <= joint <= 6 or not math.isfinite(degrees) or not 0 < abs(degrees) <= 1:
            raise ValueError("Use joint 1..6 and a nonzero step of at most 1 degree.")
        if not all(self.arm.GetArmEnableStatus()):
            raise RuntimeError("All six motors must report enabled before jogging.")
        targets = self.joints()
        targets[joint-1] += round(degrees*1000)
        self.arm.MotionCtrl_2(ctrl_mode=0x01, move_mode=0x01, move_spd_rate_ctrl=5)
        self.arm.JointCtrl(*targets)
        self.receive(0.5)
        print("Command sent. Actual degrees:", [round(v/1000, 3) for v in self.joints()])

    def close(self):
        self.transport.Close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", type=int, default=0)
    parser.add_argument("--protocol", choices=["v3"], help=argparse.SUPPRESS)
    parser.add_argument("--control", action="store_true", help="Open manual command prompt (default: receive only)")
    args = parser.parse_args()
    connection = None
    try:
        connection = Connection(args.index)
        print("Connected at 1 Mbps using Piper V3. Receiving only; no enable or motion sent.")
        connection.receive(2)
        connection.status()
        if not args.control:
            return 0 if all(i in connection.last_seen for i in (0x2A5, 0x2A6, 0x2A7)) else 2
        print("Commands: status | firmware | enable | disable | jog <joint 1..6> <degrees -1..1> | quit")
        print("Disable releases motor holding force. Support the arm before disabling.")
        print("Closing this program closes USB only; it does not disable the arm.")
        while True:
            command = input("songling> ").strip().lower().split()
            try:
                if not command:
                    continue
                if command == ["quit"]:
                    break
                if command == ["status"]:
                    connection.status()
                elif command == ["firmware"]:
                    connection.arm.SearchPiperFirmwareVersion()
                    connection.receive(1)
                    print(connection.arm.GetPiperFirmwareVersion())
                elif command == ["enable"]:
                    targets = connection.joints()
                    # Set the current measured position as target before enabling.
                    connection.arm.MotionCtrl_2(ctrl_mode=0x01, move_mode=0x01, move_spd_rate_ctrl=5)
                    connection.arm.JointCtrl(*targets)
                    connection.arm.EnableArm(7)
                    connection.receive(1)
                    print("Motor enabled feedback:", connection.arm.GetArmEnableStatus())
                elif command == ["disable"]:
                    connection.arm.DisableArm(7)
                    connection.receive(0.5)
                    print("Motor enabled feedback:", connection.arm.GetArmEnableStatus())
                elif len(command) == 3 and command[0] == "jog":
                    connection.jog(int(command[1]), float(command[2]))
                else:
                    print("Unknown command. Use status, firmware, enable, disable, jog, quit.")
            except (ValueError, RuntimeError) as exc:
                print("Command refused:", exc)
    except (Exception, KeyboardInterrupt) as exc:
        print(f"Connection/test ended: {exc}")
        return 1
    finally:
        if connection is not None:
            connection.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
