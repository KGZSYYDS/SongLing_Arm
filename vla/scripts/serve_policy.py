#!/usr/bin/env python3
"""启动 PiPER OpenPI π0.5 WebSocket 推理服务端（兼容云端 GPU 与 Jetson Thor 本地部署）。"""
from __future__ import annotations

import argparse
import logging
import os
from pathlib import Path
import socket
import sys
import threading

ROOT = Path(__file__).resolve().parents[1]
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "packages/openpi-client/src")]
os.environ.setdefault("OPENPI_DATA_HOME", str(ROOT / ".cache/openpi"))
os.environ.setdefault("JAX_COMPILATION_CACHE_DIR", str(ROOT / ".cache/jax"))


def _stop_on_disconnect():
    # The Windows launcher owns this process through the SSH stdin pipe.
    sys.stdin.buffer.read()
    os._exit(0)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="启动 PiPER OpenPI WebSocket 策略推理服务端。",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--config",
        default="pi05_piper_lora",
        help="训练配置名（如 pi05_piper_lora 或 pi05_piper_full）。",
    )
    parser.add_argument(
        "--checkpoint",
        required=True,
        help="训练产出的 checkpoint 步数目录（包含 params/ 与 assets/，例如 checkpoints/pi05_piper_lora/tape_lora_run1/29999）。",
    )
    parser.add_argument("--host", default="127.0.0.1", help="监听地址（SSH 隧道转发用 127.0.0.1，局域网直连用 0.0.0.0）。")
    parser.add_argument("--port", type=int, default=8000, help="监听端口。")
    parser.add_argument(
        "--default-prompt",
        default=None,
        help="当客户端未传 prompt 时使用的默认任务指令。",
    )
    parser.add_argument(
        "--record",
        action="store_true",
        help="开启 PolicyRecorder 将推理观测与输出记录到 policy_records 目录。",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO, force=True)
    managed = os.environ.get("PIPER_MANAGED_SSH") == "1"
    if managed:
        threading.Thread(target=_stop_on_disconnect, daemon=True).start()
        os.environ["JAX_PLATFORMS"] = "cuda"
        with socket.socket() as probe:
            probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            probe.bind((args.host, args.port))

    checkpoint_dir = Path(args.checkpoint).expanduser().resolve()
    if not (checkpoint_dir / "params").exists():
        raise FileNotFoundError(f"Checkpoint 目录下未找到 params/: {checkpoint_dir}")

    from openpi.policies import policy as _policy
    from openpi.policies import policy_config as _policy_config
    from openpi.serving import websocket_policy_server
    from openpi.training import config as _config

    train_config = _config.get_config(args.config)
    logging.info("Loading policy config=%s checkpoint=%s", args.config, checkpoint_dir)
    policy = _policy_config.create_trained_policy(
        train_config,
        checkpoint_dir,
        default_prompt=args.default_prompt,
    )
    metadata = {
        **(policy.metadata or {}),
        "config": args.config,
        "checkpoint": str(checkpoint_dir),
        "joint_unit": "radian",
        "gripper_unit": "meter",
        "action_horizon": int(train_config.model.action_horizon),
    }
    if managed:
        import jax
        metadata["device"] = jax.devices()[0].platform
        if metadata["device"] != "gpu":
            raise RuntimeError("IML GPU unavailable")

    if args.record:
        policy = _policy.PolicyRecorder(policy, str(ROOT / "policy_records"))

    hostname = socket.gethostname()
    logging.info("Serving PiPER policy on ws://%s:%d (host=%s)", args.host, args.port, hostname)
    server = websocket_policy_server.WebsocketPolicyServer(
        policy=policy,
        host=args.host,
        port=args.port,
        metadata=metadata,
    )
    server.serve_forever()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
