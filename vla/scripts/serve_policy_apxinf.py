#!/usr/bin/env python3
"""基于 RLinf/APXinf-robo 的 PiPER π0.5 高性能 WebSocket 推理服务端（适配 Jetson AGX Thor BF16/FP8）。"""
from __future__ import annotations

import argparse
import logging
from pathlib import Path
import socket
import sys
from typing import Any

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

PIPER_IMAGE_KEYS = (
    "images/cam_high",
    "images/cam_left_wrist",
    "images/cam_right_wrist",
)


class _DefaultPromptPolicy:
    """在客户端未传 prompt（或传空串）时注入默认任务指令，同时透传底层 APXinf Policy 契约。"""

    def __init__(self, inner: Any, default_prompt: str | None) -> None:
        self._inner = inner
        self._default_prompt = default_prompt
        self.metadata = dict(getattr(inner, "metadata", {}))

    def infer(self, observation: dict[str, Any]) -> dict[str, Any]:
        if self._default_prompt and not observation.get("prompt"):
            observation = {**observation, "prompt": self._default_prompt}
        return self._inner.infer(observation)

    def close(self) -> None:
        close = getattr(self._inner, "close", None)
        if callable(close):
            close()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="启动基于 APXinf-robo 的 PiPER π0.5 OpenPI 兼容 WebSocket 推理服务端。",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--model-dir",
        required=True,
        type=Path,
        help="由 export_apxinf_safetensors.py 导出的模型目录（含 model.safetensors、config.json、norm_stats.json、paligemma_tokenizer.model）。",
    )
    parser.add_argument(
        "--precision",
        default="bf16",
        choices=["bf16", "fp8", "int8", "auto"],
        help="APXinf 推理精度（Thor 上推荐使用 bf16 或 fp8）。",
    )
    parser.add_argument("--device", default="cuda:0", help="推理设备。")
    parser.add_argument("--host", default="0.0.0.0", help="监听地址（纯机载用 127.0.0.1，局域网共享用 0.0.0.0）。")
    parser.add_argument("--port", type=int, default=8000, help="监听端口。")
    parser.add_argument(
        "--default-prompt",
        default=None,
        help="当客户端未传 prompt 时使用的默认任务指令。",
    )
    parser.add_argument("--seed", type=int, default=None, help="可选固定随机种子（用于复现实验）。")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", force=True)

    model_dir = args.model_dir.expanduser().resolve()
    if not (model_dir / "model.safetensors").is_file():
        raise FileNotFoundError(f"模型目录下未找到 model.safetensors: {model_dir}")

    from apxinf import AutoPolicy
    from apxinf.serving import WebsocketPolicyServer

    variant_map = {
        "bf16": "bf16",
        "fp8": "fp8_static",
        "int8": "int8_dynamic",
        "auto": "auto",
    }
    model_variant = variant_map[args.precision]

    load_kwargs: dict[str, Any] = {
        "device": args.device,
        "model_variant": model_variant,
        "image_keys": PIPER_IMAGE_KEYS,
        "state_key": "state",
        "prompt_key": "prompt",
        "action_dim": 14,
        "discrete_state": True,
        "norm_dtype": "float64",
        "metadata": {
            "engine": "apxinf",
            "precision": args.precision,
            "model_variant": model_variant,
            "config": "pi05_piper_lora",
            "checkpoint": str(model_dir),
            "joint_unit": "radian",
            "gripper_unit": "meter",
            "action_horizon": 50,
        },
    }
    if args.seed is not None:
        load_kwargs["seed"] = args.seed

    logging.info("Loading APXinf PiPER policy from %s (precision=%s)...", model_dir, args.precision)
    raw_policy = AutoPolicy.from_pretrained(model_dir, **load_kwargs)
    policy = _DefaultPromptPolicy(raw_policy, args.default_prompt)

    hostname = socket.gethostname()
    logging.info(
        "Serving APXinf PiPER policy on ws://%s:%d (host=%s, precision=%s)",
        args.host,
        args.port,
        hostname,
        args.precision,
    )
    server = WebsocketPolicyServer(policy, args.host, args.port, metadata=policy.metadata)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        logging.info("Shutting down APXinf PiPER policy server.")
    finally:
        policy.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
