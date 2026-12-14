#!/usr/bin/env python3
"""基于 RLinf/APXinf-robo 的 PiPER π0.5 高性能 WebSocket 推理服务端（适配 Jetson AGX Thor BF16/FP8）。"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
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


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _validate_quantile_entry(stats: dict[str, Any], key: str, expected_dim: int) -> None:
    entry = stats.get(key)
    if not isinstance(entry, dict):
        raise ValueError(f"norm_stats.json 缺少 {key!r} 统计项，拒绝以 Identity 归一化启动")
    q01 = entry.get("q01")
    q99 = entry.get("q99")
    if not isinstance(q01, list) or not isinstance(q99, list):
        raise ValueError(f"norm_stats.json 中 {key!r} 缺少 q01/q99 列表")
    if len(q01) != expected_dim or len(q99) != expected_dim:
        raise ValueError(
            f"norm_stats.json 中 {key!r} 维度错误：期望 {expected_dim}，实际 q01={len(q01)}, q99={len(q99)}"
        )
    for idx, (lo, hi) in enumerate(zip(q01, q99)):
        if not (isinstance(lo, (int, float)) and isinstance(hi, (int, float))):
            raise ValueError(f"norm_stats.json 中 {key!r}[{idx}] 存在非数值项")
        lo_f, hi_f = float(lo), float(hi)
        if not (math.isfinite(lo_f) and math.isfinite(hi_f)):
            raise ValueError(f"norm_stats.json 中 {key!r}[{idx}] 存在非有限值: q01={lo_f}, q99={hi_f}")
        if hi_f <= lo_f:
            raise ValueError(f"norm_stats.json 中 {key!r}[{idx}] 区间非法: q01={lo_f} >= q99={hi_f}")


def validate_model_dir(model_dir: Path, *, expected_dim: int = 14) -> tuple[dict[str, Any], Path, Path, dict[str, str]]:
    """启动 APXinf 前强校验导出模型目录：权重、config、norm_stats（14 维有限分位数）与 tokenizer 缺一不可。"""
    weights_path = model_dir / "model.safetensors"
    cfg_path = model_dir / "config.json"
    norm_path = model_dir / "norm_stats.json"
    nested_norm_path = model_dir / "assets" / "piper" / "norm_stats.json"
    tokenizer_path = model_dir / "paligemma_tokenizer.model"

    for label, p in (
        ("model.safetensors", weights_path),
        ("config.json", cfg_path),
        ("norm_stats.json", norm_path),
        ("paligemma_tokenizer.model", tokenizer_path),
    ):
        if not p.is_file() or p.stat().st_size <= 0:
            raise FileNotFoundError(f"模型目录缺少有效文件 {label}: {p}")

    exported_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    source_config = str(exported_cfg.get("source_config") or "").strip()
    if not source_config:
        raise ValueError(f"config.json 缺少有效的 source_config 字段: {cfg_path}")

    norm_bytes = norm_path.read_bytes()
    if nested_norm_path.is_file() and nested_norm_path.read_bytes() != norm_bytes:
        raise ValueError(
            f"检测到根目录 {norm_path} 与 {nested_norm_path} 内容不一致，请检查导出资产归属"
        )
    norm_payload = json.loads(norm_bytes.decode("utf-8"))
    norm_stats = norm_payload.get("norm_stats")
    if not isinstance(norm_stats, dict):
        raise ValueError(f"norm_stats.json 缺少顶层 'norm_stats' 对象: {norm_path}")
    _validate_quantile_entry(norm_stats, "state", expected_dim)
    _validate_quantile_entry(norm_stats, "actions", expected_dim)

    digests = {
        "norm_stats_sha256": hashlib.sha256(norm_bytes).hexdigest()[:16],
        "tokenizer_sha256": _sha256_file(tokenizer_path)[:16],
        "config_sha256": _sha256_file(cfg_path)[:16],
    }
    return exported_cfg, norm_path, tokenizer_path, digests


def validate_loaded_policy_metadata(metadata: dict[str, Any]) -> None:
    """加载完成后硬断言 APXinf 未静默退化为 Identity 归一化。"""
    if metadata.get("state_normalized") is not True:
        raise RuntimeError(
            f"APXinf 策略加载后 state_normalized={metadata.get('state_normalized')!r} != True，拒绝启动！"
        )
    norm_meta = metadata.get("normalization")
    if not isinstance(norm_meta, dict):
        raise RuntimeError(f"APXinf 策略 metadata 缺少 normalization 字段: {metadata}")
    for key in ("state", "action"):
        actual = norm_meta.get(key)
        if actual != "quantile/resolved":
            raise RuntimeError(
                f"APXinf 策略 normalization[{key!r}]={actual!r}（期望 'quantile/resolved'），"
                "可能已退化为 Identity 映射，拒绝启动以防物理动作失控！"
            )


class _DefaultPromptPolicy:
    """在客户端未传 prompt（或传空串）时注入默认任务指令，同时透传底层 APXinf Policy 契约。"""

    def __init__(self, inner: Any, default_prompt: str | None) -> None:
        self._inner = inner
        self._default_prompt = default_prompt
        self.metadata = dict(getattr(inner, "metadata", {}))

    def infer(self, observation: dict[str, Any]) -> dict[str, Any]:
        prompt = observation.get("prompt")
        if self._default_prompt and (prompt is None or not str(prompt).strip()):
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
    parser.add_argument(
        "--host",
        default="127.0.0.1",
        help="监听地址（默认仅监听本机 127.0.0.1；若需局域网跨机访问请显式传 0.0.0.0）。",
    )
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
    exported_cfg, norm_stats_path, tokenizer_path, digests = validate_model_dir(model_dir, expected_dim=14)
    if args.host == "0.0.0.0":
        logging.warning("APXinf WebSocket 服务未内置 API Key 鉴权，当前绑定 0.0.0.0，请确保处于受控局域网。")

    from apxinf import AutoPolicy
    from apxinf.serving import WebsocketPolicyServer

    variant_map = {
        "bf16": "bf16",
        "fp8": "fp8_static",
        "int8": "int8_dynamic",
        "auto": "auto",
    }
    model_variant = variant_map[args.precision]

    source_config = str(exported_cfg["source_config"]).strip()
    raw_horizon = exported_cfg.get("action_horizon")
    if not isinstance(raw_horizon, int) or raw_horizon <= 0:
        raise ValueError(f"config.json 缺少有效的正整数 action_horizon 字段: {raw_horizon!r}")
    expected_horizon = int(raw_horizon)
    has_default_prompt = bool(args.default_prompt and args.default_prompt.strip())

    load_kwargs: dict[str, Any] = {
        "device": args.device,
        "model_variant": model_variant,
        "image_keys": PIPER_IMAGE_KEYS,
        "state_key": "state",
        "prompt_key": "prompt",
        "action_dim": 14,
        "discrete_state": True,
        "norm_dtype": "float64",
        "norm_stats": str(norm_stats_path),
        "tokenizer_path": str(tokenizer_path),
        "metadata": {
            "engine": "apxinf",
            "precision": args.precision,
            "model_variant": model_variant,
            "config": source_config,
            "checkpoint": str(model_dir),
            "joint_unit": "radian",
            "gripper_unit": "meter",
            "action_mode": "absolute_joint",
            "observation_format": "aloha",
            "has_default_prompt": has_default_prompt,
            **digests,
        },
    }
    if args.seed is not None:
        load_kwargs["seed"] = args.seed

    logging.info(
        "Loading APXinf PiPER policy from %s (precision=%s, source_config=%s, norm_sha=%s)...",
        model_dir,
        args.precision,
        source_config,
        digests["norm_stats_sha256"],
    )
    raw_policy = AutoPolicy.from_pretrained(model_dir, **load_kwargs)
    loaded_meta = dict(getattr(raw_policy, "metadata", {}))
    validate_loaded_policy_metadata(loaded_meta)
    actual_horizon = loaded_meta.get("action_horizon")
    if actual_horizon is None:
        raise RuntimeError("APXinf 加载后 metadata 缺少 action_horizon 字段，拒绝启动！")
    if int(actual_horizon) != expected_horizon:
        raise RuntimeError(
            f"APXinf 模型实际 action_horizon={actual_horizon} 与 config.json ({expected_horizon}) 不一致！"
        )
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
