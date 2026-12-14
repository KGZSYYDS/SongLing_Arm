#!/usr/bin/env python3
"""Robonix Skill 入口：将双臂 PiPER VLA 封装为标准异步 MCP Skill。

零修改 Robonix 系统内核，通过包私有契约暴露：
- robonix/skill/piper_vla/run
- robonix/skill/piper_vla/run/status
- robonix/skill/piper_vla/run/cancel
"""

from __future__ import annotations

import logging
import sys

from robonix_api import Err, Ok, Skill

from .runner import VlaRunManager, VlaSkillConfig, check_tcp_endpoint

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    stream=sys.stderr,
)
log = logging.getLogger("piper_vla.driver")

skill = Skill(
    id="piper_vla",
    namespace="robonix/skill/piper_vla",
)

# codegen 生成的 MCP 请求/响应 dataclass（位于 <pkg>/rbnx-build/codegen/robonix_mcp_types/）
from piper_vla_mcp import (  # noqa: E402
    CancelVla_Request,
    CancelVla_Response,
    GetVlaStatus_Request,
    GetVlaStatus_Response,
    RunVla_Request,
    RunVla_Response,
)

_config: VlaSkillConfig | None = None
_manager: VlaRunManager | None = None


@skill.on_init
def on_init(cfg: dict) -> Ok | Err:
    """REGISTERED -> INACTIVE：只解析与校验部署配置，不占用硬件资源。"""
    global _config
    try:
        _config = VlaSkillConfig.from_dict(cfg)
    except Exception as exc:  # noqa: BLE001
        return Err(f"invalid piper_vla config: {exc}")
    log.info(
        "[piper_vla] initialized: policy_mode=%s (%s:%d) backend=%s camera=%s allow_execute=%s",
        _config.policy_mode,
        _config.policy_host,
        _config.policy_port,
        _config.backend,
        _config.camera_backend,
        _config.allow_execute,
    )
    return Ok()


@skill.on_activate
def on_activate() -> Ok | Err:
    """INACTIVE -> ACTIVE：由 Executor 在首次调用时自动触发。"""
    global _manager
    if _config is None:
        return Err("piper_vla not initialized")
    if _config.policy_mode == "openpi":
        ok, msg = check_tcp_endpoint(_config.policy_host, _config.policy_port, timeout_s=3.0)
        if not ok:
            return Err(msg)
        log.info("[piper_vla] %s", msg)
    _manager = VlaRunManager(_config)
    log.info("[piper_vla] activated")
    return Ok()


@skill.on_deactivate
def on_deactivate() -> Ok:
    """ACTIVE -> INACTIVE：取消活跃 rollout 并等待机械臂安全停机。"""
    global _manager
    if _manager is not None:
        _manager.cancel(reason="skill deactivated")
        _manager.wait_idle(timeout_s=5.0)
        _manager = None
    log.info("[piper_vla] deactivated")
    return Ok()


@skill.on_shutdown
def on_shutdown() -> Ok:
    """任意状态 -> TERMINATED：退出前确保后台控制线程停止。"""
    global _manager
    if _manager is not None:
        _manager.cancel(reason="skill shutdown")
        _manager.wait_idle(timeout_s=5.0)
        _manager = None
    log.info("[piper_vla] shutdown complete")
    return Ok()


@skill.mcp("robonix/skill/piper_vla/run")
def run_vla(req: RunVla_Request) -> RunVla_Response:
    """Run the dual-arm AgileX Piper VLA manipulation policy asynchronously.

    Pass a natural-language instruction in `prompt`. Returns immediately with
    `accepted` and `run_id`; Executor tracks completion via `run/status` and
    propagates cancellation via `run/cancel`.
    """
    if _manager is None:
        return RunVla_Response(accepted=False, run_id="", detail="piper_vla skill is not active")
    accepted, run_id, detail = _manager.start_run(
        prompt=req.prompt,
        max_steps=int(req.max_steps),
        timeout_s=float(req.timeout_s),
        execute=bool(req.execute),
    )
    return RunVla_Response(accepted=accepted, run_id=run_id, detail=detail)


@skill.mcp("robonix/skill/piper_vla/run/status")
def get_vla_status(req: GetVlaStatus_Request) -> GetVlaStatus_Response:
    """Query the current execution state for a Piper VLA rollout."""
    if _manager is None:
        return GetVlaStatus_Response(known=False, state="FAILED", detail="piper_vla skill is not active")
    known, state, detail = _manager.get_status(req.run_id)
    return GetVlaStatus_Response(known=known, state=state, detail=detail)


@skill.mcp("robonix/skill/piper_vla/run/cancel")
def cancel_vla(req: CancelVla_Request) -> CancelVla_Response:
    """Cancel an active Piper VLA rollout and stop arm actuation cleanly."""
    if _manager is None:
        return CancelVla_Response(accepted=False, detail="piper_vla skill is not active")
    accepted, detail = _manager.cancel(req.run_id, reason="executor cancel")
    return CancelVla_Response(accepted=accepted, detail=detail)


if __name__ == "__main__":
    skill.run()
