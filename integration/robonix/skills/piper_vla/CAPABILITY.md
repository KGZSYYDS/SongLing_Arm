---
description: Dual-arm AgileX Piper VLA manipulation skill — execute language-conditioned grasping and placement via the local APXinf-robo/OpenPI policy server.
---

# Piper VLA Skill (`robonix/skill/piper_vla`)

Runs the closed-loop Vision-Language-Action (VLA) policy on the dual-arm AgileX Piper workstation (backed by Thor's local APXinf-robo / OpenPI WebSocket inference server).

## Tool

### `run` — `robonix/skill/piper_vla/run`
Starts an asynchronous closed-loop VLA manipulation rollout. Executor automatically polls `robonix/skill/piper_vla/run/status` until a terminal state (`SUCCEEDED`, `FAILED`, `CANCELED`, or `TIMEOUT`) and propagates RTDL cancellation to `robonix/skill/piper_vla/run/cancel`.

- `prompt` (`string`, required): Natural-language manipulation instruction for the VLA policy (for example: `"pick up the black tape and place it on the plate"`).
- `max_steps` (`int32`, optional): Maximum control steps; pass `0` to use the deployment default.
- `timeout_s` (`float64`, optional): Maximum rollout duration in seconds; pass `0.0` to use the deployment default.
- `execute` (`bool`, optional): Request physical arm actuation. Physical motion is only permitted when the deployment configuration explicitly sets `allow_execute: true`; otherwise the skill runs safely in dry-run mode or rejects unpermitted actuation according to deployment policy.

## Usage rules

- Pass a concise, concrete manipulation `prompt` describing the target object and goal.
- Only one VLA rollout can run at a time on the arms; wait for completion before issuing another `run`.
- Never call `status` or `cancel` directly; Executor manages polling and cancellation automatically.
- Completion (`SUCCEEDED`) means the policy rollout finished its step budget without runtime or communication errors; verify physical task success if a verifier or camera observation is available.
