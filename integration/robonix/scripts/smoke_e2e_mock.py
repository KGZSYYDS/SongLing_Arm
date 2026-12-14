#!/usr/bin/env python3
"""端到端 Mock 验收脚本：真实 Atlas + Executor + Pilot + piper_vla Skill。

无需外部 VLM、无需机械臂上电：
- 本地启动脚本化 OpenAI 兼容 Mock VLM（SSE）驱动真实 robonix-pilot；
- 真实启动 robonix-atlas（含包私有 capabilities/）、robonix-executor、robonix-pilot；
- 真实启动 piper_vla Skill 进程并通过 Driver(CMD_INIT) 置为 INACTIVE；
- 验证完整闭环：Pilot 发现 piper_vla -> 生成 RTDL -> Executor 懒激活 CMD_ACTIVATE
  -> 调 MCP run -> 轮询 run/status -> SUCCEEDED -> Pilot 标记任务 done。
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import socket
import subprocess
import sys
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

INTEGRATION_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = INTEGRATION_DIR.parents[1]
ROBONIX_ROOT = REPO_ROOT / "third_party" / "robonix"
SKILL_ROOT = INTEGRATION_DIR / "skills" / "piper_vla"


def free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def wait_tcp(addr: str, proc: subprocess.Popen, log_path: Path, timeout_s: float = 20.0) -> None:
    host, port_str = addr.rsplit(":", 1)
    port = int(port_str)
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            tail = log_path.read_text(errors="replace")[-3000:] if log_path.exists() else ""
            raise RuntimeError(f"进程提前退出 (rc={proc.returncode}): {log_path}\n{tail}")
        try:
            with socket.create_connection((host, port), timeout=0.15):
                return
        except OSError:
            time.sleep(0.05)
    raise TimeoutError(f"等待监听端口超时: {addr}")


def find_robonix_bin(name: str, bin_dir: Path | None) -> Path:
    candidates = []
    if bin_dir is not None:
        candidates.append(bin_dir / name)
    candidates.extend(
        [
            ROBONIX_ROOT / "target" / "release" / name,
            ROBONIX_ROOT / "target" / "debug" / name,
        ]
    )
    for path in candidates:
        if path.is_file() and os.access(path, os.X_OK):
            return path
    raise FileNotFoundError(
        f"未找到编译好的二进制 {name}（已查找: {[str(c) for c in candidates]}）"
    )


def resolve_proto_gen_dir() -> Path:
    proto_gen = SKILL_ROOT / "rbnx-build" / "codegen" / "proto_gen"
    if (proto_gen / "pilot_pb2.py").is_file() and (proto_gen / "robonix_contracts_pb2_grpc.py").is_file():
        return proto_gen
    raise FileNotFoundError(
        f"未找到 codegen 生成的 Python gRPC stubs：{proto_gen}（请先在 skills/piper_vla 运行 bash scripts/build.sh）"
    )


def init_skill_via_atlas(atlas_addr: str, config: dict) -> None:
    """模拟 Soma/rbnx boot 向刚注册的 piper_vla Skill 发送 Driver(CMD_INIT)，使其停在 INACTIVE。"""
    robonix_api_dir = ROBONIX_ROOT / "pylib" / "robonix-api"
    proto_gen = SKILL_ROOT / "rbnx-build" / "codegen" / "proto_gen"
    for p in (robonix_api_dir, proto_gen):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))

    os.environ["ROBONIX_ATLAS"] = atlas_addr
    import grpc
    import lifecycle_pb2
    import robonix_contracts_pb2_grpc
    from robonix_api import ATLAS

    deadline = time.monotonic() + 20.0
    ch_handle = None
    while time.monotonic() < deadline:
        caps = ATLAS.find_capability(contract_id="robonix/lifecycle/driver", transport="grpc")
        if any(cap.provider_id == "piper_vla" for cap in caps):
            ch_handle = ATLAS.connect_capability(
                consumer_id="smoke_init",
                provider_id="piper_vla",
                contract_id="robonix/lifecycle/driver",
                transport="grpc",
            )
            break
        time.sleep(0.2)
    if ch_handle is None or not ch_handle.endpoint:
        raise TimeoutError("超时：piper_vla 未向 Atlas 注册 robonix/lifecycle/driver")
    driver_ep = ch_handle.endpoint

    try:
        ch = grpc.insecure_channel(driver_ep, options=[("grpc.enable_http_proxy", 0)])
        stub = robonix_contracts_pb2_grpc.RobonixLifecycleDriverStub(ch)
        resp = stub.Driver(
            lifecycle_pb2.Driver_Request(
                command=lifecycle_pb2.Driver_Request.CMD_INIT,
                config_json=json.dumps(config),
            ),
            timeout=15.0,
        )
        ch.close()
    finally:
        ch_handle.close()
    if not resp.ok:
        raise RuntimeError(f"piper_vla CMD_INIT 失败: {getattr(resp, 'detail', resp)}")
    print(f"[smoke] piper_vla CMD_INIT 成功（当前为 INACTIVE，等待 Executor 懒激活）: {getattr(resp, 'detail', '')}")


class ScriptedVlmState:
    def __init__(self, prompt_for_vla: str, max_steps: int, timeout_s: float) -> None:
        self.prompt_for_vla = prompt_for_vla
        self.max_steps = max_steps
        self.timeout_s = timeout_s
        self.calls: list[dict] = []
        self.dispatched = False
        self.saw_capability = False
        self.saw_cap_doc_index = False
        self.saw_forbidden_subcontract = False
        self.executor_leaf_result: dict | None = None


def make_vlm_handler(state: ScriptedVlmState):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            payload = json.dumps(
                {"data": [{"id": "scripted-mock", "context_window": 32768}]}
            ).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def do_POST(self):
            req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            state.calls.append(req)
            messages_text = json.dumps(req.get("messages", []), ensure_ascii=False)

            if "piper_vla.piper_vla_run" in messages_text:
                state.saw_capability = True
            if "`piper_vla` [skill]" in messages_text or "piper_vla [skill]" in messages_text:
                state.saw_cap_doc_index = True
            if "piper_vla.run_status" in messages_text or "piper_vla.run_cancel" in messages_text:
                state.saw_forbidden_subcontract = True

            if not state.dispatched:
                state.dispatched = True
                envelope = {
                    "content": "Calling piper_vla skill to execute manipulation.",
                    "message_updates": [{"message_id": "m1", "parent_task_id": "new"}],
                    "rtdl_parent_task_id": "new",
                    "rtdl_description": "Execute Piper VLA manipulation",
                    "rtdl": {
                        "op": "sequence",
                        "description": "Execute Piper VLA manipulation",
                        "children": [
                            {
                                "op": "do",
                                "description": "Run Piper VLA skill",
                                "cap": "piper_vla.piper_vla_run",
                                "args": {
                                    "prompt": state.prompt_for_vla,
                                    "max_steps": state.max_steps,
                                    "timeout_s": state.timeout_s,
                                    "execute": False,
                                },
                            }
                        ],
                    },
                    "task_updates": [
                        {
                            "task_id": "new",
                            "goal": "Pick up black tape with Piper VLA",
                            "success_criterion": "VLA rollout finishes without error",
                            "status": "in_progress",
                        }
                    ],
                }
            else:
                for msg in req.get("messages", []):
                    content = msg.get("content", "")
                    prefix = "Executor feedback for the current RTDL leaf (not a new user request): "
                    if isinstance(content, str) and content.startswith(prefix):
                        payload = json.loads(content[len(prefix):])
                        state.executor_leaf_result = payload.get("leaf_result")
                envelope = {
                    "content": "Piper VLA rollout finished successfully.",
                    "message_updates": [],
                    "rtdl_parent_task_id": None,
                    "rtdl_description": "",
                    "rtdl": {"op": "sequence", "children": []},
                    "task_updates": [
                        {
                            "task_id": "T1",
                            "goal": "Pick up black tape with Piper VLA",
                            "success_criterion": "VLA rollout finishes without error",
                            "status": "done",
                        }
                    ],
                }

            raw = json.dumps(envelope, ensure_ascii=False, separators=(",", ":"))
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            self.wfile.write(
                (
                    "data: "
                    + json.dumps({"choices": [{"delta": {"content": raw}}]}, ensure_ascii=False)
                    + "\n\n"
                ).encode()
            )
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()

    return Handler


async def run_pilot_task(pilot_addr: str, proto_dir: Path) -> list[dict]:
    if str(proto_dir) not in sys.path:
        sys.path.insert(0, str(proto_dir))
    import grpc
    import pilot_pb2
    import robonix_contracts_pb2_grpc as pilot_contracts
    from google.protobuf.json_format import MessageToDict

    channel = grpc.aio.insecure_channel(pilot_addr, options=[("grpc.enable_http_proxy", 0)])
    await asyncio.wait_for(channel.channel_ready(), 15.0)
    stub = pilot_contracts.RobonixSystemPilotStub(channel)
    events: list[dict] = []
    async for event in stub.SubmitTask(
        pilot_pb2.Task(
            session_id="piper-vla-smoke",
            task_id="m1",
            text="Please pick up the black tape and place it on the plate.",
        ),
        timeout=60.0,
    ):
        d = MessageToDict(event, preserving_proto_field_name=True)
        events.append(d)
    await channel.close()
    return events


def main() -> int:
    parser = argparse.ArgumentParser(description="Robonix Pilot -> Executor -> piper_vla 端到端 Mock 验收")
    parser.add_argument("--policy-mode", default="mock", choices=["mock", "openpi"])
    parser.add_argument("--policy-host", default="127.0.0.1")
    parser.add_argument("--policy-port", type=int, default=8000)
    parser.add_argument("--backend", default="mock", choices=["mock", "sdk"])
    parser.add_argument("--camera-backend", default="mock", choices=["mock", "realsense"])
    parser.add_argument("--left-can", default="")
    parser.add_argument("--right-can", default="")
    parser.add_argument("--desktop-config", default="")
    parser.add_argument("--max-steps", type=int, default=15)
    parser.add_argument("--timeout-s", type=float, default=20.0)
    parser.add_argument("--prompt", default="pick up the black tape and place it on the plate")
    parser.add_argument("--bin-dir", default=None, help="robonix-* 二进制所在目录（默认自动探测 target/release 或 target/debug）")
    args = parser.parse_args()

    bin_dir = Path(args.bin_dir).resolve() if args.bin_dir else None
    atlas_bin = find_robonix_bin("robonix-atlas", bin_dir)
    executor_bin = find_robonix_bin("robonix-executor", bin_dir)
    pilot_bin = find_robonix_bin("robonix-pilot", bin_dir)

    work_dir = Path(tempfile.mkdtemp(prefix="robonix-piper-vla-smoke-"))
    print(f"[smoke] artifacts: {work_dir}")
    proto_dir = resolve_proto_gen_dir()

    vlm_state = ScriptedVlmState(args.prompt, args.max_steps, args.timeout_s)
    vlm_server = ThreadingHTTPServer(("127.0.0.1", 0), make_vlm_handler(vlm_state))
    threading.Thread(target=vlm_server.serve_forever, daemon=True).start()

    atlas_port = free_port()
    executor_port = free_port()
    pilot_port = free_port()
    atlas_addr = f"127.0.0.1:{atlas_port}"
    executor_addr = f"127.0.0.1:{executor_port}"
    pilot_addr = f"127.0.0.1:{pilot_port}"

    base_env = {k: v for k, v in os.environ.items() if "proxy" not in k.lower()} | {
        "ROBONIX_SOURCE_PATH": str(ROBONIX_ROOT),
        "ROBONIX_ATLAS": atlas_addr,
        "ROBONIX_SESSION_DIR": str(work_dir / "sessions"),
        "ROBONIX_PROVIDER_BIND_HOST": "127.0.0.1",
        "ROBONIX_ADVERTISE_HOST": "127.0.0.1",
        "RBNX_INSTANCE_NAME": "piper_vla",
        "SCRIBE_CONSOLE_LEVEL": "info",
        "SCRIBE_FILE_LEVEL": "debug",
        "PIPER_VLA_PYTHON": sys.executable,
        "ROBONIX_API_PATH": str(ROBONIX_ROOT / "pylib" / "robonix-api"),
    }

    procs: list[tuple[str, subprocess.Popen, Path]] = []

    def spawn_proc(name: str, cmd: list[str], cwd: Path) -> subprocess.Popen:
        log_path = work_dir / f"{name}.log"
        log_f = log_path.open("w")
        proc = subprocess.Popen(cmd, cwd=cwd, env=base_env, stdout=log_f, stderr=subprocess.STDOUT)
        procs.append((name, proc, log_path))
        return proc

    try:
        caps_roots = f"{ROBONIX_ROOT / 'capabilities'},{SKILL_ROOT / 'capabilities'}"
        p_atlas = spawn_proc(
            "atlas",
            [str(atlas_bin), "--listen", atlas_addr, "--capabilities", caps_roots],
            work_dir,
        )
        wait_tcp(atlas_addr, p_atlas, work_dir / "atlas.log")
        print(f"[smoke] atlas listening on {atlas_addr}")

        p_exec = spawn_proc(
            "executor",
            [str(executor_bin), "--atlas", atlas_addr, "--listen", executor_addr, "--id", "executor"],
            work_dir,
        )
        wait_tcp(executor_addr, p_exec, work_dir / "executor.log")
        print(f"[smoke] executor listening on {executor_addr}")

        spawn_proc("piper_vla", ["bash", str(SKILL_ROOT / "scripts" / "start.sh")], SKILL_ROOT)
        skill_cfg = {
            "policy_mode": args.policy_mode,
            "policy_host": args.policy_host,
            "policy_port": args.policy_port,
            "backend": args.backend,
            "camera_backend": args.camera_backend,
            "left_can": args.left_can,
            "right_can": args.right_can,
            "desktop_config_path": args.desktop_config,
            "gripper_unit": "meter",
            "hz": 30.0,
            "chunk_size": 50,
            "exec_chunk_size": 15,
            "async_prefetch": True,
            "prefetch_lead_steps": 6,
            "chunk_blend_steps": 4,
            "allow_execute": False,
        }
        init_skill_via_atlas(atlas_addr, skill_cfg)

        p_pilot = spawn_proc(
            "pilot",
            [
                str(pilot_bin),
                "--atlas",
                atlas_addr,
                "--listen",
                pilot_addr,
                "--vlm-upstream",
                f"http://127.0.0.1:{vlm_server.server_port}/v1",
                "--vlm-api-key",
                "local-mock",
                "--vlm-model",
                "scripted-mock",
                "--vlm-context-window-tokens",
                "32768",
            ],
            work_dir,
        )
        wait_tcp(pilot_addr, p_pilot, work_dir / "pilot.log")
        print(f"[smoke] pilot listening on {pilot_addr}")

        events = asyncio.run(run_pilot_task(pilot_addr, proto_dir))
        (work_dir / "events.json").write_text(json.dumps(events, indent=2, ensure_ascii=False))
        (work_dir / "vlm_requests.json").write_text(json.dumps(vlm_state.calls, indent=2, ensure_ascii=False))

        assert vlm_state.saw_capability, "Pilot 未向 VLM 暴露 piper_vla.piper_vla_run"
        assert vlm_state.saw_cap_doc_index, "Pilot 未向 VLM 暴露 piper_vla [skill] CAPABILITY.md 索引"
        assert not vlm_state.saw_forbidden_subcontract, "status/cancel 不应暴露给 LLM (llm_callable=false)"
        assert vlm_state.executor_leaf_result is not None, "未收到 Executor 返回的 leaf_result"
        assert vlm_state.executor_leaf_result.get("success") is True, (
            f"Executor 执行 piper_vla 失败: {vlm_state.executor_leaf_result}"
        )
        leaf_out = json.loads(vlm_state.executor_leaf_result.get("output") or "{}")
        assert leaf_out.get("state") == "SUCCEEDED", f"非 SUCCEEDED 终态: {leaf_out}"

        skill_log = (work_dir / "piper_vla.log").read_text(errors="replace")
        assert "activated" in skill_log, "Executor 未触发 piper_vla 懒激活 CMD_ACTIVATE"

        print(f"[smoke] leaf output: {leaf_out}")
        print(
            f"[smoke] PASS! Pilot -> Executor -> lazy CMD_ACTIVATE -> piper_vla "
            f"(policy_mode={args.policy_mode}, backend={args.backend}, camera={args.camera_backend}) "
            f"-> run/status -> SUCCEEDED 全链路闭环通过!"
        )
        return 0
    finally:
        for _, proc, _ in reversed(procs):
            proc.terminate()
        for _, proc, _ in procs:
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
        vlm_server.shutdown()


if __name__ == "__main__":
    raise SystemExit(main())
