"""ACT adapter: reuse verified capture/CAN/GUI with ACT's exact image transform."""
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "data-collecting/scripts"))
# Import by file name to avoid this adapter shadowing the shared module.
import importlib.util
spec = importlib.util.spec_from_file_location("songling_live_common", ROOT / "data-collecting/scripts/live_inference_windows.py")
common = importlib.util.module_from_spec(spec)
spec.loader.exec_module(common)

import cv2
import numpy as np

IML = ("172.28.150.213", 8003)
LOCAL = ("127.0.0.1", 8004)
CHUNK_SECONDS = 50 / 30


class ACTLiveInference(common.LiveInference):
    automatic = False

    def __init__(self, args):
        self.automatic = args.host is None and args.port is None
        self.cpu_process = None
        if args.host is None:
            args.host = IML[0]
        if args.port is None:
            args.port = IML[1]
        if self.automatic:
            self.server_name = "IML"
            self.response_timeout = CHUNK_SECONDS
            if args.execute:
                from piperx_toolkit.deploy.windows_policy_control import MAX_INFERENCE_LATENCY
                self.max_observation_age = MAX_INFERENCE_LATENCY
        super().__init__(args)

    def connect_model(self):
        try:
            return super().connect_model()
        except ConnectionRefusedError:
            if not self.automatic or (self.args.host, self.args.port) != LOCAL:
                raise
        python = ROOT / "local/act-cpu/Scripts/python.exe"
        log_file = self.args.log_file.with_suffix(".cpu.log")
        with self.lock:
            if self.stop.is_set():
                raise InterruptedError("部署窗口已关闭")
            if self.cpu_process is None or self.cpu_process.poll() is not None:
                self.error = "正在启动本机 CPU 推理服务"
                with log_file.open("ab") as log:
                    self.cpu_process = subprocess.Popen(
                        [str(python), "-B", "-u", "act/serve_act.py", "--device", "cpu"],
                        cwd=ROOT, stdin=subprocess.PIPE, stdout=log, stderr=subprocess.STDOUT,
                        env=dict(os.environ, SONGLING_ACT_MANAGED="1"), creationflags=subprocess.CREATE_NO_WINDOW)
                common.LOG.info("starting_cpu_server pid=%s log=%s", self.cpu_process.pid, log_file)
            process = self.cpu_process
        deadline = time.monotonic() + 60
        while not self.stop.wait(.5):
            if process.poll() is not None or time.monotonic() >= deadline:
                raise RuntimeError(f"本机 CPU 服务未就绪，请检查 {log_file}")
            try:
                return super().connect_model()
            except ConnectionRefusedError:
                continue
        raise InterruptedError("部署窗口已关闭")

    def _stop_cpu(self):
        with self.lock:
            process, self.cpu_process = self.cpu_process, None
        if process is None:
            return
        process.stdin.close()
        try:
            code = process.wait(timeout=3)
            common.LOG.info("cpu_server_exited pid=%s exit=%s", process.pid, code)
        except subprocess.TimeoutExpired:
            common.LOG.warning("cpu_server_exit_pending pid=%s", process.pid)

    def close(self):
        try:
            super().close()
        finally:
            self._stop_cpu()

    def retry_model(self):
        if not self.automatic:
            return super().retry_model()
        if self.control:
            with self.control.gate.lock:
                if self.control.mode == "policy":
                    self.control.reset_trajectory()
                    self.control.observation_not_before = time.time()
        with self.lock:
            self.latest = None
            self.last_result_at = None
        local_failed = (self.args.host, self.args.port) == LOCAL
        self.args.host, self.args.port = IML if local_failed else LOCAL
        self.server_name = "IML" if local_failed else "本机 CPU"
        # The first CPU request can be slow after idle. Never submit its result if stale.
        self.response_timeout = CHUNK_SECONDS if local_failed else 8
        self.error = f"正在切换到{self.server_name}，等待新预测 · {self.error}"
        common.LOG.warning("switch_model endpoint=%s:%d", self.args.host, self.args.port)
        if local_failed:
            self._stop_cpu()
            self.stop.wait(2)

    def validate_server_metadata(self, metadata):
        if metadata.get("model_type") != "act" or metadata.get("action_horizon") != 50:
            raise ValueError("ACT client requires an ACT server with a 50-frame action horizon")
        if metadata.get("joint_unit") != "radian" or metadata.get("gripper_unit") != "meter":
            raise ValueError("ACT server uses incompatible physical units")
        if self.automatic and (
            metadata.get("config") != "act_piper_10k" or metadata.get("checkpoint_step") != 10000
            or metadata.get("action_dim") != 14 or metadata.get("image_size") != [240, 320]
            or metadata.get("camera_names") != list(common.CAMERAS)
            or metadata.get("state_order") != "left_joint_1..6,left_gripper,right_joint_1..6,right_gripper"
            or metadata.get("action_type") != "absolute_joint_position" or metadata.get("fps") != 30
        ):
            raise ValueError("ACT 服务与 10,000 步模型不匹配")
        self.image_height, self.image_width = metadata["image_size"]
        if self.automatic and (self.args.host, self.args.port) == IML:
            self.server_name = {"cuda": "IML GPU", "cpu": "IML CPU"}.get(metadata.get("device"), "IML")

    def read_prediction(self, ws, stamp):
        result = super().read_prediction(ws, stamp)
        if not self.automatic:
            return result
        if result.get("model_type") != "act" or result.get("checkpoint_step") != 10000:
            raise ValueError("ACT 预测来自其他模型")
        self.response_timeout = CHUNK_SECONDS
        if self.control and time.time() - stamp > self.max_observation_age:
            if (self.args.host, self.args.port) == IML:
                raise TimeoutError("IML 返回预测时观测已过期")
            common.LOG.warning("discarding_stale_prediction observation_age_ms=%.1f", (time.time()-stamp)*1000)
            self.error = "观测已过期，等待本机新预测"
            return None
        return result

    def prepare_request(self, observation):
        # Training uses OpenCV INTER_AREA to resize 640x480 -> 320x240 RGB.
        # Resizing here preserves that transform while reducing LAN traffic.
        images = {
            name: np.ascontiguousarray(cv2.resize(
                image.transpose(1, 2, 0), (self.image_width, self.image_height),
                interpolation=cv2.INTER_AREA).transpose(2, 0, 1))
            for name, image in observation["images"].items()}
        return {**observation, "images": images}


def main(argv=None):
    return common.main(argv, runtime_class=ACTLiveInference, defaults={
        "host": None, "port": None, "output": ROOT / ".work/live-act-inference",
        "prompt": "将盘子移动到中央，夹取糖果放入盘子中并移交下一环",
        "policy_label": "ACT", "log_directory": ROOT / "logs/deployment-act",
        "inference_hz": 30., "trajectory_speed_deg_s": 0.0,
        "execution_rows": None,
    })


if __name__ == "__main__":
    main()
