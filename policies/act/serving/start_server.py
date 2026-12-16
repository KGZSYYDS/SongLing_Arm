"""Start/restart this project's ACT service and copy verified inference weights."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import time

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[2]


def _resolve_training_dir() -> Path:
    candidates = (
        HERE.parent / "training",
        PROJECT / "act_training",
        PROJECT.parent / "songling_training_act_30000steps",
    )
    for cand in candidates:
        if (cand / "upstream_act").is_dir():
            return cand
    for cand in candidates:
        if (cand / ".venv").exists():
            return cand
    return PROJECT.parent / "songling_training_act_30000steps"


TRAINING = _resolve_training_dir()


def digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda:f.read(4*1024*1024), b""):
            h.update(block)
    return h.hexdigest()


def main():
    source = TRAINING / "models/act_piper_30k/best.pt"
    target = PROJECT / "models/act_piper_30k/best.pt"
    report_dir = HERE / "reports"
    report_dir.mkdir(exist_ok=True)
    source_hash = digest(source)
    if not target.exists() or digest(target) != source_hash:
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_suffix(".tmp")
        shutil.copy2(source, tmp)
        if digest(tmp) != source_hash:
            raise RuntimeError("ACT checkpoint copy verification failed")
        os.replace(tmp, target)
    legacy_pidfile = PROJECT / "act" / "reports" / "server.pid"
    for pidfile in (report_dir / "server.pid", legacy_pidfile):
        if not pidfile.exists():
            continue
        try:
            pid = int(pidfile.read_text().strip())
        except ValueError:
            if pidfile == legacy_pidfile:
                pidfile.unlink(missing_ok=True)
            continue
        proc = Path(f"/proc/{pid}")
        if proc.exists():
            cmdline = (proc / "cmdline").read_bytes()
            proc_cwd = (proc / "cwd").resolve()
            allowed_cwds = {HERE.resolve(), (PROJECT / "act").resolve()}
            if b"serve_act.py" not in cmdline or proc_cwd not in allowed_cwds:
                raise RuntimeError(f"PID {pid} does not belong to this ACT service")
            os.kill(pid, signal.SIGTERM)
            for _ in range(50):
                if not proc.exists():
                    break
                time.sleep(0.1)
            if proc.exists():
                raise RuntimeError(f"Old ACT service PID {pid} did not exit after SIGTERM; refusing to start duplicate server")
        if pidfile == legacy_pidfile:
            pidfile.unlink(missing_ok=True)
    with open(report_dir / "server.log", "ab", buffering=0) as log:
        process = subprocess.Popen(
            [
                str(TRAINING / ".venv/bin/python"),
                "-u",
                str(HERE / "serve_act.py"),
                "--training-root",
                str(TRAINING),
                "--checkpoint",
                str(target),
            ],
            cwd=HERE,
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    time.sleep(0.3)
    rc = process.poll()
    if rc is not None:
        raise RuntimeError(f"ACT server exited immediately during startup (rc={rc}); check {report_dir / 'server.log'}")
    (report_dir / "server.pid").write_text(str(process.pid) + "\n")
    manifest = {"source":str(source), "checkpoint":str(target), "sha256":source_hash,
                "pid":process.pid, "endpoint":"ws://172.28.150.213:8002"}
    (report_dir/"deployment.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest))


if __name__ == "__main__":
    main()
