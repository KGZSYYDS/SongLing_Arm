"""Restart only this project's Linux inference service, loading models/ weights."""
import os
from pathlib import Path
import signal
import subprocess
import time

PROJECT=Path(__file__).resolve().parents[1]
VLA=PROJECT/'vla'
CHECKPOINT=PROJECT/'models/pi05_piper_lora_30k/piper_20261202_lora_30k_run_20261207/29999'
PID_FILE=VLA/'reports/piper_server.pid'
LOG=VLA/'reports/piper_server.log'


def main():
    for path in (CHECKPOINT/'params/_METADATA',CHECKPOINT/'assets/piper/norm_stats.json',PROJECT/'models/pretrained/paligemma_tokenizer.model'):
        if not path.is_file():raise FileNotFoundError(path)
    if PID_FILE.exists():
        pid=int(PID_FILE.read_text().strip())
        proc=Path('/proc')/str(pid)
        if proc.exists():
            command=(proc/'cmdline').read_bytes().replace(b'\0',b' ').decode()
            if 'scripts/serve_piper.py' not in command or (proc/'cwd').resolve()!=VLA.resolve():
                raise RuntimeError('Recorded PID does not belong to this project inference server')
            os.kill(pid,signal.SIGTERM)
            for _ in range(50):
                if not proc.exists() or (proc/'stat').read_text().split()[2]=='Z':break
                time.sleep(.1)
            else:raise RuntimeError('Old inference server did not stop')
    if LOG.exists():
        LOG.replace(LOG.with_name('piper_server.before_models.log'))
    episode=next(iter(sorted((PROJECT/'songling-arm_datasets-20261202').glob('episode-*.sqlite3'))),None)
    command=[str(VLA/'.venv-infer/bin/python'),'-u','scripts/serve_piper.py','--checkpoint',str(CHECKPOINT),'--port','8001']
    if episode:command.extend(['--warmup-episode',str(episode)])
    with LOG.open('w') as log:
        process=subprocess.Popen(command,cwd=VLA,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    PID_FILE.write_text(str(process.pid)+'\n')
    print(f'STARTED_PID={process.pid}',flush=True)


if __name__=='__main__':main()
