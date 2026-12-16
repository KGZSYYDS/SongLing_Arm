"""Calibrate upstream PACE on the actual PiPER 30 Hz training demonstrations."""
from dataclasses import asdict
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/'.work/live-inference-deps')]
import numpy as np
from piperx_toolkit.deploy._vendor.pace import PaceConfig
from piperx_toolkit.deploy._vendor.pace.calibration import calibrate


def main():
    source=ROOT/'policies/openpi/data/piper_20261202'
    manifest=json.loads((source/'manifest.json').read_text(encoding='utf-8'))
    config=PaceConfig(fps=manifest['fps'], min_distance=6, smoothing_window=7, polynomial_order=3)
    def episodes():
        for episode in manifest['episodes']:
            with np.load(source/episode['arrays']) as data:
                yield data['state']
    result=calibrate(episodes(),config=config)
    result.update(fps=manifest['fps'],pace_config=asdict(config),
                  dataset='piper_20261202',episode_count=len(manifest['episodes']),
                  source='https://github.com/niejunnan25/PACE',
                  commit='5d0f4a92415f8899963cba7f0f929f1b9c5f75db')
    output=ROOT/'policies/openpi/assets/pi05_piper_lora_30k/waypoint_execution.json'
    output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
