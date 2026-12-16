"""Repeat a saved observation against the model server without connecting CAN."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [
    str(ROOT / '.work/live-inference-deps'),
    str(ROOT / 'policies/openpi/scripts'),
    str(ROOT / 'policies/openpi/packages/openpi-client/src'),
]

import numpy as np
from piper_inference import resize_observation
from openpi_client import msgpack_numpy
from websockets.sync.client import connect


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--host', default='172.28.150.213')
    parser.add_argument('--port', type=int, default=8001)
    parser.add_argument('--samples', type=int, default=5)
    parser.add_argument('--observation', type=Path, default=ROOT/'.work/live-inference/latest_observation.npz')
    parser.add_argument('--output', type=Path, default=ROOT/'policies/openpi/reports/policy_repeatability.json')
    args = parser.parse_args()
    if args.samples < 2:
        parser.error('At least two samples are required')
    with np.load(args.observation) as saved:
        observation = dict(state=saved['state'], prompt='把盘子放入栏中', images={
            model:saved[camera].transpose(2,0,1) for model,camera in
            zip(('cam_high','cam_left_wrist','cam_right_wrist'),('front','left_wrist','right_wrist'))})
    packed = msgpack_numpy.packb(resize_observation(observation))
    outputs=[];latencies=[]
    with connect(f'ws://{args.host}:{args.port}', compression=None, open_timeout=5, max_size=16*1024*1024) as ws:
        metadata=msgpack_numpy.unpackb(ws.recv(timeout=5))
        for _ in range(args.samples):
            start=time.perf_counter();ws.send(packed)
            response=ws.recv(timeout=15)
            if isinstance(response,str):raise RuntimeError(response)
            outputs.append(np.asarray(msgpack_numpy.unpackb(response)['actions'],dtype=float))
            latencies.append((time.perf_counter()-start)*1000)
    values=np.stack(outputs)
    joint_axes=[*range(6),*range(7,13)]
    comparisons={}
    for row in (0,8,15,29,49):
        differences=[float(np.rad2deg(np.max(np.abs(values[i,row,joint_axes]-values[j,row,joint_axes]))))
                     for i in range(args.samples) for j in range(i)]
        comparisons[row]=dict(max_pairwise_joint_difference_deg=max(differences),
                              median_pairwise_joint_difference_deg=float(np.median(differences)))
    report=dict(observation=str(args.observation),samples=args.samples,can_connected=False,
                checkpoint=metadata.get('checkpoint'),request_ms=latencies,rows=comparisons)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report,indent=2),encoding='utf-8')
    np.savez_compressed(args.output.with_suffix('.npz'),actions=values)
    print(json.dumps(report,indent=2))


if __name__ == '__main__':main()
