"""Predict a 50x14 action chunk from real RGB/state input; never moves hardware."""
import argparse
from pathlib import Path
import time

from piper_inference import CHECKPOINT, ORDER, ROOT, add_input_args, load_observation, load_policy, resize_observation, save_result
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, default=CHECKPOINT)
    parser.add_argument('--host', help='Use a running WebSocket server instead of loading the model locally')
    parser.add_argument('--port', type=int, default=8001)
    parser.add_argument('--num-steps', type=int, default=10)
    parser.add_argument('--image-size', type=int, choices=[0, 224], default=224, help='Resize before transmission using training preprocessing; 0 sends original images')
    parser.add_argument('--repeats', type=int, default=2, help='First run includes compilation; later runs measure warm inference')
    parser.add_argument('--output', type=Path, default=ROOT/'reports/inference_smoke')
    add_input_args(parser)
    args = parser.parse_args()
    if args.num_steps < 1 or args.repeats < 1:
        parser.error('--num-steps and --repeats must be positive')
    obs = load_observation(episode=args.episode, frame=args.frame, observation=args.observation, prompt=args.prompt)
    if args.image_size:
        obs = resize_observation(obs, args.image_size)
    metadata = {}
    if args.host:
        from openpi_client.websocket_client_policy import WebsocketClientPolicy
        policy = WebsocketClientPolicy(args.host, args.port)
        metadata = policy.get_server_metadata()
    else:
        policy = load_policy(args.checkpoint, args.num_steps)
    times = []
    server_times = []
    chunks = []
    for i in range(args.repeats):
        start = time.perf_counter()
        result = policy.infer(obs)
        actions = np.asarray(result['actions'], dtype=np.float32)
        elapsed = (time.perf_counter()-start)*1000
        if actions.shape != (50, 14) or not np.isfinite(actions).all():
            raise RuntimeError(f'Invalid model actions: {actions.shape}')
        times.append(elapsed)
        server_times.append(result.get('server_timing', {}).get('total_ms'))
        chunks.append(actions)
        print(f'Run {i+1}: actions={actions.shape}, finite=True, wall_ms={elapsed:.1f}', flush=True)
    report = dict(status='passed', mode='websocket' if args.host else 'local',
                  checkpoint=metadata.get('checkpoint', str(args.checkpoint)), host=args.host, port=args.port,
                  frame=args.frame, episode=str(args.episode) if args.episode else 'first episode in dataset' if not args.observation else None,
                  observation=str(args.observation) if args.observation else None, prompt=args.prompt,
                  action_shape=list(actions.shape), wall_ms=times, server_ms=server_times,
                  image_size=args.image_size, image_bytes=sum(im.nbytes for im in obs['images'].values()), state_order=ORDER,
                  joint_unit='radian', gripper_unit='meter', hardware_executed=False,
                  first_action=actions[0].tolist(), action_min=actions.min(0).tolist(), action_max=actions.max(0).tolist())
    save_result(args.output, np.stack(chunks), report)
    print(f'Results saved to {args.output}.json / .npz', flush=True)
    if args.host:
        policy._ws.close()


if __name__ == '__main__':
    main()
