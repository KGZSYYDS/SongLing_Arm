"""WebSocket inference service compatible with openpi-client; no robot control."""
import argparse
import logging
from pathlib import Path
import threading
import time

from piper_inference import CHECKPOINT, CONFIG, ORDER, load_observation, load_policy, validate_observation
import numpy as np
from openpi_client import msgpack_numpy
from websockets.exceptions import ConnectionClosed
from websockets.sync.server import serve


def make_handler(policy, metadata, default_prompt):
    lock = threading.Lock()

    def handler(connection):
        connection.send(msgpack_numpy.packb(metadata))
        try:
            for message in connection:
                try:
                    if not isinstance(message, bytes):
                        raise ValueError('Send a binary openpi-client msgpack observation')
                    obs = validate_observation(msgpack_numpy.unpackb(message), default_prompt)
                    start = time.perf_counter()
                    with lock:
                        result = policy.infer(obs)
                    actions = np.asarray(result['actions'])
                    if actions.shape != (50, 14) or not np.isfinite(actions).all():
                        raise RuntimeError('Policy returned invalid actions')
                    result['server_timing'] = {'total_ms': (time.perf_counter()-start)*1000}
                    connection.send(msgpack_numpy.packb(result))
                except (KeyError, TypeError, ValueError) as exc:
                    connection.send(f'Invalid observation: {exc}')
                except Exception:
                    logging.exception('Policy inference failed')
                    connection.send('Policy inference failed; inspect the server log')
        except ConnectionClosed:
            pass
    return handler


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, default=CHECKPOINT)
    parser.add_argument('--host', default='0.0.0.0')
    parser.add_argument('--port', type=int, default=8001)
    parser.add_argument('--num-steps', type=int, default=10, help='Denoising steps per prediction, unrelated to training steps')
    parser.add_argument('--default-prompt', default='把盘子放入栏中')
    parser.add_argument('--warmup-episode', type=Path)
    args = parser.parse_args()
    if args.num_steps < 1:
        parser.error('--num-steps must be positive')
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')
    import jax
    logging.info('JAX devices: %s', jax.devices())
    if not any(d.platform == 'gpu' for d in jax.devices()):
        raise RuntimeError('No JAX GPU available; select the server training environment')
    policy = load_policy(args.checkpoint, args.num_steps)
    if args.warmup_episode:
        result = policy.infer(load_observation(episode=args.warmup_episode, prompt=args.default_prompt))
        if np.asarray(result['actions']).shape != (50, 14) or not np.isfinite(result['actions']).all():
            raise RuntimeError('Warmup failed')
        logging.info('Warmup passed')
    metadata = dict(config=CONFIG, checkpoint=str(args.checkpoint.resolve()), action_dim=14,
                    action_horizon=50, state_order=ORDER, joint_unit='radian', gripper_unit='meter',
                    action_type='absolute_joint_position', denoising_steps=args.num_steps)
    with serve(make_handler(policy, metadata, args.default_prompt), args.host, args.port,
               compression=None, max_size=16*1024*1024) as server:
        logging.info('READY ws://%s:%d', args.host, args.port)
        server.serve_forever()


if __name__ == '__main__':
    main()
