"""Contract/protocol tests with a fake policy; these don't validate trained weights."""
import threading
import unittest

from piper_inference import load_observation, validate_observation
from serve_piper import make_handler
import numpy as np
from openpi_client.websocket_client_policy import WebsocketClientPolicy
from websockets.sync.server import serve


class FakePolicy:
    def infer(self, obs):
        # Echo the physical state into each action to catch dtype/order changes in transport.
        return {'actions': np.tile(obs['state'], (50, 1))}


class InferenceTests(unittest.TestCase):
    def setUp(self):
        self.obs = load_observation()

    def test_real_observation_and_units(self):
        self.assertEqual(self.obs['state'].shape, (14,))
        self.assertEqual(self.obs['state'].dtype, np.float32)
        for image in self.obs['images'].values():
            self.assertEqual(image.shape, (3, 480, 640))
            self.assertEqual(image.dtype, np.uint8)

    def test_invalid_state_and_images(self):
        with self.assertRaises(ValueError):
            validate_observation({**self.obs, 'state': np.zeros(32)})
        with self.assertRaises(ValueError):
            validate_observation({**self.obs, 'state': np.full(14, np.nan)})
        images = dict(self.obs['images'])
        images['cam_high'] = images['cam_high'].transpose(1, 2, 0)
        with self.assertRaises(ValueError):
            validate_observation({**self.obs, 'images': images})

    def test_openpi_client_roundtrip_and_recovery(self):
        metadata = {'action_horizon': 50, 'action_dim': 14}
        with serve(make_handler(FakePolicy(), metadata, 'task'), '127.0.0.1', 0,
                   compression=None, max_size=16*1024*1024) as server:
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            client = None
            try:
                port = server.socket.getsockname()[1]
                client = WebsocketClientPolicy('127.0.0.1', port)
                self.assertEqual(client.get_server_metadata(), metadata)
                with self.assertRaisesRegex(RuntimeError, 'Invalid observation'):
                    client.infer({**self.obs, 'state': np.zeros(3)})
                result = client.infer(self.obs)
                np.testing.assert_array_equal(result['actions'], np.tile(self.obs['state'], (50, 1)))
                self.assertGreater(result['server_timing']['total_ms'], 0)
            finally:
                if client is not None:
                    client._ws.close()
                server.shutdown()
                thread.join(timeout=5)


if __name__ == '__main__':
    unittest.main()
