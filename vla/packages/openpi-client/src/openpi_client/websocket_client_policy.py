import logging
import time
from typing import Dict, Optional, Tuple

from typing_extensions import override
import websockets.sync.client

from openpi_client import base_policy as _base_policy
from openpi_client import msgpack_numpy


class WebsocketClientPolicy(_base_policy.BasePolicy):
    """Implements the Policy interface by communicating with a server over websocket.

    See WebsocketPolicyServer for a corresponding server implementation.
    """

    def __init__(
        self,
        host: str = "0.0.0.0",
        port: Optional[int] = None,
        api_key: Optional[str] = None,
        *,
        open_timeout: Optional[float] = 10.0,
        recv_timeout: Optional[float] = None,
        connect_timeout_s: Optional[float] = None,
    ) -> None:
        if host.startswith("ws"):
            self._uri = host
        else:
            self._uri = f"ws://{host}"
        if port is not None:
            self._uri += f":{port}"
        self._packer = msgpack_numpy.Packer()
        self._api_key = api_key
        self._open_timeout = open_timeout
        self._recv_timeout = recv_timeout
        self._connect_timeout_s = connect_timeout_s
        self._ws, self._server_metadata = self._wait_for_server()

    def get_server_metadata(self) -> Dict:
        return self._server_metadata

    def _wait_for_server(self) -> Tuple[websockets.sync.client.ClientConnection, Dict]:
        logging.info(f"Waiting for server at {self._uri}...")
        deadline = (
            time.monotonic() + float(self._connect_timeout_s)
            if self._connect_timeout_s is not None and self._connect_timeout_s > 0
            else None
        )
        while True:
            try:
                headers = {"Authorization": f"Api-Key {self._api_key}"} if self._api_key else None
                conn = websockets.sync.client.connect(
                    self._uri,
                    compression=None,
                    max_size=None,
                    additional_headers=headers,
                    open_timeout=self._open_timeout,
                    close_timeout=2.0,
                )
                try:
                    raw_meta = conn.recv(timeout=self._open_timeout)
                except Exception:
                    conn.close()
                    raise
                metadata = msgpack_numpy.unpackb(raw_meta)
                return conn, metadata
            except ConnectionRefusedError:
                if deadline is not None and time.monotonic() >= deadline:
                    raise TimeoutError(f"Timed out waiting for inference server at {self._uri}") from None
                logging.info("Still waiting for server...")
                time.sleep(min(1.0, max(0.05, deadline - time.monotonic())) if deadline is not None else 5.0)

    @override
    def infer(self, obs: Dict, timeout: Optional[float] = None) -> Dict:  # noqa: UP006
        if self._ws is None:
            raise RuntimeError(f"WebSocket connection to {self._uri} is closed")
        effective_timeout = self._recv_timeout if timeout is None else timeout
        data = self._packer.pack(obs)
        try:
            sock = getattr(self._ws, "socket", None)
            if sock is not None and effective_timeout is not None:
                sock.settimeout(float(effective_timeout))
            self._ws.send(data)
            response = self._ws.recv(timeout=effective_timeout)
        except Exception:
            # 超时或通信异常后立即关闭底层 socket，避免残留阻塞或响应错位
            self.close()
            raise
        if isinstance(response, str):
            # we're expecting bytes; if the server sends a string, it's an error.
            raise RuntimeError(f"Error in inference server:\n{response}")
        return msgpack_numpy.unpackb(response)

    def close(self) -> None:
        ws = getattr(self, "_ws", None)
        if ws is not None:
            self._ws = None
            sock = getattr(ws, "socket", None)
            if sock is not None:
                try:
                    sock.settimeout(0.5)
                except Exception:
                    pass
            try:
                ws.close()
            except Exception:
                if sock is not None:
                    try:
                        sock.close()
                    except Exception:
                        pass

    @override
    def reset(self) -> None:
        pass
