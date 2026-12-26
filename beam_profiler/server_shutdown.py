"""WebSocket shutdown for the application's NiceGUI server."""

from nicegui.server import Server
from uvicorn.protocols.websockets.wsproto_impl import WSProtocol
from wsproto.connection import ConnectionState


class _ProfilerWebSocketProtocol(WSProtocol):
    def shutdown(self) -> None:
        # Uvicorn 0.49 keeps a closed socket in its connection set until
        # connection_lost runs. A second close frame would abort lifespan
        # shutdown before the application's camera cleanup can run.
        if self.conn.state in (ConnectionState.CLOSED, ConnectionState.LOCAL_CLOSING,
                               ConnectionState.REJECTING):
            self.stop_keepalive()
            self.transport.close()
            return
        super().shutdown()


def configure_websocket_shutdown() -> None:
    """Run during startup, after Uvicorn loads config and before it accepts clients."""
    config = Server.instance.config
    if config.ws_protocol_class is WSProtocol:
        config.ws_protocol_class = _ProfilerWebSocketProtocol
