import asyncio
import unittest
from unittest.mock import AsyncMock, Mock, patch

import uvicorn
from nicegui.server import Server
from wsproto import ConnectionType, WSConnection, events
from wsproto.connection import ConnectionState

from beam_profiler.server_shutdown import configure_websocket_shutdown


class TestWebSocketShutdown(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.accepted = asyncio.Event()

        async def application(scope, receive, send):
            await receive()
            await send({'type': 'websocket.accept'})
            self.accepted.set()
            await receive()

        config = uvicorn.Config(application, ws='wsproto', log_config=None,
                                timeout_graceful_shutdown=1)
        config.load()
        self.server = uvicorn.Server(config)
        self.server.servers = []
        self.server.lifespan = AsyncMock()
        with patch.object(Server, 'instance', self.server, create=True):
            configure_websocket_shutdown()

    async def connect(self):
        """Use real WebSocket handshakes, deferring connection_lost as asyncio does."""
        config = self.server.config
        protocol = config.ws_protocol_class(config, self.server.server_state, {})
        browser = WSConnection(ConnectionType.CLIENT)
        transport = Mock(spec=asyncio.Transport)
        transport.write.side_effect = browser.receive_data
        transport.get_extra_info.return_value = None
        transport.is_closing.return_value = False

        def close():
            if not transport.is_closing():
                transport.is_closing.return_value = True
                asyncio.get_running_loop().call_soon(protocol.connection_lost, None)

        transport.close.side_effect = close
        self.accepted.clear()
        protocol.connection_made(transport)
        protocol.data_received(browser.send(events.Request(host='localhost', target='/')))
        await asyncio.wait_for(self.accepted.wait(), 2)
        self.assertIsInstance(next(browser.events()), events.AcceptConnection)
        return protocol, browser

    async def test_quit_while_one_browser_closes_reaches_lifespan_shutdown(self):
        peer, browser = await self.connect()
        other, other_browser = await self.connect()
        peer.data_received(browser.send(events.CloseConnection(code=1000)))
        self.assertIs(peer.conn.state, ConnectionState.CLOSED)
        self.assertIn(peer, self.server.server_state.connections)
        # No yield before shutdown: this is the window in SERVER-001.
        await self.server.shutdown()
        self.server.lifespan.shutdown.assert_awaited_once()
        self.assertEqual([e.code for e in browser.events()], [1000])
        self.assertEqual([e.code for e in other_browser.events()], [1012])
        self.assertIsNone(peer.ping_timer)
        self.assertIsNone(other.ping_timer)
        self.assertFalse(self.server.server_state.connections)

    async def test_app_initiated_close_is_not_sent_twice(self):
        protocol, browser = await self.connect()
        await protocol.send({'type': 'websocket.close', 'code': 1001})
        self.assertIs(protocol.conn.state, ConnectionState.LOCAL_CLOSING)
        await self.server.shutdown()
        self.server.lifespan.shutdown.assert_awaited_once()
        self.assertEqual([e.code for e in browser.events()], [1001])


if __name__ == '__main__':
    unittest.main()
