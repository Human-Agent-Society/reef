"""Reef's app served on a port of this host, in a thread of its own, for a client in another process."""

from __future__ import annotations

import asyncio
import socket
import threading

from aiohttp import web


class Served:
    """Reef's app on all interfaces of this host, in a thread of its own, so that a container reaches it."""

    def __init__(self, app: web.Application) -> None:
        # The server gets this bound socket: a port that is free now can be another process's a moment later.
        listener = socket.create_server(("0.0.0.0", 0))
        self.port = listener.getsockname()[1]
        self.loop = asyncio.new_event_loop()
        self.runner = web.AppRunner(app)
        started = threading.Event()

        def serve() -> None:
            asyncio.set_event_loop(self.loop)
            self.loop.run_until_complete(self.runner.setup())
            self.loop.run_until_complete(web.SockSite(self.runner, listener).start())
            started.set()
            self.loop.run_forever()

        self.thread = threading.Thread(target=serve, daemon=True)
        self.thread.start()
        assert started.wait(30)

    def close(self) -> None:
        asyncio.run_coroutine_threadsafe(self.runner.cleanup(), self.loop).result(30)
        self.loop.call_soon_threadsafe(self.loop.stop)
        self.thread.join(30)
