"""Bind a TCP listener before its address is published, and give it to the child process that serves on it.

A server asked for port 0 cannot publish its address until the system has chosen the port. The process that
publishes the address binds the listener first (``bind_listener``), publishes the bound port, and, when another
process serves on it, passes the listening socket to that child under ``LISTENER_FD_ENV``. The child serves on
the socket it inherits (``inherited_listener``) and binds nothing. No other process can take the port between
the bind and the serve, because the socket stays open the whole time.
"""

from __future__ import annotations

import ipaddress
import socket
from collections.abc import MutableMapping

#: The environment variable that names the descriptor of the listening socket a child process inherits.
LISTENER_FD_ENV = "REEF_LISTENER_FD"

#: The connection backlog of a listener; aiohttp's default for its own sites.
LISTEN_BACKLOG = 128


def bind_listener(host: str, port: int) -> socket.socket:
    """A TCP socket that listens on ``host`` and ``port``; port 0 lets the system choose a free port.

    ``host`` is one IPv4 or IPv6 address; an empty host is ``0.0.0.0``, every IPv4 address. A host name is
    refused: it can name several addresses, and one socket listens on one. An IPv6 socket accepts IPv6 only, as
    asyncio's servers do, so ``::`` is reached through ``::1``. The caller reads the bound port from
    ``getsockname()[1]`` and owns the socket. Raise ``ValueError`` for a host that is not an address or a port
    outside 0 to 65535, and ``OSError`` that names the address when the bind fails, for example because another
    process holds the port.
    """
    if isinstance(port, bool) or not isinstance(port, int) or not 0 <= port <= 65535:
        raise ValueError(f"port must be an integer from 0 to 65535, not {port!r}")
    try:
        address = ipaddress.ip_address(host.strip() or "0.0.0.0")
    except ValueError as exc:
        raise ValueError(f"a listener needs an IP address, not the host name {host!r}") from exc
    family, kind, protocol, _, bound = socket.getaddrinfo(
        str(address), port, type=socket.SOCK_STREAM, flags=socket.AI_PASSIVE | socket.AI_NUMERICHOST
    )[0]
    listener = socket.socket(family, kind, protocol)
    try:
        # The same options as asyncio's create_server: a restarted server can bind a port in TIME_WAIT.
        listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        if family == socket.AF_INET6:
            listener.setsockopt(socket.IPPROTO_IPV6, socket.IPV6_V6ONLY, 1)
        listener.bind(bound)
        listener.listen(LISTEN_BACKLOG)
    except OSError as exc:
        listener.close()
        raise OSError(exc.errno, f"could not listen on {host}:{port}: {exc.strerror}") from exc
    return listener


def inherited_listener(environ: MutableMapping[str, str]) -> socket.socket | None:
    """The listening socket that this process inherited under ``LISTENER_FD_ENV``, or None when it inherited none.

    The variable is removed from ``environ``, and the socket is made non-inheritable, so that a process this
    one starts does not take the socket or a descriptor number that names something else in it. Raise
    ``ValueError`` when the variable does not name an open TCP socket.
    """
    value = environ.pop(LISTENER_FD_ENV, None)
    if value is None:
        return None
    try:
        listener = socket.socket(fileno=int(value))
    except (ValueError, OSError) as exc:
        raise ValueError(f"{LISTENER_FD_ENV}={value!r} does not name an open socket") from exc
    if listener.family not in (socket.AF_INET, socket.AF_INET6) or listener.type != socket.SOCK_STREAM:
        listener.close()
        raise ValueError(f"{LISTENER_FD_ENV}={value!r} does not name a TCP socket")
    listener.set_inheritable(False)
    return listener
