"""A listener bound before its address is published, and its hand-over to a child process."""

from __future__ import annotations

import errno
import os
import socket
import subprocess
import sys

import pytest

from reef.execution.listener import LISTENER_FD_ENV, bind_listener, inherited_listener


def has_ipv6_loopback() -> bool:
    try:
        with socket.socket(socket.AF_INET6) as probe:
            probe.bind(("::1", 0))
    except OSError:
        return False
    return True


@pytest.mark.parametrize(
    "host,family",
    [
        ("127.0.0.1", socket.AF_INET),
        ("", socket.AF_INET),
        pytest.param(
            "::1",
            socket.AF_INET6,
            marks=pytest.mark.skipif(not has_ipv6_loopback(), reason="no IPv6 loopback"),
        ),
    ],
)
def test_port_zero_binds_a_real_port_that_accepts_connections(host: str, family: socket.AddressFamily) -> None:
    with bind_listener(host, 0) as listener:
        port = listener.getsockname()[1]
        assert listener.family == family and port != 0
        if family == socket.AF_INET6:
            # As asyncio's servers, an IPv6 listener takes no IPv4 connections.
            assert listener.getsockopt(socket.IPPROTO_IPV6, socket.IPV6_V6ONLY) == 1
        with socket.create_connection(("::1" if family == socket.AF_INET6 else "127.0.0.1", port), timeout=5):
            connection, _ = listener.accept()
            connection.close()


def test_a_held_port_fails_with_the_address() -> None:
    with bind_listener("127.0.0.1", 0) as held:
        port = held.getsockname()[1]
        with pytest.raises(OSError, match=f"could not listen on 127.0.0.1:{port}") as refused:
            bind_listener("127.0.0.1", port)
    assert refused.value.errno == errno.EADDRINUSE


def test_a_host_name_is_refused_because_one_socket_cannot_listen_on_each_of_its_addresses() -> None:
    with pytest.raises(ValueError, match="needs an IP address, not the host name 'localhost'"):
        bind_listener("localhost", 0)


@pytest.mark.parametrize("port", [-1, 65536, True])
def test_a_port_outside_the_tcp_range_is_refused(port: int) -> None:
    with pytest.raises(ValueError, match="from 0 to 65535"):
        bind_listener("127.0.0.1", port)


def test_a_child_serves_on_the_inherited_listener_and_its_own_children_do_not_inherit_it() -> None:
    script = """
import os, socket, sys
from reef.execution.listener import LISTENER_FD_ENV, inherited_listener
listener = inherited_listener(os.environ)
print(listener.getsockname()[1], listener.get_inheritable(), LISTENER_FD_ENV in os.environ, flush=True)
connection, _ = listener.accept()
connection.sendall(b"served")
connection.close()
"""
    with bind_listener("127.0.0.1", 0) as listener:
        port = listener.getsockname()[1]
        child = subprocess.Popen(
            [sys.executable, "-c", script],
            env={**os.environ, LISTENER_FD_ENV: str(listener.fileno())},
            pass_fds=(listener.fileno(),),
            stdout=subprocess.PIPE,
            text=True,
        )
    try:
        # This process closed its copy, so only the child holds the port and answers on it.
        assert child.stdout is not None
        assert child.stdout.readline().split() == [str(port), "False", "False"]
        with socket.create_connection(("127.0.0.1", port), timeout=5) as connection:
            assert connection.recv(16) == b"served"
    finally:
        child.kill()
        child.wait()


def test_no_inherited_listener_is_none_and_a_wrong_descriptor_is_refused(tmp_path) -> None:
    assert inherited_listener({}) is None
    with pytest.raises(ValueError, match="does not name an open socket"):
        inherited_listener({LISTENER_FD_ENV: "not a descriptor"})
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as datagram:
        environ = {LISTENER_FD_ENV: str(datagram.detach())}
        with pytest.raises(ValueError, match="does not name a TCP socket"):
            inherited_listener(environ)
        assert environ == {}
