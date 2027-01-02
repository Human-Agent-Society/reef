"""Show that an HTTP answer comes from the process that a supervisor started, and not from another one on its address.

A supervisor that only looks for a 200 on a port takes any server there for its own: one that an earlier run left, a
second deployment, or another program. So it gives each process a random key under ``PROCESS_KEY_ENV``. The server
sends the key in the ``PROCESS_KEY_HEADER`` of ``/healthz``, and the readiness command (``own_server_command``)
compares it with the key in its own environment. The key proves only which process answered, and opens nothing.
"""

from __future__ import annotations

#: The environment variable that holds the key of a supervised process, and of the command that probes it.
PROCESS_KEY_ENV = "REEF_PROCESS_KEY"
#: The header of ``/healthz`` with the key of the process that answers.
PROCESS_KEY_HEADER = "x-reef-process-key"

OWN_SERVER_SCRIPT = f"""
import os, sys, urllib.request
opener = urllib.request.build_opener(urllib.request.ProxyHandler({{}}))
with opener.open(sys.argv[1], timeout=5) as answer:
    sys.exit(answer.headers.get({PROCESS_KEY_HEADER!r}) != os.environ[{PROCESS_KEY_ENV!r}])
"""


def own_server_command(python: str, health_url: str) -> list[str]:
    """The command that ends with 0 when the process with the key of its environment answers ``health_url``, and with
    another status when nothing answers, the answer is an error, or another process gives it."""
    return [python, "-c", OWN_SERVER_SCRIPT, health_url]


__all__ = ["PROCESS_KEY_ENV", "PROCESS_KEY_HEADER", "own_server_command"]
