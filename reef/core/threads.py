"""Start background threads before their owners publish them."""

from collections.abc import Callable
from threading import Thread


def start_daemon_thread(name: str, target: Callable[..., object], *arguments: object) -> Thread:
    """Start and return a daemon thread named ``name`` that calls ``target(*arguments)``."""
    thread = Thread(target=target, args=arguments, name=name, daemon=True)
    thread.start()
    return thread
