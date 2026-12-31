"""Wait for a condition that another thread or process makes true."""

import asyncio
import inspect
import re
import subprocess
import time
from collections.abc import Awaitable, Callable
from pathlib import Path

#: The limit of a wait whose end a test expects. It only ends a test that hangs, so a slow machine has time enough.
WAIT_SECONDS = 30.0


def became_true(
    condition: Callable[[], bool], *, timeout_seconds: float = 10.0, interval_seconds: float = 0.01
) -> bool:
    """Whether ``condition`` returned true within ``timeout_seconds``.

    The call checks ``condition`` at once and then every ``interval_seconds``. It returns at the first true
    result. It returns False when the time is over and the last check was false.
    """
    deadline = time.monotonic() + timeout_seconds
    while not condition():
        if time.monotonic() >= deadline:
            return False
        time.sleep(interval_seconds)
    return True


def wait_until(
    condition: Callable[[], bool],
    *,
    timeout_seconds: float = WAIT_SECONDS,
    interval_seconds: float = 0.01,
    message: str = "the condition did not become true",
) -> None:
    """Return when ``condition`` returns true; raise ``AssertionError`` with ``message`` after ``timeout_seconds``."""
    if not became_true(condition, timeout_seconds=timeout_seconds, interval_seconds=interval_seconds):
        raise AssertionError(f"{message} within {timeout_seconds} s")


def wait_for_value[
    T
](
    read: Callable[[], T | None],
    *,
    timeout_seconds: float = WAIT_SECONDS,
    interval_seconds: float = 0.01,
    message: str = "the value did not appear",
) -> T:
    """Return the first non-None value from ``read``; raise ``AssertionError`` after ``timeout_seconds``."""
    deadline = time.monotonic() + timeout_seconds
    while (value := read()) is None:
        if time.monotonic() >= deadline:
            raise AssertionError(f"{message} within {timeout_seconds} s")
        time.sleep(interval_seconds)
    return value


async def async_became_true(
    condition: Callable[[], bool | Awaitable[bool]],
    *,
    timeout_seconds: float = WAIT_SECONDS,
    interval_seconds: float = 0.01,
) -> bool:
    """Whether ``condition`` returned true within ``timeout_seconds``.

    The call checks ``condition`` at once and then every ``interval_seconds`` using ``asyncio.sleep``. It awaits
    awaitable results. A timeout covers the full loop, including callback awaits and sleeps. It returns at the
    first true result, or False when the deadline passes.
    """
    # Track callback TimeoutError objects so only the polling deadline maps to False.
    callback_timeout: BaseException | None = None
    try:
        async with asyncio.timeout(timeout_seconds):
            while True:
                try:
                    result = condition()
                    if inspect.isawaitable(result):
                        result = await result
                except TimeoutError as exc:
                    callback_timeout = exc
                    raise
                if result:
                    return True
                await asyncio.sleep(interval_seconds)
    except TimeoutError as exc:
        if exc is callback_timeout:
            raise
        return False


async def async_wait_until(
    condition: Callable[[], bool | Awaitable[bool]],
    *,
    timeout_seconds: float = WAIT_SECONDS,
    interval_seconds: float = 0.01,
    message: str = "the condition did not become true",
) -> None:
    """Return when ``condition`` returns true; raise ``AssertionError`` with ``message`` after ``timeout_seconds``."""
    if not await async_became_true(condition, timeout_seconds=timeout_seconds, interval_seconds=interval_seconds):
        raise AssertionError(f"{message} within {timeout_seconds} s")


async def async_wait_for_value[
    T
](
    read: Callable[[], Awaitable[T | None]],
    *,
    timeout_seconds: float = WAIT_SECONDS,
    interval_seconds: float = 0.01,
    message: str = "the value did not appear",
) -> T:
    """Return the first non-None value awaited from ``read``; raise ``AssertionError`` after ``timeout_seconds``.

    A timeout covers the full loop, including callback awaits and sleeps.
    """
    # Track callback TimeoutError objects so only the polling deadline maps to AssertionError.
    callback_timeout: BaseException | None = None
    try:
        async with asyncio.timeout(timeout_seconds):
            while True:
                try:
                    value = await read()
                except TimeoutError as exc:
                    callback_timeout = exc
                    raise
                if value is not None:
                    return value
                await asyncio.sleep(interval_seconds)
    except TimeoutError as exc:
        if exc is callback_timeout:
            raise
        raise AssertionError(f"{message} within {timeout_seconds} s") from None


def written_pid(path: Path, *, timeout_seconds: float = WAIT_SECONDS) -> int:
    """The process ID that another process writes to ``path``.

    ``Path.write_text`` and ``open(..., "w")`` make the file before they write the text, so the file can
    exist and be empty. The call waits until the file has text, then reads it as an integer. It raises
    ``AssertionError`` when the file has no text after ``timeout_seconds``.
    """
    wait_until(
        lambda: path.exists() and bool(path.read_text()),
        timeout_seconds=timeout_seconds,
        message=f"no process ID in {path}",
    )
    return int(path.read_text())


def reef_server_url(process: subprocess.Popen[bytes], log_path: Path, *, timeout_seconds: float = 60.0) -> str:
    """The URL that a ``reef serve`` process names in its ``reef: ready at <url>`` line in ``log_path``.

    ``reef serve --reef.port 0`` binds a free port before it starts the Reef server, and names that port in the
    line once the server is ready. The call raises ``AssertionError`` with the log when the process exits or no
    such line appears within ``timeout_seconds``.
    """
    deadline = time.monotonic() + timeout_seconds
    while True:
        ready = re.search(r"\[reef\] reef: ready at (http://\S+)", log_path.read_text())
        if ready is not None:
            return ready[1]
        assert process.poll() is None, log_path.read_text()
        assert time.monotonic() < deadline, log_path.read_text()
        time.sleep(0.05)
