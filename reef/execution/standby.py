"""Tell the process that supervises this one that it waits as a standby, so the wait is not taken for a slow start.

A control instance cannot serve while another one holds the control lease. That wait has no bound: it ends when the
other instance stops, or when the lease of a crashed one runs out. The supervisor names a file under
``STANDBY_FILE_ENV`` and gives the process its whole readiness timeout again from the end of the wait.

The file is absent before a wait and empty during one. After the wait it holds the time at which the wait ended, on the
monotonic clock that the processes of a machine share. The supervisor can therefore look late, or miss the wait
altogether, and still count the timeout from the right moment.
"""

from __future__ import annotations

import os
import time
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from pathlib import Path

#: The environment variable that names the file in which a supervised process reports its standby wait.
STANDBY_FILE_ENV = "REEF_STANDBY_FILE"


@contextmanager
def standby(environ: Mapping[str, str]) -> Iterator[None]:
    """Report the body as a standby wait to the supervisor that ``environ`` names; without one, report nothing."""
    name = environ.get(STANDBY_FILE_ENV)
    if name is None:
        yield
        return
    path = Path(name)
    path.write_text("")
    yield
    # A reader sees the whole number or none of it. After an error the process ends, which the supervisor sees.
    written = path.with_name(f"{path.name}.{os.getpid()}")
    written.write_text(repr(time.monotonic()))
    written.replace(path)


def seconds_since_standby(path: Path) -> float | None:
    """The seconds since the wait that ``path`` reports ended: 0 while it lasts, and None when there was none."""
    try:
        ended_at = path.read_text()
    except FileNotFoundError:
        return None
    return max(0.0, time.monotonic() - float(ended_at)) if ended_at else 0.0


__all__ = ["STANDBY_FILE_ENV", "seconds_since_standby", "standby"]
