"""The disposal of the component's Slime serving session, in a process outside the server:
``python -m reef.train.slime_backend.disposal (--dispose | --dispose-and-keep-record) SAVE_ROOT LEASE RAY_ADDRESS
NAMESPACE [LOCK_DESCRIPTOR]``.

``SlimeTrainingComponent`` runs it when it closes. It disposes the session that the save root records under ``LEASE``,
and then removes the record (``dispose_component_serving``). ``--dispose-and-keep-record`` leaves the record, because
the component's own driver still runs.

``LOCK_DESCRIPTOR`` is the open file with the component's lock of the drivers. The process holds the lock until it
ends, also when the component's process ended before. So the kernel ends a disposal that hangs, after
``DISPOSAL_DEADLINE_S``. The record then stays, and a later disposal can end the session. The import of Ray and the
training stack can hang too: this module imports only the standard library, and ``main`` imports the rest after the
deadline began.
"""

from __future__ import annotations

import os
import signal
import sys
from collections.abc import Sequence
from pathlib import Path

#: How long each actor of the serving session may take to stop, in seconds.
DISPOSE_TIMEOUT_S = 120.0
#: Whole seconds after which the kernel ends a disposal that still runs. The limits of its own steps together are
#: shorter, ``DISPOSE_TIMEOUT_S`` for each of two actors and 45 s in ``retire_lease``. The rest is for the imports and
#: the connection to Ray.
DISPOSAL_DEADLINE_S = 420


def main(argv: Sequence[str] | None = None) -> None:
    arguments = sys.argv[1:] if argv is None else list(argv)
    if len(arguments) not in (5, 6) or arguments[0] not in ("--dispose", "--dispose-and-keep-record"):
        raise SystemExit(
            "usage: python -m reef.train.slime_backend.disposal (--dispose | --dispose-and-keep-record) "
            "SAVE_ROOT LEASE RAY_ADDRESS NAMESPACE [LOCK_DESCRIPTOR]"
        )
    mode, root, lease, ray_address, namespace, *lock = arguments
    if lock:
        # A process that this one starts can outlive it, and must not keep the lock.
        os.set_inheritable(int(lock[0]), False)
    set_disposal_deadline()
    # Imported here: the import of Ray and the training stack counts against the deadline.
    from reef.train.slime_backend.runner import dispose_component_serving

    dispose_component_serving(
        Path(root),
        lease,
        ray_address=ray_address,
        namespace=namespace,
        timeout_s=DISPOSE_TIMEOUT_S,
        keeps_record=mode == "--dispose-and-keep-record",
    )


def set_disposal_deadline() -> None:
    """Let the kernel end this process with SIGALRM after ``DISPOSAL_DEADLINE_S``.

    A Python handler could not run while a call to Ray hangs, so SIGALRM gets its default action. The parent process
    can pass on a SIGALRM that is ignored or blocked. The alarm stays until the process ends, whose exit can hang too.
    """
    signal.signal(signal.SIGALRM, signal.SIG_DFL)
    signal.pthread_sigmask(signal.SIG_UNBLOCK, (signal.SIGALRM,))
    signal.alarm(DISPOSAL_DEADLINE_S)


if __name__ == "__main__":
    main()
