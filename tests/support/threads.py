"""Thread startup failures for testing owners' retry and shutdown paths."""

from threading import Thread


class FailingThread(Thread):
    """Construct normally, then fail before the target can run."""

    def start(self) -> None:
        raise RuntimeError("cannot start thread")
