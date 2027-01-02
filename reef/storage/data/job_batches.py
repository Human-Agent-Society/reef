"""Bound the pending reads of a job's sample batches and task directories."""

from collections import deque
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from threading import Event


def ordered_job_reads[T](
    count: int, workers: int, read: Callable[[int], T], consume: Callable[[int, T], None]
) -> None:
    """Read at most ``workers`` entries ahead and consume results in index order on the calling thread.

    The pool size alone does not limit submitted work. Retire each future and its result before admitting
    the next read, so a long job retains neither a future per entry nor unbounded encoded batches.
    """
    if workers == 1:
        for index in range(count):
            consume(index, read(index))
        return

    failed = Event()

    def prepare(index: int) -> tuple[int, T] | None:
        if failed.is_set():
            return None
        try:
            return index, read(index)
        except BaseException:
            failed.set()
            raise

    def deliver(result: tuple[int, T] | None) -> None:
        # A later read can fail before we reach its future. Drain to the exception without reporting more progress.
        if result is not None and not failed.is_set():
            consume(*result)

    with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="job-data") as readers:
        try:
            following = min(count, workers)
            pending = deque(readers.submit(prepare, index) for index in range(following))
            while pending:
                deliver(pending.popleft().result())
                if following < count and not failed.is_set():
                    pending.append(readers.submit(prepare, following))
                    following += 1
        finally:
            failed.set()
