"""Bound the pending reads of a job's sample batches and task directories."""

from collections import deque
from collections.abc import Callable, Generator
from concurrent.futures import ThreadPoolExecutor
from threading import Event


def ordered_job_reads[T](count: int, workers: int, read: Callable[[int], T]) -> Generator[T, None, None]:
    """Read at most ``workers`` entries ahead, yielding each result in index order.

    Exhaust or close the iterator so a failed consumer stops admission and joins the pool.
    The pool size alone does not limit submitted work. Retire a result before admitting the next read.
    """
    if workers == 1:
        for index in range(count):
            yield read(index)
        return

    failed = Event()

    def prepare(index: int) -> tuple[T] | None:
        if failed.is_set():
            return None
        try:
            return (read(index),)
        except BaseException:
            failed.set()
            raise

    with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="job-data") as readers:
        try:
            following = min(count, workers)
            pending = deque(readers.submit(prepare, index) for index in range(following))
            while pending:
                result = pending.popleft().result()
                # Drain to the failed future without reporting later progress.
                if result is None or failed.is_set():
                    continue
                yield result[0]
                result = None
                if following < count and not failed.is_set():
                    pending.append(readers.submit(prepare, following))
                    following += 1
        finally:
            failed.set()
