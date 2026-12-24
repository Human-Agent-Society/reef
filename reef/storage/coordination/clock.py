"""The time of the host that keeps the work queues, read in another process (``HostClock``)."""

from __future__ import annotations

import time

#: How long a sample serves before the next one replaces it. Two clocks drift apart by a few milliseconds in this time.
SAMPLE_SECONDS = 60.0

#: A sample with a longer round trip says too little about the host's time, so it replaces no earlier one.
MAX_ROUND_TRIP_SECONDS = 1.0


class HostClock:
    """An estimate of the clock of another host, such as a database server, from samples of it.

    Values: ``sample`` is None before the first sample. Afterwards it is a pair: a time of this process's monotonic
    clock, and the host's time in seconds since the epoch at that moment. The host's time is wrong by at most half the
    round trip of the sample, or by the whole one for a slow first sample (``record``), and by the drift of the two
    clocks since then.

    Purpose: the PostgreSQL coordination database and the queue client of the data service each own one. So the
    services of a deployment compare the times of work items with one clock, also when their own clocks differ. Threads
    can share it: each sample replaces the pair at once.
    """

    def __init__(self) -> None:
        self.sample: tuple[float, float] | None = None

    @property
    def due(self) -> bool:
        """Whether there is no sample, or the sample is older than ``SAMPLE_SECONDS``."""
        return self.sample is None or time.monotonic() - self.sample[0] >= SAMPLE_SECONDS

    def record(self, asked: float, answered: float, host_time: float) -> None:
        """Keep a sample: the host read ``host_time`` between ``asked`` and ``answered``, times of the monotonic clock
        of this process. A sample with a round trip above ``MAX_ROUND_TRIP_SECONDS`` replaces no earlier one. As the
        first sample, it counts as read at ``answered``: the estimate is then never ahead of the host's time, so no
        lease seems to end early."""
        if answered - asked <= MAX_ROUND_TRIP_SECONDS:
            self.sample = ((asked + answered) / 2, host_time)
        elif self.sample is None:
            self.sample = (answered, host_time)

    def current_time(self) -> float:
        """The host's time now, in seconds since the epoch; this process's own time before the first sample."""
        # One read: another thread can replace the sample.
        sample = self.sample
        if sample is None:
            return time.time()
        return sample[1] + time.monotonic() - sample[0]


__all__ = ["HostClock"]
