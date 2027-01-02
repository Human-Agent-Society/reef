"""Stop behavior and serving timeouts shared by configuration, control and evaluation workers."""

import threading

#: The longest wait for inference to serve a candidate, in seconds: a first start can quantize its weights.
SERVE_WAIT_S = 12 * 3600.0
#: The wait between two reads of a serve item, in seconds.
SERVE_POLL_S = 1.0
#: What a stopping evaluation worker does with the rollouts that it runs: ``requeue`` cancels each one and gives it
#: back to the queue, where another worker starts it again; ``finish`` takes no new rollout and finishes each one,
#: and requeues those that still run at the end of the worker's ``finish_timeout_s``.
ON_STOP_CHOICES = ("requeue", "finish")


def check_finish_timeout(
    on_stop: str, finish_timeout_s: object, *, timeout_name: str = "finish_timeout_s", on_stop_name: str = "on_stop"
) -> None:
    """Raise ``ValueError`` unless ``finish_timeout_s`` is None, or ``on_stop`` is ``finish`` and ``finish_timeout_s``
    is an int or float, not a bool, above 0 and at most ``threading.TIMEOUT_MAX``: the longest wait of the timer that
    ends it. ``timeout_name`` and ``on_stop_name`` name the two settings in the message."""
    if finish_timeout_s is None:
        return
    if on_stop != "finish":
        raise ValueError(f"{timeout_name} needs {on_stop_name}: finish")
    if (
        isinstance(finish_timeout_s, bool)
        or not isinstance(finish_timeout_s, (int, float))
        # A comparison, not math.isfinite: it refuses NaN and infinity, and does not overflow on a large int.
        or not 0 < finish_timeout_s <= threading.TIMEOUT_MAX
    ):
        raise ValueError(f"{timeout_name} is a number of seconds above 0 and at most {threading.TIMEOUT_MAX:.0f}")
