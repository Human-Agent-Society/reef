"""The bound of the script's state: Reef takes at most 1 MiB for one state value."""

#: The most bytes that the script lets its state value have. The config decides it (``most_state_bytes``).
STATE_BYTES = 1_000_000
#: The most bytes of a seed's item ID as JSON. The script takes no seed with a longer one.
ID_BYTES = 200
#: The most parents that the script keeps. The oldest go first.
MAX_PARENTS = 256
#: The bytes of a reward and its separator, and those around the IDs of a task in the pool, of a seed in the batch and of
#: a parent: keys, numbers and separators.
REWARD_BYTES = 27
POOL_ENTRY_BYTES = 110
BATCH_ENTRY_BYTES = 20
PARENT_ENTRY_BYTES = 110
#: The most bytes of the slot of a variant: the IDs of tasks and benchmarks, the numbers, and the rewards and the error
#: of a calibration.
VARIANT_BYTES = 6_500
#: The rest of the state: the cursor, the numbers, the counts of the results and the last error of a job.
OTHER_BYTES = 10_000


def most_state_bytes(*, active_tasks: int, count: int, rewards: int, variants: int) -> int:
    """The most bytes of the state as JSON.

    ``active_tasks`` is the most tasks in the pool, those of the running job included. Each has up to ``rewards`` rewards,
    and the pool, the queue and the job each name it. ``count`` is the seeds of a batch, whose ``seeds``, ``checking`` and
    ``solved`` each name one, and ``variants`` the most variants of a batch.
    """
    return (
        active_tasks * (3 * ID_BYTES + POOL_ENTRY_BYTES + rewards * REWARD_BYTES)
        + count * (3 * ID_BYTES + BATCH_ENTRY_BYTES)
        + variants * VARIANT_BYTES
        + MAX_PARENTS * (ID_BYTES + PARENT_ENTRY_BYTES)
        + OTHER_BYTES
    )
