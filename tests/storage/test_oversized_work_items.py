"""An item whose assignment is larger than a response of the Data service ends with an error, and waits for no worker."""

from __future__ import annotations

import asyncio
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

from reef.core.work.queue import NewWork
from reef.core.work.recipe_rounds import RECIPE_ROUND_KIND, RECIPE_ROUNDS_QUEUE, RoundWork
from reef.data import queue_requests
from tests.support.queue_transport import queue_server, remote

#: Room for an assignment with a small payload, and for none with a payload of this size.
RESPONSE_BYTES = 8192


def round_item(number: int, *, large: bool) -> NewWork:
    config = {"text": "x" * (RESPONSE_BYTES if large else 10)}
    work = RoundWork("a" * 32, 0, number + 1, "b" * 64, config, None, None, (), None, 2_000_000_000)
    return NewWork(RECIPE_ROUNDS_QUEUE, f"item-{number}", "s", RECIPE_ROUND_KIND, work.to_json())


@pytest.mark.property
@settings(max_examples=15, deadline=None)
@given(st.lists(st.booleans(), min_size=1, max_size=6), st.integers(1, 2))
@example([True], 1)
def test_every_item_reaches_a_worker_or_ends_with_the_reason_that_it_cannot(large: list[bool], workers: int) -> None:
    async def drain(path: Path) -> tuple[list[str], dict[str, tuple[str, str | None]]]:
        async with queue_server(path) as (server, queue):
            for number, is_large in enumerate(large):
                queue.append(round_item(number, large=is_large))

            def take_all(name: str) -> list[str]:
                with patch.object(queue_requests, "MAX_REQUEST_BYTES", RESPONSE_BYTES):
                    client = remote(server, "evaluation")
                    try:
                        # A poll that ends an item gives none, so an idle worker polls once for each item and once more.
                        polls = [
                            client.take(RECIPE_ROUNDS_QUEUE, name, [RECIPE_ROUND_KIND]) for _ in range(len(large) + 1)
                        ]
                    finally:
                        client.close()
                return [item.id for item in polls if item is not None]

            found = await asyncio.gather(*(asyncio.to_thread(take_all, f"w{number}") for number in range(workers)))
            stored = [queue.read(RECIPE_ROUNDS_QUEUE, f"item-{number}") for number in range(len(large))]
            return sorted(item for taken in found for item in taken), {
                item.id: (item.state, item.error) for item in stored
            }

    with TemporaryDirectory() as directory:
        taken, stored = asyncio.run(drain(Path(directory) / "queue.db"))
    assert taken == [f"item-{number}" for number, is_large in enumerate(large) if not is_large]
    for number, is_large in enumerate(large):
        state, error = stored[f"item-{number}"]
        assert state == ("failed" if is_large else "assigned")
        assert error == (queue_requests.OVERSIZED_ITEM_ERROR if is_large else None)
