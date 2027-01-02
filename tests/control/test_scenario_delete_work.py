"""The delete of a scenario ends the work that its recipe runs and evaluations left in the queues."""

from __future__ import annotations

import uuid
from contextlib import closing
from pathlib import Path

import pytest
from hypothesis import HealthCheck, example, given, settings
from hypothesis import strategies as st

from reef.core.work.evaluation import (
    EVALUATION_ROLLOUT_KIND,
    EVALUATIONS_QUEUE,
    TASK_TEMPLATE_KIND,
    preparation_id,
)
from reef.core.work.inference import SERVE_ARTIFACT_KIND, SERVING_QUEUE
from reef.core.work.queue import NewWork
from reef.core.work.recipe_rounds import RECIPE_ROUND_KIND, RECIPE_ROUNDS_QUEUE
from reef.core.work.scenario import DELETES_QUEUE
from reef.storage.coordination.work_queue import WorkLeaseLostError
from tests.support.polling import wait_until
from tests.support.trajectory_uploads import dispatcher_for

KINDS = (
    (RECIPE_ROUNDS_QUEUE, RECIPE_ROUND_KIND),
    (EVALUATIONS_QUEUE, EVALUATION_ROLLOUT_KIND),
    (EVALUATIONS_QUEUE, TASK_TEMPLATE_KIND),
    (SERVING_QUEUE, SERVE_ARTIFACT_KIND),
)
STEPS = ("queued", "assigned", "running", "finished")


@pytest.mark.integration
@settings(max_examples=15, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture])
@given(
    works=st.lists(st.tuples(st.sampled_from(KINDS), st.sampled_from(STEPS), st.booleans()), min_size=1, max_size=6)
)
@example(works=[(kind, step, True) for kind in KINDS for step in STEPS])
def test_a_delete_ends_all_trials_of_its_scenario_and_no_other(tmp_path: Path, works) -> None:
    """Each work is its queue and kind, how far a worker got with it, and whether it is the deleted scenario's."""
    with closing(dispatcher_for(tmp_path / uuid.uuid4().hex)) as dispatcher:
        queue = dispatcher.coordination.work_queue
        for scenario in ("s", "other"):
            dispatcher.lifecycle.registry.get_or_create(scenario)
        held = []
        before = []
        for index, ((name, kind), step, deleted) in enumerate(works):
            item_id = preparation_id(f"e{index}") if name == SERVING_QUEUE else f"item-{index}"
            # The kind names the item, so the worker takes exactly this one.
            own_kind = f"{kind}:{index}"
            item = queue.append(NewWork(name, item_id, "s" if deleted else "other", own_kind))
            if step != "queued":
                item = queue.take(name, "worker", (own_kind,))
            if step in ("running", "finished"):
                item = queue.start(name, item_id, "worker")
            if step == "finished":
                item = queue.finish(name, item_id, "worker", {}, claim=item)
            if deleted and step in ("assigned", "running"):
                held.append(item)
            before.append(item)

        dispatcher.lifecycle.delete_scenario("s")
        wait_until(lambda: all(item.final for item in queue.items(DELETES_QUEUE)))

        for (_, step, deleted), item in zip(works, before, strict=True):
            after = queue.read(item.queue, item.id)
            if deleted and step != "finished":
                assert (after.state, after.cancelled) == ("failed", True)
            else:
                assert after == item
        for item in held:
            # The worker of a held trial learns of the delete at its next heartbeat.
            with pytest.raises(WorkLeaseLostError):
                queue.extend_lease(item.queue, item.id, "worker", claim=item)
