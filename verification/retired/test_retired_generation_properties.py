"""Replay the former generation protocols at the revisions that fixed the lost work."""

import asyncio
import json
from dataclasses import dataclass, replace
from functools import cache
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
import yaml
from hypothesis import given, settings
from hypothesis import strategies as st

from verification.retired.snapshot import functions, method, source

AUTOENV = "25e10f9d20e550bb4550a3ddc1c9fc3cde168f61"
TRAFFIC = "5c3bd7a1ae054ba9ed9861ace89581ecb719f510"
PROFILE = "1f1685496e9d55007026ee0592833831b9f91404"


@dataclass
class Cursor:
    next_generation: int
    next_seed: int = 0


@dataclass
class Proposal:
    source_record_id: str
    stage: str = ""
    refusal: str = ""


@dataclass
class Parent:
    name: str
    varied: bool = False


class DesignerOutageError(Exception):
    pass


def open_generation(number, refused, pending, error):
    return SimpleNamespace(number=number, refused=refused, pending=pending, error=error)


# Fixes: 25e10f9d2
@settings(deadline=None, max_examples=30)
@given(st.integers(0, 100), st.integers(1, 100), st.integers(1, 4))
def test_outage_keeps_parent_and_round_but_never_reuses_task_numbers(
    saved: int, requested: int, attempts: int
) -> None:
    generate = method(
        AUTOENV,
        "recipes/beta/autoenvscaling/generator.py",
        "AutoEnvScalingGenerator",
        "generate",
        asyncio=asyncio,
        replace=replace,
        TaskSlot=SimpleNamespace,
        OpenGeneration=open_generation,
        ProposalRefusedError=ValueError,
        DesignerOutageError=DesignerOutageError,
        CredentialHeldError=KeyError,
        STAGE_OUTAGE="outage",
        STAGE_CREDENTIAL="credential",
        logger=LOGGER,
    )
    request = SimpleNamespace(source_records=(), generation=requested)
    worker = Mock(designer_concurrency=1, cursor=Cursor(saved), parents=[Parent("seed")])
    worker.save_cursor.side_effect = lambda cursor: setattr(worker, "cursor", cursor)
    worker.slots.return_value = [SimpleNamespace(variant=SimpleNamespace(parent="seed"), proposal=Proposal("session"))]
    worker.slot_task = AsyncMock(side_effect=DesignerOutageError("offline"))
    worker.stop_slots = AsyncMock(return_value=[])
    for index in range(attempts):
        number = max(saved, requested) + index
        with pytest.raises(DesignerOutageError, match="offline"):
            asyncio.run(generate(worker, request))
        assert worker.cursor == Cursor(number + 1)
        assert worker.parents == [Parent("seed")]
        assert worker.save_report.call_count == index + 1
        report, refused, results = worker.save_report.call_args.args
        assert report.number == number and not report.pending and not results
        assert [proposal.stage for proposal in refused] == ["outage"]
        worker.save_open.assert_not_called()


LOGGER = Mock()


@cache
def delivery_check():
    path = "recipes/beta/continual_envs/generator.py"
    item_id = functions(TRAFFIC, path, ("delivered_item",)).delivered_item
    delivered = method(TRAFFIC, path, "TrafficTaskGenerator", "delivered", delivered_item=item_id)
    return item_id, delivered


# Fixes: 5c3bd7a1a
@given(st.integers(1, 999), st.sets(st.integers(0, 100), min_size=1, max_size=8))
def test_unsaved_candidates_are_offered_again_after_the_last_attempt(generation: int, items: set[int]) -> None:
    path = "recipes/beta/continual_envs/generator.py"
    settle = method(TRAFFIC, path, "TrafficTaskGenerator", "settle_offers", json=json)
    results = method(TRAFFIC, path, "TrafficTaskGenerator", "record_results", json=json, logger=LOGGER)
    item_id, delivered = delivery_check()
    publications = [SimpleNamespace(run_id="run", stage="train", item_id=str(i)) for i in sorted(items)]
    offer = json.dumps([item_id(publication) for publication in publications])
    key = f"offered/{generation:05d}"
    pending = {key: offer}
    state = SimpleNamespace(
        read=pending.get,
        remove=pending.pop,
        write=pending.__setitem__,
        keys=lambda prefix: [k for k in pending if k.startswith(prefix)],
    )
    worker = SimpleNamespace(state=state)
    # A failed save leaves a nonempty offer, but an empty result callback for this generation.
    asyncio.run(results(worker, (), generation=generation))
    assert key not in pending
    settle(worker, generation + 1)
    for publication in publications:
        assert not delivered(worker, publication, {"request_id": "start"})
    # Now the next generation really did keep those tasks.
    pending[f"offered/{generation + 1:05d}"] = offer
    settle(worker, generation + 2)
    for publication in publications:
        assert delivered(worker, publication, {"request_id": "start"})
        assert json.loads(pending[f"delivered/{item_id(publication)}"]) == {"generation": generation + 1}


@cache
def published_policy() -> str:
    profile = source(PROFILE, "reef/service/profiles/harness-evolve.yaml")
    assert "Every candidate whose evaluation ran is published" in profile
    return yaml.safe_load(profile)["evolution"]["selection"]


# Fixes: 1f1685496
@given(st.integers(1, 100), st.integers(1, 100))
def test_harness_evolve_always_selects_even_when_scores_fall(baseline: int, loss: int) -> None:
    choose = method(
        PROFILE,
        "reef/train/evaluation/evaluators.py",
        "AlwaysSelectMixin",
        "decide",
        SelectionDecision=SimpleNamespace,
    )
    evaluation = SimpleNamespace(baseline_score=baseline, candidate_score=baseline - loss)
    decision = choose(None, object(), evaluation)
    assert published_policy() == decision.policy == "always"
    assert decision.outcome == "select"
    assert decision.evaluation is evaluation
