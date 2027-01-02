"""One update of a scenario: conditional on the settings that the client read, and checked before the first write."""

from __future__ import annotations

import asyncio
import threading
from collections.abc import Mapping
from contextlib import closing, nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import pytest
from aiohttp.test_utils import TestClient, TestServer
from hypothesis import given, settings
from hypothesis import strategies as st

from reef.artifact.base_root import MODEL_INPUT
from reef.control.api.app import assemble_evaluations, create_app
from reef.control.operations.scenario_update import (
    UPDATED_FIELDS,
    ScenarioChangedError,
    settings_digest,
    update_scenario,
)
from reef.control.scenario.training_commits import TrainingCommits
from reef.core.errors import CommitPendingError
from reef.protocol.base import JsonValue
from tests.api.inference.served_artifacts import NamedInference, answering_each_artifact, serving_dispatcher
from tests.support.artifact_versions import train

pytestmark = pytest.mark.integration

SETTINGS = "/reef/scenarios/math/settings"
UPDATE = "/reef/scenarios/math/update"
NEVER = {"module": "never", "config": {}}


class WarmInference(NamedInference):
    """A ``NamedInference`` with one serving field, ``temperature``."""

    def serving_config(self, override: Mapping[str, JsonValue]) -> dict[str, JsonValue]:
        if set(override) - {"temperature"}:
            raise ValueError("unknown serving field")
        return {"temperature": 1.0, **override}


def trained(tmp_path):
    """A dispatcher whose scenario ``math`` trained once, and the IDs of its active artifact and of its root."""
    value, component, _ = serving_dispatcher(tmp_path, WarmInference)
    answering_each_artifact(component)
    train(value, 1)
    active, root = value.lifecycle.registry.get_or_create("math").artifact_catalog.artifacts()
    return value, active["artifact_id"], root["artifact_id"]


async def read(client: TestClient) -> tuple[dict, str]:
    answer = await client.get(SETTINGS)
    assert answer.status == 200
    return await answer.json(), answer.headers["ETag"]


def test_of_two_updates_with_one_etag_the_second_changes_nothing(tmp_path) -> None:
    value, active, root = trained(tmp_path)

    async def run() -> None:
        async with TestClient(TestServer(create_app(value))) as client:
            _, etag = await read(client)
            assert (await read(client))[1] == etag
            bodies: list[dict] = [{"served": {active: 50, root: 50}}, {"served": {root: 100}, "activation": NEVER}]
            answers = await asyncio.gather(
                *(client.post(UPDATE, json=body, headers={"If-Match": etag}) for body in bodies)
            )
            assert sorted(answer.status for answer in answers) == [200, 412]
            refused = next(answer for answer in answers if answer.status == 412)
            assert (await refused.json())["error"]["code"] == "precondition_failed"
            settings, changed = await read(client)
            won = bodies[0] if answers[0].status == 200 else bodies[1]
            assert settings["served"] == {"weights": won["served"]}
            assert settings["activation"] == won.get("activation")
            assert changed != etag
            # An update without the header does not look at the settings.
            assert (await client.post(UPDATE, json={"activation": None})).status == 200

    with closing(value):
        asyncio.run(run())


def test_a_conditional_update_waits_for_a_training_commit_that_read_the_old_rule(tmp_path, monkeypatch) -> None:
    value, _, _ = trained(tmp_path)
    decided, commit = threading.Event(), threading.Event()
    commits = TrainingCommits.commit_saved_artifact

    def held(*args, **kwargs) -> None:
        decided.set()
        assert commit.wait(30)
        commits(*args, **kwargs)

    async def run() -> None:
        async with TestClient(TestServer(create_app(value))) as client:
            before, etag = await read(client)
            monkeypatch.setattr(TrainingCommits, "commit_saved_artifact", held)
            training = asyncio.create_task(asyncio.to_thread(train, value, 2))
            assert await asyncio.to_thread(decided.wait, 30)
            update = asyncio.create_task(client.post(UPDATE, json={"activation": NEVER}, headers={"If-Match": etag}))
            early, _ = await asyncio.wait({update}, timeout=0.3)
            commit.set()
            answer = await update
            await training
            # The commit activates its artifact by the rule ``always``, so an update in between would have been lost.
            assert not early and answer.status == 412
            after, _ = await read(client)
            assert after["served"] != before["served"]
            assert after["activation"] is None

    with closing(value):
        asyncio.run(run())


def test_the_etag_follows_training_and_the_serving_flag(tmp_path) -> None:
    value, _, _ = trained(tmp_path)

    async def run() -> None:
        async with TestClient(TestServer(create_app(value))) as client:
            _, before = await read(client)
            await asyncio.to_thread(train, value, 2)
            _, after = await read(client)
            assert after != before
            stale = await client.post(UPDATE, json={"served": {}}, headers={"If-Match": before})
            assert stale.status == 412
            settings, etag = await read(client)
            assert settings["serves"] is True and etag == after
            assert (await client.post(UPDATE, json={"served": {}}, headers={"If-Match": after})).status == 200
            settings, etag = await read(client)
            assert settings["serves"] is False and settings["served"] == {"weights": {}} and etag != after

    with closing(value):
        asyncio.run(run())


def test_a_refused_field_leaves_every_other_field_unchanged(tmp_path) -> None:
    value, active, _ = trained(tmp_path)
    valid = {"activation": NEVER, "serving_config": {"weights": {"temperature": 0.5}}}

    async def run() -> None:
        async with TestClient(TestServer(create_app(value))) as client:
            before = await read(client)
            steps = len(value.lifecycle.registry.require("math").store.history())
            refused: list[tuple[dict, int]] = [
                ({**valid, "served": {active: 50, "missing": 50}}, 404),
                ({**valid, "served": {active: 50}}, 400),
                ({**valid, "served": [active]}, 400),
                ({**valid, "served": {active: 100}, "component": "other"}, 400),
                ({**valid, "serving_config": {"weights": {"unknown": 1}}, "served": {}}, 400),
                ({**valid, "activation": {"module": "unknown"}, "served": {}}, 400),
                ({**valid, "activation": {"module": "evaluated", "config": {"min_mean_score": 1}}}, 400),
            ]
            for body, status in refused:
                answer = await client.post(UPDATE, json=body)
                assert answer.status == status, (body, await answer.text())
                assert await read(client) == before, body
            assert len(value.lifecycle.registry.require("math").store.history()) == steps

    with closing(value):
        asyncio.run(run())


def test_the_same_update_completes_one_that_stopped_between_its_two_writes(tmp_path, monkeypatch) -> None:
    value, active, root = trained(tmp_path)
    body = {"serving_config": {"weights": {"temperature": 0.5}}, "served": {root: 100}}

    def stopped(*args: object) -> None:
        raise CommitPendingError("a training result waits")

    async def run() -> None:
        async with TestClient(TestServer(create_app(value))) as client:
            with monkeypatch.context() as patch:
                patch.setattr(value.serving, "set_served", stopped)
                answer = await client.post(UPDATE, json=body)
                assert answer.status == 409 and (await answer.json())["error"]["retryable"] is True
            settings, _ = await read(client)
            assert settings["serving_config"] == body["serving_config"]
            assert settings["served"] == {"weights": {active: 100}}
            assert (await client.post(UPDATE, json=body)).status == 200
            assert (await read(client))[0]["served"] == {"weights": {root: 100}}

    with closing(value):
        asyncio.run(run())


@pytest.mark.parametrize("header", ["*", "abc", '""', 'W/"abc"', '"a", "b"'])
def test_an_if_match_that_is_not_one_strong_etag_is_refused(tmp_path, header) -> None:
    value, _, _ = serving_dispatcher(tmp_path)

    async def run() -> None:
        async with TestClient(TestServer(create_app(value))) as client:
            assert (await client.post("/reef/scenarios", json={"name": "math"})).status == 201
            before = await read(client)
            answer = await client.post(UPDATE, json={"activation": NEVER}, headers={"If-Match": header})
            assert answer.status == 400 and "If-Match" in await answer.text()
            unknown = await client.post(UPDATE, json={"activation": NEVER}, headers={"If-Match": '"another"'})
            assert unknown.status == 412
            assert await read(client) == before

    with closing(value):
        asyncio.run(run())


class StopError(Exception):
    """The process stops after the settings are stored and before what the scenario serves changes."""


CHANGES = st.fixed_dictionaries(
    {},
    optional={
        "activation": st.sampled_from([None, NEVER]),
        "serving_config": st.sampled_from([0.5, 2.0]).map(lambda value: {"weights": {"temperature": value}}),
        "served": st.sampled_from([(), (0,), (1,), (0, 1)]),
    },
).filter(bool)


@settings(max_examples=15, deadline=None)
@given(
    st.lists(st.tuples(st.sampled_from(["read", "update", "conditional", "stopped"]), CHANGES), min_size=1, max_size=8)
)
def test_an_update_applies_as_a_whole_exactly_when_its_digest_is_current(steps) -> None:
    """Any order of reads, updates and updates that stop between the two writes, against a model of the document."""
    with TemporaryDirectory() as directory:
        value, active, root = trained(Path(directory))
        evaluations = assemble_evaluations(value)

        def document() -> dict:
            return value.settings.scenario_settings("math")

        with closing(value):
            expected = {key: document()[key] for key in UPDATED_FIELDS}
            known = settings_digest(document())
            for kind, drawn in steps:
                changes = dict(drawn)
                if "served" in changes:
                    chosen = [(active, root)[index] for index in changes["served"]]
                    changes["served"] = {item: 100 // len(chosen) for item in chosen}
                current = settings_digest(document())
                if kind == "read":
                    known = current
                    continue
                stopped = kind == "stopped" and "served" in changes
                digest = known if kind == "conditional" else None
                try:
                    with (
                        patch.object(value.serving, "set_served", side_effect=StopError) if stopped else nullcontext()
                    ):
                        update_scenario(value, evaluations, "math", changes, expected_digest=digest)
                    assert not stopped and digest in (None, current)
                except ScenarioChangedError:
                    assert digest not in (None, current)
                    changes = {}
                except StopError:
                    changes.pop("served")
                served = changes.pop("served", None)
                expected.update(changes)
                if served is not None:
                    expected.update(serves=bool(served), served={"weights": served})
                assert {key: document()[key] for key in UPDATED_FIELDS} == expected


def test_creations_of_one_name_at_the_same_time_agree_on_one_start(tmp_path) -> None:
    value, _, _ = serving_dispatcher(tmp_path)

    async def run() -> None:
        async with TestClient(TestServer(create_app(value))) as client:
            bodies = [{"name": "new", "model": f"provider/{size}"} for size in ("small", "large")] * 4
            for _ in range(2):  # The second round is the same creations again, as after lost answers.
                answers = await asyncio.gather(*(client.post("/reef/scenarios", json=body) for body in bodies))
                start = (await (await client.get("/reef/scenarios/new/settings")).json())["start"]
                for body, answer in zip(bodies, answers, strict=True):
                    if start["inputs"] == {MODEL_INPUT: body["model"]}:
                        assert answer.status in (200, 201) and (await answer.json())["start"] == start
                    else:
                        assert answer.status == 409
                created.append([answer.status for answer in answers].count(201))
            assert created == [1, 0]

    created: list[int] = []
    with closing(value):
        asyncio.run(run())
