"""The job of a training request, with fixed values: its ID, its data and its parameters.

A person can submit a request again after an upgrade of Reef, and a restarted control submits a waiting request again.
Both must name the job that the training service accepted before. So each case compares a job with values that an
earlier Reef wrote. Do not change a value: a new value makes a second job of an accepted request.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import pytest
from tests.support.component_trainers import (
    HARNESS,
    WEIGHTS,
    ComponentJobs,
    Dispatchers,
    _scenario,
    checked_commit,
    finish_job,
)
from tests.support.harbor_tasks import task_for
from tests.support.request_training import atif, scenario_samples
from tests.support.runtime_stubs import StubInferenceRuntime

from reef.control.dispatcher import Dispatcher
from reef.control.scenario.live_objects import LiveObjects
from reef.control.scenario.scenario import Scenario
from reef.core.tasks.harbor import write_harbor_task
from reef.core.training_request import TrainingRequest
from reef.protocol.samples import TaskSample
from reef.storage.data.items import NewItem
from reef.storage.data.job_data import JobDataRef, SampleBatches
from reef.storage.data.job_directories import JobDirectories
from reef.storage.data.training_job import TrainingJob

pytestmark = pytest.mark.integration

#: More samples than one batch of a request's data holds.
MANY = tuple(f"many-{index:03}" for index in range(130))


@dataclass(frozen=True)
class Case:
    """A request for ``component`` and the job that it makes.

    ``fields`` are the request's JSON fields. ``job_id``, ``data_key`` and ``parameters`` are the job's; ``rows`` names
    each row of its data: a trajectory as ``<session>/<group>`` and a task by its directory. ``batches`` holds the
    number of stored samples in each batch of the data, and ``consumed`` the samples that the commit names, by default
    each sample of the request.
    """

    component: str
    fields: Mapping[str, Any]
    job_id: str
    data_key: str
    rows: tuple[str, ...]
    batches: tuple[int, ...] = (1,)
    parameters: Mapping[str, Any] = field(default_factory=dict)
    consumed: tuple[str, ...] | None = None


def store_samples(dispatcher: Dispatcher, scenario: str, directory: Path) -> None:
    """Store what the cases name: uploads with and without a group, the samples that a trainer's older stages made, and
    tasks. The trainer that owns the scenario's unnamed stores has the empty component."""
    samples = scenario_samples(dispatcher, scenario)
    used = {"scenarios": {scenario: "train"}}

    def trajectory(item_id: str, **metadata: Any) -> NewItem:
        return NewItem(item_id, atif(item_id), {"kind": "trajectory", **used, **metadata})

    def owned(item_id: str, component: str, **metadata: Any) -> NewItem:
        return trajectory(item_id, origin={"scenario": scenario, "component": component, "records": []}, **metadata)

    samples.data.create(
        samples.owner,
        [
            trajectory("first"),
            trajectory("second"),
            trajectory("third"),
            trajectory("fourth", group_id="own"),
            owned("of-harness", HARNESS, group="pair"),
            owned("of-owner", "", group="pair"),
            owned("of-owner-own", "", group="pair", group_id="own"),
            *(trajectory(item_id) for item_id in MANY),
        ],
    )
    for index, name in enumerate(("task-b", "task-a")):
        task = write_harbor_task(task_for(name, f"record-{index}", 9000 + index), directory)
        samples.data.create(samples.owner, [NewItem(name, task, {"kind": "task", **used})])


def row_name(sample: Any) -> str:
    if isinstance(sample, TaskSample):
        return sample.task_path.name
    return f"{sample.trajectory['session_id']}/{sample.group_id or ''}"


@pytest.fixture
def batch_sizes(monkeypatch: pytest.MonkeyPatch) -> list[tuple[int, ...]]:
    """The sizes of the batches of each data directory that control writes."""
    sizes: list[tuple[int, ...]] = []
    write_batches = JobDirectories.write_batches

    def recorded(self: JobDirectories, data_id: str, batches: SampleBatches, workers: int | None = None) -> JobDataRef:
        sizes.append(tuple(len(batches.read_batch(index)) for index in range(batches.batch_count)))
        return write_batches(self, data_id, batches, workers)

    monkeypatch.setattr(JobDirectories, "write_batches", recorded)
    return sizes


@pytest.fixture
def dispatchers(tmp_path: Path) -> Iterator[Dispatchers]:
    opened = Dispatchers(tmp_path)
    yield opened
    opened.close()


def run(scenario: Scenario, backends: Mapping[str, Any], case: Case, request_id: str) -> tuple[TrainingJob, list[str]]:
    """File the request of ``case`` and commit its job to the end; the job, and the samples that its submission
    consumed."""
    body = {"text": "train", "session": "s-1", "artifact_id": "a-1", "component": case.component, **case.fields}
    scenario.training_requests.file(TrainingRequest.from_json(body, request_id=request_id))
    result = checked_commit(scenario, case.component)
    assert result is not None
    scenario.training_commits.commit(result, component=case.component)
    consumed = scenario.store.history()[-1].consumed_ids
    assert request_id in consumed
    finish_job(scenario, case.component)
    prefix = "sample:"
    return backends[case.component].submitted[-1], sorted(
        item.removeprefix(prefix) for item in consumed if item.startswith(prefix)
    )


def check(
    case: Case, name: str, scenario: Scenario, backends: Mapping[str, Any], batch_sizes: list[tuple[int, ...]]
) -> TrainingJob:
    """Run ``case`` as the request ``request-<name>`` and compare its job with the values of ``case``."""
    batch_sizes.clear()
    job, consumed = run(scenario, backends, case, f"request-{name}")
    assert job.job_id == case.job_id
    assert (job.request_id, job.component) == (f"request-{name}", case.component)
    data = job.data.read()
    assert tuple(row_name(sample) for sample in data.samples) == case.rows
    assert (data.data_id, job.data.key) == (f"{scenario.name}:request:request-{name}", case.data_key)
    assert batch_sizes == [case.batches]
    assert dict(job.parameters) == case.parameters
    expected = case.fields.get("samples", ()) if case.consumed is None else case.consumed
    assert consumed == sorted(expected)
    return job


#: The jobs of a scenario of two components, in the order of their requests. The trainer of ``weights`` owns the
#: samples without a component name.
TWO_COMPONENTS = {
    "trajectories": Case(
        WEIGHTS,
        {"samples": ["third", "first", "fourth"]},
        "e83ccf39c4d4adc157348d7e559608091d0e20be0f5cbeeda143189f172532cf",
        "71e8a41f43e14367e4526988a54d93cd487e2463e620d10830e72d04292ee762",
        ("first/", "third/", "fourth/own"),
        batches=(3,),
    ),
    "groups": Case(
        WEIGHTS,
        {"samples": ["of-owner", "of-owner-own", "second"]},
        "88fb8b624ab0628095abdfb4fb453ff38c3289b0f632841250dc31a209d6df39",
        "4d73bb0bc13ee1a4a9adffd3a513e4e7f52deec0e6f7d7e5f056476952887b24",
        ("second/", "of-owner/pair", "of-owner-own/own"),
        batches=(3,),
    ),
    "parameters": Case(
        WEIGHTS,
        {"samples": ["first"], "parameters": {"objective": "dpo", "algorithm_options": {"beta": 0.2}}},
        "f5c460cad00f8ef45addc86ebc42aa651fee67425862fa4970d486b64a0618e1",
        "4c6b52e4f83dd09f4cd3422628d994c21da33841e3deb2eac54b7c475a6df0d3",
        ("first/",),
        parameters={"algorithm_options": {"beta": 0.2}, "objective": "dpo"},
    ),
    "repeats": Case(
        WEIGHTS,
        {
            "samples": ["second", "third", "first"],
            "sources": [
                {"kind": "set", "name": "x", "repeat": 2.5, "positions": [0, 1]},
                {"kind": "set", "name": "y", "positions": [2]},
            ],
            "extra_positions": [0],
        },
        "b6d4623165d6507ed34920449dd31d1d12c6abf4d2df4e581b12f4395ee69a75",
        "90d77123e8b1f77cbda0eb7b2b66d6a0ad60dc18c1fb5c6c65c9ce4ca7139e29",
        ("first/", "second/", "third/", "second/", "third/", "second/"),
        batches=(3,),
    ),
    "tasks": Case(
        WEIGHTS,
        {"samples": ["task-a", "task-b"], "parameters": {"rollout": {"turns": 2}}},
        "c7fad86ec85bc8180613027327ff56c2da0a8f861c140a4f1b64506838ae314d",
        "b590b5e011ec21f21706df5aa73abef0676792bd7af7996cb5a2beb28657f20e",
        ("task-b", "task-a"),
        batches=(2,),
        parameters={"rollout": {"turns": 2}},
    ),
    "many": Case(
        WEIGHTS,
        {"samples": list(MANY)},
        "81acdfeb9d2798b20395e3511ee6596c32bfdc2e752f2624e43e8cd66ba7c3cf",
        "ab9d21c94275a107ae24dc3ecc9c32b3afac9bcc19b281165d5f5cc4fa5d8cbd",
        tuple(f"{item_id}/" for item_id in MANY),
        batches=(128, 2),
    ),
    "gone": Case(
        WEIGHTS,
        {"samples": ["first", "left-the-scenario"]},
        "531dab3b8e34ea825fdddd8844a8def5d77b05e759ec0809fa61f66e7c4c6178",
        "4c6b52e4f83dd09f4cd3422628d994c21da33841e3deb2eac54b7c475a6df0d3",
        ("first/",),
        consumed=("first",),
    ),
    "harness": Case(
        HARNESS,
        {"samples": ["third", "of-harness"], "parameters": {"objective": "agent", "steps": 3}},
        "44cd04743968528f04e99d565dc9f9cb25b6d1c9cc60505e0d67ba69232b9542",
        "bfc6bc486f2049ced6bd570ddf37bc5149be12c0b069b9c8e41dd80d0ae882e0",
        ("third/", "of-harness/pair"),
        batches=(2,),
        parameters={
            "objective": "agent",
            "request": {
                "artifact_id": "a-1",
                "id": "request-harness",
                "parameters": {"objective": "agent", "steps": 3},
                "requires": [],
                "session": "s-1",
                "text": "train",
            },
            "steps": 3,
        },
    ),
    "harness-without-samples": Case(
        HARNESS,
        {"text": "answer in French", "requires": [{"name": "jq", "kind": "binary"}]},
        "699f0705fcf9fcfbae7201d5ed7e8fd2c8a645370d611031d067c9b9e7036535",
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
        (),
        batches=(),
        parameters={
            "request": {
                "artifact_id": "a-1",
                "id": "request-harness-without-samples",
                "requires": [{"kind": "binary", "name": "jq"}],
                "session": "s-1",
                "text": "answer in French",
            }
        },
    ),
}
#: The jobs of a scenario of one component, by the component.
ONE_COMPONENT = {
    WEIGHTS: Case(
        WEIGHTS,
        {"samples": ["third", "of-owner"]},
        "13be95066cd3da6729080e541380c1f9538aa0c4e0588c32e64be5ff1caf4aae",
        "726c1ed01592a7c078a6dc4d0dd358cf9522e1896618c28eaec32b6472faf826",
        ("third/", "of-owner/pair"),
        batches=(2,),
    ),
    HARNESS: Case(
        HARNESS,
        {"samples": ["third", "of-owner"]},
        "033b8a8ea5dc18f15f3e512339041cbd0100d2822e569e11e02e7fabd7cb077a",
        "726c1ed01592a7c078a6dc4d0dd358cf9522e1896618c28eaec32b6472faf826",
        ("third/", "of-owner/pair"),
        batches=(2,),
        parameters={
            "request": {"artifact_id": "a-1", "id": "request-one", "requires": [], "session": "s-1", "text": "train"}
        },
    ),
}
#: The jobs that start from an artifact that their request names (``train_from``), whose ID differs in each run.
TRAIN_FROM = {
    WEIGHTS: Case(
        WEIGHTS,
        {"samples": ["first"]},
        "17c69a8d21b8f1149a551a09e305a6e758e2b9df7f748c8e87ac02f7c048ccb2",
        "4c6b52e4f83dd09f4cd3422628d994c21da33841e3deb2eac54b7c475a6df0d3",
        ("first/",),
    ),
    HARNESS: Case(
        HARNESS,
        {"samples": ["first"]},
        "a194dc61982a00dacf60c5729b939ea9fb7d301d0e58997eac34d07d9dd0be46",
        "4c6b52e4f83dd09f4cd3422628d994c21da33841e3deb2eac54b7c475a6df0d3",
        ("first/",),
        parameters={
            "request": {
                "artifact_id": "a-1",
                "id": "request-from-harness",
                "isolated": True,
                "requires": [],
                "session": "s-1",
                "text": "train",
            }
        },
    ),
}


def test_the_jobs_of_a_scenario_of_two_components(
    dispatchers: Dispatchers, batch_sizes: list[tuple[int, ...]], tmp_path: Path
) -> None:
    dispatcher, backends = dispatchers.open(hold_local_cycles=True)
    scenario = _scenario(dispatcher)
    store_samples(dispatcher, scenario.name, tmp_path / "tasks")
    root = scenario.artifact_selection()
    for name, case in TWO_COMPONENTS.items():
        check(case, name, scenario, backends, batch_sizes)
    for component, case in TRAIN_FROM.items():
        artifact = root.components[component]
        fields = {**case.fields, "train_from": artifact, "isolated": True}
        parameters = dict(case.parameters)
        if "request" in parameters:
            parameters["request"] = {**parameters["request"], "train_from": artifact}
        named = replace(case, fields=fields, parameters=parameters)
        job = check(named, f"from-{component}", scenario, backends, batch_sizes)
        assert job.train_from_artifact_id == artifact
        assert backends[component].started == f"{component} seed"


@pytest.mark.parametrize(
    ("component", "sample_ids", "reason"),
    [
        (WEIGHTS, ["of-harness"], "cannot train the samples"),
        (HARNESS, ["of-owner"], "cannot train the samples"),
        (HARNESS, ["task-a"], "cannot train the samples"),
        (WEIGHTS, ["first", "task-a"], "samples of one kind"),
        (WEIGHTS, ["first", "missing"], "holds no samples"),
        (WEIGHTS, [], "names no samples"),
    ],
)
def test_a_trainer_refuses_samples_that_it_cannot_train(
    dispatchers: Dispatchers, tmp_path: Path, component: str, sample_ids: list[str], reason: str
) -> None:
    dispatcher, _ = dispatchers.open(hold_local_cycles=True)
    scenario = _scenario(dispatcher)
    store_samples(dispatcher, scenario.name, tmp_path / "tasks")
    request = TrainingRequest(
        id="r", text="train", session="", artifact_id="", samples=tuple(sample_ids), component=component
    )
    with pytest.raises(ValueError, match=reason):
        scenario.trainer_for(component).check_request(request)


@pytest.mark.parametrize("component", [WEIGHTS, HARNESS])
def test_the_job_of_a_scenario_of_one_component(
    dispatchers: Dispatchers, batch_sizes: list[tuple[int, ...]], tmp_path: Path, component: str
) -> None:
    jobs = ComponentJobs(component, tmp_path / "candidates")
    live = (
        LiveObjects(runtime=StubInferenceRuntime(), training=jobs)
        if component == WEIGHTS
        else LiveObjects(harness=jobs)
    )
    dispatcher, _ = dispatchers.open(live=live, hold_local_cycles=True)
    scenario = _scenario(dispatcher)
    store_samples(dispatcher, scenario.name, tmp_path / "tasks")
    check(ONE_COMPONENT[component], "one", scenario, {component: jobs}, batch_sizes)
