"""Run the round script of a weight recipe directory as Reef runs it in a round, against a Reef app with a stub
trainer, without Harbor or Docker.

``ServedReef`` serves the app on a port of this host. ``run_round`` starts a run of a recipe directory on the
scenario ``s`` and runs ``src/run.py`` of its round 0 as a process, with the round's environment variables and
``round.json``. ``registered_trajectories`` reads the set that a round registered. ``bearer`` is the header of a
round token that the app accepts.
"""

from __future__ import annotations

import json
import os
import shutil
import time
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path

from reef.artifact.backend import DefaultStart
from reef.control.api.app import create_app
from reef.control.operations.recipe_sets import MAX_SET_RECORDS
from reef.control.recipe.rounds.models import SetPlan
from reef.control.recipe.rounds.store import scenario_recipe_rounds, scenario_recipe_runs
from reef.control.recipe.rounds.worker import RoundTrialWorker, named_models_url, round_routes_url, served_model_url
from reef.core.http.auth import RoundCredential, round_token_for
from reef.core.recipe_rounds.manifest import read_recipe_manifest
from reef.core.recipe_rounds.report_schema import read_report_schema
from reef.core.work.recipe_rounds import RoundWork
from reef.inference.named_models import NamedModels
from reef.storage.data.queries import ItemFilter
from reef.storage.data.training_job import TrainingJob
from tests.support.records import inference, report
from tests.support.runtime_stubs import RecordedJob, StubInferenceRuntime, StubTrainingComponent, live_objects
from tests.support.script_process import run_script
from tests.support.served_app import Served
from tests.support.trajectory_uploads import UploadComponent, dispatcher_for

REPO_ROOT = Path(__file__).resolve().parents[2]
TOKEN = "service-token"
REPLY = {"choices": [{"message": {"role": "assistant", "content": "It is 4."}, "finish_reason": "stop"}]}


def bearer(run_id: str, phase: str, *, round: int = 0, attempt: int = 1) -> dict[str, str]:
    """The header of the round token of ``phase`` for ``attempt`` of ``round`` of the run ``run_id`` of ``s``."""
    credential = RoundCredential("s", run_id, round, attempt, phase, int(time.time()) + 600)  # type: ignore[arg-type]
    return {"Authorization": f"Bearer {round_token_for(TOKEN, credential)}"}


class SavingComponent(UploadComponent):
    """An upload component whose jobs save one checkpoint, so that each finished job publishes an artifact."""

    def train(self, job: TrainingJob):
        super().train(job)
        return StubTrainingComponent.train(self, job)


class ServedReef:
    """A Reef app with a stub trainer, served on a port of this host: its ``dispatcher``, and the jobs that its
    trainer, the ``component``, ran, in ``batches``. The engine at ``model_url`` answers the calls to the served model; the default is an
    address that no engine answers at. ``named_models`` are the models of ``inference.models``."""

    def __init__(
        self, tmp_path: Path, *, model_url: str = "http://inference-runtime", named_models: NamedModels | None = None
    ) -> None:
        self.batches: list[RecordedJob] = []
        self.component = component = SavingComponent(self.batches, DefaultStart())
        component.checkpoint_root = tmp_path / "checkpoints"
        runtime = StubInferenceRuntime(model_url, shared_by_training_scenarios=True)
        self.dispatcher = dispatcher_for(tmp_path, live=live_objects(component, runtime))
        self.dispatcher.lifecycle.round_loop.stop()
        self.served = Served(create_app(self.dispatcher, tokens=TOKEN, named_models=named_models))

    def close(self) -> None:
        self.served.close()
        self.dispatcher.close()

    def wait_for_job(self, timeout_s: float = 120) -> RecordedJob:
        """The first job that the trainer ran."""
        deadline = time.monotonic() + timeout_s
        while not self.batches:
            if time.monotonic() > deadline:
                raise TimeoutError("timed out waiting for the training job")
            time.sleep(0.1)
        return self.batches[0]


def run_round(
    tmp_path: Path,
    reef: ServedReef,
    recipe: str | Path,
    config: dict,
    *,
    serving_artifact: str | None = None,
    served_before: Sequence[str] = (),
    run_id: str | None = None,
) -> str:
    """Start a run of ``recipe`` with ``config`` on the scenario ``s``, and run its round 0 as Reef runs it, with
    ``serving_artifact`` as the artifact that serves when the round starts; return the run's ID. ``served_before``
    are the versions that the rounds before kept in the script's state, oldest first. ``recipe`` is the name of a
    recipe of ``recipes/``, or a recipe directory. With ``run_id``, run the script of round 0 of that run again."""
    dispatcher, served = reef.dispatcher, reef.served
    directory = recipe if isinstance(recipe, Path) else REPO_ROOT / "recipes" / recipe / "recipe"
    manifest = read_recipe_manifest(directory)
    current = dispatcher.lifecycle.registry.get_or_create("s")
    target = next(row["component"] for row in current.artifact_catalog.artifacts() if row["active"])
    if run_id is None:
        with dispatcher.lifecycle.access.locked("s") as current:
            run = scenario_recipe_runs(current).start(
                "0" * 64,
                target,
                {**manifest.config, **config},
                actions=manifest.permissions.actions,
                objectives=manifest.permissions.objectives,
                report_schema=read_report_schema(directory, manifest),
            )
            run_id = run.run_id
            rounds = scenario_recipe_rounds(current, run_id)
            rounds.open(0, 1, None, None)
            if served_before:
                rounds.write_state("state", "versions", list(served_before))
    work = RoundWork(
        run_id=run_id,
        round=0,
        attempt=1,
        source="0" * 64,
        config={**manifest.config, **config},
        start_artifact=None,
        serving_artifact=serving_artifact,
        history=(),
        carry=None,
        expires_at=int(time.time()) + 600,
    )
    round_file = tmp_path / "round.json"
    round_file.write_text(json.dumps(RoundTrialWorker.context(manifest, work).document(for_tests=False)))
    credential = RoundCredential("s", run_id, 0, 1, "src", work.expires_at)
    environ = {
        **os.environ,
        "REEF_RECIPE_API_URL": round_routes_url(f"http://127.0.0.1:{served.port}", "s"),
        "REEF_MODELS_URL": named_models_url(f"http://127.0.0.1:{served.port}", "s"),
        "REEF_MODEL_GATEWAY_URL": served_model_url(f"http://127.0.0.1:{served.port}", "s"),
        "REEF_RECIPE_TOKEN": round_token_for(TOKEN, credential),
        "REEF_ROUND_FILE": str(round_file),
    }
    script = directory / manifest.src.entry
    finished = run_script([str(script)], env=environ, timeout=300)
    if finished.returncode != 0:
        raise RuntimeError(f"src/run.py of {recipe} failed: {finished.stderr}")
    return run_id


def recipe_with_small_sets(tmp_path: Path, recipe: str, set_records: int) -> Path:
    """A copy of the recipe directory of ``recipe`` whose script registers at most ``set_records`` records in one set, in
    place of Reef's limit, which the script must name. A job of several sets then needs few records."""
    directory = tmp_path / "recipe"
    shutil.copytree(REPO_ROOT / "recipes" / recipe / "recipe", directory)
    script = directory / "src" / "run.py"
    text, limit = script.read_text(), f"\nSET_RECORDS = {MAX_SET_RECORDS}\n"
    if text.count(limit) != 1:
        raise ValueError(f"the script of {recipe} does not name Reef's limit of {MAX_SET_RECORDS} records")
    script.write_text(text.replace(limit, f"\nSET_RECORDS = {set_records}\n"))
    return directory


def accept_reports(dispatcher, count: int, *, artifact_id: str | None = None, **payload: object) -> None:
    """``count`` calls that the version ``artifact_id`` of the served model answered, each with a report of
    ``payload``, such as its ``metadata``."""
    for number in range(count):
        messages = [{"role": "user", "content": f"What is {number} + 4?"}]
        called = inference(f"i{number}", scenario="s", messages=messages, response=REPLY)
        dispatcher.records.accept_record(replace(called, artifact_id=artifact_id))
        dispatcher.records.accept_record(report(f"r{number}", f"i{number}", scenario="s", **payload))


def set_plan(reef: ServedReef, run_id: str, key: str) -> SetPlan | None:
    """The plan of the set that the ``register_set`` request ``key`` of the run ``run_id`` wrote, or None."""
    store = reef.dispatcher.data.store
    found = store.stored_sets.read("s", "trajectory_set", source_key=f"recipe-round:s:{run_id}:{key}")
    with reef.dispatcher.lifecycle.access.locked("s") as current:
        return scenario_recipe_rounds(current, run_id).set_plan(key, found[0].name) if found else None


def set_plan_sizes(reef: ServedReef, run_id: str, prefix: str, count: int) -> list[int | None]:
    """The number of records of the ``register_set`` requests ``<prefix>-0`` to ``<prefix>-<count - 1>`` of round 0
    of the run ``run_id``; None for a key that no request used."""
    plans = [set_plan(reef, run_id, f"{prefix}-{index}") for index in range(count)]
    return [None if plan is None else plan.records for plan in plans]


def registered_trajectories(reef: ServedReef, run_id: str, key: str) -> list[dict]:
    """The trajectories of the set that the ``register_set`` request ``key`` of the run ``run_id`` wrote."""
    plan = set_plan(reef, run_id, key)
    if plan is None:
        raise LookupError(f"the run registered no set {key!r}")
    items = reef.dispatcher.data.store.query("s", ItemFilter(kind="trajectory", trajectory_set=plan.set_name))
    return [dict(item.content) for item in items]


def finish_reason(reef: ServedReef, run_id: str) -> str | None:
    """The reason with which the round of the run ``run_id`` that is open now finished the run, or None."""
    with reef.dispatcher.lifecycle.access.locked("s") as current:
        return scenario_recipe_rounds(current, run_id).current().finish_reason


def current_resume(reef: ServedReef, run_id: str):
    """When the round of the run ``run_id`` that is open now asked to open the next round."""
    with reef.dispatcher.lifecycle.access.locked("s") as current:
        return scenario_recipe_rounds(current, run_id).current().resume
