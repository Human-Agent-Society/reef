"""The pipeline of one recipe in memory: calls and reports in, samples and jobs out, with no server or GPU."""

from __future__ import annotations

import os
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from reef.config.parsing import mounted_recipe_settings, service_config_from_mapping
from reef.config.training import training_deployment_for
from reef.control.api.request_handling import normalize_request_payload
from reef.control.recipe import Recipe, WeightTrainingRecipe
from reef.control.trainers.pipeline import TrainingPipeline
from reef.core.job_data import JobData, Sample
from reef.core.records_types import AgentRecord, RequestType
from reef.core.trajectory.index import TrajectoryIndex
from reef.deploy.orchestrator import load_deployment
from reef.deploy.scenario_cli import recipe_object
from reef.deploy.server.startup_recipes import recipe_of
from reef.protocol.reports import ReportValidationError, validate_report_payload
from reef.samples.context import PipelineContext
from reef.train.component import training_backend_facts
from reef.train.slime_backend import objectives as slime_objectives
from reef.train.slime_backend.signals import TrainingSignal as SlimeTrainingSignal
from reef.train.tinker_backend import objectives as tinker_objectives
from reef.train.tinker_backend.signals import TrainingSignal as TinkerTrainingSignal


@dataclass(frozen=True)
class OfflineJob:
    """The data and the parameters of one training job, as control submits the job to the training service.

    Values: ``data`` is the job data that the recipe's jobs class made from the waiting samples.
    ``parameters`` are the job's parameters (``Jobs.job_parameters``), such as its ``objective``.
    Purpose: ``OfflinePipeline.next_job`` makes it, and ``OfflinePipeline.prepare`` reads it.
    """

    data: JobData
    parameters: Mapping[str, Any]


class OfflinePipeline:
    """The pipeline of one recipe for one scenario, in memory, for a recipe's tests.

    Values: ``recipe`` is the recipe, and ``pipeline`` is its pipeline for the scenario ``scenario``, built from the
    recipe's stages as control builds it. ``backend`` is the ``WeightAlgorithm.backend`` key of the training backend
    that the jobs are for: ``slime``, or ``tinker`` for the Tinker and Spindle backends; None for a backend that runs
    only built-in algorithms, or for a recipe that trains no weights. A job names the recipe's algorithm class of
    that backend (``WeightTrainingRecipe.parameters_by_kind``). ``records`` holds each call and report that the
    pipeline read, by ID, in order.
    Purpose: a test makes calls (``call``) and reports (``report``), and reads what the recipe makes of them: the
    waiting samples (``samples``), the next automatic job (``next_job``) and the objective's result for that job
    (``prepare``). Nothing here starts a process, opens a store or calls a model.

    ``report`` checks a report as control does before it stores one, and raises ``ReportValidationError`` where
    control returns 400. The pipeline makes each sample at once, also a judged one, and runs the rounds of a
    generated-task stage at once.
    """

    def __init__(self, recipe: Recipe, *, backend: str | None = None, scenario: str = "test") -> None:
        self.recipe = recipe
        self.backend = backend
        self.scenario = scenario
        parameters = recipe.parameters_by_kind(backend) if isinstance(recipe, WeightTrainingRecipe) else {}
        context = PipelineContext(
            scenario, recipe.report_type, training_mode=recipe.training_mode, job_parameters=parameters
        )
        self.pipeline: TrainingPipeline = TrainingPipeline.of(recipe.stages(), context)
        self.records: dict[str, AgentRecord] = {}
        self.trajectories = TrajectoryIndex()

    @classmethod
    def from_deployment(cls, path: str | Path, recipe_path: str | Path, *, scenario: str = "test") -> OfflinePipeline:
        """The pipeline of the weight-training recipe of the recipe file at ``recipe_path`` on the deployment of the
        deployment file at ``path``.

        Both files are read as ``reef serve`` and ``reef scenario mount`` read them, environment variables included,
        and the recipe is loaded as control loads a mounted recipe (``reef.deploy.server.startup_recipes.recipe_of``): its
        ``recipe.config``, ``pipeline`` and ``activation`` sections apply. The jobs are for the deployment's training
        backend, whose facts give ``backend``. The training backend and the inference engines are not started.
        ``ValueError``: the recipe does not train weights, or the deployment names no training backend.
        """
        loaded = load_deployment(str(path), None)
        if loaded.listener is not None:
            # Nothing serves here: release the port that reef.port 0 bound.
            loaded.listener.close()
        settings = service_config_from_mapping(loaded.resolved)
        mounted = mounted_recipe_settings(recipe_object(Path(recipe_path)))
        recipe = recipe_of(mounted, settings, os.environ)
        if not isinstance(recipe, WeightTrainingRecipe):
            raise ValueError(f"{recipe_path} selects {mounted.recipe!r}, which is not a weight-training recipe")
        if settings.training_backend is None:
            raise ValueError(f"{path} names no training.backend: the deployment trains no weights")
        component_config = training_deployment_for(settings.training_backend).component_config(asdict(settings))
        facts = training_backend_facts(component_config, model_path=str(settings.model_path))
        return cls(recipe, backend=facts.algorithm_backend, scenario=scenario)

    def call(
        self,
        messages: Sequence[Mapping[str, Any]],
        reply: str | None = None,
        *,
        response: Mapping[str, Any] | None = None,
        tools: Sequence[Mapping[str, Any]] | None = None,
        model: str = "model",
        artifact_id: str | None = None,
        record_id: str | None = None,
    ) -> str:
        """Read one chat completion that the served model answered; return its record ID, the call's receipt.

        ``messages`` is the request's message list, and the model's answer is ``response``, a chat completion body,
        or else one assistant message with the text ``reply``. A call whose messages extend an earlier call's
        messages and answer continues that call's trajectory, as in a live scenario. ``artifact_id`` is the artifact
        that answered, as each stored call names it. ``ValueError``: both or neither of ``reply`` and ``response``.
        """
        if (reply is None) == (response is None):
            raise ValueError("give the answer as reply or as response, not both")
        answer = (
            response if response is not None else {"choices": [{"message": {"role": "assistant", "content": reply}}]}
        )
        payload: dict[str, Any] = {"model": model, "messages": [dict(message) for message in messages]}
        if tools is not None:
            payload["tools"] = [dict(tool) for tool in tools]
        if artifact_id is not None:
            payload["artifact_id"] = artifact_id
        payload["response"] = dict(answer)
        record = AgentRecord.create(
            scenario=self.scenario,
            request_type=RequestType.INFERENCE,
            payload=payload,
            agent_record_id=record_id,
            artifact_id=artifact_id,
        )
        self.trajectories.add(record)
        return self.push(record)

    def report(
        self,
        references: Sequence[str],
        *,
        score: float | None = None,
        feedback: str | Mapping[str, Any] | None = None,
        metadata: Mapping[str, Any] | None = None,
        record_id: str | None = None,
    ) -> str:
        """Read one report about the calls ``references``; return its record ID.

        The body is ``POST /reef/report``'s: ``score``, ``feedback`` and ``metadata``, whose keys hold the fields of
        the recipe's report type. The report is checked as control checks it: the base rules, the recipe's report
        type, and each reference the last call of a trajectory of this pipeline. ``ReportValidationError``: control
        would refuse the report with 400; the pipeline does not read it.
        """
        body: dict[str, Any] = {"references": list(references)}
        if score is not None:
            body["score"] = score
        if feedback is not None:
            body["feedback"] = feedback
        if metadata is not None:
            body["metadata"] = dict(metadata)
        try:
            payload, parsed_references = normalize_request_payload(RequestType.REPORT, body)
        except ValueError as exc:
            raise ReportValidationError(str(exc)) from exc
        validate_report_payload(payload)
        if self.recipe.report_type is not None:
            self.recipe.report_type.from_dict(payload)
        if len(set(parsed_references)) != len(parsed_references):
            raise ReportValidationError("report references must be unique")
        for reference in parsed_references:
            source = self.records.get(reference)
            if source is None or source.request_type is not RequestType.INFERENCE:
                raise ReportValidationError(f"report reference {reference!r} must identify a call of this pipeline")
            inner = set(parsed_references) & set(self.trajectories.trajectory(reference)) - {reference}
            if inner:
                raise ReportValidationError(
                    f"report references {sorted(inner)!r} inside the trajectory that ends at {reference!r}; "
                    "reference only the last call of each trajectory"
                )
        record = AgentRecord.create(
            scenario=self.scenario,
            request_type=RequestType.REPORT,
            payload=payload,
            agent_record_id=record_id or uuid.uuid4().hex,
            references=parsed_references,
        )
        return self.push(record)

    def push(self, record: AgentRecord) -> str:
        """Read one record that the test made itself, such as an imported record; return its ID."""
        if record.agent_record_id in self.records:
            raise ValueError(f"the pipeline read the record {record.agent_record_id!r} already")
        self.records[record.agent_record_id] = record
        self.pipeline.push(record)
        return record.agent_record_id

    def samples(self) -> tuple[Sample, ...]:
        """The samples that wait for an automatic job, oldest first: what the recipe made of the reports so far."""
        self.pipeline.produce()
        self.pipeline.advance()
        return tuple(sample for _, sample in self.pipeline.auto_entries())

    def next_job(self) -> OfflineJob | None:
        """The next automatic job, as control would submit it now; None while fewer than ``job-samples`` samples
        wait. The job's samples no longer wait: the next call makes the job after it."""
        self.pipeline.produce()
        job_samples = self.pipeline.jobs.job_samples
        if not self.pipeline.ready(job_samples):
            return None
        data = self.pipeline.build_job_data(job_samples)
        evaluation_tasks = self.pipeline.classic_recipe.evaluation_tasks(self.pipeline.queries)
        job = OfflineJob(data, dict(self.pipeline.jobs.job_parameters(data, evaluation_tasks)))
        self.pipeline.acknowledge(data.data_id)
        return job

    def prepare(
        self, job: OfflineJob, state: Mapping[str, Any] | None = None
    ) -> SlimeTrainingSignal | TinkerTrainingSignal:
        """The result of the job's algorithm for the job's data on ``backend``, as the training service computes it
        before it trains: ``prepare_job(job.data, state)`` of the algorithm that ``job.parameters["objective"]`` names.

        The algorithm is resolved as ``backend`` resolves it: a built-in name, else a ``package.module:Name``
        reference. ``state`` is the algorithm's state after the jobs before; empty for the first job. Neither the
        loss nor a model runs. ``ValueError``: ``backend`` is neither ``slime`` nor ``tinker``, or the backend does not
        resolve the algorithm.
        """
        objective = job.parameters.get("objective")
        if not isinstance(objective, str) or not objective:
            raise ValueError(f"the job parameters name no objective: {dict(job.parameters)!r}")
        if self.backend == "slime":
            return slime_objectives.resolve_objective(objective).prepare_job(job.data, state or {})
        if self.backend == "tinker":
            return tinker_objectives.resolve_objective(objective).prepare_job(job.data, state or {})
        raise ValueError(f"the pipeline's backend is {self.backend!r}: give OfflinePipeline slime or tinker")

    def close(self) -> None:
        """Stop the stages' workers, if any. Calling it more than one time is safe."""
        self.pipeline.close()
