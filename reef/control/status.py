"""The training status that ``GET /reef/status`` reports: each training scenario's commits, job data and job."""

from __future__ import annotations

import logging
from collections.abc import Mapping
from typing import Any

from reef.control.scenario.live_objects import LiveObjects, weight_component_name
from reef.control.scenario.registry import ScenarioRegistry
from reef.control.scenario.scenario import Scenario
from reef.control.trainers.job_loop import JobLoopState
from reef.control.training_errors import TrainingErrors, error_text

logger = logging.getLogger(__name__)


class TrainingStatus:
    """Build the training status from the registry and the recorded errors; ``live`` holds the runtime that the
    serving status asks."""

    def __init__(self, live: LiveObjects, registry: ScenarioRegistry, errors: TrainingErrors) -> None:
        self.live = live
        self.registry = registry
        self.errors = errors

    def build(self) -> Mapping[str, Any]:
        """Assemble the training status block, checking training health as it goes.

        Reading the status records state so a repeated read does not repeat
        a log line, so callers must expect a status read to have effects.
        """
        preload_errors = self.registry.preload_errors
        # A scenario whose status fails is left out and named in the error; the other scenarios report. Each failure
        # is logged once, while it lasts.
        _, last_build_error = self.errors.snapshot()
        logged = set((last_build_error or "").splitlines())
        scenarios: dict[str, dict[str, Any]] = {}
        failures: list[str] = []
        for scenario_name in self.registry.training_status_scenario_names:
            try:
                block = self.scenario_status(scenario_name)
            except Exception as exc:
                failures.append(f"{scenario_name}: {error_text(exc)}")
                if failures[-1] not in logged:
                    logger.exception("failed to build training status for scenario %r", scenario_name)
                continue
            if block is not None:
                scenarios[scenario_name] = block
        self.errors.set_status_build_error("\n".join(failures) or None)
        errors = self.training_errors()
        return {
            "error": "\n".join(errors) or None,
            "loaded_scenarios": len(self.registry.loaded_scenarios()),
            "preload_errors": preload_errors,
            "scenarios": scenarios,
            "serving": self.serving_status(),
        }

    def scenario_status(self, scenario_name: str) -> dict[str, Any] | None:
        current = self.registry.get_optional(scenario_name)
        if current is None:
            return None
        try:
            return self.instance_status(current)
        except RuntimeError:
            # A reload can replace the instance and close it while this read runs: read the new instance then.
            replacement = self.registry.get_optional(scenario_name)
            if replacement is None or replacement is current:
                raise
            return self.instance_status(replacement)

    def instance_status(self, current: Scenario) -> dict[str, Any]:
        """The status block of the loaded instance ``current``."""
        runtime = current.runtime
        stepping_trainer = current.trainer
        job_data_ready = stepping_trainer.job_data_ready()
        # The stepping trainer's status is read once and reported again in its component block.
        stepping_pipeline_status = stepping_trainer.pipeline_status()
        pipeline = dict(stepping_pipeline_status)
        if "manual" in stepping_trainer.pipeline.facts.training_modes:
            pipeline["pending_requests"] = current.pending_requests()
        block: dict[str, Any] = {
            **current.commits.commit_status,
            # The artifact that answers the scenario's requests now: the one that served_models names.
            "served_artifact_id": current.served_artifact_id(),
            "job_data_ready": job_data_ready,
            "training_mode": stepping_trainer.pipeline.context.training_mode,
            "pipeline": pipeline,
            "inference_admission": runtime.inference_admission_status if runtime is not None else None,
            # Each component's active artifact and training start, by artifact_id.
            "artifacts": current.artifact_status(),
        }
        if stepping_trainer.job_loop is not None:
            # The jobs the trainer waits on.
            state = JobLoopState.from_dict(stepping_trainer.state)
            backend = stepping_trainer.job_loop.component.facts.name
            block["training_jobs"] = [{**job.to_dict(), "backend": backend} for job in state.jobs]
            block["finished_jobs"] = state.finished_jobs
        if runtime is not None and runtime.per_scenario_adapters:
            block["adapter_runtime_load_id"] = runtime.serving_adapter_runtime_load_id(current.name)
        if len(current.trainers) > 1:
            # Each component's trainer commits on its own; report each one beside the scenario-wide commit number.
            components: dict[str, Any] = {}
            latest = {
                record.component: record
                for record in current.snapshot_queries.records()
                if record.operation == "training"
            }
            for component_trainer in current.trainers:
                last = latest.get(component_trainer.component)
                components[str(component_trainer.component)] = {
                    "job_data_ready": component_trainer.trainer.job_data_ready(),
                    "training_mode": component_trainer.trainer.pipeline.context.training_mode,
                    "pipeline": dict(
                        stepping_pipeline_status
                        if component_trainer.trainer is stepping_trainer
                        else component_trainer.trainer.pipeline_status()
                    ),
                    "last_training_commit": (
                        None
                        if last is None
                        else {
                            "commit_number": last.commit_number,
                            "recorded_at": last.recorded_at,
                            "metrics": None if last.metrics is None else dict(last.metrics),
                        }
                    ),
                }
            block["components"] = components
        return block

    def training_errors(self) -> list[str]:
        """Every recorded training error."""
        training_errors, status_build_error = self.errors.snapshot()
        errors = [f"{scenario}: {training_errors[(scenario, source)]}" for scenario, source in sorted(training_errors)]
        if status_build_error is not None:
            errors.append(status_build_error)
        return errors

    def serving_status(self) -> dict[str, Any]:
        """The adapter residency that the runtime of the deployment's weights reports, as
        ``{"adapters": residency}`` (``InferenceRuntime.adapter_residency_status``).

        The result is empty for a deployment that trains no weights and for a runtime that reports no residency. A
        runtime that raises gives ``{"error": text}``.
        """
        runtime = self.live.runtime
        if weight_component_name(self.live) is None or runtime is None:
            return {}
        try:
            residency = runtime.adapter_residency_status()
        except Exception as exc:
            return {"error": error_text(exc)}
        if residency is None:
            return {}
        return {"adapters": residency}
