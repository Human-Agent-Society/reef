"""Contract tests for the typed section views on ``ServiceSettings``."""

from __future__ import annotations

import dataclasses

import pytest

from reef.config.service_sections import (
    SERVICE_SECTION_TYPES,
    DataSection,
    EvaluationSection,
    InferenceSection,
    ServerSection,
    SettingsSection,
    StorageSection,
    TrainingSection,
)
from reef.config.settings import ServiceSettings


def test_sections_form_disjoint_partition_of_service_settings() -> None:
    declared = {item.name: item.type for item in dataclasses.fields(ServiceSettings)}
    seen = [item for section_type in SERVICE_SECTION_TYPES.values() for item in dataclasses.fields(section_type)]
    assert len(seen) == len({item.name for item in seen}), "duplicate field across ServiceSettings sections"
    assert {item.name: item.type for item in seen} == declared


def test_each_section_holds_the_values_of_the_settings() -> None:
    settings = ServiceSettings(
        host="127.0.0.1",
        port=9001,
        inference_timeout_s=45.0,
        inference_models={"judge": {"url": "https://models.example/v1", "model": "judge-1"}},
        training_max_jobs=2,
        teacher_model_path="/models/teacher",
        work_max_attempts=5,
        max_task_archive_bytes=4096,
        evaluation_max_sandboxes=8,
        tracing_config={"enabled": True},
    )
    sections = {
        "server": settings.server,
        "inference": settings.inference,
        "training": settings.training,
        "teacher": settings.teacher,
        "storage": settings.storage,
        "data": settings.data,
        "evaluation": settings.evaluation,
        "observability": settings.observability,
    }
    assert {name: type(section) for name, section in sections.items()} == SERVICE_SECTION_TYPES
    values = [dataclasses.asdict(section) for section in sections.values()]
    assert {name: value for section in values for name, value in section.items()} == dataclasses.asdict(settings)

    assert dataclasses.replace(settings, port=9002).server.port == 9002
    assert settings.routed_service().inference_timeout_seconds == 45.0


@pytest.mark.parametrize(
    ("section_type", "invalid", "message"),
    [
        (ServerSection, {"routing_manifest": ""}, r"reef\.routing-manifest"),
        (InferenceSection, {"inference_max_loaded_adapters": 0}, "max-loaded-adapters"),
        (TrainingSection, {"training_max_jobs": 0}, r"training\.max-jobs"),
        (StorageSection, {"work_max_attempts": 0}, r"storage\.work-max-attempts"),
        (DataSection, {"task_import_manifest": "manifest.json"}, "task-import"),
        (EvaluationSection, {"evaluation_max_sandboxes": 0}, r"evaluation\.max-sandboxes"),
        (EvaluationSection, {"recipe_round_sandbox": "e2b"}, r"sandbox\.recipe-rounds must be an object"),
    ],
)
def test_sections_validate_their_own_invariants(
    section_type: type[SettingsSection], invalid: dict[str, object], message: str
) -> None:
    valid = dataclasses.asdict(ServiceSettings())
    section_type.from_values(valid)
    with pytest.raises(ValueError, match=message):
        section_type.from_values({**valid, **invalid})
    with pytest.raises(ValueError, match=message):
        dataclasses.replace(ServiceSettings(), **invalid)
