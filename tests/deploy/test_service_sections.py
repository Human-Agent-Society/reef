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
    StorageSection,
    TeacherSection,
    TrainingSection,
)
from reef.config.settings import ServiceSettings


def test_sections_form_disjoint_partition_of_service_settings() -> None:
    service_fields = {item.name for item in dataclasses.fields(ServiceSettings)}
    seen: list[str] = []
    for section_type in SERVICE_SECTION_TYPES.values():
        seen.extend(item.name for item in dataclasses.fields(section_type))
    assert len(seen) == len(set(seen)), "duplicate field across ServiceSettings sections"
    assert set(seen) == service_fields


NAMED_MODEL = {"url": "https://models.example/v1", "model": "judge-1", "api_key_env": "JUDGE_KEY"}


def test_from_sections_round_trips_with_flat_service_settings() -> None:
    settings = ServiceSettings.from_sections(
        server=ServerSection(host="127.0.0.1", port=9001),
        inference=InferenceSection(
            inference_timeout_s=45.0, inference_max_loaded_adapters=3, inference_models={"judge": NAMED_MODEL}
        ),
        training=TrainingSection(training_max_jobs=2),
        teacher=TeacherSection(teacher_model_path="/models/teacher", teacher_num_gpus=2),
        storage=StorageSection(work_max_attempts=5),
        data=DataSection(max_task_archive_bytes=4096),
        evaluation=EvaluationSection(evaluation_max_sandboxes=8),
    )
    assert settings.server.host == "127.0.0.1"
    assert settings.inference.inference_max_loaded_adapters == 3
    assert settings.inference_models == settings.inference.inference_models == {"judge": NAMED_MODEL}
    assert settings.training.training_max_jobs == 2
    assert settings.teacher.teacher_model_path == "/models/teacher"
    assert settings.storage.work_max_attempts == 5
    assert settings.max_task_archive_bytes == settings.data.max_task_archive_bytes == 4096
    assert settings.evaluation.evaluation_max_sandboxes == 8
    assert dataclasses.asdict(settings)["port"] == 9001
    assert dataclasses.replace(settings, port=9002).server.port == 9002
    assert settings.routed_service().inference_timeout_seconds == 45.0


def test_sections_validate_invariants_standalone() -> None:
    assert InferenceSection().inference_max_loaded_adapters is None
    assert ServiceSettings().inference_max_loaded_adapters is None
    with pytest.raises(ValueError, match=r"reef\.routing-manifest"):
        ServerSection(routing_manifest="")
    with pytest.raises(ValueError, match="max-loaded-adapters"):
        InferenceSection(inference_max_loaded_adapters=0)
    with pytest.raises(ValueError, match=r"training\.max-jobs"):
        TrainingSection(training_max_jobs=0)
    with pytest.raises(ValueError, match=r"storage\.work-max-attempts"):
        StorageSection(work_max_attempts=0)
    with pytest.raises(ValueError, match="task-import"):
        DataSection(task_import_manifest="manifest.json")
    with pytest.raises(ValueError, match=r"evaluation\.max-sandboxes"):
        EvaluationSection(evaluation_max_sandboxes=0)
    with pytest.raises(ValueError, match=r"sandbox\.recipe-rounds must be an object"):
        EvaluationSection(recipe_round_sandbox="e2b")
