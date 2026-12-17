"""Compatibility imports for the values defined in reef.protocol.evaluation.requests."""

from reef.protocol.evaluation.requests import (
    ENV_NAME,
    FILES_DIGEST_PATTERN,
    LEGACY_SANDBOX_KEY,
    ArtifactEvaluationRequest,
    ArtifactEvaluationSettings,
    EvaluationCollection,
    harness_item,
    harness_item_config,
    harness_item_env,
    refuse_legacy_sandbox_key,
    request_settings,
)

__all__ = [
    "ENV_NAME",
    "FILES_DIGEST_PATTERN",
    "LEGACY_SANDBOX_KEY",
    "ArtifactEvaluationRequest",
    "ArtifactEvaluationSettings",
    "EvaluationCollection",
    "harness_item",
    "harness_item_config",
    "harness_item_env",
    "refuse_legacy_sandbox_key",
    "request_settings",
]
