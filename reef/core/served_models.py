"""Compatibility imports for the definitions in reef.core.work.inference and reef.core.serving."""

from reef.core.serving import ServedArtifact
from reef.core.work.inference import ACTIVE, CACHE_SECONDS, ScenarioModel, ScheduledStop, ServedBesideArtifact

__all__ = ["ACTIVE", "CACHE_SECONDS", "ScenarioModel", "ScheduledStop", "ServedArtifact", "ServedBesideArtifact"]
