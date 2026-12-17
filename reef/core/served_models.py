"""Compatibility imports for the definitions in reef.core.work.inference and reef.protocol.inference."""

from reef.core.work.inference import ACTIVE, CACHE_SECONDS, ScenarioModel, ScheduledStop, ServedBesideArtifact
from reef.protocol.inference import ServedArtifact

__all__ = ["ACTIVE", "CACHE_SECONDS", "ScenarioModel", "ScheduledStop", "ServedArtifact", "ServedBesideArtifact"]
