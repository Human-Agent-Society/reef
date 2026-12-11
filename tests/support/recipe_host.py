"""Samples classes that a recipe process imports in the tests of ``reef.control.recipe.host``."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Self

from reef.samples.base import NoSamples
from reef.samples.context import PipelineContext


class PrintingSamples(NoSamples):
    """``NoSamples`` that prints to stdout when it is built, as careless recipe code can."""

    @classmethod
    def from_config(cls, config: Mapping[str, Any], *, context: PipelineContext, environ: Mapping[str, str]) -> Self:
        print("a line on stdout that is no frame")
        return super().from_config(config, context=context, environ=environ)
