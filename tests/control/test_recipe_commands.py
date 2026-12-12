"""A client's command reaches the recipe of a scenario, which answers it with decisions."""

import pytest
from tests.support.commanded_recipe import PausedRecipe, use_recipe
from tests.support.threshold_pipeline import threshold_pipeline

from reef.samples.context import PipelineContext


@pytest.mark.unit
def test_a_pipeline_gives_its_recipe_a_command_that_the_recipe_names_and_carries_out_its_decisions() -> None:
    pipeline = threshold_pipeline(PipelineContext("s"))
    use_recipe(pipeline, PausedRecipe(pipeline.recipe))
    pipeline.give_command("retry", {"restart": True})
    assert pipeline.queries.state("command") == {"command": "retry", "arguments": {"restart": True}}
    with pytest.raises(ValueError, match="takes no command 'resume'; its commands are: retry, stop"):
        pipeline.give_command("resume", {})
    assert pipeline.queries.state("command") == {"command": "retry", "arguments": {"restart": True}}


@pytest.mark.unit
def test_a_recipe_without_commands_refuses_every_command() -> None:
    pipeline = threshold_pipeline(PipelineContext("s"))
    with pytest.raises(ValueError, match="takes no command 'stop'; its commands are: none"):
        pipeline.give_command("stop", {})
