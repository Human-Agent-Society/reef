"""Compatibility imports for the command queue now defined in reef.core.work.commands."""

from reef.core.recipe_commands import RecipeCommand, RecipeCommandResult
from reef.core.work.commands import RECIPE_COMMAND, RECIPE_COMMAND_CONTRACT, RECIPE_COMMANDS

__all__ = ["RECIPE_COMMAND", "RECIPE_COMMANDS", "RECIPE_COMMAND_CONTRACT", "RecipeCommand", "RecipeCommandResult"]
