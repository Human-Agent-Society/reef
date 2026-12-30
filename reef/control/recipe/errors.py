"""The error of a recipe directory or of the config of its run."""

from reef.core.errors import ConfigError


class RecipeConfigError(ConfigError):
    """A recipe directory or the config of its run is invalid, or the deployment cannot run the recipe."""
