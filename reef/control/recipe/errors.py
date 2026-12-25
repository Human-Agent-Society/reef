"""The error of a recipe directory, its config, or the deployment settings that its jobs need."""

from reef.core.errors import ConfigError


class RecipeConfigError(ConfigError):
    """A recipe directory, the config of its run, or a deployment setting that its jobs need is invalid."""
