"""Reef: continual learning infra for self-improving agents.

``reef`` holds every shared mechanism
(records and their storage, the services and their deployment, scenario control,
inference, artifacts and their components, the training
loop with the evaluation of its candidates, and the rounds that run a recipe
directory). A learning method is a recipe directory; importing ``reef`` never
imports its scripts.
The repository's sibling ``recipes`` tree is a cookbook and is not part of the
installed Reef package.
"""

__all__ = ["__version__"]


def __getattr__(name: str) -> str:
    """Load distribution metadata only when a caller requests the version."""
    if name != "__version__":
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    from reef.core.version import __version__

    return __version__
