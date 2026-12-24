"""Reef: continual learning infra for self-improving agents.

``reef`` holds every shared mechanism
(records and their storage, the services and their deployment, scenario control,
inference, artifacts and their components, the training
loop with the candidate evaluation a recipe configures, and the recipe
contract a method implements). Learning methods are separate packages selected
through dotted class references; importing ``reef`` never imports method code.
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
