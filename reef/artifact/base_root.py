"""The base root: an artifact of a weight component that is the deployment's base model and holds no weight files.

A base root holds one file, ``BASE_FILE``, which names the default start by its inputs (``BaseRoot``). A reader
that finds the file serves or loads the base model; it never guesses the base from an empty artifact. A reference
artifact (``reef.artifact.sources.REFERENCE_FILE``, RFC #995) is another form: it names a Hugging Face commit whose
files are the weights. A backend whose default start is such a commit keeps the reference and writes no base file.
"""

from __future__ import annotations

from pathlib import Path

from reef.artifact.artifact import REPOSITORY_FILES
from reef.artifact.files import ArtifactFiles
from reef.protocol.weights import BASE_FILE, BASE_FORMAT, MODEL_INPUT, BaseRoot


def read_base_root(directory: Path) -> BaseRoot | None:
    """The base root that the artifact in ``directory`` is; ``None`` for an artifact without ``BASE_FILE``.

    An artifact is a base root exactly when ``BASE_FILE`` is at its root. Raise ``ValueError`` when the file is no
    ``BaseRoot.to_dict`` value. The other files of the directory are not read: ``base_root_of`` checks them when
    the artifact is admitted.
    """
    if not (directory / BASE_FILE).is_file():
        return None
    return BaseRoot.from_bytes((directory / BASE_FILE).read_bytes())


def base_root_of(files: ArtifactFiles) -> BaseRoot | None:
    """The base root that ``files`` are; ``None`` for files without ``BASE_FILE``.

    Raise ``ValueError`` when the file is no ``BaseRoot.to_dict`` value, and when ``files`` hold another file beside
    it that a repository did not add (``REPOSITORY_FILES``): a base root holds no weights of its own.
    """
    paths = files.paths()
    if BASE_FILE not in paths:
        return None
    others = sorted(path for path in paths if path != BASE_FILE and path.split("/")[0] not in REPOSITORY_FILES)
    if others:
        raise ValueError(f"a base root holds {BASE_FILE} alone, but the artifact also holds {others[:5]}")
    return BaseRoot.from_bytes(files.read_bytes(BASE_FILE))


__all__ = ["BASE_FILE", "BASE_FORMAT", "MODEL_INPUT", "BaseRoot", "base_root_of", "read_base_root"]
