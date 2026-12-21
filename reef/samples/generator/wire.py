"""Build Harbor tasks at the service boundary from the generator wire format."""

from reef.core.http.generator import WireError, task_fields
from reef.core.tasks.harbor import HarborTask, HarborTaskError


def task_document(task: HarborTask) -> dict[str, object]:
    """A task as JSON: every field of :class:`HarborTask`, the digest beside them."""
    return {**task.document(), "digest": task.digest}


def task_from_document(document: object) -> HarborTask:
    """Let the Harbor loader validate a decoded task."""
    try:
        return HarborTask(**task_fields(document))
    except HarborTaskError as exc:
        raise WireError(f"not a Harbor task: {exc}") from exc


__all__ = ["task_document", "task_from_document"]
