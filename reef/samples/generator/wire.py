"""Build Harbor tasks at the service boundary and preserve the original generator codec imports."""

from reef.core.tasks import HarborTask, HarborTaskError
from reef.protocol.http.generator import (
    WireError,
    checked_object,
    checked_optional_number,
    checked_reward_map,
    checked_string,
    checked_string_list,
    checked_task_files,
    checked_text_files,
    designer_request_document,
    oracle_document,
    oracle_from_document,
    rollout_document,
    rollout_from_document,
    source_records_from_document,
    task_fields,
)


def task_document(task: HarborTask) -> dict[str, object]:
    """A task as JSON: every field of :class:`HarborTask`, the digest beside them."""
    return {**task.document(), "digest": task.digest}


def task_from_document(document: object) -> HarborTask:
    """Let the Harbor loader validate a decoded task."""
    try:
        return HarborTask(**task_fields(document))
    except HarborTaskError as exc:
        raise WireError(f"not a Harbor task: {exc}") from exc


__all__ = [
    "WireError",
    "checked_object",
    "checked_optional_number",
    "checked_reward_map",
    "checked_string",
    "checked_string_list",
    "checked_task_files",
    "checked_text_files",
    "designer_request_document",
    "oracle_document",
    "oracle_from_document",
    "rollout_document",
    "rollout_from_document",
    "source_records_from_document",
    "task_document",
    "task_from_document",
]
