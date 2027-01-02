"""A scenario's artifact files, which the data service serves.

No aiohttp types appear here. ``reef.control.api.routes.scenario_files`` and ``reef.control.api.routes.scenarios`` adapt it
to HTTP.
"""

from __future__ import annotations

import time
from pathlib import Path, PurePosixPath
from typing import Any

from reef.artifact.artifact import ArtifactNotFoundError
from reef.artifact.files import DirectoryFiles
from reef.control.dispatcher import Dispatcher
from reef.core.http.auth import MAX_DOWNLOAD_URL_SECONDS


def artifact_directory(
    dispatcher: Dispatcher,
    scenario: str,
    artifact_id: str,
    component: str | None,
    paths: tuple[str, ...] | None = None,
) -> Path:
    """The local directory of the files of ``artifact_id``, ``component``'s content in ``scenario``: all its files, or
    at least those of ``paths`` that it has. With ``paths``, other files may be missing from the directory.

    Raise as ``Scenario.resolve_artifact`` does: ``ValueError`` for a missing or unknown component and
    ``ArtifactNotFoundError`` for an artifact that the scenario does not list.
    """
    with dispatcher.lifecycle.access.locked(scenario) as current:
        selected, snapshot = current.resolve_artifact(artifact_id, component)
        # Only the component of the artifact is made local, not the other components of its snapshot.
        if paths is None:
            view = current.components.component_artifact(snapshot, selected.component).materialize()
        else:
            view = snapshot.component_files(None if current.components.single else selected.component, paths)
    if view.local_path is None:
        raise ValueError(f"artifact {artifact_id!r} of {scenario!r} has no local files")
    return view.local_path


def artifact_files(
    dispatcher: Dispatcher,
    scenario: str,
    artifact_id: str,
    component: str | None,
    expires_in_seconds: int,
    *,
    sign_urls: bool = True,
    signed_until: int | None = None,
) -> dict[str, Any]:
    """``{scenario, artifact_id, files}``: each file of the artifact as ``{path, bytes, url, url_expires_at}``, in
    path order.

    When the repository backend signs URLs (``RepositoryBackend.component_downloads``) and ``sign_urls`` is True,
    ``url`` opens the file in its storage until ``url_expires_at``, ``expires_in_seconds`` from now, and the snapshot is
    not materialized. When ``sign_urls`` is False, ``url`` and ``url_expires_at`` are null even when
    ``RepositoryBackend.component_downloads`` returns signed URLs, and the snapshot is still not materialized. With
    ``signed_until``, a Unix time in seconds, the life of the URLs is at most the seconds left until then, less one,
    when the backend signs them, and ``url`` and ``url_expires_at`` are null for a URL that expires after ``signed_until``.
    Otherwise both are null, and the files are those of the materialized snapshot. Raise ``ValueError`` for an
    ``expires_in_seconds`` outside 1 to ``MAX_DOWNLOAD_URL_SECONDS``, and as ``Scenario.resolve_artifact`` does.
    """
    if not 1 <= expires_in_seconds <= MAX_DOWNLOAD_URL_SECONDS:
        raise ValueError(f"expires_in must be 1 to {MAX_DOWNLOAD_URL_SECONDS} seconds")
    with dispatcher.lifecycle.access.locked(scenario) as current:
        selected, ref = current.artifact_snapshot(artifact_id, component)
        if signed_until is not None:
            # Keep one second for a backend whose clock passes a second boundary before it signs.
            expires_in_seconds = max(1, min(expires_in_seconds, signed_until - int(time.time()) - 1))
        # A snapshot of several components keeps each one in a directory named after it.
        prefix = "" if current.components.single else f"{selected}/"
        downloads = current.repository.component_downloads(ref, prefix, expires_in_seconds)
    if downloads is not None:
        files: list[dict[str, Any]] = []
        for download in downloads:
            shown = sign_urls and (signed_until is None or download.expires_at <= signed_until)
            files.append(
                {
                    "path": download.path.removeprefix(prefix),
                    "bytes": download.byte_count,
                    "url": download.url if shown else None,
                    "url_expires_at": download.expires_at if shown else None,
                }
            )
    else:
        local = DirectoryFiles(artifact_directory(dispatcher, scenario, artifact_id, component))
        files = [
            {"path": path, "bytes": local.file(path).stat().st_size, "url": None, "url_expires_at": None}
            for path in local.paths()
        ]
    return {"scenario": scenario, "artifact_id": artifact_id, "files": files}


def artifact_file(dispatcher: Dispatcher, scenario: str, artifact_id: str, component: str | None, path: str) -> Path:
    """The file at ``path`` of the artifact; ``ArtifactNotFoundError`` unless ``path`` is one of its files.

    Only this file is made local where the repository backend can
    (``ArtifactRepository.materialize_component_files``). The backend never gets a path that no file can have.
    """
    relative = PurePosixPath(path)
    named = relative.parts and not relative.is_absolute() and ".." not in relative.parts and "\0" not in path
    if named and relative.as_posix() == path:
        files = DirectoryFiles(artifact_directory(dispatcher, scenario, artifact_id, component, (path,)))
        # The directory can hold other files too, also one that ``path`` names in another letter case.
        if path in files.paths():
            return files.file(path)
    raise ArtifactNotFoundError(f"artifact {artifact_id!r} of {scenario!r} holds no file {path!r}")


__all__ = [
    "artifact_directory",
    "artifact_file",
    "artifact_files",
]
