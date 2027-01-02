"""An artifact backend: where the versions of a model or a harness are kept, and how an artifact is read and checked.

Reef publishes each new version of a scenario's artifact to a ``RepositoryBackend``, which an
``ArtifactBackend`` gives for each scenario. A deployment names its ``ArtifactBackend`` class in
``storage.artifact_backend``. A ``RepositoryBackend`` stores a new version first, and moves its head to the version
(``commit_snapshot``) after the scenario's commit history holds it.
``ArtifactSourceReader`` opens the files of an import (``storage.artifact_sources``) as ``SourceFiles``.

A ``RepositoryBackend`` also keeps named file trees beside its versions (``RepositoryBackend.contents``, a
``StoredContents``): the training service stores a checkpoint there, and control commits it as a version.

The base classes of this kind: ``ArtifactBackend``, ``RepositoryBackend``, ``StoredContents``,
``ArtifactSourceReader``, ``SourceFiles``.
"""

from reef.artifact.artifact import (
    ARTIFACT_ID_METADATA_KEY,
    REPOSITORY_FILES,
    Artifact,
    ArtifactConflictError,
    ArtifactError,
    ArtifactMaterializationError,
    ArtifactNotFoundError,
    ArtifactPublicationError,
    ArtifactRepository,
    ArtifactSourceError,
    artifact_components,
    content_metadata,
    training_starts_of,
    with_training_starts,
)
from reef.artifact.backend import (
    ArtifactBackend,
    FileDownload,
    RepositoryBackend,
    RepositoryBackendContext,
    StoredFiles,
)
from reef.artifact.base_root import BASE_FILE, BaseRoot
from reef.artifact.contents import StoredContents
from reef.artifact.files import ArtifactFiles, DirectoryFiles
from reef.artifact.git_lfs import GitLFSArtifactBackend
from reef.artifact.repository import Repository
from reef.artifact.sources import (
    REFERENCE_FILE,
    ArtifactSourceReader,
    ArtifactSources,
    Checkpoint,
    DirectorySource,
    HuggingFaceRevision,
    S3Reader,
    SourceFiles,
    read_reference,
)
from reef.control.operations.scenario_files import artifact_directory
from reef.core.components import ComponentEntry, SnapshotComponents
from reef.core.evaluation.policy import ArtifactKind
from reef.core.http.auth import add_signed_download, is_signed_download, signed_download_url
from reef.core.plugin_references import PluginConfigError
from reef.core.plugins import ConfiguredPlugin, Plugin, PluginReference
from reef.core.snapshot import SCENARIO_METADATA_KEY, SnapshotRef
from reef.storage.scenario.commits import scenario_metadata_for

__all__ = [
    "ARTIFACT_ID_METADATA_KEY",
    "BASE_FILE",
    "REFERENCE_FILE",
    "REPOSITORY_FILES",
    "SCENARIO_METADATA_KEY",
    "Artifact",
    "ArtifactBackend",
    "ArtifactConflictError",
    "ArtifactError",
    "ArtifactFiles",
    "ArtifactKind",
    "ArtifactMaterializationError",
    "ArtifactNotFoundError",
    "ArtifactPublicationError",
    "ArtifactRepository",
    "ArtifactSourceError",
    "ArtifactSourceReader",
    "ArtifactSources",
    "BaseRoot",
    "Checkpoint",
    "ComponentEntry",
    "ConfiguredPlugin",
    "DirectoryFiles",
    "DirectorySource",
    "FileDownload",
    "GitLFSArtifactBackend",
    "HuggingFaceRevision",
    "Plugin",
    "PluginConfigError",
    "PluginReference",
    "Repository",
    "RepositoryBackend",
    "RepositoryBackendContext",
    "S3Reader",
    "SnapshotComponents",
    "SnapshotRef",
    "SourceFiles",
    "StoredContents",
    "StoredFiles",
    "add_signed_download",
    "artifact_components",
    "artifact_directory",
    "content_metadata",
    "is_signed_download",
    "read_reference",
    "scenario_metadata_for",
    "signed_download_url",
    "training_starts_of",
    "with_training_starts",
]
