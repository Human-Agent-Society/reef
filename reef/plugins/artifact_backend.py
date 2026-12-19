"""An artifact backend: where the versions of a model or a harness are kept, and how an artifact is read and checked.

Reef publishes each new version of a scenario's artifact to a ``RepositoryBackend``, which a
``ConfigurableRepositoryBackendFactory`` gives for each scenario. A deployment names its factory in
``storage.artifact_backend``. ``CachedRepositoryBackendFactory`` and ``StagedSnapshotRepositoryBackend`` are the bases of
a backend on an object store: they keep a local cache and publish each version in one step.
``ArtifactSourceReader`` opens the files of an import (``storage.artifact_sources``) as ``SourceFiles``.

The base classes of this kind: ``ConfigurableRepositoryBackendFactory``, ``RepositoryBackend``,
``CachedRepositoryBackendFactory``, ``StagedSnapshotRepositoryBackend``, ``ArtifactSourceReader``, ``SourceFiles``.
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
from reef.artifact.base_root import BASE_FILE, BaseRoot
from reef.artifact.files import ArtifactFiles, DirectoryFiles
from reef.artifact.git_lfs import GitLFSRepositoryBackendFactory
from reef.artifact.repository import (
    CachedRepositoryBackendFactory,
    ConfigurableRepositoryBackendFactory,
    EnumerableRepositoryBackendFactory,
    FileDownload,
    RegistrationAwareRepositoryBackendFactory,
    Repository,
    RepositoryBackend,
    RepositoryBackendContext,
    RepositoryBackendFactory,
    StagedSnapshotRepositoryBackend,
    StoredFiles,
)
from reef.artifact.sources import (
    REFERENCE_FILE,
    ArtifactSourceReader,
    ArtifactSources,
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
from reef.core.plugins import ConfiguredPlugin, Plugin, PluginConfigError, PluginReference
from reef.core.snapshot import SCENARIO_METADATA_KEY, SnapshotRef
from reef.storage.scenario.commits import scenario_metadata_for

__all__ = [
    "ARTIFACT_ID_METADATA_KEY",
    "BASE_FILE",
    "REFERENCE_FILE",
    "REPOSITORY_FILES",
    "SCENARIO_METADATA_KEY",
    "Artifact",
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
    "CachedRepositoryBackendFactory",
    "ComponentEntry",
    "ConfigurableRepositoryBackendFactory",
    "ConfiguredPlugin",
    "DirectoryFiles",
    "DirectorySource",
    "EnumerableRepositoryBackendFactory",
    "FileDownload",
    "GitLFSRepositoryBackendFactory",
    "HuggingFaceRevision",
    "Plugin",
    "PluginConfigError",
    "PluginReference",
    "RegistrationAwareRepositoryBackendFactory",
    "Repository",
    "RepositoryBackend",
    "RepositoryBackendContext",
    "RepositoryBackendFactory",
    "S3Reader",
    "SnapshotComponents",
    "SnapshotRef",
    "SourceFiles",
    "StagedSnapshotRepositoryBackend",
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
