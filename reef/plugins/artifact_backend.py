"""An artifact backend: where the versions of a model or a harness are kept, and how an artifact is read and checked.

Reef publishes each new version of a scenario's artifact to a ``RepositoryBackend``, which a
``RepositoryBackendFactory`` gives for each scenario. A deployment names its factory in ``storage.artifact_backend``.
``ArtifactSourceReader`` opens the files of an import, and ``ArtifactLayout`` and ``ArtifactValidator`` say which
artifacts a component takes.

The base classes of this kind: ``RepositoryBackend``, ``RepositoryBackendFactory``, ``CachedRepositoryBackendFactory``,
``ConfigurableRepositoryBackendFactory``, ``EnumerableRepositoryBackendFactory``,
``RegistrationAwareRepositoryBackendFactory``, ``StagedSnapshotRepositoryBackend``, ``ArtifactRepository``,
``ArtifactFiles``, ``FileTree``, ``ArtifactLayout``, ``ArtifactValidator``, ``ArtifactSourceReader``, ``SourceFiles``.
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
    ArtifactValidator,
    artifact_components,
    content_metadata,
    training_starts_of,
    with_training_starts,
)
from reef.artifact.base_root import BASE_FILE, BaseRoot
from reef.artifact.components import ArtifactLayout, FileTree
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
    "ArtifactLayout",
    "ArtifactMaterializationError",
    "ArtifactNotFoundError",
    "ArtifactPublicationError",
    "ArtifactRepository",
    "ArtifactSourceError",
    "ArtifactSourceReader",
    "ArtifactSources",
    "ArtifactValidator",
    "BaseRoot",
    "CachedRepositoryBackendFactory",
    "ComponentEntry",
    "ConfigurableRepositoryBackendFactory",
    "ConfiguredPlugin",
    "DirectoryFiles",
    "DirectorySource",
    "EnumerableRepositoryBackendFactory",
    "FileDownload",
    "FileTree",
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
