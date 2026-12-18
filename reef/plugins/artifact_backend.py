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
    Artifact,
    ArtifactConflictError,
    ArtifactError,
    ArtifactMaterializationError,
    ArtifactNotFoundError,
    ArtifactPublicationError,
    ArtifactRepository,
    ArtifactSourceError,
    ArtifactValidator,
)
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
from reef.artifact.sources import ArtifactSourceReader, DirectorySource, S3Reader, SourceFiles
from reef.core.components import ComponentEntry, SnapshotComponents
from reef.core.plugins import ConfiguredPlugin, Plugin, PluginConfigError, PluginReference
from reef.core.snapshot import SnapshotRef

__all__ = [
    "Artifact",
    "ArtifactConflictError",
    "ArtifactError",
    "ArtifactFiles",
    "ArtifactLayout",
    "ArtifactMaterializationError",
    "ArtifactNotFoundError",
    "ArtifactPublicationError",
    "ArtifactRepository",
    "ArtifactSourceError",
    "ArtifactSourceReader",
    "ArtifactValidator",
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
]
