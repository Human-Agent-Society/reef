"""The names of ``reef.artifact`` for code outside Reef that implements an artifact backend or reads published versions.

Code outside Reef imports from this module and from ``reef.protocol`` only. Each name is defined in the module
that the import below names. Reef's own code imports from there, not from here.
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
from reef.artifact.components import ArtifactLayout, ComponentSpec, FileTree
from reef.artifact.files import ArtifactFiles, DirectoryFiles
from reef.artifact.git_lfs import GitLFSRepositoryBackendFactory
from reef.artifact.repository import (
    CachedRepositoryBackendFactory,
    ConfigurableRepositoryBackendFactory,
    DefaultStart,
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

__all__ = [
    "ARTIFACT_ID_METADATA_KEY",
    "BASE_FILE",
    "REFERENCE_FILE",
    "REPOSITORY_FILES",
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
    "ArtifactSources",
    "ArtifactValidator",
    "BaseRoot",
    "CachedRepositoryBackendFactory",
    "ComponentSpec",
    "ConfigurableRepositoryBackendFactory",
    "DefaultStart",
    "DirectoryFiles",
    "DirectorySource",
    "EnumerableRepositoryBackendFactory",
    "FileDownload",
    "FileTree",
    "GitLFSRepositoryBackendFactory",
    "HuggingFaceRevision",
    "RegistrationAwareRepositoryBackendFactory",
    "Repository",
    "RepositoryBackend",
    "RepositoryBackendContext",
    "RepositoryBackendFactory",
    "S3Reader",
    "SourceFiles",
    "StagedSnapshotRepositoryBackend",
    "StoredFiles",
    "artifact_components",
    "content_metadata",
    "read_reference",
    "training_starts_of",
    "with_training_starts",
]
