"""A training backend: what turns a job of samples into a new artifact.

The training service gives each job to the ``TrainingComponent`` of the deployment's backend, and reads the checkpoints
that it saves. ``TrainingBackendFacts`` says what the backend needs and accepts, from its configuration alone, so that
control can check a job before a GPU starts. A deployment names a ``TrainingDeployment`` in ``training.backend``: it
reads the options of the backend and says which component and which serving the deployment gets.

The base classes of this kind: ``TrainingComponent``, ``TrainingComponentFactory``, ``TrainingBackendFacts``,
``TrainingDeployment``.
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
from reef.artifact.components import ArtifactLayout, ComponentSpec, FileTree
from reef.artifact.files import ArtifactFiles
from reef.artifact.repository import DefaultStart
from reef.artifact.sources import SourceFiles
from reef.core.components import ComponentEntry, SnapshotComponents
from reef.core.config import ConfiguredFactory
from reef.core.messages import Message
from reef.core.snapshot import RootSource, SnapshotRef
from reef.core.training_jobs import JobStatus, SavedCheckpoint
from reef.core.weight_layout import ArtifactFormat
from reef.core.work.jobs import JobPayload, JobRequestSummary, JobSource
from reef.storage.data.job_data import JobDataReader, JobDataRef
from reef.storage.data.training_job import TrainingJob
from reef.train.component import (
    JobCheckPendingError,
    JobFailedWithMetricsError,
    ScenarioRoot,
    TrainingBackendFacts,
    TrainingComponent,
    TrainingComponentFactory,
)
from reef.train.deployment import EngineWeights, InProcessTrainingDeployment, TrainingDeployment

__all__ = [
    "Artifact",
    "ArtifactConflictError",
    "ArtifactError",
    "ArtifactFiles",
    "ArtifactFormat",
    "ArtifactLayout",
    "ArtifactMaterializationError",
    "ArtifactNotFoundError",
    "ArtifactPublicationError",
    "ArtifactRepository",
    "ArtifactSourceError",
    "ArtifactValidator",
    "ComponentEntry",
    "ComponentSpec",
    "ConfiguredFactory",
    "DefaultStart",
    "EngineWeights",
    "FileTree",
    "InProcessTrainingDeployment",
    "JobCheckPendingError",
    "JobDataReader",
    "JobDataRef",
    "JobFailedWithMetricsError",
    "JobPayload",
    "JobRequestSummary",
    "JobSource",
    "JobStatus",
    "Message",
    "RootSource",
    "SavedCheckpoint",
    "ScenarioRoot",
    "SnapshotComponents",
    "SnapshotRef",
    "SourceFiles",
    "TrainingBackendFacts",
    "TrainingComponent",
    "TrainingComponentFactory",
    "TrainingDeployment",
    "TrainingJob",
]
