"""A training backend: what turns a job of samples into a new artifact.

The training service gives each job to the ``TrainingComponent`` of the deployment's backend, and reads the checkpoints
that it saves. ``TrainingBackendFacts`` says what the backend needs and accepts, from its configuration alone, so that
control can check a job before a GPU starts. A deployment names a ``TrainingDeployment`` in ``training.backend``: it
reads the options of the backend and says which component and which serving the deployment gets. A component reads
the samples of each job from its job data directory, of format ``JOB_DATA_FORMAT``,
``REPEATED_JOB_DATA_FORMAT`` when a trajectory trains more than once, or ``IMAGE_JOB_DATA_FORMAT`` when a trajectory
holds an image. A component that runs the job elsewhere copies the directory, checks the copy with ``verify_job_data``, and finds each task in its own copy of the
task file store by ``job_tasks``. These reads need no data store. ``rendered_job_data`` renders the trajectories of a
job with the ``ChatTemplate`` of the model, and ``render_trajectory`` renders one trajectory.
``TokenizerChatTemplate`` is the template of a Hugging Face tokenizer.
A training image can publish the files of one attempt with ``write_checkpoint_atomic``. Its backend checks the
``CheckpointManifest`` and the files with ``verify_checkpoint`` before accepting the result.

The base classes of this kind: ``ChatTemplate``, ``TrainingComponent``, ``RecoverableTrainingComponent``,
``JobParameterResolver``, ``TrainingComponentFactory``, ``TrainingBackendFacts``, ``TrainingDeployment``.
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
from reef.artifact.backend import DefaultStart
from reef.artifact.components import ArtifactLayout, ComponentSpec, FileTree
from reef.artifact.files import ArtifactFiles
from reef.artifact.sources import Checkpoint, SourceFiles
from reef.core.components import ComponentEntry, SnapshotComponents
from reef.core.config import ConfiguredFactory
from reef.core.errors import DeployConfigError
from reef.core.messages import DeclarativeMessage, Message
from reef.core.prompt_encoding import PromptCut, PromptTokens
from reef.core.snapshot import RootSource, SnapshotRef
from reef.core.tasks.harbor import primary_reward
from reef.core.training_jobs import JobStatus, SavedCheckpoint, TrainingAttempt
from reef.core.trajectory.atif import CONVERSATION_FIELDS, atif_messages, exchange_messages, make_trajectory
from reef.core.trajectory.index import trajectory_calls
from reef.core.trajectory.payloads import atif_agent
from reef.core.trajectory.rendering import (
    ChatTemplate,
    RenderedTrajectory,
    TeacherRequest,
    TokenizerChatTemplate,
    flatten_content,
    normalize_tool_call,
    recorded_template_arguments,
    render_trajectory,
    rendered_job_data,
    trained_turns,
    trajectory_tools,
)
from reef.core.values import deep_merge
from reef.core.weight_layout import ArtifactFormat
from reef.core.work.jobs import JobPayload, JobRequestSummary, JobSource
from reef.execution.sandbox.task_environment import TASK_IMAGES_VARIABLE
from reef.integration.tinker.checkpoint import MANIFEST, TinkerArtifact
from reef.integration.tinker.weights import TinkerSamplerWeights
from reef.storage.checkpoints import CheckpointFile, CheckpointManifest, verify_checkpoint, write_checkpoint_atomic
from reef.storage.data.job_data import (
    IMAGE_JOB_DATA_FORMAT,
    JOB_DATA_FORMAT,
    JOB_DATA_PREFIX,
    REPEATED_JOB_DATA_FORMAT,
    SAMPLES_FILE,
    JobDataReader,
    JobDataRef,
    JobRow,
    JobTask,
    WrittenJobData,
    job_data_key,
    job_data_kind,
    job_data_rows,
    job_data_samples,
    job_header,
    job_task_files,
    job_tasks,
    read_job_data,
    verify_job_data,
    write_job_data,
)
from reef.storage.data.training_job import TrainingJob
from reef.train.component import (
    JobCheckPendingError,
    JobDraft,
    JobFailedWithMetricsError,
    JobParameterResolver,
    RecoverableTrainingComponent,
    ScenarioRoot,
    TrainingBackendFacts,
    TrainingComponent,
    TrainingComponentFactory,
)
from reef.train.deployment import EngineWeights, InProcessTrainingDeployment, TrainingDeployment
from reef.train.harness_backend.agent.method import AgentMethod
from reef.train.slime_backend.parameters import SlimeJobParameters
from reef.train.slime_backend.reef_adapters.startup import job_runtime_env
from reef.train.slime_backend.single_job import (
    SaveRoot,
    objective_family,
    saved_rollout_id,
    single_job_arguments,
    start_single_job,
)

__all__ = [
    "CONVERSATION_FIELDS",
    "IMAGE_JOB_DATA_FORMAT",
    "JOB_DATA_FORMAT",
    "JOB_DATA_PREFIX",
    "MANIFEST",
    "REPEATED_JOB_DATA_FORMAT",
    "SAMPLES_FILE",
    "TASK_IMAGES_VARIABLE",
    "AgentMethod",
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
    "ChatTemplate",
    "Checkpoint",
    "CheckpointFile",
    "CheckpointManifest",
    "ComponentEntry",
    "ComponentSpec",
    "ConfiguredFactory",
    "DeclarativeMessage",
    "DefaultStart",
    "DeployConfigError",
    "EngineWeights",
    "FileTree",
    "InProcessTrainingDeployment",
    "JobCheckPendingError",
    "JobDataReader",
    "JobDataRef",
    "JobDraft",
    "JobFailedWithMetricsError",
    "JobParameterResolver",
    "JobPayload",
    "JobRequestSummary",
    "JobRow",
    "JobSource",
    "JobStatus",
    "JobTask",
    "Message",
    "PromptCut",
    "PromptTokens",
    "RecoverableTrainingComponent",
    "RenderedTrajectory",
    "RootSource",
    "SaveRoot",
    "SavedCheckpoint",
    "ScenarioRoot",
    "SlimeJobParameters",
    "SnapshotComponents",
    "SnapshotRef",
    "SourceFiles",
    "TeacherRequest",
    "TinkerArtifact",
    "TinkerSamplerWeights",
    "TokenizerChatTemplate",
    "TrainingAttempt",
    "TrainingBackendFacts",
    "TrainingComponent",
    "TrainingComponentFactory",
    "TrainingDeployment",
    "TrainingJob",
    "WrittenJobData",
    "atif_agent",
    "atif_messages",
    "deep_merge",
    "exchange_messages",
    "flatten_content",
    "job_data_key",
    "job_data_kind",
    "job_data_rows",
    "job_data_samples",
    "job_header",
    "job_runtime_env",
    "job_task_files",
    "job_tasks",
    "make_trajectory",
    "normalize_tool_call",
    "objective_family",
    "primary_reward",
    "read_job_data",
    "recorded_template_arguments",
    "render_trajectory",
    "rendered_job_data",
    "saved_rollout_id",
    "single_job_arguments",
    "start_single_job",
    "trained_turns",
    "trajectory_calls",
    "trajectory_tools",
    "verify_checkpoint",
    "verify_job_data",
    "write_checkpoint_atomic",
    "write_job_data",
]
