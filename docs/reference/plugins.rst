Plugin kinds
============

A plugin is a class that a deployment or a recipe writes and that Reef calls. Each kind below is one module of ``reef.plugins``: import everything for a plugin of that kind from its module. A setting of the deployment file or of a recipe file names the class (`Name a class in a setting <../developer-guide/production-interfaces.rst#name-a-class-in-a-setting>`__).

This page is generated from ``reef/plugins`` (``python .github/scripts/check_plugin_reference.py --write``).

.. list-table::
   :header-rows: 1
   :widths: 24 56 20

   * - Kind
     - What it is
     - Base classes
   * - `activation`_
     - An activation rule: whether a version that training made serves at once, after its evaluation, or never.
     - 1
   * - `artifact_backend`_
     - An artifact backend: where the versions of a model or a harness are kept, and how an artifact is read and checked.
     - 5
   * - `control_policies`_
     - The policies that a deployment gives control: admission of scenarios, processing of trajectories, and export archives.
     - 3
   * - `data_store`_
     - The data of a deployment: its items, and the files and segments beside them.
     - 4
   * - `evaluation`_
     - The evaluation of an artifact: the templates of its tasks, the run of one rollout, and what a deployment reads from each trial.
     - 2
   * - `harness`_
     - A harness and its rollout: the adapter of an agent, the tree of a harness, and what runs one rollout of a task.
     - 2
   * - `inference_runtime`_
     - A serving runtime: what answers the model calls of a scenario and serves its artifacts.
     - 5
   * - `recipe_host`_
     - A recipe and where it runs: the algorithm of one scenario, and the process or Pod that holds it.
     - 5
   * - `samples`_
     - A samples class and a jobs class: how the records of a scenario become samples, and samples become jobs.
     - 7
   * - `sandbox`_
     - The sandboxes of a run: the cloud provider that starts them, and their handoff when a worker stops.
     - 4
   * - `task_generator`_
     - A task generator: what makes new tasks for a scenario and learns from their results.
     - 2
   * - `training_backend`_
     - A training backend: what turns a job of samples into a new artifact.
     - 4
   * - `training_manager`_
     - A training manager: what a scenario in ``auto`` mode trains, and when.
     - 1
   * - `work_queue`_
     - The work queues between the services, their messages, and the workers that take their items.
     - 1

activation
----------

Control asks the scenario's ``ActivationRule`` twice: ``activates`` when a training step publishes a version, and ``activates_evaluated`` when an evaluation of a version finishes. A rule that names a side in ``sides`` waits for the evaluation, so it overrides ``activates_evaluated``: Reef refuses one that does not. The ``activation`` section of a recipe file names the rule and its config. A decision that needs no config, or that reads only the scores, can be a plain ``Evaluation`` of ``reef.protocol.evaluation.selection``, which a recipe class names.

Import from ``reef.plugins.activation``.

**Base classes to implement**

- ``ActivationRule``: Decides whether Reef activates an artifact that training made. It is the ``Evaluation`` that Reef asks for a weight recipe, and the rule that a deployment names in its ``activation`` section.
  Abstract: ``activates``.

**Built-in classes to build on or to select**

``AlwaysActivate``, ``EvaluatedActivation``, ``NeverActivate``.

**Other classes and values**

``ConfiguredPlugin``, ``MadeArtifact``, ``Plugin``, ``PluginReference``, ``PolicyEvaluation``, ``PolicyHarness``, ``PolicyModel``.

**Errors**

``PluginConfigError``.

artifact_backend
----------------

Reef publishes each new version of a scenario's artifact to a ``RepositoryBackend``, which an ``ArtifactBackend`` gives for each scenario. A deployment names its ``ArtifactBackend`` class in ``storage.artifact_backend``. A ``RepositoryBackend`` stores a new version first, and moves its head to the version (``commit_snapshot``) after the scenario's commit history holds it. ``ArtifactSourceReader`` opens the files of an import (``storage.artifact_sources``) as ``SourceFiles``.

Import from ``reef.plugins.artifact_backend``.

**Base classes to implement**

- ``ArtifactBackend``: Where a deployment keeps the versions of each scenario's artifact: a deployment names its class in ``storage.artifact_backend``.
  Abstract: ``build_backend``, ``from_config``, ``has_archived_registration``.
- ``RepositoryBackend``: Durable storage bound to one scenario repository.
  Abstract: ``artifact_snapshot``, ``commit_snapshot``, ``current``, ``materialize``, ``metadata``, ``publish``, ``publish_parts``, ``register``, ``resolve_snapshot``.
  Data to set: ``contents``.
- ``StoredContents``: The stored content of one scenario repository (``RepositoryBackend.contents``).
  Abstract: ``discard``, ``discard_all``, ``materialize``, ``store``.
- ``ArtifactSourceReader``: Opens the files that a URI names, for an artifact import (RFC #980).
  Abstract: ``open``, ``schemes``.
- ``SourceFiles``: The files that an import's URI names, where the source keeps them.
  Abstract: ``copy_into``, ``paths``, ``read_bytes``, ``sha256``, ``version``.

**Built-in classes to build on or to select**

``DirectorySource``, ``GitLFSArtifactBackend``, ``S3Reader``.

**Functions**

``add_signed_download``, ``artifact_components``, ``artifact_directory``, ``content_metadata``, ``is_signed_download``, ``read_reference``, ``scenario_metadata_for``, ``signed_download_url``, ``training_starts_of``, ``with_training_starts``.

**Other classes and values**

``Artifact``, ``ArtifactFiles``, ``ArtifactRepository``, ``ArtifactSources``, ``BaseRoot``, ``ComponentEntry``, ``ConfiguredPlugin``, ``DirectoryFiles``, ``FileDownload``, ``HuggingFaceRevision``, ``Plugin``, ``PluginReference``, ``Repository``, ``RepositoryBackendContext``, ``SnapshotComponents``, ``SnapshotRef``, ``StoredFiles``.

**Constants**

``ARTIFACT_ID_METADATA_KEY``, ``BASE_FILE``, ``REFERENCE_FILE``, ``REPOSITORY_FILES``, ``SCENARIO_METADATA_KEY``, ``ArtifactKind``.

**Errors**

``ArtifactConflictError``, ``ArtifactError``, ``ArtifactMaterializationError``, ``ArtifactNotFoundError``, ``ArtifactPublicationError``, ``ArtifactSourceError``, ``PluginConfigError``.

control_policies
----------------

Control asks the deployment's ``ScenarioAdmission`` before it creates or loads a scenario, gives a recipe's processing request to the ``TrajectoryProcessor``, and writes each export through an ``ArchiveWriter`` for the scheme of its URI.

Import from ``reef.plugins.control_policies``.

**Base classes to implement**

- ``ScenarioAdmission``: Decides whether a service creates a scenario, and what it unloads to load one.
  Abstract: ``admit_load``, ``check_creation``.
- ``TrajectoryProcessor``: Turns trajectories of a scenario's owner into a trajectory set, one run for each request of a recipe.
  Abstract: ``end``, ``start``.
- ``ArchiveWriter``: Writes one export archive to a URI of its schemes.
  Abstract: ``schemes``, ``write``.

**Built-in classes to build on or to select**

``FileWriter``, ``S3Writer``, ``ScenarioLimits``.

**Other classes and values**

``ArchiveWriters``, ``ConfiguredPlugin``, ``LoadAdmission``, ``LoadedScenario``, ``Plugin``, ``PluginReference``.

**Constants**

``KINDS``.

**Errors**

``PluginConfigError``.

data_store
----------

Reef keeps the items of each owner (trajectories, tasks, records and artifacts of the library) in its own ``DataStore``, in SQLite or PostgreSQL (``storage.data_store``). A plugin and a deployment's own service read and write items through it. ``TaskFileStore`` keeps the directories of tasks, ``SegmentStore`` the content that items keep outside their rows, and the ``DirectoryStore`` of a segment store the data directories of training jobs: implement them for another object store. ``DataServiceCredentials`` gives the tokens of the data service's reads.

Import from ``reef.plugins.data_store``.

**Base classes to implement**

- ``SegmentStore``: Keeps segments, each an immutable byte string in one partition, beside a store of directories of files.
  Abstract: ``delete``, ``from_config``, ``read``, ``write``.
- ``DirectoryStore``: Keeps directories of files, such as the data directories of training jobs (``reef.storage.data.job_data``).
  Abstract: ``delete_directory``, ``open_directory``, ``read_directory_uri``, ``write_directory``.
- ``TaskFileStore``: Keeps the directory of each saved candidate, published task and imported task, addressed by the digest of its files.
  Abstract: ``archive``, ``contains``, ``from_config``, ``path``, ``write``.
- ``DataServiceCredentials``: Where a data service read of recipe code takes its bearer token.
  Abstract: ``credential``, ``from_config``.

**Built-in classes to build on or to select**

``LocalTaskFileStore``.

**Functions**

``check_owner``, ``copied_record``, ``created_metadata``, ``directory_key``, ``evaluation_call_item``, ``files_digest``, ``held_sets``, ``patched_metadata``, ``record_item``, ``run_call_summary``, ``run_session_trajectories``, ``segment_lines``, ``task_directory_digest``, ``task_file_order``, ``task_limit_errors``, ``task_partition``.

**Other classes and values**

``DataStore``, ``DeletedItem``, ``DeletedItems``, ``Dispatcher``, ``EvaluationCallTotalStore``, ``EvaluationCallTotals``, ``FilesDigest``, ``ItemFilter``, ``ItemGroup``, ``ItemUse``, ``ItemUses``, ``JobDataReader``, ``JobDataRef``, ``JobDirectories``, ``JobDirectoryUses``, ``JobLoader``, ``JobPayload``, ``JobRequestSummary``, ``JobSource``, ``ListChange``, ``ListedSet``, ``LocalJobData``, ``Message``, ``NewItem``, ``Plugin``, ``PluginReference``, ``PostgresDataStore``, ``RecordLink``, ``RecordLoss``, ``RecordRetentionStore``, ``RunCallStore``, ``SQLiteDataStore``, ``SampleBatches``, ``ScenarioHold``, ``ScenarioHolds``, ``ScenarioUses``, ``SegmentLine``, ``StoredItem``, ``StoredSet``, ``StoredSets``, ``TaskCollection``, ``TaskCollectionStore``, ``TaskDirectoryDigest``, ``TaskFilesReference``, ``TrainingJob``.

**Constants**

``MAX_ITEMS_PER_CREATE``, ``MAX_QUERY_LIMIT``, ``MAX_TASK_FILES``, ``MAX_TASK_FILE_BYTES``, ``TASK_PARTITION_PREFIX``.

**Errors**

``CollectionNotFoundError``, ``ItemConflictError``, ``ItemNotFoundError``, ``PluginConfigError``, ``ScenarioArchivedError``, ``SegmentNotFoundError``, ``SetInUseError``, ``SetNotFoundError``, ``SetRevisionConflictError``, ``TaskConflictError``, ``TaskFilesNotFoundError``, ``TaskStoreError``.

evaluation
----------

The evaluation service prepares the sandbox templates of each task with a ``TaskTemplateBuilder``, runs each rollout in a ``TaskLab``, and shows each finished trial to the deployment's ``TrialObserver`` before it removes the trial's directory. ``ArtifactEvaluationRequest`` is the request of one evaluation, and ``PolicyEvaluation`` its result for a harness (``PolicyHarness``) and a model (``PolicyModel``). The ``harness`` kind holds ``ModelCalls``, the budget and the record of the model calls of one run.

Import from ``reef.plugins.evaluation``.

**Base classes to implement**

- ``TaskTemplateBuilder``: Makes the sandbox templates of one task ready, so that the task's trials only start sandboxes.
  Abstract: ``build_for_version``.
- ``TrialObserver``: Reads each trial of the evaluation service before the worker removes its directory.
  Abstract: ``observe``.

**Built-in classes to build on or to select**

``DockerfileTemplateBuilder``.

**Functions**

``build_task_template``, ``ensure_template``, ``run_while_held``.

**Other classes and values**

``AlwaysActivate``, ``ArtifactEvaluationRequest``, ``ConfiguredPlugin``, ``EvaluationReads``, ``EvaluationTrial``, ``LocalCandidateEndpoints``, ``NeverActivate``, ``Plugin``, ``PluginReference``, ``PolicyEvaluation``, ``PolicyHarness``, ``PolicyModel``, ``PreparedImage``, ``ReefEvalLab``, ``RolloutRow``, ``TaskImages``, ``TaskLab``, ``TreeHarness``, ``VerifierRewardScorer``.

**Constants**

``SERVICE_FAILURE_SHARE``, ``TEMPLATE_BUILD_SLOTS``.

**Errors**

``PluginConfigError``, ``ScenarioLimitReachedError``, ``TaskRolloutError``, ``TemplateNotPreparedError``.

harness
-------

Reef builds the harness of an agent from a tree of files (``HarnessTree``) with the adapter of the agent (``get_adapter``, ``AdapterDescriptor``), and runs a rollout of a Harbor task with it in a ``TaskLab``. The model calls of the run go through an ``AgentGateway``, which keeps their budget and their record (``ModelCalls``, ``RunCalls``). Use ``with_skills(tree, descriptor, bundles)`` to add independent skill trees before a run. Each bundle holds only ``skills/<name>/SKILL.md`` files. Use ``merge_mcp_servers(task, toolsets)`` to add lists of Harbor MCP servers to a copy of the task's ``environment.mcp_servers``. Both operations refuse duplicates and leave the inputs intact. Treat the server commands as task code. Run them only inside the task environment.

Import from ``reef.plugins.harness``.

**Base classes to implement**

- ``TaskLab``: What runs one rollout of a Harbor task under one agent: reef-eval's Lab, behind an interface a test can stand in for.
  Abstract: ``build_environment``, ``run``.
- ``ModelCalls``: A budget of model calls, their record, and the live activity of what calls them.
  Abstract: ``note``, ``record``, ``spend``.

**Functions**

``get_adapter``, ``headless_argv``, ``headless_env``, ``merge_mcp_servers``, ``render_tree``, ``trial_directory``, ``trial_exception_type``, ``validate_tree``, ``with_skills``, ``write_rendered``.

**Other classes and values**

``AdapterDescriptor``, ``AgentGateway``, ``CallWriters``, ``HarnessTree``, ``ModelBinding``, ``RolloutRow``, ``RunCalls``, ``TaskRolloutRunner``.

**Constants**

``DEFAULT_CONTEXT_WINDOW``, ``DEFAULT_MAX_OUTPUT_TOKENS``, ``PLACEHOLDER``.

**Errors**

``DescriptorError``, ``ModelBindingError``, ``RenderError``, ``TaskRunError``, ``TrajectoryKeepError``, ``TreeLayoutError``.

inference_runtime
-----------------

The inference service asks the deployment's ``InferenceRuntime`` to serve an artifact, and sends each model call through an ``InferenceHandler`` to the engine that serves it. A deployment names a ``RuntimeFactory`` in ``inference.serving``. A runtime reads the context of its serving work with ``stopping``, ``redeploying`` and ``serving_evaluation``, and reports its progress with ``report_startup``. A serving worker of a deployment, or a test of a runtime, gives that context with ``serving_work`` and ``reporting_startup``. When control admits an artifact evaluation, ``InferenceRuntime.evaluation_serving_config`` selects the settings to keep with the candidate. Override ``evaluation_model`` if the harness needs a model name that depends on those settings. The default calls ``artifact_model``. Each rollout gives the saved settings to both ``InferenceHandler.request_payload`` and ``InferenceArtifact.serving_config``, even if the scenario changes while the evaluation waits.

Import from ``reef.plugins.inference_runtime``.

**Base classes to implement**

- ``InferenceRuntime``: Own inference requests, serving weights and admission.
  Abstract: ``activate_checkpoint``, ``inference_handler``, ``served_artifact``.
- ``RuntimeFactory``: Build the serving runtime that a ``runtime`` config section describes.
  Abstract: ``__call__``.
- ``InferenceHandler``: Execute inference for a selected artifact without implicitly materializing it.
  Abstract: ``inference``.
- ``UpstreamRequestHeaders``: Produce request headers for one artifact-bound upstream call.
  Abstract: ``headers``.
- ``StartupReporter``: Keeps the startup reports of one serving work (``StartupReport``).
  Abstract: ``add``.

**Built-in classes to build on or to select**

``ArtifactRequestHeaders``, ``HttpInferenceHandler``, ``InferenceProxyRuntime``, ``ProviderRequestHeaders``, ``SGLangInferenceHandler``.

**Functions**

``converted_apis``, ``new_runtime_load_id_incarnation``, ``payload_provider``, ``redeploying``, ``report_startup``, ``reporting_startup``, ``serving_evaluation``, ``serving_work``, ``sse_failure``, ``stopping``, ``upstream_limit``.

**Other classes and values**

``Artifact``, ``ArtifactRepository``, ``ComponentEntry``, ``ConfiguredFactory``, ``EngineReplica``, ``EngineReplicaLoad``, ``EngineReplicas``, ``FixedEngineClients``, ``InferenceAdmissionController``, ``InferenceAdmissionHandle``, ``InferenceArtifact``, ``InferenceStream``, ``Message``, ``Plugin``, ``PluginReference``, ``PolicyModel``, ``ProviderConnections``, ``RuntimeLoadId``, ``ServedArtifact``, ``SnapshotComponents``, ``SnapshotRef``, ``StartupReport``, ``StartupStep``, ``StartupSteps``, ``UpstreamLimit``, ``WeightFiles``.

**Constants**

``ARTIFACT_HEADER``, ``ATTEMPT_HEADER``, ``BINDING_HEADER``, ``CLIENT_RECORDS_CUT_HEADER``, ``CONTEXT_WINDOW_ENV``, ``INFERENCE_ABORT_ERROR``, ``MAX_OUTPUT_TOKENS_ENV``, ``PARENT_HEADER``, ``RECORD_HEADER``, ``REQUEST_SESSION_KEY``, ``ROLLOUT_HEADER``, ``SCENARIO_HEADER``, ``SERVED_MODEL_HEADER``, ``SESSION_KEY_HEADER``, ``TAG_HEADER_PREFIX``, ``EngineState``.

**Errors**

``ArtifactConflictError``, ``ArtifactError``, ``ArtifactMaterializationError``, ``ArtifactNotFoundError``, ``ArtifactPublicationError``, ``ArtifactSourceError``, ``InferenceOwnerLostError``, ``InternalError``, ``PluginConfigError``, ``RuntimeConfigError``, ``RuntimeContractError``, ``RuntimeLoadMismatchError``, ``StartupFailedError``, ``StartupStoppedError``, ``UpstreamStatusError``.

recipe_host
-----------

Control gives each event of a scenario (``RecipeEvent``) to its recipe (``RecipeAlgorithm``) and carries out the decisions (``RecipeDecision``) that the recipe returns; the recipe reads the scenario through ``ControlQueries``. A ``RecipeHost`` says where each recipe runs: in control's process, in a child process, or, for a ``ProcessHost`` of a deployment, in a process that the deployment starts and reaches through a ``RecipeConnection``. ``RecipeSources`` keeps the source of each mounted recipe and each recipe directory that a recipe run names; the built-in ``DirectorySources`` keeps them as files of a directory (``reef.recipe-sources``).

Import from ``reef.plugins.recipe_host``.

**Base classes to implement**

- ``RecipeAlgorithm``: A recipe: control's algorithm for one scenario.
  Abstract: ``automatic_job_samples``, ``close``, ``handle``, ``progress``, ``status``, ``trains_upload``.
  Data to set: ``facts``.
- ``RecipeHost``: Where the recipe of each trainer runs.
  Abstract: ``start``.
- ``ProcessHost``: A host that runs each recipe in a process of its own, which it reaches through a ``RecipeConnection``.
  Abstract: ``connect``.
  Data to set: ``timeout_seconds``.
- ``RecipeConnection``: The duplex stream to one recipe: the frames that control reads (``reader``) and writes (``writer``).
  Abstract: ``alive``, ``close``.
  Data to set: ``reader``, ``writer``.
- ``RecipeSources``: The recipe sources of a deployment, each by its digest (``source_digest``).
  Abstract: ``contains``, ``from_config``, ``get``, ``put``.

**Built-in classes to build on or to select**

``DirectorySources``, ``RecipeChannel``, ``SocketConnection``.

**Functions**

``check_source``, ``check_source_digest``, ``source_digest``.

**Other classes and values**

``Activate``, ``CallModel``, ``CompositeRecipe``, ``ControlQueries``, ``DataServiceCredentials``, ``DataServiceReads``, ``ExperimentLogger``, ``GenerateTasks``, ``GenerationSettings``, ``GenerationState``, ``HarnessEvolutionRecipe``, ``Jobs``, ``JobsSettings``, ``KeepInactive``, ``ListedSample``, ``LogMetrics``, ``MakeNamedSample``, ``MakeSamples``, ``MarkStale``, ``NamedStage``, ``PipelineContext``, ``PipelineSettings``, ``PipelineSpec``, ``Plugin``, ``PluginReference``, ``PluginSettings``, ``ProcessTrajectories``, ``PutState``, ``ReadyUnit``, ``RecipeDecision``, ``RecipeEvent``, ``RecipeFacts``, ``RecipeProgress``, ``RecordLink``, ``RecordReader``, ``RecordSet``, ``RecordSetUnit``, ``RequestSamples``, ``RequestTraining``, ``SampleListing``, ``SampleRequests``, ``SampleStage``, ``SampleSummary``, ``Samples``, ``SaveTaskResults``, ``ServedArtifacts``, ``ServiceSampleListing``, ``ServiceTaskReads``, ``ServiceTaskStoreReads``, ``SetResult``, ``Settings``, ``SkipRecords``, ``StartEvaluation``, ``StartJob``, ``StorePublishedTasks``, ``StoredTask``, ``TaskCandidate``, ``TaskReads``, ``TaskStoreReads``, ``WithdrawSamples``, ``WriteTaskDocuments``.

**Constants**

``FRAME_TIMEOUT_SECONDS``, ``MAX_SOURCE_BYTES``.

**Errors**

``PluginConfigError``, ``RecipeFailedError``, ``RecipeHostError``, ``RecipeSourceError``, ``RecipeSourceNotFoundError``, ``TaskConflictError``, ``TaskFilesNotFoundError``, ``TaskStoreError``.

samples
-------

A recipe's pipeline gives the records of a scenario to a ``Samples`` class, which makes the samples of each record set, and to a ``Jobs`` class, which cuts the samples into jobs. A recipe file names both in its ``pipeline`` section. Most recipes subclass a built-in class of this module.

Import from ``reef.plugins.samples``.

**Base classes to implement**

- ``Samples``: What a recipe writes to turn records into samples: the samples of one record set.
  Abstract: ``make_samples``, ``make_stage``.
- ``SampleStage``: The bookkeeping of one pipeline around its samples class: Reef's part of turning records into samples.
  Abstract: ``push``.
- ``RecordSet``: The records that a samples class makes samples from, together.
  Abstract: ``records``.
- ``RecordSetUnit``: Record sets whose samples train together.
  Abstract: ``record_sets``.
- ``RecordReader``: Reads again, by ID, the records that one trainer gives its pipeline from its stores.
  Abstract: ``read_many``.
- ``SampleRequests``: Where a stage gets the samples of the record sets that it forms: at once, or later.
  Abstract: ``deliver``, ``send``, ``take_results``, ``take_sent``.
- ``Jobs``: The jobs class: the size of each job, and the job's data and parameters from its samples.
  Abstract: ``make_job_data``.

**Built-in classes to build on or to select**

``DatasetJobData``, ``DemonstrationSamples``, ``DistillJobData``, ``FinishedRunSamples``, ``GeneratedTaskJobData``, ``GeneratedTaskSamples``, ``InferenceSamples``, ``NoJobData``, ``NoSamples``, ``ReportSamples``, ``SFTJobData``, ``SFTSamples``, ``ScoredRolloutSamples``, ``TrainTaskJobData``.

**Functions**

``record_document``, ``recorded_response``, ``report_score``.

**Other classes and values**

``ExperimentLogger``, ``GenerationState``, ``JobsSettings``, ``ListedSample``, ``PipelineContext``, ``Plugin``, ``PluginReference``, ``PluginSettings``, ``ReadyUnit``, ``RecordLink``, ``ReportContext``, ``SampleListing``, ``ScoredRolloutReport``, ``SetResult``, ``Settings``, ``SkippedReport``, ``StoredTask``, ``TaskCandidate``, ``TaskReads``, ``TaskStoreReads``, ``TeacherContextReport``, ``WeightTrainingRecipe``.

**Errors**

``PluginConfigError``, ``TaskConflictError``, ``TaskFilesNotFoundError``, ``TaskStoreError``.

sandbox
-------

A rollout runs its agent and its task in sandboxes of a provider. A trial of a Harbor task on E2B runs in an ``E2BTrialEnvironment``: a deployment on another E2B-compatible service subclasses it and overrides the methods that its docstring names, and tags its sandboxes with ``trial_sandbox_metadata`` as the base class does. ``SandboxHandoff`` lets a deployment follow the sandboxes of each attempt of a rollout (``AttemptSandboxes``) and stop or recover them when the worker that ran the attempt is gone. The run of a harness recipe, or its coding agent, runs in the ``RemoteSession`` that ``RemoteExecutor.open`` starts. ``sandbox.harness-runs.provider`` and ``sandbox.harness-agent.provider`` name a ``RemoteExecutor`` class. A session's ``launch`` runs the process in a jail: the command of ``protected_command`` for the result of ``remote_command``. On E2B, the session is an ``E2BSession`` that ``E2BExecutor.open`` starts. A deployment on another E2B-compatible service subclasses ``E2BExecutor`` and overrides the methods that ``open`` calls, in this order: ``sandbox_options`` for the extra arguments of ``Sandbox.create``, ``check_sandbox`` to refuse a new sandbox, and ``new_session`` to return its own subclass of ``E2BSession``. Their docstrings give the rules.

Import from ``reef.plugins.sandbox``.

**Base classes to implement**

- ``AttemptSandboxes``: The sandboxes a provider tracks for one running or recovered attempt.
  Abstract: ``move_requested``, ``record``, ``stop``.
- ``SandboxHandoff``: Optional provider interface for tracking a rollout's sandboxes and recovering them after a worker exits.
  Abstract: ``attempt``, ``recover``.
- ``RemoteExecutor``: Launch each process in a cloud sandbox of one provider; ``open`` keeps one sandbox for several.
  Abstract: ``from_config``, ``has_image``, ``open``, ``preflight``, ``reap``, ``with_program``.
- ``RemoteSession``: One running cloud sandbox: launch processes in it, pull what they wrote, close it when done.
  Abstract: ``launch``, ``public_url``, ``read_file``, ``run``, ``start``, ``stop``, ``write_file``.

**Built-in classes to build on or to select**

``E2BExecutor``, ``E2BSession``.

**Functions**

``e2b_trial_environment``, ``environment_config``, ``protected_command``, ``remote_command``, ``remote_executor``, ``remote_root``, ``task_template_alias``, ``trial_sandbox_metadata``.

**Other classes and values**

``E2BTrialEnvironment``, ``PreflightState``, ``PreparedImage``, ``ProcessOutcome``, ``ProcessScope``, ``ProgramExecutor``, ``SandboxProgram``.

**Constants**

``CAPACITY_WAIT_SHARE``, ``CURRENT_PROCESS_SCOPE``, ``E2B_TRIAL_ENVIRONMENT_VARIABLE``, ``IMAGE_REFERENCE``, ``SANDBOX_CAPACITY_ERRORS``, ``SANDBOX_MARGIN_S``, ``SANDBOX_MAX_TIMEOUT_S``, ``TUNNEL_PORT_BASE``.

**Errors**

``HandoffRecordError``, ``InternalError``, ``ProgramLaunchError``, ``ProgramTimeoutError``, ``SandboxCapacityError``, ``SandboxCreateError``, ``SandboxRequestError``, ``SandboxUnavailableError``, ``TemplateNotPreparedError``.

task_generator
--------------

The generated-task stage asks a ``TaskGenerator`` for the tasks of each generation, validates each one, and gives the generator the results of the agent on them. The generator keeps its state in the ``GeneratorState`` that the stage gives it. A recipe file names the generator in the config of its samples class.

Import from ``reef.plugins.task_generator``.

**Base classes to implement**

- ``TaskGenerator``: Makes tasks for one scenario, and adapts to how the agent did on them.
  Abstract: ``from_config``, ``generate``, ``validate``.
- ``GeneratorState``: The durable state of the task generator of one scenario: documents by key, and saved directories.
  Abstract: ``files``, ``keys``, ``read``, ``remove``, ``save_files``, ``write``.

**Functions**

``oracle_check``, ``read_harbor_task``, ``task_instruction``, ``write_harbor_task``.

**Other classes and values**

``FailedTask``, ``HarborTask``, ``HeldOutTask``, ``Plugin``, ``PluginReference``, ``RejectedTask``, ``RolledOutTask``, ``TaskValidationResult``, ``VerifiedTerminus2``.

**Constants**

``GeneratedTaskResult``.

**Errors**

``HarborTaskConflictError``, ``HarborTaskError``, ``OracleUnavailableError``, ``PluginConfigError``.

training_backend
----------------

The training service gives each job to the ``TrainingComponent`` of the deployment's backend, and reads the checkpoints that it saves. ``TrainingBackendFacts`` says what the backend needs and accepts, from its configuration alone, so that control can check a job before a GPU starts. A deployment names a ``TrainingDeployment`` in ``training.backend``: it reads the options of the backend and says which component and which serving the deployment gets. A component reads the samples of each job from its job data directory, of format ``JOB_DATA_FORMAT``, ``REPEATED_JOB_DATA_FORMAT`` when a trajectory trains more than once, or ``IMAGE_JOB_DATA_FORMAT`` when a trajectory holds an image. A component that runs the job elsewhere copies the directory, checks the copy with ``verify_job_data``, and finds each task in its own copy of the task file store by ``job_tasks``. These reads need no data store.

Import from ``reef.plugins.training_backend``.

**Base classes to implement**

- ``TrainingComponent``: A training backend that runs whole jobs with its framework's own training loop.
  Abstract: ``cancel``, ``import_start``, ``status``, ``submit``.
  Data to set: ``facts``.
- ``TrainingComponentFactory``: Build the training component that a training deployment's component config describes.
  Abstract: ``__call__``, ``facts``.
- ``TrainingBackendFacts``: What a training backend states about itself from its configuration alone, without a training component.
  Abstract: ``check_import_start``, ``check_root_start``, ``default_start``, ``default_start_inputs``, ``parameters_schema``.
  Data to set: ``name``, ``artifact_format``, ``shares_scenarios``, ``concurrent_jobs``, ``builtin_algorithms``, ``start_files``.
- ``TrainingDeployment``: Lightweight integration definition; preparation never allocates model resources.
  Abstract: ``component_config``, ``prepare``.

**Built-in classes to build on or to select**

``InProcessTrainingDeployment``.

**Functions**

``atif_agent``, ``atif_messages``, ``deep_merge``, ``exchange_messages``, ``flatten_content``, ``job_data_key``, ``job_data_kind``, ``job_data_rows``, ``job_data_samples``, ``job_header``, ``job_runtime_env``, ``job_task_files``, ``job_tasks``, ``make_trajectory``, ``normalize_tool_call``, ``objective_family``, ``primary_reward``, ``read_job_data``, ``recorded_template_arguments``, ``rendered_job_data``, ``saved_rollout_id``, ``single_job_arguments``, ``start_single_job``, ``trained_turns``, ``trajectory_calls``, ``trajectory_tools``, ``verify_job_data``, ``write_job_data``.

**Other classes and values**

``AgentMethod``, ``Artifact``, ``ArtifactFiles``, ``ArtifactFormat``, ``ArtifactLayout``, ``ArtifactRepository``, ``ArtifactValidator``, ``ComponentEntry``, ``ComponentSpec``, ``ConfiguredFactory``, ``DefaultStart``, ``EngineWeights``, ``FileTree``, ``JobDataReader``, ``JobDataRef``, ``JobPayload``, ``JobRequestSummary``, ``JobRow``, ``JobSource``, ``JobStatus``, ``JobTask``, ``Message``, ``RootSource``, ``SaveRoot``, ``SavedCheckpoint``, ``ScenarioRoot``, ``SlimeJobParameters``, ``SnapshotComponents``, ``SnapshotRef``, ``SourceFiles``, ``TeacherRequest``, ``TinkerArtifact``, ``TinkerSamplerWeights``, ``TokenizerChatTemplate``, ``TrainingJob``, ``WrittenJobData``.

**Constants**

``CONVERSATION_FIELDS``, ``IMAGE_JOB_DATA_FORMAT``, ``JOB_DATA_FORMAT``, ``JOB_DATA_PREFIX``, ``MANIFEST``, ``REPEATED_JOB_DATA_FORMAT``, ``SAMPLES_FILE``, ``TASK_IMAGES_VARIABLE``.

**Errors**

``ArtifactConflictError``, ``ArtifactError``, ``ArtifactMaterializationError``, ``ArtifactNotFoundError``, ``ArtifactPublicationError``, ``ArtifactSourceError``, ``DeployConfigError``, ``JobCheckPendingError``, ``JobFailedWithMetricsError``.

training_manager
----------------

Control shows the manager one trainer's state, a ``ManagerView``, at an interval, and runs the actions that ``actions`` returns: ``Train`` files a training request, ``TrainFrom`` sets the training start, and ``Cancel`` cancels a job. Reef checks each action when it runs, as it checks a person's request. ``training.manager`` in the deployment file names the manager.

Import from ``reef.plugins.training_manager``.

**Base classes to implement**

- ``TrainingManager``: Decides what the scenarios in ``auto`` mode train.
  Abstract: ``actions``.

**Other classes and values**

``Cancel``, ``ConfiguredPlugin``, ``ManagedJob``, ``ManagerView``, ``Plugin``, ``PluginReference``, ``Train``, ``TrainFrom``.

**Constants**

``ManagerAction``.

**Errors**

``PluginConfigError``.

work_queue
----------

The services of Reef talk only through queues: one service appends a work item, and a worker of another service takes it, runs it and writes its result. ``WorkQueue`` is Reef's store of the queues, in SQLite or PostgreSQL (``storage.coordination_backend``); a deployment's service appends and reads items through it. Its part ``logs`` (``WorkLogs``) keeps the log lines of the attempts, and its part ``maintenance`` (``WorkMaintenance``) returns expired work and deletes old final items. Implement a ``QueueWorker`` to take the items of some kinds of one queue. Each payload, result and progress entry is a ``Message``.

Import from ``reef.plugins.work_queue``.

**Base classes to implement**

- ``QueueWorker``: A worker that takes the items of some kinds from one queue and runs each one, until it stops.
  Abstract: ``run_item``.

**Built-in classes to build on or to select**

``DataWorker``, ``EvaluationRolloutWorker``, ``TaskTemplateWorker``.

**Functions**

``instance_id``, ``rollout_of``, ``transfer_json``.

**Other classes and values**

``DataExportRequest``, ``DeletedScenarioFollower``, ``EvaluationCall``, ``EvaluationCallSummary``, ``EvaluationRollout``, ``ItemCount``, ``JobPayload``, ``JobRequestSummary``, ``Message``, ``NewWork``, ``PostgresDataStore``, ``RolloutResult``, ``SQLiteDataStore``, ``SampleWork``, ``ServiceWorker``, ``SetToMake``, ``StartupReport``, ``TrainingJob``, ``TrainingRequest``, ``WorkItem``, ``WorkLogLine``, ``WorkLogs``, ``WorkMaintenance``, ``WorkQueue``.

**Constants**

``DATA_EXPORT_KIND``, ``DATA_EXPORT_KIND_CONTRACT``, ``DATA_QUEUE``, ``EVALUATIONS_CONTRACT``, ``EVALUATIONS_QUEUE``, ``EVALUATION_ROLLOUT_KIND_CONTRACT``, ``TASK_TEMPLATE_KIND``.

**Errors**

``ItemAttemptFailedError``, ``ItemDeferredError``, ``ItemFailedError``, ``ItemHandedBackError``, ``WorkConflictError``, ``WorkLeaseLostError``, ``WorkerStoppedError``.
