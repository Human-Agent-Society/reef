Plugin kinds
============

A plugin is a class that a deployment writes and that Reef calls. Each kind below is one module of ``reef.plugins``: import everything for a plugin of that kind from its module. A setting of the deployment file names the class (`Name a class in a setting <../developer-guide/production-interfaces.rst#name-a-class-in-a-setting>`__).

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
     - The policies that a deployment gives control: admission of scenarios, and export archives.
     - 2
   * - `data_store`_
     - The data of a deployment: its items, and the files and segments beside them.
     - 3
   * - `evaluation`_
     - The evaluation of an artifact: the templates of its tasks, the run of one rollout, and what a deployment reads from each trial.
     - 3
   * - `harbor_task`_
     - A Harbor task: its directory, and the lab and the agent of its rollouts.
     - 1
   * - `harness`_
     - A harness and its rollout: the adapter of an agent, the tree of a harness, and what runs one rollout of a task.
     - 2
   * - `inference_runtime`_
     - A serving runtime: what answers the model calls of a scenario and serves its artifacts.
     - 7
   * - `recipe_host`_
     - The recipe directories of a deployment: where Reef keeps each one that a client uploads.
     - 1
   * - `sandbox`_
     - The sandboxes of a run: the cloud provider that starts them, and their handoff when a worker stops.
     - 4
   * - `training_backend`_
     - A training backend: what turns a job of samples into a new artifact.
     - 7
   * - `work_queue`_
     - The work queues between the services, their messages, and the workers that take their items.
     - 1

activation
----------

Control asks the scenario's ``ActivationRule`` twice: ``activates`` when a training step publishes a version, and ``activates_evaluated`` when an evaluation of a version finishes. The scenario setting ``activation`` names a built-in rule and its config: ``always``, ``never`` or ``evaluated``. It takes no other class. A recipe round decides about its own versions without the rule.

Import from ``reef.plugins.activation``.

**Base classes to implement**

- ``ActivationRule``: Decides whether Reef activates an artifact that training made.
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
  Abstract: ``artifact_snapshot``, ``commit_snapshot``, ``current``, ``materialize``, ``publish``, ``publish_parts``, ``register``, ``resolve_snapshot``.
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

``Artifact``, ``ArtifactFiles``, ``ArtifactRepository``, ``ArtifactSources``, ``BaseRoot``, ``Checkpoint``, ``ComponentEntry``, ``ConfiguredPlugin``, ``DirectoryFiles``, ``FileDownload``, ``HuggingFaceRevision``, ``Plugin``, ``PluginReference``, ``Repository``, ``RepositoryBackendContext``, ``SnapshotComponents``, ``SnapshotRef``, ``StoredFiles``.

**Constants**

``ARTIFACT_ID_METADATA_KEY``, ``BASE_FILE``, ``REFERENCE_FILE``, ``REPOSITORY_FILES``, ``SCENARIO_METADATA_KEY``, ``ArtifactKind``.

**Errors**

``ArtifactConflictError``, ``ArtifactError``, ``ArtifactMaterializationError``, ``ArtifactNotFoundError``, ``ArtifactPublicationError``, ``ArtifactSourceError``, ``PluginConfigError``.

control_policies
----------------

Control asks the deployment's ``ScenarioAdmission`` before it creates or loads a scenario, and writes each export through an ``ArchiveWriter`` for the scheme of its URI.

Import from ``reef.plugins.control_policies``.

**Base classes to implement**

- ``ScenarioAdmission``: Decides whether a service creates a scenario, and what it unloads to load one.
  Abstract: ``admit_load``, ``check_creation``.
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

Reef keeps the items of each owner (trajectories, tasks, records and artifacts of the library) in its own ``DataStore``, in SQLite or PostgreSQL (``storage.data_store``). A plugin and a deployment's own service read and write items through it. ``TaskFileStore`` keeps the directories of tasks, ``SegmentStore`` the content that items keep outside their rows, and the ``DirectoryStore`` of a segment store the data directories of training jobs: implement them for another object store.

Import from ``reef.plugins.data_store``.

**Base classes to implement**

- ``SegmentStore``: Keeps segments, each an immutable byte string in one partition, beside a store of directories of files.
  Abstract: ``delete``, ``from_config``, ``read``, ``write``.
- ``DirectoryStore``: Keeps directories of files, such as the data directories of training jobs (``reef.storage.data.job_data``).
  Abstract: ``delete_directory``, ``open_directory``, ``read_directory_uri``, ``write_directory``.
- ``TaskFileStore``: Keeps the directory of each task, addressed by the digest of its files.
  Abstract: ``archive``, ``contains``, ``from_config``, ``path``, ``write``.

**Built-in classes to build on or to select**

``LocalTaskFileStore``.

**Functions**

``check_expected_digest``, ``check_expected_generation``, ``check_expected_instance_id``, ``check_expected_instances``, ``check_expected_revisions``, ``check_one_split``, ``check_owner``, ``check_publication``, ``check_replacement_condition``, ``copied_record``, ``created_metadata``, ``directory_key``, ``evaluation_call_item``, ``files_digest``, ``held_sets``, ``joining_items``, ``patched_metadata``, ``record_item``, ``run_call_summary``, ``run_session_trajectories``, ``segment_lines``, ``task_directory_digest``, ``task_file_order``, ``task_limit_errors``, ``task_partition``.

**Other classes and values**

``DataStore``, ``DeclarativeMessage``, ``DeletedItem``, ``DeletedItems``, ``Dispatcher``, ``EvaluationCallTotalStore``, ``EvaluationCallTotals``, ``EvaluationTaskPins``, ``FilesDigest``, ``ItemFilter``, ``ItemGroup``, ``ItemLifecycle``, ``ItemUse``, ``ItemUses``, ``JobDataReader``, ``JobDataRef``, ``JobDirectories``, ``JobDirectoryUses``, ``JobLoader``, ``JobPayload``, ``JobRequestSummary``, ``JobSource``, ``ListChange``, ``ListedSet``, ``LocalJobData``, ``Message``, ``NewItem``, ``Plugin``, ``PluginReference``, ``PostgresDataStore``, ``RecordLink``, ``RecordLoss``, ``RecordRetentionStore``, ``RunCallStore``, ``SQLiteDataStore``, ``SampleBatches``, ``ScenarioHold``, ``ScenarioHolds``, ``ScenarioUses``, ``SegmentLine``, ``SetMembers``, ``StoredItem``, ``StoredSet``, ``StoredSets``, ``TaskCollection``, ``TaskCollectionStore``, ``TaskDirectoryDigest``, ``TaskFilesReference``, ``TaskHolds``, ``TaskLimitChecker``, ``TaskLimitError``, ``TrainingJob``, ``TrajectoryPublication``, ``TrajectoryPublisher``, ``TrajectoryReceipt``, ``TrajectoryWrites``.

**Constants**

``MAX_ITEMS_PER_CREATE``, ``MAX_QUERY_LIMIT``, ``MAX_TASK_DIRECTORY_ENTRIES``, ``MAX_TASK_FILES``, ``MAX_TASK_FILE_BYTES``, ``TASK_PARTITION_PREFIX``, ``ContentReplacement``.

**Errors**

``CollectionNotFoundError``, ``HoldPreconditionError``, ``ItemConflictError``, ``ItemDigestConflictError``, ``ItemNotFoundError``, ``ItemRevisionConflictError``, ``PluginConfigError``, ``ScenarioArchivedError``, ``SegmentNotFoundError``, ``SetInUseError``, ``SetNotFoundError``, ``SetRevisionConflictError``, ``TaskFilesNotFoundError``, ``TaskStoreError``.

evaluation
----------

The evaluation service prepares the sandbox templates of each task with a ``TaskTemplateBuilder``, runs each rollout in a ``TaskLab``, and shows each finished trial to the deployment's ``TrialObserver`` before it removes the trial's directory. A ``RolloutPreparer`` prepares each attempt of a rollout before its trial, and ends the preparation after the score. It gives a ``PreparedRollout``: the harness that the attempt runs, and the lab around its trial. No setting selects a preparer. A deployment that builds its own ``EvaluationRolloutWorker`` (``reef.plugins.work_queue``) gives it to the worker as ``rollout_preparer``. ``ArtifactEvaluationRequest`` is the request of one evaluation, and ``PolicyEvaluation`` its result for a harness (``PolicyHarness``) and a model (``PolicyModel``). ``ROLLOUT_FAILURE_CAUSES`` lists the names that ``EvaluationReads`` gives as the ``cause`` of a rollout with no score. The ``harness`` kind holds ``ModelCalls``, the budget and the record of the model calls of one run.

Import from ``reef.plugins.evaluation``.

**Base classes to implement**

- ``RolloutPreparer``: Prepares each attempt of an evaluation rollout before its trial runs, and ends the preparation after it.
  Abstract: ``prepare``.
- ``TaskTemplateBuilder``: Makes the sandbox templates of one task ready, so that the task's trials only start sandboxes.
  Abstract: ``build_for_version``.
- ``TrialObserver``: Reads each trial of the evaluation service before the worker removes its directory.
  Abstract: ``observe``.

**Built-in classes to build on or to select**

``DockerfileTemplateBuilder``.

**Functions**

``build_task_template``, ``ensure_template``, ``run_while_held``.

**Other classes and values**

``AlwaysActivate``, ``ArtifactEvaluationRequest``, ``ConfiguredPlugin``, ``DeclarativeMessage``, ``EvaluationReads``, ``EvaluationRollout``, ``EvaluationTrial``, ``LocalCandidateEndpoints``, ``Message``, ``NeverActivate``, ``Plugin``, ``PluginReference``, ``PolicyEvaluation``, ``PolicyHarness``, ``PolicyModel``, ``PreparedImage``, ``PreparedRollout``, ``ReefEvalLab``, ``RolloutRow``, ``ServedArtifact``, ``TaskImages``, ``TaskLab``, ``TreeHarness``, ``TreeHarnessSpec``, ``VerifierRewardScorer``.

**Constants**

``ROLLOUT_FAILURE_CAUSES``, ``SERVICE_FAILURE_SHARE``, ``TEMPLATE_BUILD_SLOTS``.

**Errors**

``ItemDeferredError``, ``ItemFailedError``, ``PluginConfigError``, ``ScenarioLimitReachedError``, ``TaskRolloutError``, ``TemplateNotPreparedError``, ``TemplatePendingError``.

harbor_task
-----------

``write_harbor_task`` writes a task (``HarborTask``) as the directory that Harbor loads, ``read_harbor_task`` reads such a directory back and checks its digest, and ``task_instruction`` reads the instruction of any task directory. A ``TaskLab`` runs the rollouts of a task. ``VerifiedTerminus2`` is an agent for them: Terminus 2 whose run ends for the verifier, instead of failing, when its context is full or its terminal is lost. A training job names it in the ``import_path`` of its agent.

Import from ``reef.plugins.harbor_task``.

**Base classes to implement**

- ``TaskLab``: What runs one rollout of a Harbor task under one agent: reef-eval's Lab, behind an interface a test can stand in for.
  Abstract: ``build_environment``, ``run``.

**Functions**

``read_harbor_task``, ``task_instruction``, ``write_harbor_task``.

**Other classes and values**

``HarborTask``, ``RolloutRow``, ``VerifiedTerminus2``.

**Errors**

``HarborTaskConflictError``, ``HarborTaskError``, ``TaskRolloutError``.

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

The inference service asks the deployment's ``InferenceRuntime`` to serve an artifact, and sends each model call through an ``InferenceHandler`` to the engine that serves it. A deployment names a ``RuntimeFactory`` in ``inference.serving``. A runtime reads the context of its serving work with ``stopping``, ``redeploying`` and ``serving_evaluation``, and reports its progress with ``report_startup``. A serving worker of a deployment, or a test of a runtime, gives that context with ``serving_work`` and ``reporting_startup``. When control admits an artifact evaluation, ``InferenceRuntime.evaluation_serving_config`` selects the settings to keep with the candidate. Override ``evaluation_model`` if the harness needs a model name that depends on those settings. The default calls ``artifact_model``. Each rollout gives the saved settings to both ``InferenceHandler.request_payload`` and ``InferenceArtifact.serving_config``, even if the scenario changes while the evaluation waits. A runtime whose engine fields depend on the artifact also implements ``ArtifactServingConfigurer``, which gets the artifact with the scenario's settings before each activation. An ``HttpInferenceHandler`` takes the headers of each call from an ``UpstreamRequestHeaders``, and starts each call under an ``UpstreamCallPolicy`` when it has one. A handler that knows the token IDs of a call puts them in the ``training`` object of its answer: ``tokens`` holds the IDs of the prompt and then of the reply, and ``prompt_length`` the number of the prompt's. Reef records them and takes the object out of the client's answer.

Import from ``reef.plugins.inference_runtime``.

**Base classes to implement**

- ``InferenceRuntime``: Own inference requests, serving weights and admission.
  Abstract: ``activate_checkpoint``, ``inference_handler``, ``served_artifact``.
- ``RuntimeFactory``: Build the serving runtime that a ``runtime`` config section describes.
  Abstract: ``__call__``.
- ``InferenceHandler``: Execute inference for a selected artifact without implicitly materializing it.
  Abstract: ``inference``.
- ``ArtifactServingConfigurer``: What an ``InferenceRuntime`` also implements when its engine fields depend on the artifact that it serves.
  Abstract: ``apply_artifact_serving_config``.
- ``UpstreamRequestHeaders``: Produce request headers for one artifact-bound upstream call.
  Abstract: ``headers``.
- ``UpstreamCallPolicy``: Decide when each upstream call of an ``HttpInferenceHandler`` starts, and learn when and how it ends.
  Abstract: ``admit``.
- ``StartupReporter``: Keeps the startup reports of one serving work (``StartupReport``).
  Abstract: ``add``.

**Built-in classes to build on or to select**

``ArtifactRequestHeaders``, ``HttpInferenceHandler``, ``InferenceProxyRuntime``, ``ProviderRequestHeaders``, ``SGLangInferenceHandler``.

**Functions**

``converted_apis``, ``new_runtime_load_id_incarnation``, ``payload_provider``, ``redeploying``, ``report_startup``, ``reporting_startup``, ``serving_evaluation``, ``serving_work``, ``sse_failure``, ``stopping``, ``upstream_limit``.

**Other classes and values**

``Artifact``, ``ArtifactRepository``, ``ComponentEntry``, ``ConfiguredFactory``, ``DeclarativeMessage``, ``EngineReplica``, ``EngineReplicaLoad``, ``EngineReplicas``, ``FixedEngineClients``, ``InferenceAdmissionController``, ``InferenceAdmissionHandle``, ``InferenceArtifact``, ``InferenceStream``, ``Message``, ``Plugin``, ``PluginReference``, ``PolicyModel``, ``ProviderConnections``, ``RuntimeEndpoint``, ``RuntimeLoadId``, ``ServedArtifact``, ``SnapshotComponents``, ``SnapshotRef``, ``StartupReport``, ``StartupStep``, ``StartupSteps``, ``UpstreamLimit``, ``WeightFiles``.

**Constants**

``ARTIFACT_HEADER``, ``ATTEMPT_HEADER``, ``BINDING_HEADER``, ``CLIENT_RECORDS_CUT_HEADER``, ``CONTEXT_WINDOW_ENV``, ``INFERENCE_ABORT_ERROR``, ``MAX_OUTPUT_TOKENS_ENV``, ``PARENT_HEADER``, ``RECORD_HEADER``, ``REQUEST_SESSION_KEY``, ``ROLLOUT_HEADER``, ``SCENARIO_HEADER``, ``SERVED_MODEL_HEADER``, ``SESSION_KEY_HEADER``, ``TAG_HEADER_PREFIX``, ``EngineState``.

**Errors**

``ArtifactConflictError``, ``ArtifactError``, ``ArtifactMaterializationError``, ``ArtifactNotFoundError``, ``ArtifactPublicationError``, ``ArtifactSourceError``, ``InferenceOwnerLostError``, ``InternalError``, ``PluginConfigError``, ``RuntimeConfigError``, ``RuntimeContractError``, ``RuntimeLoadMismatchError``, ``StartupFailedError``, ``StartupStoppedError``, ``UpstreamStatusError``.

recipe_host
-----------

``RecipeSources`` keeps the source of each uploaded recipe directory by its digest, and a recipe run names that digest. The deployment setting ``reef.recipe-sources`` names the class. The built-in ``DirectorySources`` keeps the sources as files of a directory.

Import from ``reef.plugins.recipe_host``.

**Base classes to implement**

- ``RecipeSources``: The recipe sources of a deployment, each by its digest (``source_digest``).
  Abstract: ``contains``, ``from_config``, ``get``, ``put``.

**Built-in classes to build on or to select**

``DirectorySources``.

**Functions**

``check_source``, ``check_source_digest``, ``source_digest``.

**Other classes and values**

``Plugin``, ``PluginReference``.

**Constants**

``MAX_SOURCE_BYTES``.

**Errors**

``PluginConfigError``, ``RecipeSourceError``, ``RecipeSourceNotFoundError``.

sandbox
-------

A rollout runs its agent and its task in sandboxes of a provider. A trial of a Harbor task on E2B runs in an ``E2BTrialEnvironment``: a deployment on another E2B-compatible service subclasses it and overrides the methods that its docstring names, and tags its sandboxes with ``trial_sandbox_metadata`` as the base class does. Its ``template_plan`` is the ``TemplatePlan`` of the environment: the alias, the resources and the source of its template, for a plugin that prepares templates separately. It calls no provider, and it is valid while the task directory exists. An environment with a prepared image builds nothing, and its plan says what a build would use. ``SandboxHandoff`` lets a deployment follow the sandboxes of each attempt of a rollout (``AttemptSandboxes``) and stop or recover them when the worker that ran the attempt is gone. The run of a harness job, or its coding agent, runs in the ``RemoteSession`` that ``RemoteExecutor.open`` starts. ``sandbox.harness-runs.provider`` and ``sandbox.harness-agent.provider`` name a ``RemoteExecutor`` class. ``sandbox.recipe-rounds.provider`` names one that sets ``limits_network``, and each recipe round then runs in a session of its own. A session's ``launch`` runs the process in a jail: the command of ``protected_command`` for the result of ``remote_command``. On E2B, the session is an ``E2BSession`` that ``E2BExecutor.open`` starts. A deployment on another E2B-compatible service subclasses ``E2BExecutor`` and overrides the methods that ``open`` calls, in this order: ``sandbox_options`` for the extra arguments of ``Sandbox.create``, ``check_sandbox`` to refuse a new sandbox, and ``new_session`` to return its own subclass of ``E2BSession``. Their docstrings give the rules.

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

``E2BTrialEnvironment``, ``PreflightState``, ``PreparedImage``, ``ProcessOutcome``, ``ProcessScope``, ``ProgramExecutor``, ``RelayDestination``, ``SandboxProgram``, ``TemplatePlan``.

**Constants**

``CAPACITY_WAIT_SHARE``, ``CURRENT_PROCESS_SCOPE``, ``E2B_TRIAL_ENVIRONMENT_VARIABLE``, ``IMAGE_REFERENCE``, ``SANDBOX_CAPACITY_ERRORS``, ``SANDBOX_MARGIN_S``, ``SANDBOX_MAX_TIMEOUT_S``, ``TUNNEL_PORT_BASE``.

**Errors**

``HandoffRecordError``, ``InternalError``, ``ProgramLaunchError``, ``ProgramTimeoutError``, ``SandboxCapacityError``, ``SandboxCreateError``, ``SandboxRequestError``, ``SandboxUnavailableError``, ``TemplateNotPreparedError``.

training_backend
----------------

The training service gives each job to the ``TrainingComponent`` of the deployment's backend, and reads the checkpoints that it saves. ``TrainingBackendFacts`` says what the backend needs and accepts, from its configuration alone, so that control can check a job before a GPU starts. A deployment names a ``TrainingDeployment`` in ``training.backend``: it reads the options of the backend and says which component and which serving the deployment gets. A component reads the samples of each job from its job data directory, of format ``JOB_DATA_FORMAT``, ``REPEATED_JOB_DATA_FORMAT`` when a trajectory trains more than once, or ``IMAGE_JOB_DATA_FORMAT`` when a trajectory holds an image. A component that runs the job elsewhere copies the directory, checks the copy with ``verify_job_data``, and finds each task in its own copy of the task file store by ``job_tasks``. These reads need no data store. ``rendered_job_data`` renders the trajectories of a job with the ``ChatTemplate`` of the model, and ``render_trajectory`` renders one trajectory. ``TokenizerChatTemplate`` is the template of a Hugging Face tokenizer. A training image can publish the files of one attempt with ``write_checkpoint_atomic``. Its backend checks the ``CheckpointManifest`` and the files with ``verify_checkpoint`` before accepting the result.

Import from ``reef.plugins.training_backend``.

**Base classes to implement**

- ``ChatTemplate``: A model's chat template: messages and tools in, token IDs out.
  Abstract: ``render``, ``with_arguments``.
- ``TrainingComponent``: A training backend that runs whole jobs with its framework's own training loop.
  Abstract: ``cancel``, ``import_start``, ``status``, ``submit``.
  Data to set: ``facts``.
- ``RecoverableTrainingComponent``: A component that can stop external work even after a worker restart.
  Abstract: ``cancel``, ``import_start``, ``status``, ``stop_attempt``, ``submit``, ``submit_attempt``.
- ``JobParameterResolver``: An optional interface of a ``TrainingComponent`` whose parameters can name something that changes later, such as a preset. A component without it trains each job with the parameters that control submitted.
  Abstract: ``resolved_parameters``.
- ``TrainingComponentFactory``: Build the training component that a training deployment's component config describes.
  Abstract: ``__call__``, ``facts``.
- ``TrainingBackendFacts``: What a training backend states about itself from its configuration alone, without a training component.
  Abstract: ``check_import_start``, ``check_root_start``, ``default_start``, ``default_start_inputs``, ``parameters_schema``.
  Data to set: ``name``, ``artifact_format``, ``shares_scenarios``, ``concurrent_jobs``, ``builtin_algorithms``, ``start_files``.
- ``TrainingDeployment``: Lightweight integration definition; preparation never allocates model resources.
  Abstract: ``component_config``, ``prepare``.

**Built-in classes to build on or to select**

``InProcessTrainingDeployment``, ``TokenizerChatTemplate``.

**Functions**

``atif_agent``, ``atif_messages``, ``deep_merge``, ``exchange_messages``, ``flatten_content``, ``job_data_key``, ``job_data_kind``, ``job_data_rows``, ``job_data_samples``, ``job_header``, ``job_runtime_env``, ``job_task_files``, ``job_tasks``, ``make_trajectory``, ``normalize_tool_call``, ``objective_family``, ``primary_reward``, ``read_job_data``, ``recorded_template_arguments``, ``render_trajectory``, ``rendered_job_data``, ``saved_rollout_id``, ``single_job_arguments``, ``start_single_job``, ``trained_turns``, ``trajectory_calls``, ``trajectory_tools``, ``verify_checkpoint``, ``verify_job_data``, ``write_checkpoint_atomic``, ``write_job_data``.

**Other classes and values**

``AgentMethod``, ``Artifact``, ``ArtifactFiles``, ``ArtifactFormat``, ``ArtifactLayout``, ``ArtifactRepository``, ``ArtifactValidator``, ``Checkpoint``, ``CheckpointFile``, ``CheckpointManifest``, ``ComponentEntry``, ``ComponentSpec``, ``ConfiguredFactory``, ``DeclarativeMessage``, ``DefaultStart``, ``EngineWeights``, ``FileTree``, ``JobDataReader``, ``JobDataRef``, ``JobDraft``, ``JobPayload``, ``JobRequestSummary``, ``JobRow``, ``JobSource``, ``JobStatus``, ``JobTask``, ``Message``, ``PromptCut``, ``PromptTokens``, ``RenderedTrajectory``, ``RootSource``, ``SaveRoot``, ``SavedCheckpoint``, ``ScenarioRoot``, ``SlimeJobParameters``, ``SnapshotComponents``, ``SnapshotRef``, ``SourceFiles``, ``TeacherRequest``, ``TinkerArtifact``, ``TinkerSamplerWeights``, ``TrainingAttempt``, ``TrainingJob``, ``WrittenJobData``.

**Constants**

``CONVERSATION_FIELDS``, ``IMAGE_JOB_DATA_FORMAT``, ``JOB_DATA_FORMAT``, ``JOB_DATA_PREFIX``, ``MANIFEST``, ``REPEATED_JOB_DATA_FORMAT``, ``SAMPLES_FILE``, ``TASK_IMAGES_VARIABLE``.

**Errors**

``ArtifactConflictError``, ``ArtifactError``, ``ArtifactMaterializationError``, ``ArtifactNotFoundError``, ``ArtifactPublicationError``, ``ArtifactSourceError``, ``DeployConfigError``, ``JobCheckPendingError``, ``JobFailedWithMetricsError``.

work_queue
----------

The services of Reef talk only through queues: one service appends a work item, and a worker of another service takes it, runs it and writes its result. ``WorkQueue`` is Reef's store of the queues, in SQLite or PostgreSQL (``storage.coordination_backend``); a deployment's service appends and reads items through it, and reads the number of open items of a queue in all scenarios (``WorkQueue.backlog``). Its part ``logs`` (``WorkLogs``) keeps the log lines of the attempts, and its part ``maintenance`` (``WorkMaintenance``) returns expired work and deletes old final items. A queue with ``training_stops`` (``TrainingStops``) records each ``TrainingAttempt`` before dispatch and keeps its stop request until a worker confirms it. Its part ``job_records`` (``JobRecords``) keeps which stored records belong to each job, and a queue that shares a database with the worker has ``job_locks`` (``JobLocks``). Implement a ``QueueWorker`` to take the items of some kinds of one queue. Each payload, result and progress entry is a ``Message``.

Import from ``reef.plugins.work_queue``.

**Base classes to implement**

- ``QueueWorker``: A worker that takes the items of some kinds from one queue and runs each one, until it stops.
  Abstract: ``run_item``.

**Built-in classes to build on or to select**

``DataWorker``, ``EvaluationRolloutWorker``, ``RoundTrialWorker``, ``TaskTemplateWorker``.

**Functions**

``instance_id``, ``rollout_of``, ``transfer_json``.

**Other classes and values**

``DataExportRequest``, ``DeclarativeMessage``, ``DeletedScenarioFollower``, ``EvaluationCall``, ``EvaluationCallSummary``, ``EvaluationRollout``, ``ItemCount``, ``JobLocks``, ``JobPayload``, ``JobRecords``, ``JobRequestSummary``, ``Message``, ``NewWork``, ``PostgresDataStore``, ``PrefixChanges``, ``RolloutResult``, ``SQLiteDataStore``, ``ServiceWorker``, ``StartupReport``, ``TrainingAttempt``, ``TrainingJob``, ``TrainingRequest``, ``TrainingStops``, ``WorkBacklog``, ``WorkItem``, ``WorkLogLine``, ``WorkLogs``, ``WorkMaintenance``, ``WorkQueue``.

**Constants**

``DATA_EXPORT_KIND``, ``DATA_EXPORT_KIND_CONTRACT``, ``DATA_QUEUE``, ``EVALUATIONS_CONTRACT``, ``EVALUATIONS_QUEUE``, ``EVALUATION_ROLLOUT_KIND_CONTRACT``, ``TASK_TEMPLATE_KIND``.

**Errors**

``ItemAttemptFailedError``, ``ItemDeferredError``, ``ItemFailedError``, ``ItemHandedBackError``, ``ItemPendingError``, ``WorkConflictError``, ``WorkLeaseLostError``, ``WorkerStoppedError``.
