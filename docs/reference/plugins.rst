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
   * - `artifact_backend`_
     - An artifact backend: where the versions of a model or a harness are kept, and how an artifact is read and checked.
     - 14
   * - `control_policies`_
     - The policies that a deployment gives control: admission of scenarios, processing of trajectories, and export archives.
     - 3
   * - `data_store`_
     - A data store: the items of a deployment, and the files and segments beside them.
     - 6
   * - `evaluation`_
     - The evaluation of an artifact: the templates of its tasks, the run of one rollout, and what a deployment reads from each trial.
     - 2
   * - `harness`_
     - A harness and its rollout: the adapter of an agent, the tree of a harness, and what runs one rollout of a task.
     - 2
   * - `inference_runtime`_
     - A serving runtime: what answers the model calls of a scenario and serves its artifacts.
     - 9
   * - `recipe_host`_
     - A recipe and where it runs: the algorithm of one scenario, and the process or Pod that holds it.
     - 8
   * - `samples`_
     - A samples class and a jobs class: how the records of a scenario become samples, and samples become jobs.
     - 7
   * - `sandbox`_
     - The sandboxes of a rollout: how a deployment tracks them and takes them over when a worker stops.
     - 3
   * - `scenario_storage`_
     - The storage of one scenario: its records, commits, tasks, training state and evaluations.
     - 12
   * - `task_generator`_
     - A task generator: what makes new tasks for a scenario and learns from their results.
     - 2
   * - `training_backend`_
     - A training backend: what turns a job of samples into a new artifact.
     - 4
   * - `work_queue`_
     - The work queues between the services, their messages, and the workers that take their items.
     - 6

artifact_backend
----------------

Reef publishes each new version of a scenario's artifact to a ``RepositoryBackend``, which a ``RepositoryBackendFactory`` gives for each scenario. A deployment names its factory in ``storage.artifact_backend``. ``ArtifactSourceReader`` opens the files of an import, and ``ArtifactLayout`` and ``ArtifactValidator`` say which artifacts a component takes.

Import from ``reef.plugins.artifact_backend``.

**Base classes to implement**

- ``RepositoryBackend``: Durable storage bound to one scenario repository.
  Abstract: ``artifact_content``, ``artifact_snapshot``, ``bind_artifact_id``, ``current``, ``discard_all_content``, ``discard_content``, ``materialize``, ``materialize_content``, ``metadata``, ``publish``, ``publish_parts``, ``register``, ``resolve_snapshot``, ``store_content``.
- ``RepositoryBackendFactory``: Gives the ``RepositoryBackend`` of each scenario: a call with a scenario name returns that scenario's backend.
  Abstract: ``__call__``.
- ``CachedRepositoryBackendFactory``: Own per-scenario backend caching instead of hiding it in a closure.
  Abstract: ``_build_backend``, ``has_archived_registration``.
- ``ConfigurableRepositoryBackendFactory``: A repository backend factory that a deployment names in ``storage.artifact_backend``.
  Abstract: ``__call__``, ``from_config``.
- ``EnumerableRepositoryBackendFactory``: A factory that lists the stored scenarios.
  Abstract: ``__call__``, ``list_registrations``.
- ``RegistrationAwareRepositoryBackendFactory``: A factory that finds a stored scenario without making its backend.
  Abstract: ``__call__``, ``has_registration``.
- ``StagedSnapshotRepositoryBackend``: Optional storage contract for publication followed by head promotion.
  Abstract: ``artifact_content``, ``artifact_snapshot``, ``bind_artifact_id``, ``commit_snapshot``, ``current``, ``discard_all_content``, ``discard_content``, ``materialize``, ``materialize_content``, ``metadata``, ``publish``, ``publish_parts``, ``register``, ``resolve_snapshot``, ``store_content``.
- ``ArtifactRepository``: Minimal repository capability needed by an artifact.
  Abstract: ``materialize``.
- ``ArtifactFiles``: The files of one artifact directory ``D``: a finite map from relative POSIX paths to bytes.
  Abstract: ``paths``, ``read_bytes``, ``sha256``.
- ``FileTree``: A client-readable file tree derived from an artifact.
  Abstract: ``read_files``.
- ``ArtifactLayout``: The directory layout of one component's artifacts, which an artifact import must meet (RFC #980).
  Abstract: ``check``.
- ``ArtifactValidator``: An admission check of the artifacts of one component of a scenario.
  Abstract: ``validate``.
- ``ArtifactSourceReader``: Opens the files that a URI names, for an artifact import (RFC #980).
  Abstract: ``open``, ``schemes``.
- ``SourceFiles``: The files that an import's URI names, where the source keeps them.
  Abstract: ``copy_into``, ``paths``, ``read_bytes``, ``sha256``, ``version``.

**Built-in classes to build on or to select**

``DirectoryFiles``, ``DirectorySource``, ``GitLFSRepositoryBackendFactory``, ``Repository``, ``S3Reader``.

**Functions**

``add_signed_download``, ``artifact_components``, ``artifact_directory``, ``content_metadata``, ``is_signed_download``, ``read_reference``, ``scenario_metadata_for``, ``signed_download_url``, ``training_starts_of``, ``with_training_starts``.

**Other classes and values**

``Artifact``, ``ArtifactSources``, ``BaseRoot``, ``ComponentEntry``, ``ConfiguredPlugin``, ``FileDownload``, ``HuggingFaceRevision``, ``Plugin``, ``PluginReference``, ``RepositoryBackendContext``, ``SnapshotComponents``, ``SnapshotRef``, ``StoredFiles``.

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

**Functions**

``atif_agent``, ``atif_messages``, ``exchange_messages``, ``flatten_content``, ``make_trajectory``, ``normalize_tool_call``, ``recorded_template_arguments``, ``trajectory_calls``, ``trajectory_tools``.

**Other classes and values**

``ArchiveWriters``, ``ConfiguredPlugin``, ``LoadAdmission``, ``LoadedScenario``, ``Plugin``, ``PluginReference``.

**Constants**

``CONVERSATION_FIELDS``, ``KINDS``.

**Errors**

``PluginConfigError``.

data_store
----------

The data service of Reef calls a ``DataStore`` for each write and read of the items of an owner: trajectories, tasks, records and artifacts of the library. A deployment names its class in ``storage.data_store``. ``TaskFileStore`` keeps the directories of tasks, and ``SegmentStore`` the content that items keep outside their rows. Implement the store for another database or object store.

Import from ``reef.plugins.data_store``.

**Base classes to implement**

- ``DataStore``: The data of a deployment: items of content and metadata, each in one owner.
  Abstract: ``close``, ``collections``, ``count``, ``create``, ``create_set``, ``delete``, ``delete_collection``, ``delete_job_directory_record``, ``delete_scenario``, ``deleted_items``, ``from_config``, ``hold``, ``holding_scenarios``, ``holds``, ``item_splits``, ``job_directories_unused_since``, ``last_sequence``, ``last_use_sequence``, ``prune_records``, ``purge``, ``purge_deleted``, ``query``, ``read``, ``read_deleted``, ``read_many``, ``record_links``, ``record_loss``, ``record_watermarks``, ``release``, ``replace_task``, ``replace_trajectory``, ``restore``, ``rollout_call_totals``, ``scenario_generation``, ``scenario_items``, ``scenarios_with_records``, ``stored_sets``, ``task_path``, ``update``, ``update_set``, ``write_collection``, ``write_job_directory_use``, ``write_rollout_call_totals``.
- ``SegmentStore``: Keeps segments, each an immutable byte string in one partition.
  Abstract: ``delete``, ``delete_directory``, ``from_config``, ``open_directory``, ``read``, ``read_directory_uri``, ``write``, ``write_directory``.
- ``TaskFileStore``: Keeps the directory of each saved candidate, published task and imported task, addressed by the digest of its files.
  Abstract: ``archive``, ``close``, ``contains``, ``from_config``, ``path``, ``write``.
- ``DataServiceCredentials``: Where a data service read of recipe code takes its bearer token.
  Abstract: ``credential``, ``from_config``.
- ``ScenarioUses``: What a data write asks of the scenarios that its items name.
  Abstract: ``check_use``, ``scenario_owner``.
- ``JobDataReader``: Gives the local copies of what a job data reference names.
  Abstract: ``job_directory``, ``job_task_paths``.

**Built-in classes to build on or to select**

``Dispatcher``, ``LocalJobData``, ``LocalTaskFileStore``, ``MemoryDataStore``, ``PostgresDataStore``, ``SQLiteDataStore``.

**Functions**

``check_owner``, ``copied_record``, ``created_metadata``, ``directory_key``, ``evaluation_call_item``, ``files_digest``, ``held_sets``, ``patched_metadata``, ``record_item``, ``run_call_summary``, ``run_session_trajectories``, ``segment_lines``, ``task_directory_digest``, ``task_file_order``, ``task_limit_errors``, ``task_partition``.

**Other classes and values**

``DeletedItem``, ``EvaluationCallTotals``, ``FilesDigest``, ``ItemGroup``, ``ItemUse``, ``JobDataRef``, ``JobLoader``, ``JobPayload``, ``JobRequestSummary``, ``JobSource``, ``Message``, ``NewItem``, ``Plugin``, ``PluginReference``, ``RecordLink``, ``RecordLoss``, ``RunCallStore``, ``SampleBatches``, ``ScenarioHold``, ``SegmentLine``, ``StoredItem``, ``StoredSet``, ``TaskCollection``, ``TaskDirectoryDigest``, ``TaskFilesReference``, ``TrainingJob``.

**Constants**

``MAX_ITEMS_PER_CREATE``, ``MAX_QUERY_LIMIT``, ``MAX_TASK_FILES``, ``MAX_TASK_FILE_BYTES``, ``TASK_PARTITION_PREFIX``.

**Errors**

``CollectionNotFoundError``, ``ItemConflictError``, ``ItemNotFoundError``, ``PluginConfigError``, ``ScenarioArchivedError``, ``SegmentNotFoundError``, ``SetNotFoundError``, ``TaskConflictError``, ``TaskFilesNotFoundError``, ``TaskStoreError``.

evaluation
----------

The evaluation service prepares the sandbox templates of each task with a ``TaskTemplateBuilder``, runs each rollout in a ``TaskLab``, and shows each finished trial to the deployment's ``TrialObserver`` before it removes the trial's directory. ``ModelCalls`` is the budget and the record of the model calls of one run.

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

``AlwaysActivate``, ``ConfiguredPlugin``, ``EvaluationReads``, ``EvaluationResults``, ``EvaluationTrial``, ``LocalCandidateEndpoints``, ``ModelCalls``, ``NeverActivate``, ``Plugin``, ``PluginReference``, ``PreparedImage``, ``ReefEvalLab``, ``RolloutRow``, ``TaskImages``, ``TaskLab``, ``TreeHarness``.

**Constants**

``HARBOR_E2B_ENVIRONMENT``, ``SERVICE_FAILURE_SHARE``, ``TEMPLATE_BUILD_SLOTS``.

**Errors**

``PluginConfigError``, ``ScenarioLimitReachedError``, ``TaskRolloutError``, ``TemplateNotPreparedError``.

harness
-------

Reef builds the harness of an agent from a tree of files (``HarnessTree``) with the adapter of the agent (``get_adapter``, ``AdapterDescriptor``), and runs a rollout of a Harbor task with it in a ``TaskLab``. The model calls of the run go through an ``AgentGateway``, which keeps their budget and their record (``ModelCalls``, ``RunCalls``). A deployment that runs agents of its own, or its own sessions with an agent, uses these parts.

Import from ``reef.plugins.harness``.

**Base classes to implement**

- ``TaskLab``: What runs one rollout of a Harbor task under one agent: reef-eval's Lab, behind an interface a test can stand in for.
  Abstract: ``build_environment``, ``run``.
- ``ModelCalls``: A budget of model calls, their record, and the live activity of what calls them.
  Abstract: ``note``, ``record``, ``spend``.

**Functions**

``get_adapter``, ``headless_argv``, ``headless_env``, ``render_tree``, ``trial_directory``, ``trial_exception_type``, ``validate_tree``, ``write_rendered``.

**Other classes and values**

``AdapterDescriptor``, ``AgentGateway``, ``CallWriters``, ``HarnessTree``, ``ModelBinding``, ``RolloutRow``, ``RunCalls``, ``TaskRolloutRunner``.

**Constants**

``DEFAULT_CONTEXT_WINDOW``, ``DEFAULT_MAX_OUTPUT_TOKENS``, ``PLACEHOLDER``.

**Errors**

``DescriptorError``, ``ModelBindingError``, ``RenderError``, ``TaskRunError``, ``TrajectoryKeepError``, ``TreeLayoutError``.

inference_runtime
-----------------

The inference service asks the deployment's ``InferenceRuntime`` to serve an artifact, and sends each model call through an ``InferenceHandler`` to the engine that serves it. A deployment names a ``RuntimeFactory`` in ``inference.serving``. A runtime reads the context of its serving work with ``stopping``, ``redeploying`` and ``serving_evaluation``, and reports its progress with ``report_startup``. A serving worker of a deployment, or a test of a runtime, gives that context with ``serving_work`` and ``reporting_startup``.

Import from ``reef.plugins.inference_runtime``.

**Base classes to implement**

- ``InferenceRuntime``: Own inference requests, serving weights and admission.
  Abstract: ``activate_checkpoint``, ``inference_handler``, ``served_artifact``.
- ``RuntimeFactory``: Build the serving runtime that a ``runtime`` config section describes.
  Abstract: ``__call__``.
- ``InferenceHandler``: Execute inference for a selected artifact without implicitly materializing it.
  Abstract: ``inference``.
- ``RequestHeadersFactory``: Produce request headers for one artifact-bound upstream call.
  Abstract: ``headers``.
- ``EngineClients``: The handlers that reach the engines that ``served_models`` names.
  Abstract: ``handler``.
- ``InferenceEngine``: One inference engine as its control actor, backend and weight updaters see it.
  Abstract: ``continue_generation``, ``flush_cache``, ``get_runtime_load_id``, ``get_url``, ``load_lora_adapter_from_disk``, ``pause_generation``, ``set_runtime_load_id``, ``shutdown``, ``unload_lora_adapter``, ``update_weights_from_disk``.
- ``AdapterEngine``: Engine-side adapter operations the residency manager drives.
  Abstract: ``load_adapter``, ``unload_adapter``.
- ``InferenceBackend``: Receiver operations with acknowledged completion and no commit policy.
  Abstract: ``abort``, ``inference_url``, ``initialize_version``, ``pause``, ``recover``, ``resume``, ``runtime_load_ids``, ``unload_adapter``.
- ``StartupReporter``: Keeps the startup reports of one serving work (``StartupReport``).
  Abstract: ``add``.

**Built-in classes to build on or to select**

``ArtifactRequestHeaders``, ``FixedEngineClients``, ``HttpInferenceHandler``, ``InferenceProxyRuntime``, ``ProviderRequestHeaders``, ``SGLangInferenceHandler``.

**Functions**

``new_runtime_load_id_incarnation``, ``payload_provider``, ``redeploying``, ``report_startup``, ``reporting_startup``, ``serving_evaluation``, ``serving_work``, ``sse_failure``, ``stopping``, ``upstream_limit``.

**Other classes and values**

``Artifact``, ``ArtifactRepository``, ``ComponentEntry``, ``ConfiguredFactory``, ``EngineReplica``, ``EngineReplicaLoad``, ``EngineReplicas``, ``InferenceAdmissionController``, ``InferenceAdmissionHandle``, ``InferenceArtifact``, ``InferenceStream``, ``Message``, ``Plugin``, ``PluginReference``, ``PolicyModel``, ``ProviderConnections``, ``RuntimeLoadId``, ``ServedArtifact``, ``SnapshotComponents``, ``SnapshotRef``, ``StartupReport``, ``StartupStep``, ``StartupSteps``, ``UpstreamLimit``, ``WeightFiles``.

**Constants**

``CONTEXT_WINDOW_ENV``, ``INFERENCE_ABORT_ERROR``, ``MAX_OUTPUT_TOKENS_ENV``, ``REQUEST_SESSION_KEY``, ``EngineState``.

**Errors**

``ArtifactConflictError``, ``ArtifactError``, ``ArtifactMaterializationError``, ``ArtifactNotFoundError``, ``ArtifactPublicationError``, ``ArtifactSourceError``, ``InferenceOwnerLostError``, ``InternalError``, ``PluginConfigError``, ``RuntimeConfigError``, ``RuntimeContractError``, ``RuntimeLoadMismatchError``, ``StartupFailedError``, ``StartupStoppedError``, ``UpstreamStatusError``.

recipe_host
-----------

Control gives each event of a scenario to its recipe (``RecipeAlgorithm``) and carries out the decisions that the recipe returns. A ``RecipeHost`` says where each recipe runs: in control's process, in a child process, or, for a ``ProcessHost`` of a deployment, in a process that the deployment starts and reaches through a ``RecipeConnection``. ``RecipeSources`` keeps the source of each mounted recipe.

Import from ``reef.plugins.recipe_host``.

**Base classes to implement**

- ``RecipeHost``: Where the recipe of each trainer runs.
  Abstract: ``start``.
- ``ProcessHost``: A host that runs each recipe in a process of its own, which it reaches through a ``RecipeConnection``.
  Abstract: ``connect``.
- ``RecipeConnection``: The duplex stream to one recipe: the frames that control reads (``reader``) and writes (``writer``).
  Abstract: ``alive``, ``close``.
- ``RecipeSources``: The recipe sources of a deployment, each by its digest (``source_digest``).
  Abstract: ``contains``, ``from_config``, ``get``, ``put``.
- ``RecipeAlgorithm``: A recipe: control's algorithm for one scenario.
  Abstract: ``automatic_job_samples``, ``close``, ``describe``, ``handle``, ``progress``, ``status``, ``trains_upload``.
- ``RecipeEvent``: One event of a scenario that control gives its recipe.
  Abstract: ``fields_json``.
- ``RecipeDecision``: One decision that a recipe gives control.
  Abstract: ``fields_json``.
- ``ControlQueries``: The reads that control answers for the recipe of one scenario, while the recipe handles an event.
  Abstract: ``imported_tasks``, ``records``, ``running_job_ids``, ``sample_summaries``, ``samples``, ``served``, ``state``, ``untrained_samples``.

**Built-in classes to build on or to select**

``Activate``, ``CallModel``, ``GenerateTasks``, ``KeepInactive``, ``LogMetrics``, ``MakeNamedSample``, ``MakeSamples``, ``MarkStale``, ``ProcessTrajectories``, ``PutState``, ``RecipeChannel``, ``RequestSamples``, ``RequestTraining``, ``SaveTaskResults``, ``SkipRecords``, ``SocketConnection``, ``StartEvaluation``, ``StartJob``, ``StorePublishedTasks``, ``WithdrawSamples``, ``WriteTaskDocuments``.

**Functions**

``check_source``, ``check_source_digest``, ``source_digest``.

**Other classes and values**

``DataServiceCredentials``, ``DataServiceReads``, ``ExperimentLogger``, ``GenerationSettings``, ``GenerationState``, ``Jobs``, ``JobsSettings``, ``ListedSample``, ``NamedStage``, ``PipelineContext``, ``PipelineSettings``, ``PipelineSpec``, ``Plugin``, ``PluginReference``, ``PluginSettings``, ``ReadyUnit``, ``RecipeFacts``, ``RecipeProgress``, ``RecordLink``, ``RecordReader``, ``RecordSet``, ``RecordSetUnit``, ``SampleListing``, ``SampleRequests``, ``SampleStage``, ``SampleSummary``, ``Samples``, ``ServedArtifacts``, ``ServiceSampleListing``, ``ServiceTaskReads``, ``ServiceTaskStoreReads``, ``SetResult``, ``Settings``, ``StoredTask``, ``TaskCandidate``, ``TaskReads``, ``TaskStoreReads``.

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

``DatasetJobData``, ``DemonstrationSamples``, ``DistillJobData``, ``FinishedRunSamples``, ``GeneratedTaskJobData``, ``GeneratedTaskSamples``, ``GridSamples``, ``InferenceSamples``, ``NoJobData``, ``NoSamples``, ``ReportSamples``, ``SFTJobData``, ``SFTSamples``, ``ScoredRolloutSamples``, ``SiblingDemonstrationJobData``, ``StudentSequenceSamples``, ``TrainTaskJobData``.

**Functions**

``record_document``, ``report_score``.

**Other classes and values**

``ExperimentLogger``, ``GenerationState``, ``JobsSettings``, ``ListedSample``, ``PipelineContext``, ``Plugin``, ``PluginReference``, ``PluginSettings``, ``ReadyUnit``, ``RecordLink``, ``ReportContext``, ``SampleListing``, ``SetResult``, ``Settings``, ``SkippedReport``, ``StoredTask``, ``TaskCandidate``, ``TaskReads``, ``TaskStoreReads``, ``TeacherContextReport``, ``WeightTrainingRecipe``.

**Errors**

``PluginConfigError``, ``TaskConflictError``, ``TaskFilesNotFoundError``, ``TaskStoreError``.

sandbox
-------

A rollout runs its agent and its task in sandboxes of a provider. A trial of a Harbor task on E2B runs in an ``E2BTrialEnvironment``: a deployment on another E2B-compatible service subclasses it and overrides the methods that its docstring names. ``SandboxHandoff`` lets a deployment follow the sandboxes of each attempt of a rollout (``AttemptSandboxes``) and stop or recover them when the worker that ran the attempt is gone.

Import from ``reef.plugins.sandbox``.

**Base classes to implement**

- ``AttemptSandboxes``: The sandboxes a provider tracks for one running or recovered attempt.
  Abstract: ``move_requested``, ``record``, ``stop``.
- ``SandboxHandoff``: Optional provider interface for tracking a rollout's sandboxes and recovering them after a worker exits.
  Abstract: ``attempt``, ``recover``.
- ``PreparedImageHost``: A trial environment whose sandbox starts from a prepared image on AgentENV (``start_prepared_image``).
  Abstract: ``attach_sandbox``, ``cold_sandbox``, ``command_passes``, ``discard_sandbox``, ``start_command``, ``start_from_template``.

**Built-in classes to build on or to select**

``KillOnTimeoutE2BEnvironment``.

**Functions**

``build_task_templates``, ``dockerfile_with_copy_modes``, ``e2b_trial_environment``, ``environment_config``, ``is_capacity_refusal``, ``is_missing_snapshot``, ``remote_executor``, ``remote_root``, ``task_environments``, ``task_template_alias``.

**Other classes and values**

``AgentEnvTemplates``, ``ColdSandbox``, ``E2BExecutor``, ``E2BSession``, ``E2BTrialEnvironment``, ``PreparedImage``, ``ProcessScope``, ``TemplateState``.

**Constants**

``CAPACITY_ERROR_CODE``, ``CAPACITY_WAIT_SHARE``, ``CURRENT_PROCESS_SCOPE``, ``E2B_TRIAL_ENVIRONMENT_VARIABLE``, ``IMAGE_REFERENCE``, ``SANDBOX_CAPACITY_ERRORS``, ``SANDBOX_MARGIN_S``, ``SANDBOX_MAX_TIMEOUT_S``, ``TRANSIENT_STATUSES``, ``TUNNEL_PORT_BASE``.

**Errors**

``AgentEnvBuildError``, ``AliasConflictError``, ``ColdSandboxError``, ``HandoffRecordError``, ``InternalError``, ``ProgramLaunchError``, ``SandboxCapacityError``, ``SandboxCreateError``, ``SandboxRequestError``, ``SandboxUnavailableError``, ``TemplateBuildDeferredError``, ``TemplateNotPreparedError``, ``TransientBuildError``.

scenario_storage
----------------

Control opens one ``ScenarioStore`` for each scenario through the deployment's ``ScenarioStorage``, and reads and writes the scenario through the stores of that session. Implement ``ScenarioStorage`` to keep scenarios in another database. The other base classes are the stores of one session.

Import from ``reef.plugins.scenario_storage``.

**Base classes to implement**

- ``ScenarioStorage``: Open sessions and maintain their storage without exposing file paths.
  Abstract: ``archive``, ``close``, ``durable``, ``from_config``, ``open``, ``read_settings``, ``write_settings``.
- ``ScenarioStore``: One scenario's storage session, including its record connection.
  Abstract: ``append_commit``, ``close``, ``durable``, ``evaluations``, ``history``, ``records``, ``recover``, ``tasks``, ``training_run_position``, ``training_state``.
- ``RecordStore``: Persist records independently of the stages that read them.
  Abstract: ``append``, ``append_result``, ``audit_page``, ``close``, ``count``, ``existing_receipt``, ``last_sequence``, ``read``, ``read_for_audit``, ``replay``, ``replay_page``.
- ``CommitSnapshots``: Finds the storage snapshot of each record read from a commit history.
  Abstract: ``locate``.
- ``EvaluationStore``: The artifact evaluations of one scenario.
  Abstract: ``begin``, ``create``, ``fail``, ``finish``, ``limit_rollouts``, ``newest``, ``read``, ``reopen``.
- ``TaskStorage``: Opens the task stores of one scenario by name.
  Abstract: ``open``.
- ``TaskStore``: The generations, published tasks and documents of one named store of a scenario.
  Abstract: ``begin_generation``, ``complete_generation``, ``delete_state_document``, ``documents``, ``generation``, ``generations``, ``path``, ``publish_task``, ``reject_task``, ``state_document``, ``state_document_keys``, ``task_files``, ``tasks``, ``write_candidates``, ``write_document``, ``write_files``, ``write_state_document``.
- ``TaskReads``: Opens the reads of the task stores of one scenario by name.
  Abstract: ``open``.
- ``TaskStoreReads``: The reads of one named task store of a scenario: its generations, published tasks and documents.
  Abstract: ``documents``, ``generation``, ``generations``, ``state_document``, ``state_document_keys``, ``tasks``.
- ``TrainingState``: The training state of one scenario: what its trainers trained and consumed.
  Abstract: ``consume_records``, ``consumed_record_ids``, ``train_counts``.
- ``SampleBatches``: The samples of one job, in job order, in batches that threads can read at once.
  Abstract: ``batch_count``, ``read_batch``.
- ``SampleListing``: The listing of a scenario's stored samples, without their content.
  Abstract: ``listing``.

**Built-in classes to build on or to select**

``MemoryTrainingState``, ``SampleStore``, ``ServiceSampleListing``, ``ServiceTaskReads``, ``ServiceTaskStoreReads``.

**Other classes and values**

``AppendResult``, ``ArtifactEvaluationRequest``, ``ArtifactSelection``, ``CommitRecord``, ``DataStore``, ``DeletedItem``, ``EvaluationCallTotals``, ``EvaluationCollection``, ``EvaluationRecipeCall``, ``GenerationState``, ``ItemGroup``, ``ItemUse``, ``JobDataReader``, ``JobDataRef``, ``JobLoader``, ``JobPayload``, ``JobRequestSummary``, ``JobSource``, ``ListedSample``, ``Message``, ``NewItem``, ``Plugin``, ``PluginReference``, ``PolicyEvaluation``, ``PolicyHarness``, ``PolicyModel``, ``RecordLink``, ``RecordLoss``, ``ScenarioHold``, ``ScenarioSettings``, ``SegmentLine``, ``SegmentStore``, ``ServingConfig``, ``SnapshotRef``, ``StoredEvaluation``, ``StoredItem``, ``StoredRecord``, ``StoredSample``, ``StoredSet``, ``StoredTask``, ``TaskCandidate``, ``TaskCollection``, ``TaskFileStore``, ``TaskFilesReference``, ``TrainerSamples``, ``TrainingJob``.

**Errors**

``CollectionNotFoundError``, ``CommitHistoryError``, ``EvaluationStartConflictError``, ``EvaluationStateConflictError``, ``ItemConflictError``, ``ItemNotFoundError``, ``PluginConfigError``, ``RecordConflictError``, ``ScenarioArchivedError``, ``ScenarioStoreConflictError``, ``SegmentNotFoundError``, ``SetNotFoundError``, ``TaskConflictError``, ``TaskFilesNotFoundError``, ``TaskStoreError``.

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

``FailedTask``, ``HarborTask``, ``HeldOutTask``, ``Plugin``, ``PluginReference``, ``RejectedTask``, ``RolledOutTask``, ``TaskValidationResult``.

**Constants**

``GeneratedTaskResult``.

**Errors**

``HarborTaskConflictError``, ``HarborTaskError``, ``OracleUnavailableError``, ``PluginConfigError``.

training_backend
----------------

The training service gives each job to the ``TrainingComponent`` of the deployment's backend, and reads the checkpoints that it saves. ``TrainingBackendFacts`` says what the backend needs and accepts, from its configuration alone, so that control can check a job before a GPU starts. A deployment names a ``TrainingDeployment`` in ``training.backend``: it reads the options of the backend and says which component and which serving the deployment gets.

Import from ``reef.plugins.training_backend``.

**Base classes to implement**

- ``TrainingComponent``: A training backend that runs whole jobs with its framework's own training loop.
  Abstract: ``artifact_format``, ``cancel``, ``import_start``, ``name``, ``status``, ``submit``.
- ``TrainingComponentFactory``: Build the training component that a training deployment's component config describes.
  Abstract: ``__call__``, ``facts``.
- ``TrainingBackendFacts``: What a training backend states about itself from its configuration alone, without a training component.
  Abstract: ``artifact_format``, ``builtin_algorithms``, ``check_import_start``, ``check_root_start``, ``concurrent_jobs``, ``default_start``, ``default_start_inputs``, ``name``, ``parameters_schema``, ``shares_scenarios``, ``start_files``.
- ``TrainingDeployment``: Lightweight integration definition; preparation never allocates model resources.
  Abstract: ``component_config``, ``prepare``.

**Built-in classes to build on or to select**

``InProcessTrainingDeployment``.

**Functions**

``atif_agent``, ``atif_messages``, ``deep_merge``, ``exchange_messages``, ``flatten_content``, ``job_data_key``, ``job_data_kind``, ``job_data_samples``, ``job_runtime_env``, ``job_task_files``, ``make_trajectory``, ``normalize_tool_call``, ``objective_family``, ``primary_reward``, ``read_job_data``, ``recorded_template_arguments``, ``rendered_job_data``, ``saved_rollout_id``, ``single_job_arguments``, ``start_single_job``, ``trained_turns``, ``trajectory_calls``, ``trajectory_tools``, ``write_job_data``.

**Other classes and values**

``Artifact``, ``ArtifactFiles``, ``ArtifactFormat``, ``ArtifactLayout``, ``ArtifactRepository``, ``ArtifactValidator``, ``ComponentEntry``, ``ComponentSpec``, ``ConfiguredFactory``, ``DefaultStart``, ``EngineWeights``, ``FileTree``, ``JobDataReader``, ``JobDataRef``, ``JobPayload``, ``JobRequestSummary``, ``JobSource``, ``JobStatus``, ``Message``, ``RootSource``, ``SaveRoot``, ``SavedCheckpoint``, ``ScenarioRoot``, ``SlimeJobParameters``, ``SnapshotComponents``, ``SnapshotRef``, ``SourceFiles``, ``TeacherRequest``, ``TinkerArtifact``, ``TinkerSamplerWeights``, ``TokenizerChatTemplate``, ``TrainingJob``.

**Constants**

``CONVERSATION_FIELDS``, ``JOB_DATA_PREFIX``, ``MANIFEST``, ``SAMPLES_FILE``.

**Errors**

``ArtifactConflictError``, ``ArtifactError``, ``ArtifactMaterializationError``, ``ArtifactNotFoundError``, ``ArtifactPublicationError``, ``ArtifactSourceError``, ``DeployConfigError``, ``JobCheckPendingError``, ``JobFailedWithMetricsError``.

work_queue
----------

The services of Reef talk only through queues: one service appends a work item, and a worker of another service takes it, runs it and writes its result. ``WorkQueue`` is the store of the queues. ``QueueWorker`` is a worker of some kinds of one queue, and ``ServiceWorker`` any background worker of a service. Each payload, result and progress entry is a ``Message``.

Import from ``reef.plugins.work_queue``.

**Base classes to implement**

- ``WorkQueue``: A set of work queues in one store.
  Abstract: ``append``, ``append_log``, ``append_progress``, ``cancel``, ``cancel_items``, ``delete_final``, ``extend_lease``, ``fail``, ``finish``, ``give_back``, ``items``, ``locked_item``, ``read``, ``read_changes``, ``read_log``, ``relabel_failed``, ``request``, ``requeue_expired``, ``retry``, ``start``, ``take``, ``write_metadata``.
- ``QueueWorker``: A worker that takes the items of some kinds from one queue and runs each one, until it stops.
  Abstract: ``run_item``.
- ``ServiceWorker``: A worker that a service runs in the background until it stops.
  Abstract: ``start``, ``stop``.
- ``Message``: A typed JSON object whose public fields round-trip through to_json and from_json.
  Abstract: ``from_json``, ``to_json``.
- ``JobSource``: A job that can describe its inputs without serializing its reader or opening any files.
  Abstract: ``job_payload``.
- ``JobLoader``: Bind a message to a runtime job. Parsing a message alone never opens a directory.
  Abstract: ``open_training_job``.

**Built-in classes to build on or to select**

``DataExportRequest``, ``DataWorker``, ``DeletedScenarioFollower``, ``EvaluationRollout``, ``EvaluationRolloutWorker``, ``ItemCount``, ``JobPayload``, ``JobRequestSummary``, ``MemoryDataStore``, ``PostgresDataStore``, ``RolloutResult``, ``SQLiteDataStore``, ``SampleWork``, ``SetToMake``, ``StartupReport``, ``TaskTemplateWorker``, ``TrainingJob``, ``TrainingRequest``.

**Functions**

``instance_id``, ``rollout_of``, ``transfer_json``.

**Other classes and values**

``EvaluationCall``, ``EvaluationCallSummary``, ``NewWork``, ``WorkItem``, ``WorkLogLine``.

**Constants**

``DATA_EXPORT_KIND``, ``DATA_EXPORT_KIND_CONTRACT``, ``DATA_QUEUE``, ``EVALUATIONS_CONTRACT``, ``EVALUATIONS_QUEUE``, ``EVALUATION_ROLLOUT_KIND_CONTRACT``, ``TASK_TEMPLATE_KIND``.

**Errors**

``ItemAttemptFailedError``, ``ItemDeferredError``, ``ItemFailedError``, ``ItemHandedBackError``, ``WorkConflictError``, ``WorkLeaseLostError``, ``WorkerStoppedError``.
