.. This page is generated. Do not edit it. Change the ``help`` of the setting, then run:
   python .github/scripts/check_settings_reference.py --write

Settings reference
==================

The settings of the deployment file, such as ``serve.yaml``, which ``reef serve`` reads once at startup, with their types and defaults. A ``reef serve`` flag uses the same path, such as ``--inference.backend``. See `The deployment file <configuration.rst>`__ for the sections and the value syntax.

Keys accept hyphens or underscores unless stated otherwise.

- ``unset``: no value supplied. The description explains the resulting behavior.
- ``object``: nested keys or backend options.
- ``plugin``: a built-in name, ``package.module:ClassName``, or an object with ``module`` and ``config``.

Server
------

The Reef server: its address, authentication and scenario limits.

.. container:: config

   ``reef.host`` : string : 127.0.0.1
       HTTP bind address.

   ``reef.port`` : integer : 8900
       HTTP bind port. With 0, reef serve binds a free port that the system chooses before it starts any process, and its 'reef: ready at' line names the port; reef.host must then be an IP address.

   ``reef.tokens`` : list : []
       Accepted bearer tokens as a JSON/YAML list.

   ``reef.allow-unauthenticated`` : boolean : false
       Serve without bearer tokens on an address that other machines can reach. When false, startup refuses a reef.host that is not loopback unless a token is set.

   ``reef.served-url`` : string : unset
       URL at which the src script of a recipe run's round calls the model that its scenario serves (default: reef.recipe-api-url). Set it to the inference service's address in a split deployment. A harness training job calls the served model there too (default: the bind address, loopback for a wildcard).

   ``reef.console-origins`` : list : []
       Exact HTTP(S) origins of the browser consoles that may call the Reef server, as a JSON/YAML list, with no path or wildcard. Empty allows no console.

   ``reef.allowed-hosts`` : list : []
       Additional DNS hostnames accepted in the HTTP Host header when authentication is disabled, as a JSON/YAML list, without ports or wildcards. Loopback names, IP literals, reef.console-origins hosts, and a non-wildcard reef.host are always accepted.

   ``reef.routing-manifest`` : string : unset
       Path of the manifest that routes requests among external targets, for a deployment that trains nothing. Unset turns routing off; reef.routing-deployment holds the router's settings.

   ``reef.recipe-sources`` : plugin : unset
       Where the deployment keeps uploaded recipe directories (PUT /reef/recipe-sources/{sha256}), which a recipe run names: a RecipeSources plugin reference, such as module directory with config path. Unset, the deployment keeps none and refuses a recipe run.

   ``reef.recipe-api-url`` : string : unset
       The http or https URL at which the scripts of a recipe run reach control's recipe API from their sandboxes, such as https://reef.example.com. The evaluation service gives it to each round. With sandbox.recipe-rounds, only the evaluation service must reach it. Unset refuses the start of a recipe run.

   ``reef.recipe-harbor`` : string : harbor
       The Harbor program that the evaluation service runs each round of a recipe run with: a name on PATH or a path. Each round runs in the sandbox provider of sandbox.tasks.provider. With sandbox.recipe-rounds, the harbor program of each round's sandbox runs it, and Reef does not read this key.

   ``reef.allow-implicit-scenario-creation`` : boolean : true
       Let a report or a record import create a scenario that does not exist yet. When false, such a request gets HTTP 404.

   ``reef.scenario-idle-unload-s`` : number : unset
       Unload a scenario that is idle for this many seconds. The next request loads it again. Default: never.

   ``reef.max-loaded-scenarios`` : integer : unset
       Maximum loaded scenarios. At the limit, the idle scenario with the oldest use unloads. Default: no limit. With SQLite, each loaded scenario keeps about four files open.

   ``reef.max-scenarios`` : integer : unset
       Maximum registered scenarios. Default: no limit.

   ``reef.scenario-admission`` : plugin : unset
       ScenarioAdmission plugin reference. The plugin decides whether a scenario is created or loaded, in place of reef.max-loaded-scenarios and reef.max-scenarios; startup refuses it with either.

   ``reef.routing-deployment`` : object : {}
       Semantic Router settings as a JSON/YAML object; reef serve owns the router unless the lifecycle is external.

   ``reef.run-dir`` : string : .reef/run
       Log directory of the processes that reef serve starts.

   ``reef.ready-timeout`` : integer : 30
       Readiness deadline of the Reef server in seconds; with Slime or Reef's serving engines it is at least training.ready-timeout. When set, it is also the deadline of a standalone local engine. The time that control waits as a standby does not count.

**reef.routing-deployment.** The Semantic Router of a deployment with ``reef.routing-manifest``.

.. container:: config

   ``reef.routing-deployment.lifecycle`` : string : managed
       Who runs the router: managed (reef serve) or external (beside --service inference). With external, only sr-management-port, selection-timeout-seconds, preview-max-concurrency and finalization-timeout-seconds apply.

   ``reef.routing-deployment.deployment-id`` : string : unset
       Stable local deployment identifier, required by a managed deployment. Use 1 to 48 lowercase letters, digits or hyphens, starting with a letter or digit.

   ``reef.routing-deployment.restart-policy`` : string : fail_stop
       Failure policy: fail_stop or bounded. With bounded, Reef recreates a failed router container up to max-restarts times.

   ``reef.routing-deployment.max-restarts`` : integer : 2
       Recovery attempts allowed during this explicit deployment, at least 1 with a bounded restart policy. A failed attempt counts, and the count never resets.

   ``reef.routing-deployment.restart-backoff-seconds`` : list : [1.0, 2.0]
       Seconds to wait before each recovery attempt, as a list. Later attempts reuse the last value.

   ``reef.routing-deployment.ready-timeout-seconds`` : number : 120
       Seconds allowed for the router to become ready at startup, at recovery and after a policy update.

   ``reef.routing-deployment.drain-timeout-seconds`` : number : 30
       Seconds allowed for accepted requests to drain at a stop. A policy update also waits this long for requests that still select.

   ``reef.routing-deployment.finalization-timeout-seconds`` : number : 5
       Seconds allowed for pending record writes after drain-timeout-seconds ends and Reef cancels the remaining requests.

   ``reef.routing-deployment.container-stop-timeout-seconds`` : number : 10
       Container stop command deadline in seconds.

   ``reef.routing-deployment.image-build-timeout-seconds`` : number : 3600
       Seconds a managed startup may spend building the Semantic Router image it has not cached.

   ``reef.routing-deployment.sr-management-port`` : integer : 50053
       Host loopback port of the router's authenticated HTTP API (preview and configuration). Must differ from reef.port.

   ``reef.routing-deployment.selection-timeout-seconds`` : integer : 10
       Whole seconds, from 1 to 300, that the router may spend selecting for one request (its preview worker deadline).

   ``reef.routing-deployment.preview-max-concurrency`` : integer : 32
       Router preview workers, from 1 to 4096; more concurrent selections are refused with 429. Changes need a restart.

   ``reef.routing-deployment.sr-cpus`` : number : 4
       Semantic Router container CPU limit.

   ``reef.routing-deployment.sr-memory-bytes`` : integer : 4294967296
       Semantic Router container memory limit in bytes.

Storage
-------

Deployment storage. Select a built-in backend name or a plugin with ``module`` and ``config``.

.. container:: config

   ``storage.artifact-backend`` : plugin : git_lfs
       Artifact backend: git_lfs, or an ArtifactBackend plugin reference.

   ``storage.artifact-repository`` : string : .reef/artifacts.git
       Git LFS artifact repository location, for storage.artifact-backend git_lfs. Startup refuses another value than the default with a plugin backend.

   ``storage.artifact-work-dir`` : string : .reef/artifact-work
       Artifact working directory.

   ``storage.artifact-cache-dir`` : string : .reef/artifact-cache
       Artifact cache directory.

   ``storage.artifact-sources`` : plugin list : []
       Artifact source reader plugin references, as a JSON/YAML list, beside the hf, file and s3 readers.

   ``storage.agent-record-dir`` : string : .reef/agent-record
       Directory of the SQLite scenario storage: records, commits and settings. The SQLite data store, the SQLite coordination tables and the local segments are also under it.

   ``storage.record-backend`` : string : sqlite
       Scenario storage backend: sqlite or postgres (storage.record-database-url).

   ``storage.data-store`` : string : unset
       Data store of the deployment's items: sqlite or postgres. Unset follows storage.record-backend. postgres uses storage.data-database-url, or storage.record-database-url when that is unset.

   ``storage.data-database-url`` : string : unset
       PostgreSQL connection URL of the data store. Unset uses storage.record-database-url.

   ``storage.data-database-schema`` : string : reef_data
       PostgreSQL schema of the data store's tables.

   ``storage.coordination-backend`` : string : unset
       Coordination tables of the services: sqlite (one host) or postgres (storage.record-database-url). Unset follows storage.record-backend.

   ``storage.work-max-attempts`` : integer : 3
       Attempts of one work item (a job, a selection, a rollout, a data task) before it fails. An attempt that ends because its service stops does not count.

   ``storage.work-retention-s`` : number : 604800
       Seconds that control keeps an ended work item before it deletes it. The rollouts of an evaluation stay while it runs, and for this time after it ends. Default: 7 days.

   ``storage.job-directory-ttl-s`` : number : 604800
       Seconds that the data store keeps a job data directory that no training job used; a job of the same samples uses it again. Default: 7 days.

   ``storage.job-data-writers`` : integer : 4
       Threads that control uses to read the samples of a training request when it writes the job's data directory. Each thread holds one batch of samples in memory, and reads from the data store's database and segments. Default: 4.

   ``storage.task-file-backend`` : plugin : local
       Store of the files of task items: local, or a TaskFileStore plugin reference.

   ``storage.segment-backend`` : plugin : unset
       Store of the segment files that keep trajectory content outside the data store's database: unset (in the database), local (under storage.agent-record-dir), or a SegmentStore plugin reference.

   ``storage.task-file-dir`` : string : .reef/task-files
       Directory of the files of task items, or the local cache of a plugin store.

   ``storage.record-database-url`` : string : unset
       PostgreSQL connection URL. Required when storage.record-backend or storage.coordination-backend is postgres; startup refuses it otherwise.

   ``storage.record-database-schema`` : string : reef_records
       PostgreSQL schema of the scenario storage. The coordination tables use the schema of this name with the suffix _coordination.

   ``storage.agent-record-retention-max-bytes`` : integer : 21474836480
       Maximum bytes of the record items in the data store, for all owners and scenarios, archived ones included. Above it, Reef deletes the oldest record items, consumed or not.

   ``data.max-task-archive-bytes`` : integer : 536870912
       The most bytes of the body of a task archive upload (POST and PUT .../data/tasks). Default: 512 MiB.

**storage.artifact-backend.config.** With ``module: git_lfs``.

.. container:: config

   ``storage.artifact-backend.config.repository`` : string : required
       The Git repository: a local path, created on first use, or a remote URL.

   ``storage.artifact-backend.config.refs`` : string : reef
       Where the refs live: reef keeps them under refs/reef/; branches-and-tags keeps them on branches and tags under reef/, which a Hugging Face repo needs.

   ``storage.artifact-backend.config.token-env`` : string : unset
       The environment variable of a token that authorizes an https:// repository, such as HF_TOKEN.

**storage.artifact-sources[].config.** With ``module: reef.plugins.artifact_backend:S3Reader``.

.. container:: config

   ``storage.artifact-sources[].config.endpoint-url`` : string : unset
       An S3-compatible endpoint; unset is AWS S3.

Inference
---------

Request providers and engines that serve trained weights.

.. container:: config

   ``inference.url`` : string : unset
       Reserved. Startup refuses a value, because Reef starts or names its engines itself.

   ``inference.backend`` : string : unset
       Managed inference engine: sglang (default), vllm, or none. none trains without an inference engine.

   ``inference.tensor-parallel-size`` : integer : unset
       Tensor parallel GPU count per inference engine (default: 1).

   ``inference.num-gpus`` : integer : unset
       GPUs of the inference component that reef serve starts on this host; its engine groups hold them together. Without inference.profiles it is also the GPU count of each engine group, and defaults to inference.tensor-parallel-size: a positive multiple of that size, equal to it for standalone and vLLM serving. With a profile it defaults to the profile's num-gpus.

   ``inference.options`` : object : {}
       Native options of the inference engine, by flag name without the leading dashes. Reef refuses the options that it sets itself.

   ``inference.profiles`` : object : {}
       Engine shapes by name: each has num-gpus (the GPUs of one engine group), tensor-parallel-size and options, as the top-level keys of the same names describe them. A deployment names at most one profile, which every engine group runs, and then sets no top-level tensor-parallel-size or options. Without a profile, the top-level keys describe the one engine group.

   ``inference.remote`` : object : {}
       Run the engines that inference.backend names on a remote inference component, in place of a local one.

   ``inference.serving`` : string : unset
       How a weight-training deployment serves its snapshots: engines, trainer (the training backend's own serving), none (nothing serves) or a module:Factory runtime. Default: engines when an engine setting is set, else the training backend's default.

   ``inference.serving-config`` : object : {}
       The settings of a module:Factory serving runtime; refused without one.

   ``inference.max-loaded-adapters`` : integer : unset
       Adapters the serving engines keep resident when the snapshots are PEFT adapters. Set at least the number of training scenarios; one more lets a new adapter load beside the served one, without a pause of generation. Default: 2.

   ``inference.prefix-sharing`` : boolean : unset
       Share the engines' prefix cache among requests on the same snapshot. Default: true for serving engines; false turns the prefix cache off. The engines finish their requests and clear the cache before each load that pauses them. An adapter that loads beside the others keeps the cache, which holds the prefixes of each adapter apart.

   ``inference.upstream-url`` : string : unset
       Upstream provider base URL, without the /v1 suffix.

   ``inference.upstream-api-key`` : string : unset
       Upstream provider credential.

   ``inference.upstream-api`` : string : openai, else the first of ``inference.upstream-apis``
       The API in which Reef calls the provider itself: openai (Chat Completions), responses (OpenAI Responses) or anthropic (Anthropic Messages). With inference.upstream-apis, it is an entry of that list: by default openai when the list has it, else the first entry.

   ``inference.upstream-apis`` : list : []
       The APIs that the provider answers, as a JSON/YAML list (openai, responses, anthropic). With openai in the list, Reef converts calls in the other dialects to it.

   ``inference.timeout-s`` : number : 300
       Inference request timeout in seconds; a positive number.

   ``inference.models`` : object : {}
       Models outside Reef by name: url, model, optional api (openai, responses or anthropic), timeout-s, api-key or api-key-env, and metadata. The src script of each recipe round, of every scenario, can call them, and Reef adds the key. They are not the models of harness.models. A name has letters, digits, '_' and '-', and starts with a letter or a digit. The names active and served are refused.

   ``inference.record-token-ids`` : boolean : true
       Keep the token IDs of each recorded call that Reef's own handler of SGLang, vLLM or Tinker ran, so that training uses the tokens that the model read and sampled. The client gets them only when its call asks for them. With false, a record has them only then, and training renders the text of the other calls. A call whose prompt does not start with the tokens of the call before it trains as a sequence of its own. An agent that leaves the model's reasoning out of its next request makes each call one, so a long run of it trains many more tokens than its text.

   ``inference.connection-limit`` : integer : unset
       Most provider connections in use at once in one connection pool; a positive integer. An inference service has one pool for its model routes and, with a routing manifest, one for routed calls. The calls to inference.models have a pool of their own without a limit. Idle connections do not count. A call waits for a free connection within its own timeout. Default: no limit.

   ``inference.handler-factory`` : string : unset
       InferenceHandler subclass as package.module:ClassName. Engine serving accepts only the built-in handler of inference.backend.

   ``inference.handler-config`` : object : {}
       Options of the engines' request handler as a JSON/YAML object: tool_call_parser, sampling_defaults, chat_template_kwargs and force_reasoning. It does not configure the engine process.

   ``inference.retry-initial-s`` : number : 0.05
       Initial retry delay for a routed request, in seconds. Greater than 0 and at most inference.retry-max-s.

   ``inference.retry-max-s`` : number : 1
       Maximum retry delay for a routed request, in seconds.

   ``inference.retry-timeout-s`` : number : ``inference.timeout-s``
       Retry deadline for a routed request, in seconds. Unset takes inference.timeout-s.

**inference.remote.** The remote inference component that runs the engines.

.. container:: config

   ``inference.remote.components`` : list : required
       The inference components, each with its url and, optionally, num-gpus: the GPUs that the engine groups may hold on it together. Without num-gpus a component holds one engine group. Full-weight serving places an engine group for each served checkpoint on a component with room for it.

   ``inference.remote.control-token-env`` : string : REEF_REMOTE_CONTROL_TOKEN
       Environment variable that holds the component's control token. It must differ from inference.remote.inference-token-env.

   ``inference.remote.inference-token-env`` : string : REEF_REMOTE_INFERENCE_TOKEN
       Environment variable that holds the component's inference token. It must differ from inference.remote.control-token-env.

   ``inference.remote.startup-timeout-s`` : number : 3600
       Deadline of one engine start on the component, in seconds, including the model download.

   ``inference.remote.shared-filesystem`` : boolean : false
       Whether the components see the control plane's files at the same paths. A full-weight load then sends the path instead of uploading the files; each component must run with --shared-filesystem. reef serve sets it for the component that it starts on its own host.

**inference.runtime.** With ``inference.runtime.type: inference_proxy``.

.. container:: config

   ``inference.runtime.base-url`` : string : empty
       Inference provider base URL.

   ``inference.runtime.api`` : string : unset
       Primary provider API format.

   ``inference.runtime.apis`` : list : []
       Supported provider API formats, in preference order.

   ``inference.runtime.api-key`` : string : unset
       Provider credential.

   ``inference.runtime.api-key-env`` : string : unset
       Environment variable containing the provider credential.

   ``inference.runtime.timeout-s`` : number : 300
       Inference request timeout in seconds.

**inference.runtime.** With ``inference.runtime.type: tinker``.

.. container:: config

   ``inference.runtime.api-key`` : string : unset
       Tinker API key; prefer api_key_env.

   ``inference.runtime.api-key-env`` : string : TINKER_API_KEY
       Environment variable holding the Tinker API key.

   ``inference.runtime.project-id`` : string : unset
       Optional Tinker project ID.

   ``inference.runtime.base-url`` : string : unset
       Base URL of the Tinker-compatible service; unset is Thinking Machines' hosted Tinker.

   ``inference.runtime.timeout-s`` : number : 300
       Sampling request timeout in seconds.

   ``inference.runtime.max-concurrent-samples`` : integer : 64
       Most Tinker samples that one inference process waits for at once; a further request waits.

   ``inference.runtime.parameterization`` : string : lora
       lora: each snapshot is a LoRA's manifest; full: Spindle's full-parameter snapshots.

**inference.runtime.** With ``inference.runtime.type: local_engine``, which ``reef serve`` writes for ``inference.backend`` on a deployment that trains no weights.

.. container:: config

   ``inference.runtime.command`` : list : []
       The engine's command line, with {model_path} and {served_model_name}.

   ``inference.runtime.base-url`` : string : empty
       The engine's HTTP address.

   ``inference.runtime.health-path`` : string : /health
       The path that answers 200 when the engine is ready.

   ``inference.runtime.ready-timeout-s`` : number : 3600
       Seconds that the engine gets to start.

   ``inference.runtime.timeout-s`` : number : 300
       Inference request timeout in seconds.

Training
--------

Training backend and teacher engine.

.. container:: config

   ``training.ray-address`` : string : unset
       Ray cluster address that Slime's training workers and the inference component join; an in-process backend such as tinker refuses it. Unset: the RAY_ADDRESS variable, else Reef starts a local cluster.

   ``training.ray-namespace`` : string : reef
       Ray namespace of the training component.

   ``training.backend`` : string : unset
       The weight-training backend: slime, tinker, spindle_full, an installed reef.training_backends entry-point name, or the package.module:ClassName of a TrainingDeployment class. Unset, the deployment trains no weights.

   ``training.ready-timeout`` : integer : 3600
       Startup deadline in seconds of the inference component and the teacher engine; a positive integer. With Slime or serving engines, reef.ready-timeout is at least this value.

   ``training.options`` : object : {}
       Options owned by the selected training backend. For Slime, they are its native flags without the leading dashes; a relative path in a path flag, such as save or save-hf, resolves against the working directory of the Reef process.

   ``training.timeout-s`` : number : unset
       Seconds that one call to Slime's training workers or to the Tinker service may take; a positive number. Unset: 14400 with Slime; Tinker waits as long as its SDK does.

   ``training.max-jobs`` : integer : 1
       The training jobs that one process of the training service runs at once for each training component. Jobs of one scenario run together only on a component that allows it, such as Tinker.

   ``training.config`` : object : {}
       Workload variables that the file's other values reference, such as ${training.config.checkpoint_dir}. Reef passes none of them to the training backend.

   ``teacher.model-path`` : string : unset
       Teacher engine HF model or directory; frozen SGLang.

   ``teacher.num-gpus`` : integer : 1
       Teacher engine GPUs, also its tensor parallel size.

   ``teacher.port`` : integer : 30001
       Teacher engine's internal HTTP port.

   ``teacher.timeout`` : number : 300
       Deadline of one teacher engine scoring request in seconds.

   ``teacher.options`` : object : {}
       Native SGLang teacher options.

**training.options.** With ``training.backend: tinker`` or ``spindle_full``. Slime takes its own native flags here.

.. container:: config

   ``training.options.state-dir`` : string : required
       Persistent local directory for Tinker checkpoint manifests.

   ``training.options.learning-rate`` : number : 0.0001
       Adam learning rate.

   ``training.options.kl-coef`` : number : 0
       Frozen-base KL coefficient for loss adapters that support it.

   ``training.options.batch-size`` : integer : 1
       Rollouts per optimizer step; the component cuts each job's data into steps of this size.

   ``training.options.api-key-env`` : string : TINKER_API_KEY
       Environment variable containing the Tinker API key.

   ``training.options.base-url`` : string : unset
       Base URL of the Tinker-compatible service that trains and holds the checkpoints, such as a Spindle deployment; unset is Thinking Machines' hosted Tinker.

   ``training.options.project-id`` : string : unset
       Optional Tinker project ID.

   ``training.options.chat-template-kwargs`` : object : unset
       Chat template arguments with which the component renders a recorded trajectory, such as {enable_thinking: false}; set the serving engine's chat_template_kwargs to the same value.

**training.options.** With ``training.backend: tinker``.

.. container:: config

   ``training.options.lora-rank`` : integer : 32
       Rank of the remote LoRA adapter.

   ``training.options.seed`` : integer : 0
       Initial adapter seed; null lets the service choose (Spindle's multi-LoRA trainer refuses a seed).

**training.options.** With ``training.backend: spindle_full``.

.. container:: config

   ``training.options.base`` : string : required
       hf://<repo>@<commit>: the Hugging Face revision that the Spindle full-parameter engine trains.

   ``training.options.release-repo`` : string : required
       org/name: the Hugging Face repo that each saved checkpoint's weights are exported to, one commit each.

   ``training.options.checkpoint-volume`` : string : spindle-checkpoints
       The Modal Volume where the Spindle deployment saves its checkpoints.

   ``training.options.modal-environment`` : string : unset
       The Modal environment of the Spindle deployment; unset is the profile's default.

   ``training.options.hf-secret`` : string : huggingface-secret
       The Modal Secret whose HF_TOKEN may write release_repo and read the base.

   ``training.options.score-centering`` : boolean : false
       Train importance_sampling jobs as Spindle's cispo loss with score centering, and record the sampler's top-k log probabilities in task rollouts.

   ``training.options.score-centering-top-k`` : integer : 128
       Sampler log probabilities per sampled token that score centering reads.

   ``training.options.score-centering-min-tail-mass`` : number : 1e-06
       Floor of the sampler's and the trainer's tail masses before score centering takes their ratio.

   ``training.options.score-centering-weight-low`` : number : 1
       Lower bound of the score-centered token weight clamp(p / q); 1 with a high bound of 1 is REINFORCE.

   ``training.options.score-centering-weight-high`` : number : 1
       Upper bound of the score-centered token weight clamp(p / q).

Harness
-------

The harness that every scenario of the deployment evolves: the adapter, the models and the coding agent. With this section, the deployment has a harness component, and a training service builds the harness training component from it.

.. container:: config

   ``harness.inference-url`` : string : unset
       URL at which clients reach the inference service: a client's harness layer sends its model calls there (default: the address the client gave). Set it when the inference service has its own address.

   ``harness`` : object : unset
       The harness section as a JSON or YAML object on the command line.

**harness.**

.. container:: config

   ``harness.adapter`` : string : pi
       The harness adapter the trees render for: pi, opencode, claude, codex, dsh, hermes, native, python, or an adapter of the reef.harness_adapters entry point.

   ``harness.binary`` : string : unset
       The harness binary; none installs the adapter's pinned one.

   ``harness.models`` : object : {}
       The methods' own models by name: url, model, optional api (openai, responses or anthropic), timeout-s, api-key or api-key-env, and metadata. The name served is refused.

   ``harness.model-metadata`` : object : {}
       Model metadata by exact model name: context-window, a positive token count, and reasoning, a boolean. Reef gives the window to each adapter whose model binding states one. Without an entry for the model, an adapter whose binding writes {model_metadata}, such as codex, reads the provider's /models; the others state a default window.

   ``harness.state-dir`` : string : .reef/harness
       The directory of each scenario's history and job records. A relative path resolves against the working directory of the Reef process.

   ``harness.agent`` : object : unset
       The coding agent a method runs: adapter, binary and timeout-s. sandbox.harness-agent sets where it runs. An agent on the harness's own adapter without a binary runs on harness.binary. Unset runs no agent, and a job whose method needs one fails its check.

   ``harness.multimodal`` : object : unset
       The gateway for images, embeddings, speech and decisions that a method's agent reaches in its trials: preset (openrouter or openai-compatible), url, and api-key or api-key-env. Without a key, Reef uses the served model's key when that model is at the same address. Unset, those routes answer 501.

Sandboxes
---------

Where tasks and agents run, one subsection for each purpose. Each subsection names a ``provider``, and a harness subsection holds that provider's options beside it.

.. container:: config

   ``sandbox.tasks.provider`` : string : docker
       Where Harbor task trials run, for the evaluations and, without sandbox.recipe-rounds, for the rounds of a recipe run: docker, e2b or modal. An evaluation request that names no sandbox uses it.

   ``sandbox.harness-agent`` : object : unset
       Where a harness method's own coding agent (harness.agent) runs: provider (host, none, e2b, modal or a package.module:ClassName) and its options. Unset runs the agent in the host's sandbox where the host has one, and runs no agent where it has none.

   ``sandbox.recipe-rounds`` : object : unset
       The cloud sandbox in which each recipe round runs, with a sandbox of its own: provider (e2b, or a package.module:ClassName that limits the network of a running sandbox) and its options, among them an image with Docker and Harbor (docker/Dockerfile.recipe-round). A recipe with src.secrets does not start then. Unset runs Harbor on the evaluation service's host, in sandbox.tasks.provider.

Evaluation
----------

Evaluation service and Harbor task imports.

.. container:: config

   ``evaluation.agent-host`` : string : host.docker.internal
       The address at which a task's container reaches this host, for an evaluation with a harness tree on docker. Other environments do not use it.

   ``evaluation.max-sandboxes`` : integer : 4
       The task sandboxes that one process of the evaluation service holds at once, across all evaluations: one for each rollout. Set it to the provider's quota divided by the evaluation processes.

   ``evaluation.on-stop`` : string : requeue
       requeue or finish: what a stopping evaluation process does with the rollouts that it runs. requeue cancels them and gives them back to the queue; finish takes no new rollout and lets them end.

   ``evaluation.finish-timeout-s`` : number : unset
       With evaluation.on-stop finish, the seconds that a stopping evaluation process lets its rollouts finish before it requeues the rest; unset is no limit. The stop time of its container or process manager must be longer. A reef serve that runs the whole deployment first stops its routing, then gives its services 30 seconds to stop, whatever this value is. Its own stop time must cover both.

   ``evaluation.trial-observer`` : plugin : unset
       A TrialObserver plugin reference that reads each evaluation trial before its directory is removed.

   ``evaluation.task-template-builder`` : plugin : unset
       A TaskTemplateBuilder plugin reference that makes the sandbox templates of each task of an e2b evaluation. Unset builds them from the task's Dockerfiles.

   ``evaluation.require-prepared-templates`` : boolean : false
       Run each e2b evaluation rollout only from the templates that its task's template item prepared; a trial then builds no template. A rollout whose template item failed reports that error and runs no trial.

   ``evaluation.pin-task-files`` : boolean : false
       Use the task files selected at evaluation acceptance for all attempts of that evaluation.

   ``evaluation.require-pinned-inputs`` : boolean : false
       Pin every new evaluation, require input digests on automatic policies and refuse work without saved task versions.

   ``task-import.manifest`` : string : unset
       Split manifest of the Harbor tasks that each scenario imports into its samples. Set it together with task-import.tasks-root.

   ``task-import.tasks-root`` : string : unset
       Directory that holds a Harbor task directory for each task name of task-import.manifest. Set both keys or neither.

Executors
---------

``execution.<role>`` selects a worker executor:

- ``services``: the Reef server and the other processes that ``reef serve`` starts.
- ``training``: Slime training workers.
- ``rollout``: serving engines.

Select a backend name, ``package.module:ClassName``, a profile under ``executors``, or an object with the keys below. Profiles accept the same keys.

**execution.<role>.**

.. container:: config

   ``execution.<role>.backend`` : string : auto
       Built-in executor (auto, uni, mp or ray) or package.module:ClassName. With Slime, execution.training refuses uni and mp.

   ``execution.<role>.options`` : object : {}
       Backend-owned executor options.

   ``execution.<role>.workers`` : integer : unset
       Number of workers, a positive integer; omitted uses the component requirement. training and rollout refuse more than 1.

**execution.<role>.resources.**

.. container:: config

   ``execution.<role>.resources.cpus-per-worker`` : number : unset
       CPU allocation per worker, a finite number of at least 0. Omitted keeps the component's default, normally 1.

   ``execution.<role>.resources.gpus-per-worker`` : number : unset
       GPU allocation per worker, a finite number of at least 0 and not below the component's declared need. Omitted keeps the component's default, normally 0.

Observability
-------------

Experiment tracking and record tracing.

.. container:: config

   ``observability.wandb`` : object : {}
       W&B experiment tracking, as a JSON/YAML object.

   ``observability.tracing`` : object : {}
       Record tracing over OpenTelemetry, as a JSON/YAML object.

**observability.wandb.**

.. container:: config

   ``observability.wandb.enabled`` : boolean : false
       Turn on W&B experiment tracking.

   ``observability.wandb.project`` : string : reef
       W&B project of the runs.

   ``observability.wandb.entity`` : string : unset
       W&B entity (user or team) of the runs. Reef needs it to give the URL of an offline run.

   ``observability.wandb.group-prefix`` : string : unset
       Prefix of each scenario's W&B group. The group is <group-prefix>/<scenario>; without a prefix it is the scenario name.

   ``observability.wandb.name-prefix`` : string : unset
       Start of each run name in place of the scenario name. A run is named <name-prefix>-segment-<N>.

   ``observability.wandb.tags`` : list : []
       W&B tags of every run.

   ``observability.wandb.mode`` : string : disabled
       W&B mode: online, offline (local files for a later wandb sync) or disabled. A section without it is online when enabled is true.

   ``observability.wandb.directory`` : string : unset
       Directory of the local W&B run files. Reef creates it.

   ``observability.wandb.upload-checkpoints`` : boolean : false
       Upload the files of each committed checkpoint as a W&B artifact.

**observability.tracing.**

.. container:: config

   ``observability.tracing.enabled`` : boolean : false
       Turn on record tracing over OTLP/HTTP.

   ``observability.tracing.endpoint`` : string : unset
       Complete OTLP/HTTP traces URL. When unset, the exporter reads the standard OTEL_EXPORTER_OTLP_ENDPOINT variable.

   ``observability.tracing.authorization`` : string : unset
       Value of the Authorization header that the tracing backend expects, such as Bearer <token>. The startup report masks it. Environment fallback: ``REEF_TRACING_AUTHORIZATION``.

   ``observability.tracing.headers`` : object : unset
       Other request headers for the tracing backend, as a mapping of strings. Authorization is refused here; use observability.tracing.authorization.

   ``observability.tracing.service-name`` : string : reef
       The service.name resource attribute of the spans.
