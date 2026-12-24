# The `reef` package

This page shows how the code in `reef/` is organized: four layers, the packages in each layer, and what each package
does. Each package's `__init__.py` has more detail.

## Layers

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../docs/assets/codebase-layers-dark.svg">
  <img src="../docs/assets/codebase-layers-light.svg" alt="The packages of reef/ in four layers, from top to bottom: entry, control, domain and foundation. Each box is a package and lists its subpackages. Imports go down." width="680">
</picture>

A package can import from its own layer and from the layers below it. This rule applies to every import, including
imports inside functions. [`tests/contributing/test_codebase_structure.py`](../tests/contributing/test_codebase_structure.py)
checks this page, the diagram and the imports against the code. To see how the services run, see the
[services reference](https://reefinfra.ai/docs/reference/services/).

## Packages

### Entry

Starts Reef and receives its requests. Two entry packages live next to the domains they serve.
`control/api/` and `inference/api/` may import their domain implementations. The implementations
cannot import either HTTP package. Reusable HTTP utilities live in `core/http/` and depend only on Core and the shared
protocol definitions within Reef.

- **`config/`**: the deployment configuration: its settings, and reading and resolving the file. It is fixed once `reef serve`
  starts.
- **`deploy/`**: runs `reef serve`, which reads the config and starts the processes, and the commands that act on a
  running Reef: `reef scenario mount`, and `reef recipe run|status|stop`, which runs a recipe directory on a scenario.
  `reef token create` calls no Reef: it signs a token for a client of one scenario.
  - `routing/`: commands for a deployment that uses Semantic Router.
  - `server/`: selects services in `services.py` and builds their dispatchers and configured stores in `startup.py`.
    `service_contracts.py` describes each service and its queues; the services reference is generated from it.
- **`data/`**: the Data Service. Start at `app.py` for the HTTP application and `routes.py`
  for internal REST endpoints. Data registers the collections in `core/http/resources.py`. `worker.py` executes transfers.
- **`assembly/`**: the list of the parts that build a Reef service, for a deployment that hosts Reef in a process of its own: the settings, the stores, the application and its dispatcher, and the backends from the settings. It defines nothing.
- **`plugins/`**: the catalog of what code outside Reef can write: one module for each kind of plugin, with its base classes, their values and errors, and the built-in classes. It defines nothing. `docs/reference/plugins.rst` is made from it.
- **`testing/`**: tools for the tests of code on Reef, with no server or GPU: a recipe's pipeline in memory, a recipe file loaded as control loads it, one generation of a task generator, and a Slime save root with a saved rollout.

### Control

Manages the scenarios and runs their training in the background.

- **`control/`**: loads scenarios, accepts records, queues training requests (`training_requests.py`) and reports the
  training status.
  - `api/`: Entry layer for Control, the combined service and Harness. `routes/` contains public endpoints and `pages/` renders harness pages.
  - `scenario/`: keeps and recovers scenario state. The committer serializes changes and the artifact catalog serves reads.
  - `trainers/`: the trainers of a scenario: they turn its records into samples and samples into the data of each
    job, and each job's progress into commits.
  - `workers/`: background workers for training, serving, sync and cleanup.
  - `evaluations/`: artifact evaluation admission, scheduling, retry planning, activation, settlement and automatic triggers.
  - `operations/`: client data, task, harness and recipe operations.
  - `recipe/`: the recipes that control runs on a scenario. For a recipe directory: its uploaded source, and in
    `rounds/` its runs and the loop that opens and decides their rounds. For a recipe class: the contract, its
    loading, and the decision interface between control and the recipe.

### Domain

The features: samples, training, evaluation, serving and agents.

- **`samples/`**: picks the records to train on and turns them into samples: the samples class that a recipe
  writes, and the stage that Reef runs around it.
  - `service/`: runs record selections, makes samples and generates tasks using `core/work/samples.py`.
  - `generated_tasks/`: the samples class of a recipe that trains on generated tasks, with its task generator contract and
    training pool.
  - `generator/`: a process that `reef serve` starts beside the services. It uses `core/http/generator.py` to exchange tasks and rollouts.
- **`train/`**: runs training. It sends the data of each job to a backend.
  - `service/`: runs training jobs and checks with the messages in `core/work/jobs.py`.
  - `jobs/`: puts samples together into the data of one training job: the jobs class that a recipe writes.
  - `slime_backend/`: validates Slime jobs and runs them in a driver process; a job that directly continues the last one trains in that job's driver, on the same workers.
  - `tinker_backend/`: trains LoRA weights on Tinker.
  - `spindle_backend/`: trains all the weights on Spindle, with Tinker's job loop.
  - `harness_backend/`: evolves a harness, with the built-in method that makes each new tree (Reefine).
  - `types/`: data types for the result and the commit of a job.
- **`evaluation/`**: scores candidate versions and decides which version serves.
  - `service/`: runs rollouts, renders harness trees and builds sandbox templates.
  - `harness/`: scores harness candidates and keeps their scores.
- **`inference/`**: serves model requests with the published weights.
  - `api/`: Entry layer for model routes, routed inference, streaming responses and receipts.
  - `engines/`: runs serving engines on this machine: `sglang/` and `vllm/`, on a shared engine control, worker,
    process launch and failure recovery (`recovery.py`).
  - `remote/`: controls engines on another machine with `core/http/remote.py`.
- **`routing/`**: sends each request to the model that Semantic Router picks.
  - `managed/`: starts, watches and stops the Semantic Router of a managed deployment.
- **`harness/`**: builds the harness for an agent, runs the agent and reads the result.
  - `tree/`: the files of a harness, and their checks.
  - `adapters/`: one adapter for each agent. It says where the files go and how to run the agent.
  - `runs/`: runs one harness and reads its trajectory.
  - `harbor/`: runs an agent on Harbor tasks.
  - `runners/`: `reef-native`, the agent program that comes with Reef.

### Foundation

Shared building blocks that the layers above use.

- **`core/`**: shared data types, snapshot locators and component manifests, config parsing and errors.
  Shared component selection, weight formats, checkpoint progress and model routes live in
  `artifact_selection.py`, `weight_layout.py`, `training_jobs.py` and `serving.py`.
  `messages.py` validates service messages. `training_request.py` adds resolved sample IDs and client context.
  - `evaluation/`: separate modules for rollout policy, requests, scores, collection results, calls and candidate selection.
  - `http/`: owns HTTP routes and codecs for the public API, Data, remote engines and generators.
    It also provides web server setup, authentication, CORS and error responses.
  - `work/`: internal messages and queue declarations, grouped by domain. `queue.py` defines work items,
    kinds and contracts. Data and the service reference share the index in `catalog.py`.
  - `reports/`: shared report subclasses.
  - `tasks/`: data types of Harbor tasks.
  - `recipe_rounds/`: a recipe directory in the format `reef.recipe/1`: its manifest, the JSON Schema of the
    reports that it takes, the Harbor task of one round, and the result of the round's tests.
  - `trajectory/`: agent trajectories in ATIF, and the rules that link and render them.
- **`protocol/`**: learning contracts for recipes and algorithms. These modules import only each other
  and the standard library. `records.py` describes recorded requests. `reports.py` defines
  the `Report` base class, its validation rules and its schema.
  - `evaluation/`: rollout scores, paired comparisons and acceptance rules.
  - `samples/`: trajectories, tasks, sample stage results and generator inputs and outputs.
  - `training/`: input selectors, requests, job data and outcomes.
- **`storage/`**: stores records, data and work queues in SQLite or PostgreSQL.
  - `scenario/`: commit records, recovery and record access for one scenario.
  - `data/`: the data store interface, item types, read and write checks, training job directories and batch summaries.
  - `coordination/`: the shared work queues, served models and the control lease.
  - `sql/`: SQLite and PostgreSQL implementations of the three stores, including atomic work request receipts.
- **`artifact/`**: stores each published version of the weights or the harness.
- **`execution/`**: schedules jobs, and starts and cleans up processes.
  - `executor/`: starts the training and inference workers.
  - `sandbox/`: runs harnesses and Harbor tasks in isolation, and one round of a recipe as a Harbor trial.
- **`observability/`**: sends experiment metrics to W&B and traces to OpenTelemetry.
- **`integration/`**: code for an outside service that more than one package uses.
  - `tinker/`: Tinker code that Tinker training and Tinker serving share.

## Other files and folders

- `reef/cli.py` is the `reef` command. `reef/__init__.py` exports the public names.
- `plugins/` lists, for each kind of plugin, the names that code outside Reef may import, and `assembly/` the parts
  that build a service. That code imports from these, from `protocol/` and, in tests, from `testing/` only. Reef's
  own code imports each name from the module that defines it.
  [`tests/contributing/test_plugin_kinds.py`](../tests/contributing/test_plugin_kinds.py) checks them.
- `recipes/` holds the recipes and the examples of the built-in training algorithms, and `tutorials/` holds runnable
  examples. Both are separate from the `reef` package. The training algorithms are in `train/`.
- `tests/` holds the tests ([`tests/AGENTS.md`](../tests/AGENTS.md) lists the suites), `docs/` the documentation, and
  `docker/` the container images.

## Change the structure

Change the code and this page in the same pull request. When you add, remove, rename or move a package or a
subpackage, or change what a package does:

1. Update its line in the list above, and the docstring of its `__init__.py`.
2. Redraw the diagram:
   `.venv/bin/python .github/scripts/check_codebase_structure.py --write`.
3. Run `pytest tests/contributing/test_codebase_structure.py`. It fails if a package or a subpackage is missing from
   this page, if a module imports from a higher layer, or if the diagram is out of date. It also checks that parts
   of the same kind keep one layout:
   - each work queue is defined under `core/work/` and registered in `core/work/catalog.py`;
   - `storage/sql/` has one subpackage for each storage package;
   - every serving engine under `inference/engines/` has the same module for each role;
   - the Slime and Tinker training backends have the same module for each role.

To move a package to another layer, move its line to that layer and fix the imports that the new layer does not allow.
To add a recipe, a backend, a runtime or an adapter, see
[Extending Reef](https://reefinfra.ai/docs/contributing/codebase-structure/#extending-reef).
