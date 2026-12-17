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
- **`deploy/`**: runs `reef serve`, which reads the config and starts the processes.
  - `routing/`: commands for a deployment that uses Semantic Router.
  - `server/`: selects services in `services.py` and builds their dispatchers and configured stores in `startup.py`.
- **`data/`**: the Data Service. Start at `app.py` for the HTTP application and `routes.py`
  for internal REST endpoints. Data registers the collections in `protocol/http/resources.py`. `worker.py` executes transfers.
  Data also serves recipe snapshots and queues commands for Control.
- **`testing/`**: runs a recipe's pipeline in memory for the recipe's tests, with no server or GPU.

### Control

Manages the scenarios and runs their training in the background.

- **`control/`**: loads scenarios, accepts records and reports the training status.
  - `api/`: Entry layer for Control, the combined service and Harness. `routes/` contains public endpoints and `pages/` renders harness pages.
  - `scenario/`: keeps and recovers the state of one scenario.
  - `trainers/`: the trainers of a scenario: they turn its records into samples and samples into the data of each
    job, and each job's progress into commits.
  - `workers/`: background workers for training, serving, sync and cleanup.
  - `operations/`: the actions that a client can ask for. The HTTP routes call them.
  - `recipe/`: the recipe that control runs on a scenario: the recipe contract, its loading, and the decision
    interface between control and a recipe. Recipes run on the same trainer and can call each other.

### Domain

The features: samples, training, evaluation, serving and agents.

- **`samples/`**: picks the records to train on and turns them into samples: the samples class that a recipe
  writes, and the stage that Reef runs around it.
  - `service/`: runs record selections, makes samples and generates tasks using `protocol/samples/queues.py`.
  - `generated_tasks/`: the samples class of a recipe that trains on generated tasks, with its task generator contract and
    training pool.
  - `generator/`: a process that `reef serve` starts beside the services. It uses `protocol/http/generator.py` to exchange tasks and rollouts.
- **`train/`**: runs training. It sends the data of each job to a backend.
  - `service/`: runs training jobs and checks with the messages in `protocol/training/`.
  - `jobs/`: puts samples together into the data of one training job: the jobs class that a recipe writes.
  - `slime_backend/`: trains weights with Slime.
  - `tinker_backend/`: trains LoRA weights on Tinker.
  - `spindle_backend/`: trains all the weights on Spindle, with Tinker's job loop.
  - `harness_backend/`: evolves a harness, with the built-in methods that make each new tree (GEPA, ACE and others).
  - `types/`: data types for the result and the commit of a job.
- **`evaluation/`**: scores candidate versions and decides which version serves.
  - `service/`: runs rollouts, renders harness trees and builds sandbox templates.
  - `harness/`: scores harness candidates and keeps their scores.
- **`inference/`**: serves model requests with the published weights.
  - `api/`: Entry layer for model routes, routed inference, streaming responses and receipts.
  - `engines/`: runs serving engines on this machine: `sglang/` and `vllm/`, on a shared engine control, worker
    and process launch.
  - `remote/`: controls engines on another machine with `protocol/http/remote.py`.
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

- **`core/`**: shared data types, config parsing and errors.
  - `evaluation/`: data types of evaluations: scores, requests, the base class of a recipe's `evaluation`, and model calls.
  - `http/`: shared web server setup, authentication, CORS, JSON parsing, headers and error responses.
  - `reports/`: data types of feedback reports.
  - `tasks/`: data types of Harbor tasks.
  - `trajectory/`: agent trajectories in ATIF, and the rules that link and render them.
- **`protocol/`**: contracts shared by Reef and installed programs. `message.py` defines the message base class and
  field readers. `catalog.py` lists the queues defined with the types in `queue.py`. `data.py` defines data transfers,
  artifact copies and scenario syncs. `harness.py` defines file sync requests and results. `scenario.py`
  defines deletion requests and cleanup results. `artifact.py` defines component selections.
  `weights.py` defines weight layouts, base roots, pinned model references and adapter metadata.
  `commits.py` defines scenario registration metadata and commit records.
  `snapshot.py` defines locators, root sources and the artifact manifest. `components.py` defines the component manifest.
  `inference.py` defines serving requests, routes and inference ownership. `records.py` defines records and their receipts.
  Protocol modules import only the standard library and each other.
  - `evaluation/`: evaluation requests, collections, calls, rollout and template messages, scores, images and harness inputs.
  - `http/`: public routes in `public.py`, headers, records, scenario and artifact requests and Data responses.
  - `recipe/`: catalog entries, awaitable calls, replay history and results. It also defines the snapshots,
    command queue and public command receipts shared by clients, Data and Control.
  - `samples/`: trajectory and task values, record selection, sample creation, designer requests and generator results.
  - `training/`: request validation and receipts, input selectors, job and check messages, job data files,
    local submissions and results, checkpoint progress,
    queue contracts and worker metadata shared by Control, Data and Training.
- **`storage/`**: stores records, data and work queues in SQLite or PostgreSQL.
  - `scenario/`: storage and record access contracts for one scenario.
  - `data/`: storage for the data items of each user.
  - `coordination/`: the shared work queues, served models and the control lease.
  - `sql/`: the SQLite and PostgreSQL code, in one subpackage for each of the three stores.
- **`artifact/`**: stores each published version of the weights or the harness.
- **`execution/`**: schedules jobs, and starts and cleans up processes.
  - `executor/`: starts the training and inference workers.
  - `sandbox/`: runs harnesses and Harbor tasks in isolation.
- **`observability/`**: sends experiment metrics to W&B and traces to OpenTelemetry.
- **`integration/`**: code for an outside service that more than one package uses.
  - `tinker/`: Tinker code that Tinker training and Tinker serving share.

## Other files and folders

- `reef/cli.py` is the `reef` command. `reef/__init__.py` exports the public names.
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
   - each work queue is defined under `protocol/` and registered in `protocol/catalog.py`;
   - `storage/sql/` has one subpackage for each storage package;
   - every serving engine under `inference/engines/` has the same module for each role;
   - the Slime and Tinker training backends have the same module for each role.

To move a package to another layer, move its line to that layer and fix the imports that the new layer does not allow.
To add a recipe, a backend, a runtime or an adapter, see
[Extending Reef](https://reefinfra.ai/docs/contributing/codebase-structure/#extending-reef).
