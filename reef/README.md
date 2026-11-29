# The `reef` package

This file is the map of the code: the layer and the responsibility of each package of `reef/`, and its subpackages.
The `__init__.py` docstring of each package states its contract and how to extend it.

## Layers

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../docs/assets/codebase-layers-dark.svg">
  <img src="../docs/assets/codebase-layers-light.svg" alt="The packages of reef/ in four layers, from top to bottom: entry, control, domain and foundation. Each box is a package and lists its subpackages. Imports go down." width="680">
</picture>

A package imports from its own layer and from the layers below. It imports from no layer above, not even inside a
function. For the processes of a deployment, see the
[seven-service diagram](https://reefinfra.ai/docs/user-guide/split-services/).

## Packages

Each layer, its packages, and the subpackages of each package. Read the `__init__.py` docstring of a package for its
contract. [`tests/contributing/test_codebase_structure.py`](../tests/contributing/test_codebase_structure.py) checks
this tree, the diagram, the package docstrings and the imports against the code.

```text
reef/
  Entry                  how a command or an HTTP request reaches Reef
    deploy/              reef serve: the configuration of a deployment, and its processes
      routing/           the commands of a routed deployment
    api/                 the HTTP process of each service: app assembly, auth, streaming, pages
      routes/            the aiohttp routes
  Control                the loaded scenarios, their commits and their workers
    control/             the dispatcher of the loaded scenarios: record intake, training status
      scenario/          the state, commit order and recovery of one scenario
      workers/           the background workers of the dispatcher
      operations/        the operations that a client asks for, without HTTP
  Domain                 one package for each capability of learning, serving and agents
    recipe/              the recipe contract that a method implements, and its loading
      dataset/           built-in recipe: Slime trains on a prompt dataset
      generated_tasks/   built-in recipe: train on the tasks that a task generator makes
      sft/               built-in recipe: supervised fine-tuning on target responses
    samples/             the record-to-sample stage: which records train, and their samples
      service/           the samples service
      generator/         the generator service: writes Harbor tasks, checks and plays them
    train/               the training pipeline, the job loop and the training components
      sample2job/        the sample-to-job stage: the data of the next training job
      slime_backend/     Slime as a training component
      tinker_backend/    Tinker as a training component: remote LoRA training
      harness_backend/   harness evolution: evolves one harness tree
      types/             the commit and publication values of a job
    evaluation/          candidate evaluation, and the rules that decide what serves
      harness/           evaluates harness candidates and keeps their scores
    inference/           inference contracts, and the serving of published weights on engines
      sglang/            the SGLang engines
      vllm/              the vLLM engines
      remote/            engines on another host, controlled over HTTP
    routing/             the Semantic Router integration: manifest, preview and managed router
    harness/             a harness as a file tree, rendered for one agent, run and read back
      tree/              the tree, its checks and its rendering
      adapters/          one mapping for each agent: what Reef evolves, and how the agent runs
      runs/              one run of a harness, its model binding and its trajectory
      harbor/            an agent that plays Harbor tasks
      runners/           reef-native, the harness program that Reef ships
  Foundation             the shared mechanisms, which know no domain
    core/                shared value types, wire contracts, config parsing, root errors
      reports/           the typed report contracts
      tasks/             Harbor task values and split manifests
    storage/             the storage contracts of a deployment
      scenario/          the stored state of one scenario
      data/              the data store: the data items of every owner
      coordination/      the work queues, the served models and the control lease
      sql/               the SQLite and PostgreSQL implementations of the stores
    artifact/            the snapshot chain: snapshots, repository backends, components
    execution/           job scheduling, local processes and their cleanup
      executor/          starts the workers of the training and inference components
      sandbox/           runs harnesses and Harbor trials in isolation
    observability/       experiment tracking (W&B), record tracing (OpenTelemetry), metrics
    tinker/              the Tinker SDK pieces that Tinker training and Tinker serving share
```

Outside the packages:

- `reef/cli.py` is the `reef` command, and `reef/__init__.py` exports the public names. No package imports them.
- `recipes/` holds the methods, and `tutorials/` the runnable examples. `reef` never imports them, and the wheel does
  not ship them.
- `tests/` holds the tests ([`tests/AGENTS.md`](../tests/AGENTS.md) maps its suites), `docs/` the documentation, and
  `docker/` the images.

## Change the structure

Change the code and this map in one pull request. When a change adds, removes, renames or moves a package or a
subpackage, or changes what a package owns:

1. Update the package's line in the tree above, and the docstring of its `__init__.py`.
2. Align the tree and draw the diagram again:
   `.venv/bin/python .github/scripts/check_codebase_structure.py --write`.
3. Run `pytest tests/contributing/test_codebase_structure.py`. It fails when a package or a subpackage has no line,
   when a module imports from a higher layer, and when the diagram is stale.

To move a package to another layer, move its line in the tree, and move the imports that the new layer does not
allow. To add a recipe, a backend, a runtime or an adapter, see
[Extending Reef](https://reefinfra.ai/docs/contributing/codebase-structure/#extending-reef).
