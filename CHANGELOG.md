# Changelog

This file lists the changes to Reef's public surface: what a recipe, a deployment file or a client writes. The
[compatibility policy](docs/contributing/development.rst#compatibility) says what is public and how a public name
changes. Every other change is in the commit history.

## Unreleased

### The recipe contract

A recipe is four classes, each with one base class, all exported by `reef.recipe`:

| Attribute | Base class | You implement |
| --- | --- | --- |
| `report` | `Report` | the fields of a report |
| `samples` | `ReportSamples` (root `Samples`); `jobs` with `Jobs` for the data of a job | `make_sample(context)` |
| `algorithm` | `WeightAlgorithm` (`SlimeAlgorithm`, `TinkerAlgorithm`) or `HarnessAlgorithm` | `prepare_job` and the loss, or `run(job)` |
| `evaluation` | `Evaluation` | `accepts(scores)` |

### Renamed (the older name still works)

| Older name | New name | Since |
| --- | --- | --- |
| `ReportBase` | `Report` | #1799 |
| `Record2Sample` | `Samples` | #1799 |
| `Sample2Job`, `Sample2JobSettings` | `Jobs`, `JobsSettings` | #1799 |
| `Algorithm`, `BackendAlgorithm` | `WeightAlgorithm` | #1814 |
| `TinkerLoss` | `TinkerAlgorithm` | #1794 |
| `Method`, `MethodJob` | `HarnessAlgorithm`, `HarnessJob` | #1814 |
| deployment key `recipe.objective` | `recipe.algorithm` | #1790 |
| deployment keys `pipeline.record2sample`, `pipeline.sample2job` | `pipeline.samples`, `pipeline.jobs` | #1803 |
| HTTP field `record2sample_config` | `samples_config` | #1803 |
| contract key `sample2job` (and `processor`) | `jobs` | #1803 |

### Added

- A weight recipe names its `evaluation` class; the default, `AlwaysActivate`, serves every version at once (#1794, #1795).
- A weight recipe has a default jobs class, `DistillJobData`: a recipe names `jobs` only to arrange the samples of a job (#1796).
- A Slime algorithm names its worker functions on its class (`loss`, `token_loss`, `token_advantages`, `before_train`, `at_worker_start`); the training service checks each reference against the module's source when Reef starts (#1797, #1813).

- A Slime algorithm declares its options as one dataclass, `settings_type`; the base class makes its flags, writes the values on Slime's arguments and checks `bind`'s config (#1818).
- An older name of a public Python name warns with a `DeprecationWarning`, and an older deployment key or HTTP field logs a warning once (`reef.core.compat`).

### Removed (a class that still uses it is refused with the replacement)

- `@worker_hook`, `worker_module`, `required_objective_hooks` of a Slime algorithm, and the worker attribute `before_step` (now `before_train`) (#1813).
- The Objective classes (`SlimeObjective`, `TinkerObjective`, `BackendObjective`, `SftObjective`, `SlimeDatasetObjective`) and the recipe attribute `objective`: a job's `objective` parameter resolves to one algorithm class (#1817).
- `requires_driver_options` and `missing_driver_options_message` of a Slime algorithm, which no algorithm set (#1818).
- `Jobs.status()` (#1803).

### Unchanged on purpose

The job parameter `objective`, the harness deployment key `evolution.method`, and the stored scenario setting
`record2sample_config` keep their names: deployments and an external training component read them.
