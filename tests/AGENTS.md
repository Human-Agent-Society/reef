# Test organization

Choose the suite that owns the behavior under test. Extend an existing relevant
module before adding another. Keep new test modules out of the `tests/` root.

## Directory map

| Directory | Responsibility |
| --- | --- |
| `artifact/`, `storage/` | Artifact repositories, scenario components, and record persistence |
| `core/`, `control/` | Shared value contracts, scenario lifecycle, dispatcher coordination, and commit recovery |
| `execution/`, `inference/`, `train/` | Worker executors, inference contracts and integrations, and the training pipeline |
| `sandbox/` | Shared execution, environment contracts, isolation, file transfer, and cleanup |
| `slime_backend/`, `tinker_backend/`, `spindle_backend/` | Contracts specific to a training backend |
| `samples/` | The samples class of the training pipeline, the samples worker, and the generator |
| `evaluation/`, `harness/`, `observability/` | Candidate evaluation, harness execution, and tracking |
| `recipe/` | Shared recipe contracts and built-in recipes from `reef/control/recipe/` |
| `recipes/<recipe>/` | Cookbook methods and their examples; use the method name for beta recipes too |
| `api/` | HTTP contracts and service workflows across components |
| `deploy/` | Deployment configuration, process startup, executors, and component selection |
| `routing/` | The Semantic Router integration: routing policy, lifecycle, and the routing deployment |
| `cli/`, `reef_client/` | CLI behavior and the separate `reef_client` package |
| `contributing/` | Repository policy, documentation, and checks across shipped examples |
| `plugin_contracts/`, `packaging/` | Plugin boundaries and installed-package verification |
| `smoke/` | Opt-in runs against real harnesses and external services |
| `support/` | Shared fixtures and helpers; no collected test modules |

Keep component tests with their owner even when they use a dispatcher or a
service fixture. A test belongs in `api/` when it checks the service
contract or the service's coordination of several components.

Two suites group related modules in subdirectories:

| Subdirectory | Responsibility |
| --- | --- |
| `inference/engines/sglang/`, `inference/engines/vllm/` | Behavior of one serving engine |
| `api/harness/` | Harness routes, the evolution recipe, client sync, and vendor installs |
| `api/inference/` | Inference routes, served artifacts, traffic weights, and streams |

Keep contracts that all engines share in `inference/`. Keep contracts across
service components in `api/`.

Use markers for `unit`, `integration`, `acceptance`, and `sandbox`; do not add a
second directory hierarchy for those categories. A mock-based test stays with
its component, even when the real component needs a GPU.

## Fixtures and imports

- Keep fixtures in the nearest applicable `conftest.py`. Reuse scoped support
  modules for helpers shared across suites.
- Do not introduce imports from collected test modules. Extract the shared
  helper when adding a new consumer; avoid unrelated helper rewrites.
- Import test helpers through `tests.<owner>`. Pytest uses importlib mode, so
  test directories do not shadow production or third-party packages.
- Make each test pass alone and in any order. CI runs `pytest -n 8` with
  `--dist worksteal`, so tests of one file run in different processes. Keep
  files in `tmp_path`, allocate ports dynamically, and share a module-scoped
  fixture only for read-only setup.
- Merge tests that repeat an expensive setup (a subprocess, a Git
  repository, a service start) only to check another property of the same
  result. Parametrize tests that differ only in their input.
- Run the script of a recipe's round with `tests.support.script_process`, which
  does not start an interpreter for each script. To test an attempt after a
  stop, let one run stop after several calls in turn
  (`tests.support.script_stops`): each further run costs all its rounds.
- Keep test data beside its consuming suite. Harness golden trees are exact
  fixtures; their instruction files are data, not repository instructions.

## Moving and verifying tests

Update imports, resource paths, fixture scope, CI selection, and documented
commands together. Compare collected test IDs through an old-to-new path map,
including parameters and markers. Keep assertions and fixture contents intact
during a directory-only migration.

`packaging/wheel-tests.txt` lists the modules run against installed wheels.
Update it when moving a listed module or adding a wheel-compatible contract.
These tests run outside the checkout and must not import Reef from source.
The source job still collects all of `tests/`. The sandbox job collects only the
files that write `pytest.mark.sandbox`; the source job fails when a test gets
that marker in another way.
A pull request runs these contracts when a change can make the wheel differ
from the source tree, or can make the listed modules, their helpers, or recipes
need a package outside the wheel; `.github/scripts/select_wheel_suite.py`
lists those changes. Pushes to `main` always run them.

Run `python .github/scripts/check_test_layout.py` from the repository root.
The check rejects misplaced test modules and invalid wheel-suite entries; it
also runs through pre-commit in CI. Update this map and the check together when
adding an owner directory.

Apply placement rules to new tests. Keep moves of existing tests in focused
cleanup changes rather than unrelated feature PRs.
