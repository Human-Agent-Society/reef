# Agent Instructions for Reef

These instructions apply to AI-assisted work in `Human-Agent-Society/reef`.
`AGENTS.md` is the shared source of truth; `CLAUDE.md` is a relative symlink to
this file. Edit this file when updating shared instructions.

Read [CONTRIBUTING.md](CONTRIBUTING.md) for project policy. Follow any more
specific `AGENTS.md` in the area you change. Explicit user instructions take
precedence over repository guidance.

## Contribution workflow

- Inspect the working tree before editing and preserve existing user changes.
  Keep each change focused on the requested problem.
- Before opening an issue or pull request, search existing issues and PRs for
  overlapping work. Follow the RFC criteria in `CONTRIBUTING.md` for changes to
  architecture, public contracts, persistence, or project policy.
- Before drafting or updating an issue or RFC, follow
  [Issue and RFC writing](CONTRIBUTING.md#issue-and-rfc-writing). Keep the
  proposal concise; do not expand the design just to fill template sections.
- Reproduce bugs and inspect the relevant implementation before changing it.
  Avoid speculative fixes, unrelated formatting, and unnecessary abstractions.
- Before submitting a pull request, review every changed line against
  [Python style and design](#python-style-and-design),
  [Code structure and readability](#code-structure-and-readability), and
  [Naming and terminology](#naming-and-terminology), and fix any violation.
  Passing pre-commit does not replace this review; these rules are not all
  checked mechanically.
- When reviewing a pull request, check each new or changed type against
  [Define every type with mathematical rigor](CONTRIBUTING.md#define-every-type-with-mathematical-rigor).
  Report a definition that is not exact, complete, or consistent as a blocking
  finding.
- Before submitting a pull request that changes documentation, complete the
  [Documentation review checklist](#documentation-review-checklist) and fix
  any issues. Review the resulting sections in context, not only the diff.
- Use [.github/PULL_REQUEST_TEMPLATE.md](.github/PULL_REQUEST_TEMPLATE.md).
  Explain the problem, resulting behavior, compatibility impact, and actual
  verification results. Disclose non-trivial AI assistance. The human
  contributor remains responsible for reviewing and understanding the change.
- Keep credentials and private transcripts out of logs, fixtures, and commits.
  Follow [SECURITY.md](SECURITY.md) for vulnerability reporting.

## Codebase and boundaries

Reef connects inference, feedback, learning, and versioned delivery for model
weights and agent harnesses. The distribution is `reef-infra`; imports use
`reef`.

[`reef/README.md`](reef/README.md) is the map of the code: the layer and the
responsibility of each package under `reef/`, its subpackages, and the import
rule between layers. Read it, then the `__init__.py` docstring of the affected
package, to find the owner of a change.

- Keep the code structure and its map in step, in the same pull request. When
  you add, remove, rename, or move a package or a subpackage, or change what a
  package does, update its line in `reef/README.md` and the docstring of its
  `__init__.py`. Then run
  `.venv/bin/python .github/scripts/check_codebase_structure.py --write` to
  draw the layer diagram again.
  `tests/contributing/test_codebase_structure.py` fails when the page, the
  diagram, the docstrings, or the imports disagree.
- Services talk only through the work queues of the shared store. Define each
  `QueueContract` in its domain under `reef.core.work`. Register the same
  object in `reef/core/work/catalog.py`. Data uses this catalog for dispatch
  and the services reference. Keep storage, execution and lease management
  in the services. Each payload, result and progress entry is a `Message`
  (`reef.core.messages`).
  Build and read items only through the contract (`WorkKind.new_work`,
  `payload_of`, `result_of`, `progress_of`). Never read stored keys by hand.
  Document each message's `JSON keys:` in its docstring, and run
  `.venv/bin/python .github/scripts/check_service_reference.py --write` to
  regenerate `docs/reference/services.rst`.
- Reserve `reef.protocol` for values and interfaces that recipe and algorithm
  authors construct, read or implement directly. For each new public type,
  show the author task in an example or contract test. Keep this package
  importable with the standard library alone. HTTP, storage, work queues
  and runtime implementations belong in their owning packages.
- A package's `interfaces.py` lists the names that code outside Reef may
  import from it: the base classes of a store, a runtime or a backend, their
  values and errors, and the functions that assemble a service. Such code
  imports from these modules and from `reef.protocol` only. Define each name
  in its own module and list it in the `interfaces.py` of the same package.
  When a listed abstract class names another Reef class in a signature, list
  that class too. List each public error class of a module that has a listed
  name.
  Reef's own code imports from the defining module, never from an
  `interfaces.py`. To move or rename a listed name, change its line there in
  the same pull request and say so under Compatibility. To remove one, first
  move its users. `tests/contributing/test_package_interfaces.py` checks the
  shape of these modules.
- `reef/plugins` is the catalog of the plugin kinds (RFC #2285): one module
  for each kind, such as `data_store` or `inference_runtime`. A module lists
  the base classes of the kind, the classes that their signatures name, the
  errors, and the built-in classes. Its docstring says what Reef calls and
  when, and ends with the line of its base classes. When you add a base
  class for code outside Reef, add it to the module of its kind, or add a
  kind, and run `.venv/bin/python .github/scripts/check_plugin_reference.py
  --write`. `tests/contributing/test_plugin_kinds.py` checks the modules and
  the page.
- `reef/assembly` lists the parts that build a Reef service, for a deployment
  that hosts Reef in its own process: reading the settings, opening the
  stores, and building the application. A plugin does not use it. It has the
  shape of a module of `reef/plugins`, and the same test checks it.
- A file outside `reef/` names a Reef class in a `module:Class` reference
  through the interface of its package, such as
  `reef.samples.interfaces:SFTSamples`. This holds for the documents, the
  recipes and the workflows. List a built-in class that a user selects by
  reference in the interface of its package.
  `tests/contributing/test_class_references.py` checks the references.
- `reef.testing` holds tools for the tests of code outside Reef. Each tool
  is a whole operation for a test, such as "load this recipe file as control
  loads it". Do not use it to list names of other modules. A part of one of
  Reef's own services belongs in neither `reef.testing` nor an
  `interfaces.py`: give the test a tool in `reef.testing` that hides the
  part. A name that a plugin or a worker of a deployment calls in
  production, such as the context of a serving work, belongs in an
  `interfaces.py`.
- A package imports only from its own layer and from the layers below, at any
  scope. Fix an import that goes up by moving the shared code down, not by
  moving the import into a function.
- A training algorithm, such as a Slime or Tinker loss or a harness evolution
  method, is a built-in of its backend in `reef/train/<backend>/`, named by a
  short name. `recipes/` holds control recipes and the examples of the
  built-in algorithms, and does not ship in the Reef wheel. The core must not
  import `recipes`.
- Keep `reef-client` a separate, dependency-free protocol client. Harnesses
  consume `reef_client`; they should not need Reef's server or training stack.
- Keep the base installation usable on CPU. GPU dependencies belong to the
  supported training environment, and concrete adapters belong under their
  integration. Declare or pin third-party dependencies instead of copying them.
- Preserve provider request bodies, scenario isolation, receipt-to-feedback
  linkage, and artifact publication/recovery contracts.

## Development environment

Use `uv` and the repository virtual environment for Python work. Reuse an
existing environment; for a new checkout, the usual setup is:

```bash
git submodule update --init --recursive
uv venv --python 3.12
source .venv/bin/activate
uv pip install -e ".[dev]" -e ./third_party/reef-client
pre-commit install
```

Reef requires Python 3.12 or newer, one interpreter for `reef serve` and every
process it starts; CI tests 3.12. Git LFS is required for artifact/checkpoint work.

Training-related work may also need:

```bash
uv pip install -e ".[slime]"
uv pip install --no-deps --group runtime
```

The `slime` extra supplies Python-side adapter dependencies; the `runtime`
group pins Slime itself. Preserve `--no-deps` so the installation does not
replace the container's CUDA-compatible stack. Follow
[development](docs/contributing/development.rst) and [docker/README.md](docker/README.md)
for the environment required by the selected backend.

## Python style and design

- Follow `pyproject.toml`: Black and isort format at 119 columns; Ruff checks
  code and naming; mypy checks `reef`. Match nearby code and add types to new
  or changed interfaces.
- Prefer focused functions, data classes for values, and cohesive objects for
  state and lifecycle. Use composition and explicit abstract base classes for behavior.
- Do not use `typing.Protocol`, `typing_extensions.Protocol`, or `runtime_checkable`.
  Define an `ABC` and inherit it explicitly. CI checks all first-party Python files,
  including tutorials, Docker/docs/CI scripts, and root files, without baseline exceptions.
  Third-party code, local dependency/build trees, vendored benchmarks, published result
  programs, and golden fixtures are excluded; see the paths in
  [.github/scripts/check_python_design.py](.github/scripts/check_python_design.py).
- Do not use `TYPE_CHECKING`. Fix dependency direction or move shared contracts
  so annotation imports work at runtime.
- Do not model long-lived behavior as `Callable` constructor arguments,
  callable-valued fields, or callback containers. Use an explicit interface. Keep unavoidable
  third-party dynamic behavior local to its boundary adapter.
- Do not use `assert` or `del` statements in `reef/`; use explicit validation,
  exceptions, and mutation APIs. Test assertions are allowed.
- Use descriptive domain names and short comments that explain intent or
  constraints. Follow the Google-style documentation guidance in
  `CONTRIBUTING.md`.
- Do not bypass checks by adding broad suppressions or growing
  `.github/python-design-baseline.txt` to accommodate new violations.

### Code structure and readability

Apply these rules when writing or reviewing code. The
[Code Review Style Guide](https://github.com/zhaochenyang20/sglang-diffusion-routing/issues/32)
is a reference; the rules here take precedence where it differs.

- **Avoid fragmented functions.** Inline tiny helpers used only once or twice
  when they merely split up a continuous operation. Extract functions for a
  meaningful responsibility or substantial reuse, not to meet an arbitrary
  line limit. Keep related logic readable in one place.
- **Use ordinary identifier names.** Only functions nested inside other
  functions should use a leading underscore. Start other variables, fields,
  constants, module-level functions, and methods with an English letter.
  Preserve Python-required special names such as `__init__`.
- **Handle realistic failures.** Validate types and data at entry points, then
  rely on those contracts internally. Keep `try/except` blocks narrow and catch
  specific, expected failures only when there is a meaningful recovery or error
  translation. Do not add speculative fallbacks, repeated checks, or tests for
  impossible states. Tests should be concise and cover observable behavior and
  the operation's main failure modes.
- **Keep constants with their consumer.** If a constant is defined in one
  module solely to be imported by one other module, define it in the consuming
  module instead. Share constants when they have actual shared use; avoid
  unnecessary imports and separate modules for single-use values.
- **Describe types explicitly.** Do not use `Any` fields or annotations to
  bypass pre-commit, mypy, or other checks. Model the actual value types and
  interfaces instead of weakening annotations to silence failures.
- **Define each type with mathematical rigor.** For each new or changed type,
  state in its docstring the membership condition of its values (fields,
  domains, invariants) and its one purpose (the code that makes and reads the
  values). Define each operation on the type by the relation between its
  inputs and outputs. The definition must be complete, so that no value
  reaches an undefined state, and consistent, so that a subclass only adds
  conditions to its base class. Check the invariants at construction. Give each
  type one role, and split a type that has two. See
  [Define every type with mathematical rigor](CONTRIBUTING.md#define-every-type-with-mathematical-rigor).
- **Name the actual quantity or concept.** Variable and function names must
  express their domain, scientific, or physical meaning. Include units or
  representation where needed, such as `timeout_seconds`, `token_count`, or
  `weight_dtype`; avoid arbitrary abbreviations and vague placeholder names.
- **Make branches complete and shallow.** Use explicit `else` branches when
  choosing values, assigning variables, or returning alternative results.
  Guard clauses that return, raise, or continue early do not need `else`.
  Check types and invalid data early to keep the main path clear and avoid
  excessive branching or deeply nested `if/else` blocks.
- **Use explicit attributes and interfaces.** Do not use `getattr`, `hasattr`,
  or dynamic attribute mutation to guess object capabilities or add defensive
  defaults. Replace these patterns in code being changed with typed attributes,
  direct access, and explicit interfaces; fix the contract instead of probing
  for attributes at runtime.

## Naming and terminology

Prefer simple, conventional terminology already used in this repository.

Do not introduce abstract or uncommon terminology when a simpler name is sufficient.
In particular, avoid terms such as:

- ledger
- sidecar
- provenance
- evidence

unless the term is already established in the codebase or is the standard technical term for the concept.

Prefer concrete alternatives such as:

- metadata
- manifest
- record
- source information
- checksum
- validation result
- training metadata

When adding new concepts, reuse existing repository vocabulary before inventing new terminology.

Prefer concrete names over metaphors in code, UI text, logs, and documentation:

- Use `check` for a condition, `validation` for checking validity, and
  `evaluation` for running and scoring tasks instead of `gate`.
- Use `result` for an outcome, `selection_result` for a candidate selection,
  and `review_result` for a review instead of `verdict`.
- Name the actual operation or quantity: `evaluation_score`, `evaluation_tasks`,
  `result_html`, and "passed the checks" are clearer than metaphorical names.
- Apply terminology changes to identifiers, serialized keys, producers, consumers,
  tests, and documentation. New records should use the preferred keys. Preserve
  older records and callers with targeted fallback reads or API aliases where
  compatibility is needed; keep those legacy names at the boundary rather than
  spreading them through new code or displayed labels.
- Keep standard technical names such as neural-network gates and third-party identifiers.

## Writing style

Use an [ASD-STE100](https://www.asd-ste100.org/)-inspired style for replies,
documentation, comments, docstrings, and issue and pull request text.
Aim for "80% of the way to ASD-STE100": clear technical writing, without
requiring the full controlled dictionary or claiming formal compliance.

- Use short sentences, familiar words, and active voice. Make the actor and
  action clear. Give each instruction its own sentence.
- For English, aim for at most 20 words per instruction and 25 per descriptive
  sentence. Treat these as guidelines; preserve meaning and natural phrasing.
- Use the same term for the same concept. Preserve necessary technical terms,
  code identifiers, commands, and literal values.
- Keep conditions, exceptions, technical details, and uncertainty explicit.
  Split complex sentences instead of deleting information to shorten them.
- Keep each paragraph focused on one topic. Remove filler and repetition.
- For Chinese and other languages, apply the clarity principles without
  imposing English word counts or vocabulary restrictions.

## Documentation review checklist

Apply this checklist to documentation changes in `docs/`, READMEs, recipes,
and tutorials before submitting a pull request. Passing link, terminology,
and build checks does not establish readability.

Documentation is user-facing: each page should expose only the interface its
intended readers need. That interface varies by audience: workflows and
configuration for users, API contracts for callers, and extension contracts or
component boundaries for developers. Describe the behavior, guarantees, and
constraints readers must rely on. Omit implementation details they do not need
to use that interface correctly; moving those details to an advanced page does
not by itself make them relevant.

Every pull request must assess documentation impact; this does not require a
documentation change. Internal refactors and implementation-only fixes normally
need none when existing documentation remains accurate and sufficient. Explain
that in the template's `Documentation impact` section. When documentation changes,
state the reader question, updated pages, and actual verification, including
anything not verified. Refer to results in `Verification` rather than duplicating them.

- **Reader and purpose.** Identify the question the change answers and make
  the page's purpose clear near the start. Keep explanations concise while
  preserving necessary prerequisites, examples, and failure behavior. Update
  affected workflows, interfaces, and defaults; do not document each PR's
  implementation details. Keep implementation history and PR commentary in
  the PR or issue.
- **Content placement.** Keep each page focused. Put introductory workflows,
  task instructions, API reference, and developer contracts in their appropriate
  pages. Prefer revising existing explanations over appending sections; merge
  duplicates and remove obsolete text in the affected sections. Add content
  only for a reader need the existing text does not cover. Explain each concept
  in its owning page and link to it elsewhere. Update navigation and links when
  moving content.
- **Reading order.** Explain the main workflow and define concepts before
  relying on them. Introduce the normal path before optional modes, exceptions,
  and troubleshooting. A reader should not need to understand several
  internal types before learning what an operation does.
- **Findable details.** Organize sections around reader tasks or distinct
  responsibilities. Separate inputs, outputs, required behavior, and optional
  configuration. Use lists for parallel items and tables for comparisons;
  split paragraphs that mix different adapters, modes, or responsibilities.
- **Useful examples.** For task instructions, include prerequisites, commands
  or examples, and the expected result. For interfaces, explain inputs, return
  values, and relevant failure behavior. Match the detail to the page's purpose
  rather than forcing every page into one template.
- **Accuracy and plain language.** Check claims, defaults, names, and examples
  against the current implementation, tests, or actual runs. Preserve relevant
  constraints when simplifying prose. Use concrete descriptions and established
  terms; remove vague claims and redundant explanations. Optimize for reader
  understanding rather than minimum word count.
- **Final read-through.** Read the complete affected sections, and the whole
  page when changing its structure. Check transitions, duplication, and
  consistency with linked pages. Inspect rendered output when changing layout
  and run the applicable documentation checks. Report actual verification and
  any unverified examples in the PR.

Use these reviewed changes as examples of specific improvements, not as blanket
endorsements of every sentence or historical API detail:

- @yanxz: [#185](https://github.com/Human-Agent-Society/reef/pull/185) and
  [#561](https://github.com/Human-Agent-Society/reef/pull/561): introduce the
  workflow and its concepts before expanding modes and configuration.
- @yanxz: [#324](https://github.com/Human-Agent-Society/reef/pull/324): separate
  the core loop from advanced state details and move reference material to
  the pages that own it.
- @YihongT: [#606](https://github.com/Human-Agent-Society/reef/pull/606) and
  [#607](https://github.com/Human-Agent-Society/reef/pull/607): organize dense
  method and adapter descriptions by responsibility, with explicit inputs,
  outputs, and configuration mappings.

## Tests and checks

Read [tests/AGENTS.md](tests/AGENTS.md) before adding or moving tests. Place new
tests under their owning component, not directly under `tests/`. Keep
`tests/api/` for service contracts and service workflows. Update CI
selection and fixture paths with every move; preserve existing test coverage.

Start with the smallest existing suite that exercises the changed behavior.
Extend nearby tests and fixtures; check observable results and failure cases.
Public interface changes need contract tests. For training or performance
changes, include relevant evaluation or baseline comparisons.

```bash
# Focused test example; substitute the suite relevant to the change.
.venv/bin/python -m pytest tests/artifact/test_reef_artifacts.py -q

# Python checks (activate .venv first for pre-commit's local hooks).
pre-commit run --files path/to/changed_file.py
.venv/bin/python -m mypy

# Full checks before requesting review for Python changes.
pre-commit run --all-files
.venv/bin/python -m pytest tests/ -n 8
```

Run the full suite in parallel, as CI does. `pyproject.toml` selects
`--dist worksteal`, so `-n 8` spreads single tests, not files, over the
workers. Each test must pass alone and in any order: keep state in `tmp_path`,
allocate ports dynamically, and share a module-scoped fixture only for
read-only setup. `pytest-xdist` ships in the `dev` extra. Use `-n 0` for a
serial run when you diagnose a failure.

The full suite needs training dependencies even for collection. Some tests
skip unavailable optional runtimes; others import Slime and torch directly.
Use the [development checks](docs/contributing/development.rst#checks) and
[CI configuration](.github/workflows/ci.yml) to reproduce the needed environment.
CI uses `GIT_CONFIG_GLOBAL=/dev/null` and `GIT_CONFIG_SYSTEM=/dev/null` for
Git LFS test isolation. Record skipped or unavailable checks honestly.

For full-suite coverage on Python 3.12, use
`.venv/bin/python -m pytest tests -n 8 --cov=reef --cov-report=term`.
The configured coverage floor applies to the whole package, not a focused run.

Pre-commit includes repository-wide Python design, statement, and README
pairing checks even when invoked with `--files`. Review formatter edits and
keep unrelated working-tree changes intact.

## Area-specific guides and documentation

- Before adding a component, read
  [Extending Reef](docs/contributing/codebase-structure.rst#extending-reef).
- For recipes and examples, read [recipes/AGENTS.md](recipes/AGENTS.md) and the
  README of the recipe or algorithm. Keep examples self-contained.
- For harness adapters, read
  [Connect an agent](docs/user-guide/connect-an-agent.rst#write-an-adapter).
  Golden harness trees under `tests/harness/data/harness_goldens/` are
  test fixtures, including their instruction files; preserve exact output.
- For documentation site changes, read [docs/site/AGENTS.md](docs/site/AGENTS.md).
  With Node.js 22, run `npm ci`, `npm run check:docs`, `npm run lint`, and
  `npm run build` from `docs/site/`, matching the docs CI job.
- Diagrams use the fonts of the docs site: DM Sans for text, and DM Mono only
  for code such as a route or a path. The font files are in
  `docs/assets/fonts`. Change a generated diagram in its
  `docs/assets/render_*.py` script and run the script; do not edit its SVG.
- Keep `README.md` and `README.zh.md` synchronized. After reviewing both, run
  `.venv/bin/python .github/scripts/check_readme_i18n.py --write`, then
  `.venv/bin/python .github/scripts/check_readme_i18n.py`, and include the
  updated `README.i18n.yaml` with the change.
- The settings reference, `docs/reference/configuration-settings.rst`, is
  generated from the settings that the code declares; do not edit it by hand.
  Give each new setting a `help` text: it is the setting's description. After
  you add or change a setting, run
  `.venv/bin/python .github/scripts/check_settings_reference.py --write` and
  include the updated page with the change.
- Update affected API, configuration, and user documentation alongside code.
  Keep this guide concise and link detailed rules to their owning documents.
