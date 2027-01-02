# Regression properties and invariant checks

Run commands from the repository root in the development environment described in
[Development](../docs/contributing/development.rst). Use a full clone for the history index.
Install the updated dev extra for Hypothesis and Z3. The CPU test job in
[CI](../.github/workflows/ci.yml) gives the commands for the pinned client, training runtime,
CPU Torch, E2B, OpenTelemetry and other optional dependencies. Check the skip count when
comparing results across machines.

Run `verification/quickstart "$(mktemp -d)/reef"` for the CLI journey. It runs both README examples
against a local model stub, restarts Reef on the same data and checks that reading back each
scenario preserves the receipts and feedback without another model call. A new call then appends a
second pair to the original scenario. The output directory keeps `result.json` with both snapshots,
the JUnit report, the pytest log and the CLI version.

## New fixes

Use a `fix(scope):` commit and add a new top-level Hypothesis test in `tests/**/test_*.py`.
Use `@given`, check an observable result with `assert` or `with pytest.raises(...)`, and keep
the smallest failing case with `@example`. Verify that it fails on the old implementation.
No commit hash is needed. In a multi-fix branch, add each property in its fix commit.
For one fix a separate test commit in the same range also works.

```bash
python -m verification.fixes --base origin/main
python -m pytest -p verification.property_runs tests -m "not sandbox" -n 8 --junitxml=source.xml
python -m verification.fixes --base origin/main --junit source.xml
```

CI checks the PR head against the merge base and main pushes against the previous tip.
It recognizes commit and PR titles starting with fix, fixes, fixed, bug, bugfix or hotfix,
a `Fixes #123` reference or the PR's `bug` label. A manual dispatch can supply `fix_base`.
The source report must show at least two valid Hypothesis generation cases for every
parameter variant of each selected test. Skips, expected failures and example-only tests
do not qualify. Run these regressions without external services or sandbox privileges.
The check cannot identify undeclared fixes or judge whether a property captures the bug.

## Regression suite

Set `REEF_TEST_POSTGRES_URL` to a disposable PostgreSQL database. From a full checkout
with the CPU dependencies and Node 22 installed, run the linked tests and finite checks.

```bash
source .venv/bin/activate
export GIT_CONFIG_GLOBAL=/dev/null GIT_CONFIG_SYSTEM=/dev/null CI=1
python verification/history.py --nodes > /tmp/reef-nodes
python -m pytest $(grep '^tests/' /tmp/reef-nodes) tests/core/test_transition_proofs.py \
  tests/core/test_state_invariants.py tests/harness/test_harness_invariants.py \
  tests/train/test_training_invariants.py -n 4 --junitxml=/tmp/reef-source.xml
python -m pytest verification/retired --junitxml=/tmp/reef-retired.xml
python verification/history.py --full --junit /tmp/reef-source.xml --junit /tmp/reef-retired.xml
(cd docs/site && npm ci && npm run check:docs && npm run build && npm run test:site)
```

For the site, set `CHROME_BIN` to a local Chrome or Chromium executable or install the
Playwright browser with `./docs/site/node_modules/.bin/playwright-core install --only-shell chromium`.
The build requires GitHub statistics or a complete local cache.

For backfilling the historical inventory, place `# Fixes: 123456789` above the first
decorator or use `// Fixes: 123456789` above a Node test. Separate multiple prefixes with
a comma and a space. The hook checks adjacency and test shape. The full check requires
all fix titles through the audited revision, rejects unknown or ambiguous links and checks
the reported Python and Node results for skips, failures and missing tests. The Python check also
requires all top-level tests in `test_*_invariants.py` and `test_*_proofs.py`. CI reruns the offline
SDK modules after installing the optional dependencies and requires each module to run without skips. Retired tests execute
selected source from fixed Git revisions, sometimes with substituted dependencies.
They preserve old behavior separately from tests of the live package.

The Linux source job compares the adapter with the real Codex CLI pinned in `adapter.yaml`
using a local model server. It rejects skips and runs through any expected-failure marks.
It also installs `setproctitle` and rejects skips in the engine cleanup,
data store and file limit modules. For a manual CI run, enable `platform_checks` to
require the macOS Seatbelt tests, the two Docker Harbor rounds and the real Ray
tests using logical GPU allocations. These jobs need no model credentials.

## Proof boundaries

[Transition proofs](../tests/core/test_transition_proofs.py) check satisfiable preconditions
and ask Z3 for a violation of the joint postcondition. A model, an unknown result or a timeout
fails the check. Each model is an atomic transition with mathematical integers or real-valued clock readings. The tests in
the right column compare Reef behavior with concrete expectations.

A pull request link identifies the proposed implementation and the revision containing its companion
tests. Read that row as a conditional claim about the linked design. These proofs run independently
of those patches. At the reference revision `6b3e27707`, automatic notifications are in memory,
Git LFS checkout expiry uses a two-sweep grace period, and Responses frames are numbered on arrival.
The linked journaling, reader leases and completion buffer require their respective patches.

| Model | Claim and assumptions | Concrete checks under tests/ |
| --- | --- | --- |
| Rollout packing | Positive limits and non-negative input counts preserve capacity. Only a newly opened singleton can be oversized. | train/test_step_scheduling.py |
| Remainder policy | Given a whole-step prefix and a Euclidean remainder, dropping the tail preserves at least one full step and precisely the prefix before shuffling. | train/test_training_invariants.py |
| Scenario append | An accepted append advances one slot. Replays and conflicts leave the prior prefix intact. Payload identity follows the store's equivalence relation. | control/test_commit_properties.py |
| [Lost reply (#3583)](https://github.com/Human-Agent-Society/reef/pull/3583) | With one writer, an unmarked lost reply can cause a conflict at the occupied slot. Marking the operation before append and reloading under the store lock ensures the next attempt uses a free slot. | control/test_reef_concurrency.py and control/test_commit_properties.py |
| [Snapshot publication (#3583)](https://github.com/Human-Agent-Society/reef/pull/3583) | For immutable uploads with no head advance, excluding readers from append through sequence advance prevents mixed reads. Removing that exclusion admits a counterexample. | control/test_reef_concurrency.py |
| [Stopped suffix (#3581)](https://github.com/Human-Agent-Society/reef/pull/3581) | With retained templates, a cancelled item or a retry marker holds every unstarted position until resume. | control/test_evaluation_properties.py |
| Job takeover | With a stable identity, a run lock and a durable result before release, each successful run consumes its claim once and adoption preserves submission order. A crash before writing the result is excluded. | train/test_local_job_properties.py |
| [Automatic evaluation (#3584)](https://github.com/Human-Agent-Society/reef/pull/3584) | For an eligible SQL publication with a stable revision, a transactional journal and retained start key ensure that either a trigger is pending or exactly one admission exists. In-memory delivery lacks these guarantees. | control/test_new_artifacts.py and api/test_artifact_evaluations_settings.py |
| [Checkout lifetime (#3585)](https://github.com/Human-Agent-Society/reef/pull/3585) | POSIX shared and exclusive locks on the same validated marker inode exclude retirement through the final pinned read. Stale descriptors admit a counterexample without revalidation. | artifact/test_reef_git_lfs_workspaces.py |
| Retry admission | Every ready or blocked item is accounted for. A cap decrease cannot increase existing excess. | control/test_evaluation_properties.py |
| Worker return | Returning a claim leaves the failed-attempt count unchanged. Capacity deferrals are a subset of returns. | storage/test_work_queue_properties.py |
| Log rebasing | A fitting prefix and at most one terminal marker stay within the limit after removing a previous marker. | execution/test_attempt_properties.py |
| Flush retries | Each forced transient failure on one batch strictly decreases its remaining budget. | execution/test_attempt_properties.py |
| Activation | Two successful auto-activations of known commit numbers on one component choose the same maximum in either order. Manual restore is outside the model. | control/test_evaluation_properties.py |
| Worker exit | Under the worker lock, a retiring worker leaves a successor alone and can restart only for a registered scenario. | control/test_worker_lifetime_properties.py |
| Minimum scored count | With a reachable, monotone scored-share threshold, each search step retains the first qualifying count and shrinks the interval. | evaluation/test_numeric_properties.py |
| Endpoint retirement | A due stop stays due after clock rollback. One queue timestamp bounds a deferred retry by both backoff and the remaining deadline. | control/test_serving_worker_properties.py |
| Record eviction | With unique positive sequences and rows locked through deletion, replaying a scanned eviction cannot remove a replacement or charge twice. | storage/test_lifecycle_properties.py |
| Shared trajectories | With disjoint releases and no intervening writes, paging and release order preserve total bytes charged when the last reference leaves. | storage/test_data_store_pruning.py |
| [Process log (#3557)](https://github.com/Human-Agent-Society/reef/pull/3557) | Absolute offset zero includes earlier starts. Recording the launch size and seeking relative to it excludes the old prefix. With append-only output and serialized drains, each nonempty read reduces the initial backlog. | deploy/test_process_executors.py |
| [Trial cleanup (#3566)](https://github.com/Human-Agent-Society/reef/pull/3566) | When services share a lease file, an exclusive startup sweep cannot overlap a serving replica. The locks may have a gap before a replica acquires its shared lease. | deploy/test_service_properties.py |
| [Decoded stop strings (#3563)](https://github.com/Human-Agent-Society/reef/pull/3563) | Before the first eligible match, `StopBuffer.feed` in `reef/inference/engines/vllm/chat.py` holds up to the longest stop length minus one characters. Holding one fewer can leak a future match. | inference/engines/vllm/test_vllm_chat_capture.py |
| Responses numbering | Each emitted frame consumes one sequence number. Numbering alone permits out-of-order output indices. | inference/test_dialects.py |
| [Responses item order (#3338)](https://github.com/Human-Agent-Society/reef/pull/3338) | For unique completed item indices, inserting into `finished` and draining from `next_output` preserves a contiguous prefix. The pending set contains exactly the received indices beyond it. | inference/test_dialects.py |
| [Repeated prompts (#3567)](https://github.com/Human-Agent-Society/reef/pull/3567) | Automatic links to the oldest identical request add at most one retry per distinct length on a new path. Newest-copy selection at `6b3e27707` violates the bound on three identical requests. | core/test_trajectory_index.py |
| Tool announcements | For path-independent matches, the earliest path for each prefix stays optimal under skip and take transitions. | inference/test_chat_stream.py |

[Validator checks](../tests/core/test_state_invariants.py) enumerate 320 work-state tuples and
256 operation tuples through the real constructors with all remaining fields fixed. Changes
to the state or operation alphabets require updating these tables. No proof here establishes
a refinement from all Python executions to a model, distributed liveness or database isolation.

## Review and replay

```bash
python verification/history.py --ref HEAD /tmp/reef-history.tsv
python verification/contracts.py /tmp/reef-contracts.tsv
REEF_COMMIT=73321efe8 python verification/replay.py /tmp/reef-history.tsv 13871
REEF_SAMPLE=1 python verification/replay.py /tmp/reef-history.tsv 13871 -n 4
```

The history index uses the selected revision for the Git log and the current checkout for
test names and explicit property links. A unique surviving test name from a patch or hunk
header is a replay lead. Check the original diff before attributing coverage. Tests may have
moved, changed purpose or disappeared. The replay plugin sets the hash seed, shuffles the
selected items, omits smoke files and filters out sandbox-marked cases. The sample option
chooses one name per eligible commit before deduplication and parametrization. Omit both
environment variables to run every surviving lead from the three candidate categories.
This can take as long as a large portion of the original suite.

The contracts inventory scans tracked Python under `reef/` and `recipes/`. It lists explicit
assertions, immediate rejection branches and selected docstring sentences. Read each entry in
context. Several entries may correspond to one rule, while a cross-module assumption may have
no matching sentence or guard.

## Additional finite checks

The harness suite enumerates directory edits and head notification transitions. The
training suite enumerates turn ownership and batching configurations. The OpenAI relay
suite compares 16,000 stream and completion pairs with an independent subsequence
search. On a normal finish with valid final objects, complete announcements must survive
in order. Reusable fragments keep their IDs when they can extend that ordered prefix.
New calls follow all announced indices. Request text parts use the same line breaks
in serving and training. Generated reply fragments retain their sampled text.
