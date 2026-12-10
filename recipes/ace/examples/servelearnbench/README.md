# ACE on ServeLearnBench

This example connects ServeLearnBench's original agent, stream and scorer to
Reef's ACE method. It also runs the benchmark's frozen, empty-context Blind
baseline. It is an evaluation of **Reef ACE**, not a reproduction of the ACE
paper. See [the method audit](../../AUDIT.md) for that separate experiment.

The optional dependency is pinned in [requirements.txt](requirements.txt).
The driver supports the six banking and retail scenarios, whose graders are
deterministic. Pitch needs a separately configured judge and is not included.

## Existing components used

| Responsibility | Owner |
| --- | --- |
| Agent loop, native tools, stream order, score, result JSONL | `servelearnbench.Runner`, agent and scorer |
| Forward streaming calls and collect receipts | `reef.harness.capture.CaptureProxy` |
| Preserve native provider requests and streamed responses | Reef's external-provider HTTP integration |
| Report, source-tree reads and manual training requests | `reef_client.ReefClient` and existing HTTP routes |
| Convert a final receipt and score into one complete trajectory | `ReportSamples` |
| Select the report's exact sample for a request | `TraceJobData` |
| Schedule steps, persist method state, validate and publish rules | `HarnessEvolutionRecipe` / harness backend |
| Reflection, curation and playbook updates | Reef's built-in `ace` method |
| Local process ownership, deadlines and shutdown on Volt | `reef.execution.processes.ProcessScope` |

`run.py` only adapts the benchmark hooks to these components. It does not call
`ACE.run` directly, copy the method's state, rebuild an agent loop, or implement
a second training scheduler. The `pi` setting chooses the source-tree validation
contract; the actor is ServeLearnBench and no pi task is executed.

The example has two configuration files:

- [serve.yaml](serve.yaml) is the deployment file that `reef serve` reads. It
  holds no recipe or model. Its `harness` section sets the `pi` adapter and the state
  directory.
- [recipe.yaml](recipe.yaml) is the recipe file. It names the scenario model
  through `REEF_MODEL`, selects `HarnessEvolutionRecipe` with the built-in `ace`
  method, sets `training_mode: manual` and limits a step to two model calls.
  Its evaluation policy is `none`, so each valid update is published without
  extra task runs. It sets no seed, so each comparison starts from empty rules.

`run.py` mounts the recipe file on each scenario that it creates, as
[`reef scenario mount`](../../../../docs/user-guide/recipes/recipe-file.rst#mount-a-recipe-on-a-scenario)
does. Its `--model` argument supplies the model for both scenarios and the
benchmark actor, overriding any existing `REEF_MODEL` value.

Reef's current [native vLLM integration](../../../../reef/inference/engines/vllm/__init__.py)
buffers a turn before returning stream frames. This benchmark instead uses the
existing [external-provider HTTP path](../../../../reef/inference/http.py) to
preserve native streaming tools and usage. The Volt script supplies the pinned
provider command; `ProcessScope` supplies its process ownership and shutdown.

## Setup and run

Use the repository's Python 3.12 environment, including `reef-client`, as in
[development](../../../../docs/contributing/development.rst). From the repo root:

```bash
source .venv/bin/activate
uv pip install -r recipes/ace/examples/servelearnbench/requirements.txt
export REEF_UPSTREAM_URL=https://your-provider.example
export REEF_MODEL=your-exact-model-id
# Set REEF_UPSTREAM_API_KEY using your existing secret setup.
# Optionally set REEF_TOKEN to authenticate the local Reef service.

bash recipes/ace/examples/servelearnbench/run.sh \
  --scenario banking_l1 --method blind --reef-scenario slb-blind-001 \
  --out .reef/slb/blind-001.jsonl
bash recipes/ace/examples/servelearnbench/run.sh \
  --scenario banking_l1 --method ace --reef-scenario slb-ace-001 \
  --out .reef/slb/ace-001.jsonl
```

`REEF_UPSTREAM_URL` is the prefix before `/v1`; Reef appends the native request
path. Both runs must use the same provider model, decoding configuration, task stream
and seed. The provider must support native tools, streaming and streamed token
usage. `--reasoning-effort default` omits that provider parameter; otherwise the
default is `high`, as in the pinned benchmark. The default block size is **1**:
one serving episode followed by one ACE update. Record any changed block size
and use it consistently across learning comparisons.

Use `--windows 0` for a diagnostic run before a full scenario. This is still a
whole benchmark window, not a one-call connectivity check. Subsets are not full
benchmark scores. Each invocation requires a new output file and a new Reef
scenario; use a new name after an interruption. Resume is deliberately absent
because upstream resume replays learning blocks into a reconstructed method,
whereas Reef persists them already.

The launcher starts Reef on loopback port 8900, waits for readiness and stops it
on exit. All children use `.venv`'s interpreter. Set `REEF_WORK` to an absolute
path to change its local record/artifact directory. To use a service already
running with this deployment file, invoke `run.py` with `--reef-url` instead.
`run.py` mounts the recipe, so the service must accept the service token in
`REEF_TOKEN`, or run without a token. Keep the work
directory private: it contains model transcripts. Credentials are not written
to the benchmark configuration.

## Run the complete first window on Volt

[volt-qwen3-32b.yaml](volt-qwen3-32b.yaml) runs Qwen3-32B, Reef and the benchmark
on one ARM64 worker with **two GB200 GPUs**. The model uses tensor parallelism 2,
BF16 weights and KV cache, and the pinned vLLM 0.11.0 image and model revision.
Reef uses a separate Python environment, leaving the image's CUDA packages intact.

The job runs the synthetic model compatibility check, then the native Blind
baseline and Reef ACE sequentially for `banking_l1 --windows 0`. Each arm uses
one worker and a fresh scenario. The benchmark requests 65,536 output tokens;
Qwen thinking remains enabled with temperature 0.6, top-p 0.95, top-k 20 and
min-p 0. Total context is 131,072 using static YaRN factor 4 from 32,768, as
specified by [Qwen](https://huggingface.co/Qwen/Qwen3-32B#processing-long-texts).
Static YaRN can affect short-context quality; report this as a Qwen/YaRN
experiment, not the paper's DeepSeek-V3.1 result.

The server has 16 sequence slots because setting one slot triggers the pinned
engine's [FlashInfer startup bug](https://github.com/vllm-project/vllm/issues/24858).
Benchmark concurrency remains one. Actor, reflector and curator share the same
endpoint. The external-provider integration preserves the native streaming
responses and token usage.

Prepare an explicit bundle from the repository's Python environment. Install
`uv` on the local PATH first. The script builds Reef, the local `reef-client`
submodule and the pinned upstream benchmark as wheels. It includes only those
wheels, tracked ACE example files, dependency constraints and a source/checksum
manifest. The built-in ACE method and its prompts ship in the Reef wheel.
Add new example files to Git before bundling; untracked files are excluded.
The source metadata hashes both staged and unstaged changes relative to HEAD.
Keep records, transcripts and credentials outside the tracked source. The local
virtual environment is excluded. Use a new destination each time.

```bash
source .venv/bin/activate
bash recipes/ace/examples/servelearnbench/prepare_volt.sh .reef/slb-bundle-001
volt job submit recipes/ace/examples/servelearnbench/volt-qwen3-32b.yaml \
  --project YOUR_PROJECT --name reef-slb-qwen3-32b-UNIQUE --tar .reef/slb-bundle-001
volt job logs JOB_ID
```

No SSH tunnel or local runner must remain connected. The job records progress
counts in its logs and writes results under `/volt/artifacts/reef-slb`. Reef's
`ProcessScope` owns the model and runner process groups, stops them on failure,
and allows 20 seconds for graceful shutdown before killing remaining children.
The campaign has a seven-hour deadline after installation; the Volt job has an
eight-hour hard limit, leaving time for setup and artifact collection. Normal
completion ends the job immediately.

Retrieve the archived output after the job becomes terminal:

```bash
volt job artifacts JOB_ID .reef/slb-results-001
```

The downloaded worker directory contains `reef-slb/`: result JSONL, the full
Reef record store and artifact repository in `reef.tar.gz`, model/runtime logs, `status.json`,
`summary.json`, and source/package metadata. `summary.json` publishes a held-out
comparison only when both processes succeed, all 41 Blind tests, 84 ACE serving
episodes and 41 ACE tests are present, both arms have the same test task IDs,
and all 84 learning outcomes are free of errors. Completion also requires the
archive to finish; terminal status records each arm's final episode count.
Partial outputs stay available without being presented as a score.
An installation failure leaves `status.json` and `install.log` instead.
The archive preserves Reef's private file permissions while allowing Volt's
artifact uploader to read the archive. Extract it with `tar -xzf reef.tar.gz`
inside the downloaded `reef-slb` directory when inspecting the saved state.

A failed CPU job has verified that Volt archives these files after a normal
process error. Abrupt worker loss can still interrupt artifact collection;
this driver does not resume interrupted streams. Preserve such output and use
a new scenario and bundle for a fresh run. Reconcile the job name before
retrying an uncertain submission to avoid duplicate GPU hosts.

## Evaluation boundaries

The [pinned benchmark protocol](https://github.com/Infini-AI-Lab/ServeLearnBench/blob/57aa919b5ae71d60c38a7ed559262447406f1e8b/docs/protocol.md)
controls the actor and feedback. Only serving scores train ACE. Test inference
uses a separate, manual-mode scenario named `<reef-scenario>-test`. Its records
receive no reports or training requests and never enter the learner's scenario.
Both scenarios preserve native streaming and use the same model configuration.
Separate scenarios keep test records available for inspection without admitting
them to the learner's samples.
The driver does not read hidden answers, drift variables, grading details or future
tasks into context or reflection. No extra graded replay is used for candidate
selection; the recipe file's `none` evaluation policy publishes validated updates.

All episodes in a serving block read the same published rules. After the block,
updates consume its trajectories in order. Test episodes read the rules after
that window's serving updates. Blind follows the benchmark's `learns=False`
schedule: test episodes only, always with empty extra context. This is the
official Blind baseline; serving accuracy is not available for it.

The bridge fixes `workers=1`, since a single client changes between serving and
test proxies. A missing receipt, missing token usage, retry that produces
extra captures, failed update or timeout stops learning with an error. A run
that stops is incomplete and must not be reported as a complete scenario.

## Verification and results

```bash
.venv/bin/python -m pytest tests/api/harness/test_servelearnbench_ace.py \
  tests/recipes/ace tests/train/harness_backend/methods/ace -q
```

The service test uses local canned model responses, creates both scenarios
through the driver and real HTTP route, and checks their model binding. It
exercises the real receipt, sample, manual-request and publication path. It
checks that learned rules reach the next episode and test records stay isolated
from learning samples.
It does **not** measure model quality. Source and installed-wheel CI install the
pinned optional benchmark dependency so these cases run rather than skip. Campaign tests check matched
test sets, complete outcomes, final counts, archive failure and process cleanup.

[The recorded Qwen3-32B experiment](RESULTS.md) completed the first banking_l1
window: Blind scored 27/41 and Reef ACE 24/41 on the same held-out tasks.
It ran on the recorded older Reef base; the current main compatibility checks
are separate from that measurement. One window and one run do not establish a
full benchmark result or a general improvement.

For a real experiment, retain the result JSONL, Reef commit and dependency
revision, exact model identifier, decoding settings, block size, selected
windows, repeat identifier, final artifact and method call records. Report each
window's held-out score and the upstream aggregate alongside Blind. Separate
actor tokens from reflection/curation tokens; benchmark JSONL counts only the
actor. Repeat complete streams with independent fresh scenarios, and report
variation as well as the mean.

## Compute

An external model API needs **zero local GPUs**; ACE changes context, not model
weights. A scored serving episode adds two method calls, reflection and
curation, to its actor calls. Blind has only test actor calls. Measure tokens
and elapsed time on a diagnostic window before approving a complete run.
Self-hosted GPU memory depends on the chosen model, context length and serving
concurrency; this example deliberately fixes concurrency to one.

At the pinned revision, `banking_l1 --windows 0` contains 84 serving and 41 test
episodes. With one actor call per episode and two valid ACE method calls per
serving episode, ACE plus Blind takes 334 calls. Actual multi-turn actors need
more. The full `banking_l1` has four windows, 336 serving and 178 test episodes;
the same lower-bound calculation is 1,364 calls for the pair. Token counts and
provider pricing, rather than GPU count, determine the API budget.
