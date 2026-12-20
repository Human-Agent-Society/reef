# Mix harnesses across Harbor rollouts

Run the same model under Claude Code, Codex, Pi, OpenCode and Hermes Agent. Compare their rewards or collect
training examples with different names for the same MCP tools. A group shares one harness and one set of
names across its repeats.

## Preview the assignments

From a Reef source checkout with the [development dependencies](../../docs/contributing/development.rst)
installed, run the following command at the repository root. The preview reads task configurations locally.
It needs no running service, Docker or Node.js.

```sh
python -m tutorials.harness_mix.run --groups 20 recipes/basic/harbor
```

The first JSON line maps each group to its adapter, model API and alias seed. With [mix.json](mix.json),
the 20 groups use Claude Code 6 times, Codex 5, Pi 4, OpenCode 3 and Hermes 2. The planner takes the integer
part of each quota, then gives the remaining groups to the largest fractional remainders. It uses the seed to
break ties and shuffle group IDs. The proportions apply to assigned groups. Failed trials can change the
proportions among completed reports.

Pass `--config PATH` to use your own copy of the file. Set an adapter's weight to zero to disable it. Keep
the same seed, task directory names, group count and configuration to reproduce the assignments. Order does
not matter. Adding tasks can change earlier assignments. Save the first line with the experiment results.

## Choose a model and task

Use a running Reef scenario serving one model. List the APIs that model accepts in `available_apis`, in order
of preference. The planner selects the first supported by each enabled adapter and rejects an incompatible mix
before launching a task. It relies on your declaration and does no protocol conversion.

| Adapter | Accepted API values |
| --- | --- |
| Claude Code | `anthropic` |
| Codex | `responses` |
| Pi | `anthropic`, `openai`, `responses` |
| OpenCode | `anthropic`, `openai` |
| Hermes Agent | `openai` |

For example, an endpoint serving Chat Completions alone can run Pi, OpenCode and Hermes. Set the weights
of Claude Code and Codex to zero and use `["openai"]`.

The runner uses each adapter's default empty tree. To run your own trees, pass `--trees DIR` with a source
tree in a subdirectory named after each enabled adapter, such as `DIR/pi/` and `DIR/codex/`. Keep the
trees fixed for the experiment. Use distinct directory names for the tasks.

## Vary MCP names

For tasks with a fixed set of stdio tools, install the tutorial dependencies and build the two bundles
on the host with Node.js 22 and npm. The test starts a local server, lists its tools through the proxy,
calls an alias, checks the result and verifies replay.

```sh
npm --prefix tutorials/harness_mix install --no-package-lock
npm --prefix tutorials/harness_mix test
```

The runner copies the bundles into the task container. The task's original commands run there. Hermes
needs Node.js on the task image's PATH for the proxy. Reef supplies Node.js to the npm agents on glibc.
Pi uses a bundled extension for text results and reserves `extensions/reef_mix.ts`.

- `rename_server` changes the server registration name.
- `rename_tools` gives each tool a stable alias within its group and server. The proxy translates the
  alias back on calls. Arguments, schemas and descriptions stay intact.

The example accepts only stdio servers and snapshots their tools at startup. Use tasks that can be solved
from tool descriptions. Instructions, descriptions or results can still mention original names. Avoid
name-based permission policies that no longer match the aliases. This experiment measures robustness to
renaming and provides no confidentiality guarantees.

## Run and report

Start Docker, set `REEF_TOKEN` if the server requires it, and supply the URL, scenario, model and task
directory in the environment. Use a scenario intended for collecting reports. Each scored rollout sends
feedback to the scenario and can trigger its recipe.

```sh
python -m tutorials.harness_mix.run --reef-url "$REEF_URL" --scenario "$SCENARIO" \
  --model "$MODEL" --groups 20 --repeats 2 "$TASK_DIR"
```

This runs 40 trials sequentially. Each result line gives the group, repeat, adapter, API, alias seed,
reward, error and report IDs. Reef attaches the adapter, API, alias seed and repeat to the calls and
reports as labels. A missing report gives a nonzero exit status. Repeating a run sends new reports.
