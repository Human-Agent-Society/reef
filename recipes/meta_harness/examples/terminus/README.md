# The terminus adapter

`reef_terminus` is an example of a harness adapter in a Python package of its own. It adds Harbor's Terminus 2, which
Reef does not bundle. Read it to [write an adapter](../../../../docs/user-guide/connect-an-agent.rst#write-an-adapter).

No recipe directory uses it. A recipe directory such as [Meta-Harness](../../README.md) or
[Reefine](../../../beta/reefine/README.md) evaluates a harness in the task's container, and Terminus 2 does not run
there. The adapter serves a harness whose rules, skills, commands, config and code you
[run yourself](#run-a-published-tree-yourself).

From the repository root, in Reef's environment:

```bash
pip install -e recipes/meta_harness/examples/terminus
```

This:

- registers it as `terminus` on the `reef.harness_adapters` entry point group, so a deployment file names it with
  `harness.adapter: terminus`;
- installs the `reef-terminus` runner that its runs launch.

## How it works

Terminus 2 is a Harbor agent class, not a CLI. `reef-terminus` reads the tree from `REEF_TERMINUS_DIR`, configures
Harbor's `terminus-2` agent through `reef-eval`, and runs the one Harbor task (a directory or a registry id) that
`--task` names.

It writes the verifier reward and the ATIF trajectory under `REEF_TERMINUS_SESSION_DIR`: one trial file per run, which
`reef_terminus.trajectory.TrialReader`, the adapter's `sessions` reader, reads back.

How the tree maps to Terminus:

- `config` supplies constructor arguments; unknown keys are refused. `rules` supplies an `extra_instruction_paths`
  entry. `skill` and `command` are two `AgentConfig.skills` roots, and Harbor does not mark commands as commands.
- One extension file, `extensions/<name>.py`, may define `Agent(Terminus2)`. Rendering checks its syntax without
  running it.
- The binding keeps the served name in `model_name` and sets `llm_kwargs.custom_llm_provider` to `litellm_proxy`, so
  litellm sends the name unchanged. It passes `reasoning_effort`, the thinking budget and `llm_call_kwargs` in the body.
  A name that litellm does not list gets a context limit of 1,000,000 tokens.
- Refused routes: `llm_kwargs` fields that the binding does not write; `llm_call_kwargs` arguments that select an
  endpoint, provider, credential, model, fallback or logging callback (such as `base_url`, `model` and `fallbacks`);
  and `model` or `models` in `llm_call_kwargs.extra_body`.

## Run a published tree yourself

1. Save the `files` of `GET /reef/harness` under a tree root.
2. Write `terminus/config.json` with a client token of the scenario, which `reef token create <scenario> --expires-in
   30d` prints (any text when the service has no token). Your own run through Reef needs the scenario header, or Reef
   refuses it; evaluation runs call the upstream directly.

   ```json
   {
     "model_name": "<served model>",
     "api_base": "http://127.0.0.1:8901/v1",
     "llm_kwargs": {
       "api_key": "<client token>",
       "custom_llm_provider": "litellm_proxy",
       "extra_headers": {"x-reef-scenario": "<scenario>"}
     }
   }
   ```

3. Run one task:

   ```bash
   TREE_ROOT="$HOME/reef-harness/terminus"
   REEF_TERMINUS_DIR="$TREE_ROOT" \
     REEF_TERMINUS_SESSION_DIR="$TREE_ROOT/terminus/sessions" \
     REEF_TERMINUS_TRIALS_DIR="$HOME/reef-trials" \
     reef-terminus --task /path/to/harbor/task
   ```

The trial record under `$TREE_ROOT/terminus/sessions` holds the rewards and the trajectory. Docker must share the
trials directory with the host; with colima on macOS, use a path under your home directory. A trial with neither
reward nor verifier output is reported as a possible mount problem.

## Docker or a remote environment

`REEF_TERMINUS_ENVIRONMENT` names the Harbor environment of the task: `docker` (the default), `e2b` or `modal`.

- **Docker:** the runner uses the daemon of your `DOCKER_HOST`, `DOCKER_CONTEXT` and `DOCKER_CONFIG`.
- **E2B:** set `E2B_API_KEY`.
- **Modal:** set `MODAL_TOKEN_ID` and `MODAL_TOKEN_SECRET`, and install the `modal` package.

An `extension` file is Python that runs in the process of `reef-terminus`, outside the task's environment. So the runner
refuses a tree with one unless Reef runs it in its sandbox and the task runs in a remote environment. In a run of your
own, it always refuses such a tree. In a service, the sandbox is `sandbox.harness-runs`, here for E2B:

```yaml
sandbox:
  harness-runs:
    provider: host
    egress_hosts: [api.e2b.dev]
    env_from: [REEF_TERMINUS_ENVIRONMENT, E2B_API_KEY]
```

Start that service with `REEF_TERMINUS_ENVIRONMENT=e2b` and `E2B_API_KEY`. It needs Linux and bubblewrap.

Use this only with extensions that you trust. The extension runs in the process that holds `E2B_API_KEY`, and
`egress_hosts` is not a firewall: the process can reach any host.

## Tests

```bash
pytest tests/recipes/meta_harness -k terminus
```

They need no model and no Docker. `test_real_terminus.py` runs a real task; its docstring gives the variables that it
needs.
