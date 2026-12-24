# The terminus adapter

`reef_terminus` is a harness adapter for Harbor's Terminus 2. Reef does not bundle it. With it, a harness method, such as
[Reefine](../../beta/reefine/README.md), evolves the rules, skills, commands, config and code of Terminus 2. The
[Meta-Harness recipe directory](../README.md) cannot use it: Terminus 2 does not run in the task's container.

From the repository root, in Reef's environment:

```bash
pip install -e recipes/meta_harness/terminus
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

Tasks run the Harbor task in local Docker by default. The run keeps the service's `DOCKER_HOST`, `DOCKER_CONTEXT` and
`DOCKER_CONFIG` (default `~/.docker`), because `HOME` points into the run. On macOS the run root is under
`~/.reef/runs`. Elsewhere it is in the temp directory; if Docker's VM does not share it, set `TMPDIR` for the service.

To run tasks in a remote Harbor environment, run the harness in the host's sandbox and pass the switch and the
credentials into it. For E2B, in the deployment file (`serve.yaml`):

```yaml
sandbox:
  harness-runs:
    provider: host
    egress_hosts: [api.e2b.dev]
    env_from: [REEF_TERMINUS_ENVIRONMENT, E2B_API_KEY]
```

Start the service with `REEF_TERMINUS_ENVIRONMENT=e2b` and `E2B_API_KEY`.

- **Modal:** allow `api.modal.com`, pass `MODAL_TOKEN_ID` and `MODAL_TOKEN_SECRET`, and set
  `REEF_TERMINUS_ENVIRONMENT=modal`.
- **The runtime** needs Linux, bubblewrap, Python 3.12+, and Harbor with the environment's extra (`harbor[e2b]`, or the
  `modal` package). The interpreter and local task directories must be visible inside the sandbox, for example under
  `/opt`.
- `egress_hosts` does not yet enforce a hostname firewall.

Reef refuses these before launch:

- local Docker under the sandbox executor;
- a remote environment without `egress_hosts`, or without its credentials in `env_from`;
- an `extension` file under any executor other than `sandbox`.

Such a tree still renders: the refusal depends on how the run runs, not on what the tree holds.

## Tests

```bash
pytest tests/recipes/meta_harness -k terminus
```

They need no model and no Docker. `test_real_terminus.py` runs a real task; its docstring gives the variables that it
needs.
