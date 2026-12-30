# SkillLibrary

SkillLibrary turns scored agent runs into procedural skills for pi. Each skill gives a procedure, a check to run
before trusting the result, and a known bad result that should fail the check. A skill from a failed run must improve
a replay of **that same task**. Later failures can trigger replays that retire a harmful skill.

## Run the example

You need a Reef checkout, Docker on the Reef host, an OpenAI-compatible endpoint and a client that reports scores.
[The deployment](examples/serve.yaml) uses pi and a model server at `http://127.0.0.1:8000`. Set
`REEF_UPSTREAM_API_KEY` if the endpoint requires it. From the checkout root on Docker Desktop, run

```bash
touch ~/.reef-token && chmod 600 ~/.reef-token
[ -s ~/.reef-token ] || openssl rand -hex 32 > ~/.reef-token
export REEF_TOKEN=$(cat ~/.reef-token)
reef serve -c recipes/skill_library/examples/serve.yaml
```

On Linux, add `--reef.host 0.0.0.0 --reef.recipe-api-url http://172.17.0.1:8900` if that is your Docker bridge
address. Keep the token private because other machines can then reach Reef.

In another terminal, use the model name of your endpoint in place of `qwen3-8b`. Choose one of the following setups.

### Learn from successful reports

```bash
export REEF_TOKEN=$(cat ~/.reef-token)
reef recipe run skill-library recipes/skill_library/recipe --model qwen3-8b
```

With the default empty benchmark, failures add nothing and no ablations run. Successful reports can add
unverified skills.

### Enable verification and ablation

Use a Harbor benchmark with a verifier for each task. If you already have a scenario with a benchmark in its
`train` split alone, use the last command with those names. To start from scratch with a gzip archive of your
Harbor task directories named `tasks.tar.gz`, run

```bash
export REEF_TOKEN=$(cat ~/.reef-token)
api=http://127.0.0.1:8900/reef
auth="Authorization: Bearer $REEF_TOKEN"
json="Content-Type: application/json"
curl -f -X POST "$api/scenarios" -H "$auth" -H "$json" -d '{"name":"skill-library","model":"qwen3-8b"}'
metadata='%7B%22benchmarks%22%3A%5B%22practice%22%5D%7D'
curl -f -X POST "$api/namespaces/skill-library/data/tasks?metadata=$metadata" \
  -H "$auth" -H 'Content-Type: application/gzip' --data-binary @tasks.tar.gz
curl -f -X PUT "$api/namespaces/skill-library/scenarios/skill-library/benchmarks/practice" \
  -H "$auth" -H "$json" -d '{"split":"train"}'
reef recipe run skill-library recipes/skill_library/recipe --config '{"benchmark":"practice","repeats":2}'
```

### Report a run

[Connect an agent](../../docs/user-guide/connect-an-agent.rst) to the scenario. Send the score to
`POST /reef/report` with the service token and `x-reef-scenario: skill-library`. For example, a report body for
a successful run looks like this

```json
{"references":["<receipt of the last model call>"],"score":1.0,"feedback":"The totals match."}
```

Use the final receipt of each conversation. Feedback can be text or an object and is optional. A report needs a
finite score, retained calls and a user prompt. The recipe skips overlapping references and remembers the last
1,000 call IDs to skip repeated reports. The **last nonempty user message** must match exactly one
`instruction.md`, including whitespace, for a replay. The script downloads the benchmark tasks to match their
instructions. It never uses a model's guess about the task or the original reported score as the replay baseline.

Use `reef recipe status skill-library` to inspect the run and `reef recipe stop skill-library RUN_ID` to stop it.

## What it trains

Only the harness changes. Each entry becomes `skills/sl-<slug>/SKILL.md`. The agent reads the descriptions and
opens the skills that fit its task. The recipe owns `skills/sl-*` and preserves all other files.

1. Gather `job_samples` scored runs and sort them by increasing score, preserving report order for ties.
   Learn from the first `max_runs_per_step` if limited. The cursor advances over the whole batch.
2. Ask the extractor once per run for at most one skill and any implicated names. It sees the current library,
   the transcript without system messages, the score and feedback. Reasoning ends at the first `</think>`.
   A skill needs all five fields in [the prompt](recipe/src/prompts/induce.md). Credentials and instruction
   overrides are screened out. Reusing a name revises its skill and preserves the counts.
3. For a replayable failure, remove each implicated skill in turn and compare that harness to the current library.
   A higher mean without the skill gives it a loss. A higher mean with it gives it a win. Either difference must
   exceed `min_margin`. Ties, smaller differences and missing means give neither. This works even if the extractor
   proposes no skill.
4. Replay a failed run's task with the candidate and with the current library. Only a strict improvement greater
   than `min_margin` admits the candidate, marks it verified and adds one win. Average only scored rollouts.
   Successes skip both kinds of replay and can teach unverified skills when `keep_unverified` is enabled.
5. After the whole batch, retire skills with `losses - wins >= max_losses`. To fit `max_skills`, drop unverified
   skills first, then those with fewer net wins, then older ones.
6. Propose only the final changed tree. Each comparison uses two harness artifacts on one task ID. Reef validates
   trees on import. Intermediate imports stay inactive. Each comparison costs up to `2 × repeats` rollouts
   with an effective minimum of one per side.

A batch can span rounds while evaluations finish. Run state holds the cursor, pending work and the library for
each serving version, including counter changes that leave its files unchanged. Action keys let a retry find the
same evaluation. If a different harness starts serving during a wait, the batch starts over on that harness.
A fresh recipe run can recover well-formed skill texts from the harness, with zero counts and unverified status.
Reef limits each state value to 1 MiB. Keep batches and the library small enough for the progress checkpoint.

## When to use it

Use SkillLibrary when a client can score its work and replayable tasks can check procedures. For lessons from
unscored sessions, see [ReasoningBank](../reasoning_bank/README.md) and [ACE](../ace/README.md).

## Configuration

Override [recipe.yml](recipe/recipe.yml) with `reef recipe run --config`.

| Key | Type | Default | Meaning |
|---|---|---|---|
| `job_samples` | integer | 1 | Scored reports per batch, 1 to 1,000 |
| `extract_model` | string | `active` | Serving model or a name under `inference.models` |
| `model_timeout_s` | number | 600 | Seconds per call, above 0 and at most 1,500 |
| `success_score` | number | 1.0 | Minimum score for success |
| `benchmark` | string | empty | Training benchmark for replay. Empty disables replay |
| `repeats` | integer | 0 | Rollouts per tree, 1 to 64. Zero uses one |
| `min_margin` | number | 0.0 | Nonnegative margin that a gain must exceed |
| `keep_unverified` | boolean | true | Admit candidates from successes |
| `max_runs_per_step` | integer | 0 | Runs learned from per batch. Zero removes the limit |
| `max_ablations_per_step` | integer | 2 | Ablations per batch. Zero disables them |
| `max_losses` | integer | 2 | Net losses required for retirement, at least one |
| `max_skills` | integer | 30 | Skill count after pruning. Zero removes the count limit |

## Differences from the earlier implementation

- The round API accepts an artifact and a benchmark task ID. It has no direct call for the old free-form prompt
  and scorer. See [evaluation requests](../../reef/control/operations/recipe_evaluations.py#L92),
  [the benchmark requirement](../../reef/control/operations/recipe_evaluations.py#L127) and
  [task access](../../reef/control/operations/recipe_tasks.py#L303). A failure with no unique accessible match
  can neither verify a skill nor change the counts by ablation.
- `repeats: 0` formerly inherited the deployment's evaluation repeats. This API
  [defaults to one](../../reef/control/operations/recipe_evaluations.py#L111). Set two explicitly to match the old example.
- The closest operation to the old standalone tree check is
  [import and validation](../../reef/control/operations/recipe_artifacts.py#L130). A valid trial tree can therefore
  remain in the artifact catalog even when rejected.
- The old example's `policy: compare` also compared the entire library against the serving version on all tasks.
  This recipe follows ReasoningBank and has no separate release test. The final proposal can serve directly.
  [A recipe tests script](../../docs/user-guide/recipes/recipe-scripts.rst#the-tests-script) is where a separate
  release decision belongs.

## Results

The [published ServeLearnBench results](examples/servelearnbench/results/glm-5.3-flash-2026-11-09/README.md)
and [scores](examples/servelearnbench/results/glm-5.3-flash-2026-11-09/scores.json) are historical.
The SkillLibrary replay numbers were measured with the earlier implementation at commit **85d71987**.
The results page identifies the comparison arms run at `f97bff77`. No measurements are available for this port.

The method draws on [Agent Workflow Memory](https://arxiv.org/abs/2409.07429),
[Voyager](https://arxiv.org/abs/2305.16291), [SkillWeaver](https://arxiv.org/abs/2504.07079) and
[ExpeL](https://arxiv.org/abs/2308.10144).

## Files

- [Deployment](examples/serve.yaml), [manifest](recipe/recipe.yml) and [image](recipe/environment/Dockerfile)
- [Round script](recipe/src/run.py), [reports](recipe/src/runs.py) and [extractor client](recipe/src/models.py)
- [Learning rules](recipe/src/algorithm.py), [prompt](recipe/src/prompts/induce.md) and [replay](recipe/src/replay.py)
- [Tests](../../tests/recipes/skill_library/)
