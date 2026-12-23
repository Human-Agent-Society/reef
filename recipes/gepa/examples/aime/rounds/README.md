# AIME with GEPA

This example runs [GEPA's recipe directory](../../../README.md) on the AIME problems of upstream GEPA's quickstart: 45
training and 45 validation problems, and a budget of 150 metric calls. Each problem is a Harbor task, and pi solves it in
the task's container with the model that the scenario serves.

- **You will:** search for better rules of a pi harness, and see each version that scores higher serve.
- **You need:**
  - Reef, [installed from a checkout](../../../../../docs/getting-started/installation.rst#install-reef-on-a-laptop).
  - Docker on the host of Reef, for the rounds and the tasks.
  - A model endpoint that speaks the OpenAI API, and no GPU.
  - The Python package `datasets`, which downloads the problems from Hugging Face.

## Run it

From the repository root, write the problems as tasks and start Reef. The endpoint, the key and the model below are
samples: set your own, with the address of the endpoint without `/v1`.

```bash
uv pip install datasets
PYTHONPATH="$PWD" python recipes/gepa/examples/aime/rounds/tasks.py recipes/gepa/work/aime
export REEF_TOKEN=reef-local REEF_UPSTREAM_URL=https://api.openai.com
export REEF_UPSTREAM_API_KEY=sk-your-key GEPA_MODEL=gpt-4.1-mini
reef serve -c recipes/gepa/examples/aime/rounds/serve.yaml
```

On Linux, Docker does not know `host.docker.internal`, and a container does not reach a Reef that listens on
`127.0.0.1`. So start Reef with a copy of `serve.yaml` in which Reef listens on every address of the host, and a round
calls it at an address of the host that a container reaches, here the address of Docker's bridge
([Run the example](../../../../minimal/README.md#run-the-example) of `minimal`). Other machines may then reach Reef, and
the token opens the whole API. So use a long random token in place of `reef-local`, and keep it in a file that only you
can read. A second start uses the same file. In place of the last command above:

```bash
touch ~/.reef-gepa-token && chmod 600 ~/.reef-gepa-token
[ -s ~/.reef-gepa-token ] || openssl rand -hex 32 > ~/.reef-gepa-token
export REEF_TOKEN=$(cat ~/.reef-gepa-token)
sed -e 's/host: 127.0.0.1/host: 0.0.0.0/' -e 's/host.docker.internal/172.17.0.1/' \
  recipes/gepa/examples/aime/rounds/serve.yaml > recipes/gepa/work/serve.yaml
reef serve -c recipes/gepa/work/serve.yaml
```

In a second terminal, set the same variables; on Linux, `REEF_TOKEN` is again `$(cat ~/.reef-gepa-token)`. Then create
the scenario and give it the two benchmarks for training:

```bash
api=http://127.0.0.1:8900/reef auth="Authorization: Bearer $REEF_TOKEN" json="Content-Type: application/json"
curl -f -X POST "$api/scenarios" -H "$auth" -H "$json" -d "{\"name\": \"aime\", \"model\": \"$GEPA_MODEL\"}"
for split in train validation; do
  metadata="%7B%22benchmarks%22%3A%5B%22aime-$split%22%5D%7D"  # {"benchmarks":["aime-<split>"]}
  curl -f -X POST "$api/namespaces/aime/data/tasks?metadata=$metadata" \
    -H "$auth" -H "Content-Type: application/gzip" --data-binary "@recipes/gepa/work/aime/$split.tar.gz"
  curl -f -X PUT "$api/namespaces/aime/scenarios/aime/benchmarks/aime-$split" -H "$auth" -H "$json" \
    -d '{"split": "train"}'
done
```

Then copy the recipe directory with the feedback of this benchmark, and run it:

```bash
cp -R recipes/gepa/recipe recipes/gepa/work/recipe
cp recipes/gepa/examples/aime/rounds/feedback.py recipes/gepa/work/recipe/src/feedback.py
reef recipe run aime recipes/gepa/work/recipe --config @recipes/gepa/examples/aime/rounds/config.json
reef recipe status aime
```

The run checks its budget of 150 metric calls only before each iteration. The 45 validation runs of the first harness
count from the start, and an iteration takes up to 51 calls: two minibatches of 3 and a validation pass of 45. So the
run can end with 198 calls, for example when 17 children lose and the next one goes to validation. When a person
activates a harness that the search did not make, its validation pass adds 45 more. `reef recipe status` gives the
reason when the run ended.

A child replaces the harness that serves when its mean is higher over the validation runs that have a score of that
harness. [How a search goes on](../../../README.md#how-a-search-goes-on) says how failed runs count.

## Score the held-out problems

`tasks.py` also writes `test.tar.gz`: the 30 problems of AIME 2025. Upload it as the benchmark `aime-test`, give it to
the scenario with `{"split": "eval"}`, and [start an evaluation](../../../../../docs/reference/http-api-evaluation.rst)
of the first and the last version with `rollouts_per_task` 5. The recipe's script reaches no held-out task.

## Differences from the quickstart

- The agent is pi, with its own system prompt and tools. In the quickstart, the evolved text is the whole system prompt,
  and there is no tool.
- The verifier reads the last reply of the agent from its trajectory. A reply that contains `### <answer>` scores 1, as
  in the quickstart. So a longer number that starts with the answer counts too: for the answer 42, `### 420` scores 1.
- A run whose command failed scores 0.

## Results

No measured results. The [results of 2026-09-02](https://github.com/Human-Agent-Society/reef/blob/4f14e4653619b491477bdb95900e107a9ed45f0a/recipes/gepa/examples/aime/README.md#the-validation-contract) are of Reef's earlier
built-in method, whose example replaced pi's system prompt and turned its tools off.

## Files

```text
rounds/
  README.md      this page
  tasks.py       writes the problems as Harbor tasks, and downloads their pinned splits
  task/          the files that each task has: its image, limits and verifier
  feedback.py    the feedback that the reflection model reads: the answer and the solution
  config.json    the config of the run
  serve.yaml     the deployment
```

The tests are in [`tests/recipes/gepa/test_gepa_aime_tasks.py`](../../../../../tests/recipes/gepa/test_gepa_aime_tasks.py).
