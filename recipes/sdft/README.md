# SDFT

Self-Distillation Fine-Tuning ([arXiv:2601.19897](https://arxiv.org/abs/2601.19897)) teaches the served model a new
skill from demonstrations, and makes it forget less of its old skills than SFT does. The model trains on its own
responses: the same model, with the demonstration in its prompt, is the teacher. The SDFT recipe is a recipe
directory: each round trains Slime's built-in `sdft` algorithm on the reports that came since the round before. The
reference implementation is [idanshen/Self-Distillation](https://github.com/idanshen/Self-Distillation) at
`d77573212fa0`.

- **You will:** train Qwen2.5-1.5B-Instruct for five steps on sums, with a demonstration for each answer, and see each
  new version serve.
- **You need**, from a Reef checkout:
  - **Docker** on the host of Reef. Each round runs in a Docker container, with Harbor, which installs with Reef.
  - **Two GPUs**, one to serve the model and one to train it, inside the Reef GPU image
    (`docker/Dockerfile.reef`).
  - `Qwen/Qwen2.5-1.5B-Instruct` in `~/models/Qwen2.5-1.5B-Instruct`.

## Run the example

Start Reef with the quickstart's deployment file:

```bash
hf download Qwen/Qwen2.5-1.5B-Instruct --local-dir ~/models/Qwen2.5-1.5B-Instruct
touch ~/.reef-token && chmod 600 ~/.reef-token
[ -s ~/.reef-token ] || openssl rand -hex 32 > ~/.reef-token
export REEF_TOKEN=$(cat ~/.reef-token)
reef serve -c recipes/sdft/examples/quickstart/serve.yaml \
  --reef.host 0.0.0.0 --reef.recipe-api-url http://172.17.0.1:8900
```

The two flags are for Linux ([Run the example](../minimal/README.md#run-the-example) of `minimal`): with Docker
Desktop, leave them out. With them, other machines may reach Reef, so the first lines make a random token, in a file
that only you can read.

When `/healthz` answers, open a second terminal. Start the recipe directory on the client's scenario,
`sdft-quickstart`, and run the client:

```bash
export REEF_TOKEN=$(cat ~/.reef-token)
reef recipe run sdft-quickstart recipes/sdft/recipe --model ~/models/Qwen2.5-1.5B-Instruct \
  --config @recipes/sdft/examples/quickstart/config.json
python recipes/sdft/examples/quickstart/client.py
```

`reef recipe run` uploads the directory, creates the scenario with the model, and prints the run, with its `run_id`
and the state `running`. For each step, the client asks four questions, reports each answer with the demonstration
`Answer: <number>`, and waits until a new artifact serves. It prints the artifact and the loss of the newest training
job. `SDFT_STEPS` sets the number of steps (5). Each step saves a checkpoint of about 13 GB under `work/checkpoints`.
[Evolve a model](../../docs/user-guide/evolve-your-model.rst) goes through each step.

Read the runs of the scenario, and stop one:

```bash
reef recipe status sdft-quickstart
reef recipe stop sdft-quickstart RUN_ID
```

## What it trains

The served model's weights. The served model that reads the demonstration in its prompt is the teacher. The same model
without it is the student. The `sdft` loss is the forward KL over the whole vocabulary along the student's response.
Serving and training must use the same chat template.

### The report

The client sends one report for each model call, to `POST /reef/report` or with `ReefClient.report`:

```json
{"references": ["<inference receipt>"], "metadata": {"teacher_context": "<demonstration>"}}
```

| Field | Type | Required | Meaning |
| --- | --- | --- | --- |
| `references` | list of one string | yes | The receipt of the call whose answer trains. |
| `metadata.teacher_context` | string, not blank | yes | The demonstration, which only the teacher reads. |
| `score` | number | no | Reef keeps it with the sample. It does not enter the loss. |

A report trains nothing in these cases:

- It has no demonstration: `teacher_context` is missing, blank, or no string. Such a report takes no place in a job. The
  title of the job's trajectory set gives the number of these reports since the last job, and the first 200
  characters of the ID of the first one.
- It does not reference exactly one call.
- The call has no reply, or the token limit cut its reply.

When the first `job_samples` reports of a run all have no demonstration, the run ends. Its `reason`, which
`reef recipe status` prints, says so. Send reports with the demonstration first, and then start the recipe again. After
one report with a demonstration, also one that did not train, the run does not end for this reason: it waits for more.

[Report feedback](../../docs/reference/http-api-records.rst#report-feedback) gives the whole request and its errors.

### How a round goes

Each round of `recipe/src/run.py` does one of these:

1. When the round before started a training job, and the job finished, it proposes the job's artifact and starts no job.
   The recipe has no `tests/`, so the last candidate of a round serves. The round after it finds the new version as
   the serving one, and reads on.
2. Else it takes the next `job_samples` reports since the last job, oldest first, without those that have no
   demonstration and without the stale ones: a report is stale when none of the last `max_artifact_lag + 1` versions
   that served answered its call. Then it:
   - writes a teacher request for each report: the student's request with the demonstration block;
   - registers the reports with these requests as a trajectory set, in which each report is one sample, the model's own
     answer;
   - trains the built-in `sdft` algorithm on the set. The next round opens when the job ends.

Without enough reports, the round starts no job. The next round opens when as many new reports came as are missing. It
then reads the reports since the last job again, from the first one that has a demonstration.

A round that fails runs again, up to three attempts, and repeats the same calls with the same keys. When a job fails,
its reports do not train again: the next round reads the reports after them.

## When to use it

- You have demonstrations, and the model must learn a new skill and forget less of the old ones.

Use another algorithm for other feedback:

- To train directly on the demonstration tokens: the built-in `sft` algorithm, with the
  [minimal](../minimal/README.md#when-to-use-it) recipe.
- To learn from scored attempts without demonstrations: [SDPO](../sdpo/README.md).

## Configuration

### Recipe config

The keys of `config` in [`recipe/recipe.yml`](recipe/recipe.yml):

| Key | Type | Default | Meaning |
| --- | --- | --- | --- |
| `job_samples` | integer | `4` | The reports of one job. Set Slime's `global-batch-size` to the same number, so that one job is one optimizer step. |
| `max_teacher_tokens` | integer | `2048` | The longest teacher sequence (the request, the demonstration and the response) that trains, in tokens; `0` is no limit. Set it to the trainer's `seq-length` or less. |
| `max_artifact_lag` | integer | `0` | How many versions older than the serving one the version that answered a report's call may be. An older one makes the report stale: it does not train, and does not count for `job_samples`. |
| `job_parameters.options` | object | none | Slime's training hyperparameters of each job, such as `global-batch-size` and `lr`. |
| `job_parameters.algorithm_options` | object | `{divergence: forward}` | The options of the `sdft` algorithm, in the next table. |

`reef recipe run --config` takes a JSON object, or `@PATH` of a JSON file, and merges it into these keys. Nested
objects merge key by key too.

[`examples/quickstart/config.json`](examples/quickstart/config.json) holds the options of the quickstart.
`--model` names the model of a new scenario. The quickstart's `serve.yaml` names no model.

The versions that a round of this run found serving count for `max_artifact_lag`. A version that served only between two
rounds does not count.

The quickstart's client sends the next reports after the new artifact serves, so each job trains the responses of the
weights that it starts from.

The keys of `algorithm_options` that a reader changes. Each is the Slime flag `sdft-<name>`, and
[`DistillAlgorithmSettings`](../../reef/train/slime_backend/objectives/distill/algorithm.py) describes them all:

| Key | Type | Default | Meaning |
| --- | --- | --- | --- |
| `divergence` | string | `forward` | The loss at each token. `forward` is SDFT's own: `KL(teacher \|\| student)`. |
| `teacher` | string | `self` | Who scores the student's response. `self` is SDFT's method: a copy of the weights that the training workers start with. |
| `teacher-update-rate` | number, 0 to 1 | `0.01` | How far the self-teacher moves toward the student before it scores the samples of a job. `0` freezes it. |
| `top-k` | integer | `0` | The token IDs of each position that the loss compares. `0` is SDFT's method: the whole vocabulary. |
| `importance-sampling-cap` | number | `2.0` | The largest importance weight. `0` turns the weights off. Each row uses its recorded sampler log-probabilities when available. Only a row missing them uses the job's start weights. Score centering with importance sampling requires recorded values on every row. |
| `skip-response-tokens` | integer | `0` | The first response tokens that the loss leaves out. With a value above 0, training refuses `calculate-per-token-loss`. |

The self-teacher lives in the training workers. A job that continues the one before with the same parameters trains on
the same workers, and the teacher goes on from there. New workers, such as after a restart of Reef, copy the weights
that their first job starts from.

With `teacher: separate` or a `top-k` above 0, the workers run the general functions of the distillation base.

The demonstration block of the teacher prompt is `DEMONSTRATION_TEMPLATE` in
[`recipe/src/run.py`](recipe/src/run.py), the block of the reference implementation. A `register_set` request holds
the teacher requests of up to 1000 reports and is at most 64 MiB: for a job of many long requests, lower `SET_RECORDS`
in the script.

### Deployment file

The keys of `serve.yaml` ([the deployment file](../../docs/reference/configuration.rst)) that the recipe needs:

| Key | Meaning |
| --- | --- |
| `reef.recipe-sources` | Where Reef keeps the recipe directories that `reef recipe run` uploads. |
| `reef.recipe-api-url` | The address at which a round's container reaches Reef. |
| `training.options` | Slime's GPUs, parallelism and model architecture flags. `seq-length` is the longest sequence that trains. |

The [settings reference](../../docs/reference/configuration-settings.rst) lists every key of `serve.yaml`.

## The skill stream example

[SDFT on a skill stream](examples/skill_stream/README.md) trains Qwen2.5-7B-Instruct on Tool Use and then on Science
Q&A, and scores both skills every ten steps. Its recorded run is compared with an SFT control. It needs eight GPUs, four
to train and four to serve, and `uv` on the host.

Its `run.py` starts a Reef stack for each stage, and runs the same recipe directory on it with the settings of the
experiment, in its `config.json`.

```bash
hf download Qwen/Qwen2.5-7B-Instruct --local-dir ~/models/Qwen2.5-7B-Instruct
cd recipes/sdft/examples/skill_stream
./run.sh
```

## Results

- [Skill stream](examples/skill_stream/README.md#results): one run each on Qwen2.5-7B-Instruct, with the settings
  of the example. After both stages, Tool Use falls from 67% to 61% with SDFT and from 70% to 56% with an SFT control
  on the same demonstrations. The skill stream sets `teacher-update-rate` to 0: its runs with a moving teacher
  collapsed. The recipe directory did not make these runs.

## Files

```text
sdft/
  recipe/                the recipe directory that reef recipe run uploads, and nothing else
    recipe.yml           the manifest: the script, the config, and the actions and objective that it may use
    environment/
      Dockerfile         the image of each round: Python and reef-client
    src/
      run.py             one round: propose the finished job's artifact, then train sdft on the next reports
  examples/              deployment files and clients, which Reef does not upload
    quickstart/
      serve.yaml         a deployment on two GPUs
      config.json        the Slime job parameters, for --config of reef recipe run
      client.py          calls the model, reports each answer with a demonstration, waits for the new version
    skill_stream/        Tool Use, then Science Q&A
```

The algorithm ships with Reef, one file for each service that runs a part:

- [`reef/train/slime_backend/objectives/sdft/algorithm.py`](../../reef/train/slime_backend/objectives/sdft/algorithm.py):
  training service: every job trains; SDFT's settings; a sample's row holds its teacher sequence.
- [`reef/train/slime_backend/objectives/sdft/worker.py`](../../reef/train/slime_backend/objectives/sdft/worker.py):
  GPU workers: the self-teacher's pass before each step, and the KL loss of each step.

The tests are in [`tests/slime_backend/test_sdft_algorithm.py`](../../tests/slime_backend/test_sdft_algorithm.py),
[`tests/slime_backend/test_sdft_worker.py`](../../tests/slime_backend/test_sdft_worker.py) and
[`tests/recipes/sdft/`](../../tests/recipes/sdft/). `test_sdft_quickstart.py` checks the recipe directory and the
quickstart, and `test_sdft_round_script.py` what each round trains.
