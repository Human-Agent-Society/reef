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
  - One chat template for serving and training.

## Run the example

Start Reef with the quickstart's deployment file:

```bash
hf download Qwen/Qwen2.5-1.5B-Instruct --local-dir ~/models/Qwen2.5-1.5B-Instruct
export REEF_TOKEN=reef-local
reef serve -c recipes/sdft/examples/quickstart/serve.yaml
```

When `/healthz` answers, open a second terminal. Start the recipe directory on the client's scenario,
`sdft-quickstart`, and run the client:

```bash
export REEF_TOKEN=reef-local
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

Each round runs in a Docker container on the host of Reef, and reaches Reef at `reef.recipe-api-url` of
`serve.yaml`: `http://host.docker.internal:8900`. Docker Desktop gives the host this name. On Linux, Docker does not
give it by default: bind Reef to an address that the container reaches, such as `reef.host: 0.0.0.0` (Reef then
needs a token), and set `reef.recipe-api-url` to an address of the host that the container reaches, such as the
address of Docker's bridge, `http://172.17.0.1:8900`.

## What it trains

The served model's weights. Each report references one model call and gives a demonstration:

```json
{"references": ["<inference receipt>"], "metadata": {"teacher_context": "<demonstration>"}}
```

Each round of `recipe/src/run.py` does two things:

1. When the round before started a training job, and the job finished, it proposes the job's artifact. The recipe
   has no `tests/`, so the last candidate of a round serves.
2. It takes the next `job_samples` reports since the last job, oldest first, without the stale ones: a report is
   stale when a version older than the serving one answered its call (`max_artifact_lag`). It writes a teacher
   request for each: the student's request with the demonstration block. It registers the reports with these
   requests as a trajectory set, in which each report is one sample, the model's own answer. Then it trains the
   built-in `sdft` algorithm on the set.

A report trains nothing when its `teacher_context` is no text, when it does not reference exactly one call, or when
that call has no reply.

The next round opens when the job ends. It proposes the artifact and starts no job; the round after it finds the new
version as the serving one, and reads on. Without a job, it opens when a report came after the last report read for
each report that is missing. A round that fails runs again, and repeats the same calls with the same
keys.

The served model that reads the demonstration in its prompt is the teacher. The same model without it is the
student. The `sdft` loss is the forward KL over the whole vocabulary along the student's response. Scores do not
enter the loss.

## When to use it

- You have demonstrations, and the model must learn a new skill and forget less of the old ones.

Use another algorithm for other feedback:

- To train directly on the demonstration tokens: [SFT](../../docs/user-guide/recipes/sft.rst).
- To learn from scored attempts without demonstrations: [SDPO](../sdpo/README.md).

## Configuration

Recipe (`config` of `recipe/recipe.yml`, which `--config` of `reef recipe run` changes key by key):

- `job_samples`: the reports of one job (4). Set Slime's `global-batch-size` to the same number, so that one job is
  one optimizer step. The quickstart's client sends the next reports after the new artifact serves, so each job
  trains the responses of the weights that it starts from.
- `max_artifact_lag`: how many versions older than the serving one the version that answered a report's call may be
  (0). A staler report does not train, and does not count for `job_samples`. The versions that a round of this run
  found serving count, not one that served only between two rounds.
- `max_teacher_tokens`: the longest teacher sequence (the request, the demonstration and the response) that trains
  (2048); 0 is no limit. Set it to the trainer's `seq-length` or less.
- `job_parameters`: the parameters of each training job, which the training backend checks. A key of `--config`
  replaces the whole key of the manifest, so a `job_parameters` of `--config` must repeat `algorithm_options`
  ([`examples/quickstart/config.json`](examples/quickstart/config.json)).
  - `options`: Slime's training hyperparameters of each job, such as `global-batch-size` and `lr`. Training refuses
    `calculate-per-token-loss` with a `skip-response-tokens` option above 0.
  - `algorithm_options`: the options of the `sdft` algorithm and its
    [distillation base](../../reef/train/slime_backend/objectives/distill/algorithm.py). Each is the Slime flag
    `sdft-<name>`. `divergence: forward` is SDFT's own loss, KL(teacher || student).
  - `algorithm_options.teacher-update-rate`: how far the self-teacher moves toward the student before each training
    call (default 0.01). One call can span several optimizer steps. The same workers keep the teacher across jobs.
  - `algorithm_options.teacher` and `top-k`: SDFT's method is `teacher: self` with `top-k: 0`. With
    `teacher: separate` or a `top-k` above 0, the workers run the general functions of the distillation base.
  - `algorithm_options.importance-sampling-cap`: the importance weight compares the trainer with the sampler when
    every sample records the sampler's log-probabilities, and with the job's start weights otherwise.

The demonstration block of the teacher prompt is `DEMONSTRATION_TEMPLATE` in
[`recipe/src/run.py`](recipe/src/run.py), the block of the reference implementation. A `register_set` request holds
the teacher requests of up to 1000 reports and is at most 64 MiB: for a job of many long requests, lower `SET_RECORDS`
in the script.

`--model` names the model of a new scenario. The quickstart's `serve.yaml` names no model.

Deployment file (`serve.yaml`, [the deployment file](../../docs/reference/configuration.rst)):

- `reef.recipe-sources`: where Reef keeps the recipe directories that `reef recipe run` uploads.
- `reef.recipe-api-url`: the address at which a round's container reaches Reef.
- `training.options`: Slime's GPUs, parallelism and model architecture flags. `seq-length` is the longest sequence
  that trains.

The [settings reference](../../docs/reference/configuration-settings.rst) lists every key of `serve.yaml`.

## The skill stream example

[SDFT on a skill stream](examples/skill_stream/README.md) trains Qwen2.5-7B-Instruct on Tool Use and then on Science
Q&A, scores both skills every ten steps, and compares SDFT with an SFT control. It needs eight GPUs, four to train
and four to serve, and `uv` on the host. It does not use the recipe directory yet: its `run.py` mounts its own
`recipe.yaml`, a recipe file of the same built-in classes, on the scenario of each stage with `reef scenario mount`.
Its README gives the protocol and its settings.

```bash
hf download Qwen/Qwen2.5-7B-Instruct --local-dir ~/models/Qwen2.5-7B-Instruct
cd recipes/sdft/examples/skill_stream
./run.sh
```

## Results

- [Skill stream](examples/skill_stream/README.md#results): one run each on Qwen2.5-7B-Instruct, with the recipe file
  of the example. After both stages, Tool Use falls from 67% to 61% with SDFT and from 70% to 56% with an SFT control
  on the same demonstrations. The skill stream sets `teacher-update-rate` to 0: its runs with a moving teacher
  collapsed.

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
    skill_stream/        Tool Use, then Science Q&A, against an SFT control (a recipe file)
```

The algorithm ships with Reef, one file for each service that runs a part:

- [`reef/train/slime_backend/objectives/sdft/algorithm.py`](../../reef/train/slime_backend/objectives/sdft/algorithm.py):
  training service: every job trains; SDFT's settings; a sample's row holds its teacher sequence.
- [`reef/train/slime_backend/objectives/sdft/worker.py`](../../reef/train/slime_backend/objectives/sdft/worker.py):
  GPU workers: one teacher pass per training call and a KL loss at each optimizer step.

The tests are in [`tests/slime_backend/test_sdft_pipeline.py`](../../tests/slime_backend/test_sdft_pipeline.py),
[`tests/slime_backend/test_sdft_worker.py`](../../tests/slime_backend/test_sdft_worker.py) and
[`tests/recipes/sdft/`](../../tests/recipes/sdft/). `test_sdft_quickstart.py` checks the recipe directory and the
quickstart, and that a round makes the same samples and job as a recipe file of the same built-in classes.
