# OPD on mathematical reasoning

This example distils `Qwen/Qwen3-32B` into a Qwen3-8B-Base student with the [`opd` algorithm](../../README.md), and
evaluates on AIME'24. Each update samples 64 prompts four times through Reef. The teacher scores every token that the
student generated, and one optimizer step moves the student toward the teacher.

- **You will:** run 55 updates and get a learning curve: the AIME'24 score of the served student every five updates.
- **You need:** eight 80 GB GPUs with the
  [Reef GPU image](../../../../docs/getting-started/installation.rst#build-the-gpu-image-for-weight-training),
  and Docker on the host of Reef for the rounds of the recipe.

The teacher is four times the student's size and shares only its tokenizer. So it runs on the teacher
engine of the deployment file's `teacher` section, not inside the actor.

The method follows the
[Thinking Machines write-up](https://thinkingmachines.ai/blog/on-policy-distillation/), which used the same
Qwen3-8B/Qwen3-32B pair after SFT on about 400k examples, and reported AIME'24 moving from about 60% to 70%. This
example starts from a published SFT checkpoint; it does not train one.

## Setup (once)

Start the GPU image with the command that
[runs recipe rounds from the image](../../../../docs/getting-started/installation.rst#run-recipe-rounds-from-the-image),
and add the mount `-v /work:/work` to it. The host's Docker reads the files of each round below `OPD_RUN_DIR`, so this
directory must have the same path on the host and in the image. The mount also keeps the models and the results on the
host.

`serve.yaml` puts the TP2 actor, four single-GPU serving engines and the TP2 teacher engine on separate GPUs. It
expects the models, the data and the output under `/work`.

```bash
hf download seomh/Qwen3-8B-Base-OpenThoughts3Math-SFT-step750-lr5e-6 \
  --revision 273e685cf58c09149986e058e4a1a391d45c6b7e --local-dir /work/models/Qwen3-8B-Base-SFT
hf download Qwen/Qwen3-32B --revision 9216db5781bf21249d130ec9da846c4624c16137 --local-dir /work/models/Qwen3-32B
python -c "import json; print(json.load(open('/work/models/Qwen3-32B/tokenizer_config.json'))['chat_template'], end='')" \
  > /work/models/Qwen3-8B-Base-SFT/chat_template.jinja
python recipes/opd/examples/math/prepare.py --output /work/data --tokenizer /work/models/Qwen3-8B-Base-SFT
```

- The third command writes the teacher's chat template into the student directory, as the measured run did.
- `prepare.py` pins the two datasets. It writes `deepmath.jsonl` and `aime24.jsonl`, with their checksums in
  `manifest.json`.

## Run

```bash
export OPD_MODEL_PATH=/work/models/Qwen3-8B-Base-SFT
export OPD_TEACHER_PATH=/work/models/Qwen3-32B
export OPD_RUN_DIR=/work/opd
recipes/opd/examples/math/run.sh
```

`run.sh` does these steps:

1. It writes a private service token to `$OPD_RUN_DIR/token` when there is none, starts `reef serve` with `serve.yaml`, and
   waits for `/healthz`.
2. It runs the recipe directory [`recipes/opd/recipe`](../../recipe) on the campaign's scenario, with the config of
   `config.json`.
3. It runs the campaign. After each evaluation, the driver prints the metric as one JSON line.

Use a launcher-owned run directory in a trusted location. Other users must not be able to write to it.
If an earlier run left a token readable by other users, stop Reef, remove the token file, and rerun the
launcher to generate a fresh token. Update any clients that used the old token.

The output goes to `$OPD_RUN_DIR/results`:

- the responses and receipts of every job and evaluation;
- `metrics.jsonl`: the accuracy and the truncations of each evaluated step.

These variables change the run:

| Variable | Default | Meaning |
| --- | --- | --- |
| `OPD_MODEL_PATH` | required | The directory of the student. |
| `OPD_TEACHER_PATH` | required | The directory of the teacher. |
| `OPD_RUN_DIR` | `work` beside `run.sh` | The state, the logs and the results of the run. |
| `OPD_DATA` | `/work/data` | The output of `prepare.py`. |
| `OPD_STEPS` | `55` | The updates. |
| `OPD_EVAL_EVERY` | `5` | Evaluate every so many updates. |
| `OPD_EVAL_TOKENS` | `30720` | The most tokens of an evaluation response. |
| `OPD_EVAL_REPEATS` | `16` | The samples of each evaluation question. |
| `REEF_SCENARIO` | `opd-math` | The scenario of the run. Use it for this experiment only. |
| `REEF_PORT` | `8900` | The port of Reef. It replaces `reef.port` of `serve.yaml`. |
| `OPD_RECIPE_API_URL` | `http://host.docker.internal:$REEF_PORT` | The address at which the Docker container of each round reaches Reef. |

On Linux, Docker does not give the host the name `host.docker.internal`. Set `OPD_RECIPE_API_URL` to an address of the
host that the container reaches, such as the address of Docker's bridge, `http://172.17.0.1:8900`.

### How the driver trains

The driver collects the responses of a complete job before it sends any training report. It checks that every
response came from one artifact. One round of the recipe then trains one job on these reports, and the next round
serves the trained artifact. The driver waits until it serves. It checks that one job trained this artifact, from the
artifact that sampled the batch, on as many samples as the batch holds. It saves the job's two commits as `submitted`
and `checkpoint` in `commit-<step>.json`.

### Resume an interrupted run

The driver refuses an existing output directory, and a scenario that trained before, unless you give `--resume`:

- For a Reef that still runs, run `run.py --resume` with the arguments that `run.sh` gives it.
- `run.sh --resume` starts its own Reef on the state of `OPD_RUN_DIR`, and stops it when it ends. Use the same
  `OPD_RUN_DIR`, scenario and settings.

The driver reuses the completed responses, and generates again only the missing samples of the active selection. Resume
does not restore a stopped trainer or its optimizer.

### Evaluate a frozen model

`run.py --steps 0` against a separately served frozen model gives a control evaluation under the same data, seeds,
budget, prompt and scorer. The teacher control below was measured that way.

## The protocol

- Student:
  [`seomh/Qwen3-8B-Base-OpenThoughts3Math-SFT-step750-lr5e-6`](https://huggingface.co/seomh/Qwen3-8B-Base-OpenThoughts3Math-SFT-step750-lr5e-6):
  Qwen3-8B-Base after 750 steps of batch 255 on the 103,760 complete solutions of
  `knowledge-distillation/openthoughts3_math` at learning rate 5e-6.

  The weights are used as published, and OPD trains a fresh rank/alpha 128 adapter on every attention and MLP
  projection, the adapter shape of the reference recipe.

  The checkpoint ships a plain ChatML template without thinking tags. [Setup](#setup-once) replaces it with the
  teacher's Qwen3 template, which renders a single-turn prompt identically, so student and teacher read the same ids.
- Teacher: [`Qwen/Qwen3-32B`](https://huggingface.co/Qwen/Qwen3-32B), frozen on
  its own TP2 SGLang engine. Training requests set `return_token_ids` so the student and teacher use the
  same prompt and sampled reply IDs. Neither applies the chat template again to the decoded reply.
- Prompts: DeepMath-103K questions truncated to 1024 tokens, in a seeded order,
  excluding exact-match AIME'24 questions and ten questions that also appear in
  OpenThoughts3 math. That gives 3840 prompts, 64 per update, each used once.
- OPD: four responses per prompt at temperature 1 under a 16384-token response
  limit, 55 optimizer updates at learning rate 5e-5, the sampled-token reverse
  KL (the algorithm option `top-k: 1`) with no importance-sampling correction: one on-policy update
  per job. No answer labels, correctness rewards or teacher-only context.
- Evaluation: the 30 AIME'24 questions, 16 samples per question at seeds 0 through 15, temperature 1, top-p 1, top-k
  disabled, a 30720-output-token budget (the student's 32768-token window less the prompt), the same boxed-answer
  instruction and scorer at update 0 and every five updates.

  The metric is mean accuracy over the 16 samples, not pass@16, and a response that hits the budget counts as wrong.
  Evaluation receipts are never reported for training. The scorer accepts the final boxed integer and does not convert
  symbolic equivalents. SGLang deterministic inference is enabled because the pinned runtime otherwise ignores
  per-request seeds.
- Control: the teacher evaluated under the same protocol scores 385/480, 80.2%.

## Results

![AIME'24 avg@16 against optimizer steps](results/2026-10-13-aime24-qwen3-8b-32b/learning_curve.png)

One recorded run of 55 updates with seed 0 on eight H100s. The recipe directory has the same settings, but did not make
this run. The actor, the rollout
engines and the teacher engine ran on separate GPUs.

AIME'24 accuracy goes from 41.0% at the SFT checkpoint to 49.4% at update 15
and to 52.7% at update 45. It stays between 49.8% and 52.7% from update 35 on
and ends at 52.1% at update 55. The teacher scores 80.2%. Adjacent evaluations
exchange about 60 correct responses in each direction, so a two-point
difference between them is noise.

The training loss, the sampled-token reverse KL between student and teacher, falls from 0.454 at update 1 to 0.216 at
update 5 and to 0.18 by update 30, where it stays, while the gradient norm falls from 5.7 to about 0.07.

Loss and accuracy agree: as the student matches the teacher more closely, it answers more AIME'24 questions. No
training response reaches the 16384-token limit. The evaluation responses that hit the 30720-token budget go from 30 at
the checkpoint to 191 at update 5 and stay between 70 and 118 from update 20 on.

## Files

```text
run.sh                          starts the Reef stack and runs the campaign
run.py                          samples, reports and evaluates against the live service
prepare.py                      pins the datasets and writes the prompts and the evaluation set
serve.yaml                      the stack: TP2 actor, four serving engines and the TP2 teacher engine on eight GPUs
config.json                     the config of the recipe's run: the reports of one job, and Slime's options of each job
results/                        the learning curve of the recorded run
```
