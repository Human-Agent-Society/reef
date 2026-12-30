# Guidance-TTT on four discovery tasks

Guidance-TTT trains a guidance model while a frozen executor writes the candidate programs. The guidance model reads the
task and the summary and score of a parent program, and writes guidance. The executor turns the parent program and that
guidance into a new program, and the task judge scores it. Only the guidance receipt reaches Reef, which trains with the
[TTT-Discover recipe](../../README.md).

- **You will:** prepare one task, start its judge, and run one training update of the guidance model.
- **You need:** Linux, Docker, the [Reef GPU
  image](../../../../docs/getting-started/installation.rst#build-the-gpu-image-for-weight-training),
  started with the
  [command for recipe rounds](../../../../docs/getting-started/installation.rst#run-recipe-rounds-from-the-image)
  with four GPUs, a judge for the task, and a frozen executor (a local GPT-OSS-120B server or OpenRouter).

| `GUIDANCE_TASK` | Candidate | Evaluator | Archive ranking |
|---|---|---|---|
| `polyomino_packing` (default) | C++17 | FrontierCS, 70 cases | Maximum packing score |
| `lasso_path` | Python wrapper with C++17 `CPP_CODE` | SimpleTES, 17 cases | Maximum inverse geometric-mean solve time |
| `ahc058` | C++20 | Official tester, 150 public cases | Maximum mean raw score |
| `trimul` | Python/Triton | H100, 18 correctness tests and seven timing cases | Minimum latency |

## Run

1. Install the example and prepare the task. From the repository root:

   ```bash
   git submodule update --init third_party/reef-client
   python -m pip install -e ./third_party/reef-client
   python -m pip install -e . -e recipes/tttd/examples/guidance_ttt
   cd recipes/tttd/examples/guidance_ttt
   export GUIDANCE_TASK=lasso_path
   python prepare.py "$GUIDANCE_TASK"
   ```

2. Start the task's [judge](judges/README.md), then check its bootstrap:

   ```bash
   python smoke.py
   ```

3. Choose the frozen executor and start the training stack:

   ```bash
   # Local OpenAI-compatible GPT-OSS-120B server:
   export GUIDANCE_EXECUTOR=local
   export GUIDANCE_EXECUTOR_URL=http://127.0.0.1:8000/v1
   ./run.sh
   ```

   `run.sh` starts Reef and runs the recipe directory `recipes/tttd/recipe` on the task's scenario. Each round of the
   recipe runs in a Docker container that calls Reef at the host's IP. So Reef listens on every address of the host,
   with a random token that `run.sh` keeps in `$GUIDANCE_STATE_DIR/token`, unless you set `REEF_TOKEN`. Run the example
   on a network that you trust.

   Choose a fixed, nonzero port. The launcher uses the same settings as `reef serve` to resolve the port and
   the first nonempty entry in `reef.tokens`. If you run the Harbor agent separately, set `GUIDANCE_SERVICE_URL`
   and `GUIDANCE_SERVICE_TOKEN` in its environment. Use an empty token for a service without authentication.

   For GLM-5.2, set `GUIDANCE_EXECUTOR=openrouter` and give `OPENROUTER_API_KEY` through your environment. The
   script reads the key only for executor requests. Do not put its value in configuration or source files.

`serve.yaml` and `config.json` run one update with two groups of four rollouts on four GPUs, and `run.sh` uses
Qwen3-8B. `run.sh` selects GPUs `0,1,2,3` unless `CUDA_VISIBLE_DEVICES` is set: two for the LoRA actor and two for the
serving engines.

### Change the run

- **Grid.** The grid is `groups_per_step` and `rollouts_per_group` in `config.json`. `run.sh` runs the recipe with that
  file, and the harness reads the grid there. Use at least three rollouts per group. Under
  `job_parameters.options`, set `rollout-batch-size` to the groups, `n-samples-per-prompt` to the rollouts per group,
  and `global-batch-size` to their product: `run.sh` stops when the product differs.
- **Paper budget.** Set the grid to 8 by 16. Under `job_parameters.options` in `config.json`, set
  `rollout-batch-size` to 8, `n-samples-per-prompt` to 16, `global-batch-size` to 128 and `num-rollout` to 30. The
  harness reads the step count from `num-rollout`.
- **Paper model.** Set `GUIDANCE_MODEL=Qwen/Qwen3-14B` for the paper's AHC058 and TriMul configurations, and size the
  GPU allocation for that model.
- **Executor output.** Set `GUIDANCE_EXECUTOR_MAX_TOKENS=16384` to limit each executor response during a smoke run.
  Otherwise the provider selects its default output limit. Executor service errors stop the step; they are not
  candidate rewards.
- **Files and paths.** `GUIDANCE_CONFIG` selects another deployment file, and `GUIDANCE_RECIPE_CONFIG` another
  `config.json`.
  `GUIDANCE_STATE_DIR` selects an isolated state root, and `GUIDANCE_MODEL_PATH` existing weights. The launcher
  passes absolute paths to the runtime, and `run.sh` sets the defaults of the `GUIDANCE_*` paths.
- **Judge URLs.** The host judge URL is `GUIDANCE_JUDGE_URL`; the Docker verifier uses
  `GUIDANCE_JUDGE_CONTAINER_URL`. The [judges README](judges/README.md) gives their values.

## What the harness guarantees

1. The guidance model reads the task, parent summary, and verifier score.
2. The frozen executor reads the parent program and new guidance.
3. Each score references the exact guidance receipt and step-grid coordinate.
4. Invalid programs do not enter the executable archive. AHC partial rewards remain trainable.
5. Raw metrics determine archive ranking. Training rewards can use a different scale.
6. Judge infrastructure failures stop the step instead of generating synthetic rewards.
7. A committed archive is restored only with its matching training identity and checkpoint. A restart keeps the
   running recipe run and waits until the checkpoint of the last step serves. `run.sh` stops when that run ended, or
   when `config.json` changed since it started, and asks for a new state directory. The run
   stops when more than one artifact answered the rollouts of a step: the recipe does not train such a step.

The harness makes one guidance attempt per rollout. Malformed guidance gets a zero reward, with no format repair and
no executor call. The executor returns a full `<solution>` and a canonical `<summary>`.

- Search uses rank-prior PUCT, `best_child` Q, ancestor visit updates, two children per expansion, and a top-1000
  archive.
- Training uses the TTT-Discover recipe and the built-in `tttd` algorithm: adaptive entropic advantages, frozen-base
  KL, and rank-32 LoRA publication.
- The final Harbor verifier's reward is evaluation-only, because every training rollout reports its own reward.

## Results

The paper reports 91.89 for Polyomino, 0.1739 ms⁻¹ for Lasso,
850,082,731 on AtCoder for AHC058, and 1,129 µs for TriMul.

- [Discovered solutions](solutions/README.md): complete programs, evaluation commands, and measurement settings.
- [Paper results and search trajectories](results/paper/README.md): comparison data, model configurations, and progress
  during search.
- [Earlier Reef runs](results/README.md): separate Polyomino and TriMul experiments with different configurations.

## Local checks

From the repository root:

```bash
python -m pytest tests/recipes/tttd/test_guidance_ttt.py tests/recipes/tttd/test_guidance_ttt_tasks.py -q -o addopts=
cd docs/site
npm ci
npm run check:docs
npm run lint
npm run build
```

The CPU tests check task selection, reward semantics, archive direction, receipt linkage, invalid candidates,
infrastructure errors, and configuration consistency. A real bootstrap check needs its external evaluator. A
complete training test also needs the frozen executor and a supported GPU stack.

## Files

- `harbor/<task>/`: instruction, task contract, container, and final verifier.
- `harness/`: guidance search, executor client, judge adapter, archive, and controller.
- `prepare.py`: pinned external benchmark and bootstrap downloads.
- `judges/`: official evaluator adapters and setup instructions.
- `run.sh`, `run.py`, `serve.yaml`, `config.json`: one complete Reef and Harbor trajectory.
- `results/`: historical measurements and paper result records.

## Source licenses

Reef's harness and adapters use the repository's Apache-2.0 license.
The [benchmark notices](harbor/NOTICE.md) identify external task sources.
Preparation keeps external code and its original license under ignored `work/` paths.
