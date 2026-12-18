# OPSD

On-Policy Self-Distillation with a hint and an anchor trains the served model on its own attempts at scored tasks.
A stronger model reads each failed attempt and writes a hint. The failed attempt then distils the same model with
the hint in its prompt, and a solved attempt distils the weights of the start, so the model keeps what it could do
already. The method follows On-Policy Self-Distillation ([arXiv:2601.18734](https://arxiv.org/abs/2601.18734)),
whose teacher reads a reference solution. It is Slime's built-in `opsd` algorithm, and this directory holds its
example.

- **You will:** improve an artifact in rounds: it attempts tasks, a stronger model hints the failed attempts, and
  one job trains the round's attempts.
- **You need:**
  - A runtime on the Reef platform, whose training backend is Slime. The example uses the `hint` operator of the
    platform's sample processing, which `reef serve` alone does not have.
  - Tasks in the runtime's evaluation split, and a harness that attempts them.
  - A stronger model in the platform's LLM gateway, to write the hints.
  - One chat template for serving and training.
- **Time:** not measured.

## Run the example

In [`examples/rounds/recipe.yaml`](examples/rounds/recipe.yaml), replace `M0` with the ID of the artifact to
improve, the task names with tasks of the evaluation split, `terminus-2` with your harness, and
`<a stronger model>` with a model of the LLM gateway. Mount the file on the runtime's scenario and start the
recipe `opsd`:

```bash
reef scenario mount <scenario> recipes/opsd/examples/rounds/recipe.yaml --url "$REEF_URL"
curl -sS -H "Authorization: Bearer $REEF_TOKEN" -H "Content-Type: application/json" \
  -d '{"command":"run","arguments":{"name":"opsd","request_id":"opsd-1"}}' \
  "$REEF_URL/reef/scenarios/<scenario>/recipe/commands"
```

The command starts the run. The recipe's status holds each round: its evaluation, its trajectory set, its job, its
new artifact and its score ([Rounds](../../docs/user-guide/recipes/recipe-programs.rst#rounds)). The run activates
no artifact: serve the best one yourself.

## What it trains

The served model's weights. Each round takes three steps:

1. **Attempts.** The round's artifact attempts each rollout task, without a hint. The task's own check scores
   each attempt.
2. **Hints.** The `hint` operator sends each failed attempt to the stronger model: the task and the session. The
   model writes a hint for the next attempt. The operator puts the hint into the request that the attempt's
   teacher reads, after the task. The attempt itself stays as the model wrote it.
3. **Training.** One `opsd` job trains the round's attempts from the round's artifact.

The hint and the score of an attempt select its teacher and its weight in the loss:

- A failed attempt with a hint: the teacher is the model with the hint in its prompt. It is a copy of the weights
  that moves 1% toward the policy after each step. The sample has the weight 1.
- A solved attempt: the teacher is the weights of the start on the student's own sequence. The sample has the
  weight `anchor-weight`, 0.1 by default.
- A failed attempt without a hint has the weight 0. The stronger model gave no usable hint for it.

Reef starts new workers for each job, from the checkpoint of the job before. So both teachers come from files:

- The weights of the start are the model of the scenario, which each job's workers load.
- The copy that moves is kept in `opsd-self-teacher/` beside the Megatron checkpoints. Each job's workers read
  it, move it once, and write it again. It is a float32 copy of all the weights.

The `opsd` loss is the forward KL from the teacher to the student at each token that the student sampled. By
default each distribution is its probabilities at the teacher's 64 highest ids, plus one bucket for the rest.

OPSD has no recipe class and no samples class. The algorithm reads two fields of each trajectory of the set that
it trains:

- `extra.reef.teacher`: the request that the teacher reads, which holds the hint. A trajectory without it has no
  hint.
- `extra.reef.reward`: the score of the attempt.

The `hint` operator writes the first field. Another program can write it too: the algorithm does not ask where a
hint comes from.

## When to use it

- The tasks have a score, the model fails a part of them, and a stronger model can say how to do better.
- The model must not lose the tasks that it solves already.

Use another algorithm for other feedback:

- A demonstration of the response for each call, without scores: [SDFT](../sdft/README.md).
- Several scored attempts at each question, without a stronger model: [SDPO](../sdpo/README.md).
- A stronger model that scores the student's tokens directly: [OPD](../opd/README.md).

## Configuration

The recipe `opsd` of the recipe file is Reef's [Rounds](../../docs/user-guide/recipes/recipe-programs.rst#rounds).
These keys of its `config` make the rounds on-policy and select the method:

- `rollout_with: newest` and `data_policy: this_round`: each round trains its own attempts from the artifact that
  made them. An attempt of an older artifact does not train.
- `rollout.rollouts_per_task`: the attempts at each task in a round. All attempts of a round train in one job.
- `process.steps`: the steps of the round's sample processing. The params of the `hint` operator:
  - `model`: the stronger model, a model of the LLM gateway.
  - `solved_score`: an attempt at or above this score gets no hint. Keep it equal to
    `success-reward-threshold`.
  - `insert_before`: a text of the first user message. The hint goes before it, so the hint follows the task
    when an agent's own instructions come after the task. Empty puts the hint at the end of the message.
  - `template` and `max_words`: the block that holds the hint, and the longest hint.
- `parameters.objective: opsd`: Slime's built-in `opsd` algorithm trains each job.
- `parameters.algorithm_options`: the options of the `opsd` algorithm and its
  [distillation base](../../reef/train/slime_backend/objectives/distill/algorithm.py). Each is the Slime flag
  `opsd-<name>`.
  - `anchor-weight`: the weight of a solved attempt. 0 leaves the solved attempts without a target.
  - `success-reward-threshold`: an attempt at or above this score is solved.
  - `teacher-update-rate`: the rate at which the self-teacher follows the policy. 0 keeps the weights of the start.
  - `top-k` and `top-k-distribution`: the ids on which the loss compares the two distributions.
  - `anchor-checkpoint`: the weights that score the solved attempts. Empty selects the model of the scenario.
- `parameters.options`: Slime's training hyperparameters of each job.
  - `calculate-per-token-loss`: divide the loss by the trained tokens of the step, so a long attempt counts by its
    tokens.
  - `rollout-temperature`: the loss divides the logits of both models by it. Set 1 to compare the distributions
    as they are.
  - `seq-length`: the longest sequence that trains.
  - `log-probs-chunk-size`: the rows of one block of the loss and of the teachers' passes. With the top-K
    representation the model hands out its logits in the dtype of the weights, and each block is converted to
    float32 by itself. A long attempt then needs about 1 MB of GPU memory for each token with bf16 weights, for
    the logits and their gradient, and the memory of one block. With `top-k: 0` the logits are float32.

An attempt of several calls trains every reply when the chat template renders it as one sequence. A chat template
can leave the thinking of earlier turns out of a later prompt, as Qwen3.5's template does after each new user
message. Such an attempt with a hint is not one sequence, and it does not train.

Each worker keeps two more copies of the weights in host memory: the self-teacher, with a float32 accumulator, and
the anchor.

## Results

No measured results. The example has not run on a platform deployment.

## Files

The directory holds the example:

```text
opsd/
  examples/
    rounds/
      recipe.yaml   rounds of attempts, hints and one opsd job each
```

The algorithm ships with Reef, one file for each service that runs a part:

- [`reef/train/slime_backend/objectives/opsd/algorithm.py`](../../reef/train/slime_backend/objectives/opsd/algorithm.py):
  training service: every job trains; OPSD's settings; a sample's row holds its teacher sequence.
- [`reef/train/slime_backend/objectives/opsd/worker.py`](../../reef/train/slime_backend/objectives/opsd/worker.py):
  GPU workers: the weight of each sample, the two teachers' passes before each step, the kept copy of the
  self-teacher, and the KL loss of each step, computed in blocks of rows.

The `hint` operator is part of the platform's sample processing, not of Reef.

The tests are in [`tests/slime_backend/test_opsd_pipeline.py`](../../tests/slime_backend/test_opsd_pipeline.py),
[`tests/slime_backend/test_opsd_worker.py`](../../tests/slime_backend/test_opsd_worker.py) and, for the example,
[`tests/recipes/opsd/`](../../tests/recipes/opsd/).
