# Learn one task of SDPO's Table 3 through Reef

This task trains the model Reef serves with the `sdpo` recipe
(arXiv:2601.20802) on one task of the paper's Table 3. The prompts, the
splits and the scorers are those of the reference implementation
([lasgroup/SDPO](https://github.com/lasgroup/SDPO) at `7c457fc1b1f6`).
`SDPO_TASK` names the task:

- `chemistry`, `physics`, `biology` or `material`: a SciKnowEval domain. A
  prompt is the authors' system message, which fixes the
  `<reasoning>`/`<answer>` format, and a multiple-choice question. An answer
  is correct when the letter between its last `<answer>` tags matches the
  dataset's.
- `tooluse`: ToolAlpaca tool use. A prompt is the documentation of a tool and
  a user question in the ReAct format. An answer is correct when its action
  names and its merged action inputs equal those of the dataset's calls.

The harness runs `python /opt/sdpo/stage.py` in this container. For each
step the runner samples 32 questions 8 times each through the Reef service at
`$REEF_SERVICE_URL`, reports every rollout against its receipt with its
coordinates in the grid and its score, and waits for the step's training
snapshot before sampling the next grid. The recipe holds the step until the grid
is complete, then each rollout's teacher rereads the question with a successful
sibling's response, and its distribution over the student's own tokens is the
target of one optimizer step.

Every five steps, and before the first, the runner evaluates avg@16 on the
task's test split at temperature 0.6 and top-p 0.95. That series is the learning
curve, and the task's reward is its last value.
