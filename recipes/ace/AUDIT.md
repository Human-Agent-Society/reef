# ACE reproduction and benchmark audit

Scope: the ACE part of [task #1081](https://github.com/Human-Agent-Society/reef/pull/1081).
Measured Reef base: `223f14ed48c0e61da01860fb2f796cc4b54e8cf5`.
Integration reviewed against main: `2f6eeb4bf84ead60362119e6afc4a2cd01c778c4`.
Reference implementation: [ace-agent/ace at 82709de](https://github.com/ace-agent/ace/tree/82709de050e1db6e6ef2f07bcb0393560b94992a).
The open [ACE refactor #1076](https://github.com/Human-Agent-Society/reef/pull/1076)
overlaps method organization; this example leaves that implementation intact.

## Current implementation

Read [algorithm.py](../../reef/train/harness_backend/methods/ace/algorithm.py),
[prompts](../../reef/train/harness_backend/methods/ace/prompts/) and the
[existing differences](README.md#differences-from-the-paper) together. Reef
already implements the Generator/Reflector/Curator division and incremental
playbook updates. It owns persistence and publication through the standard
harness backend.

| Dimension | Current Reef behavior | Reproduction consequence |
| --- | --- | --- |
| Generator | The served actor reads `rules.md` | Match the chosen task's actor and prompt, not just the method name. |
| Bullet tags | Reflector may tag any existing bullet | Generator does not emit the paper's used-bullet IDs. |
| Reflection | One call per trajectory | No iterative reflection or answer regeneration. |
| Curation | One call, validated ADD operations | Prompts are Reef's own; do not claim prompt equivalence. |
| Refinement | Exact normalized-text deduplication, count pruning, 100-bullet default cap | Does not match semantic merging and token-budget variants. |
| Trace | No system prompt; long text keeps start/end up to 30,000 characters | Record truncation and context limits in any comparison. |
| Evaluation | Optional generic publication policy | Official online feedback timing must determine when updates occur. |

## One paper result to reproduce

Proposed target: **FiNER online ACE with ground-truth feedback**, plus the same
base model without learned context. [The paper, Table 2](https://arxiv.org/html/2510.04618v1)
reports 76.7 for this ACE condition and 70.7 for the DeepSeek-V3.1 base model.
Those are reference values, not results produced by this repository.

Before reporting a reproduction, pin the upstream financial evaluation data,
ordered split, prompt files, exact model version and endpoint, decoding
parameters, reflection rounds, feedback condition and playbook limits. Run the
unmodified pinned upstream setup first as the reference, then the Reef variant
on the same ordered tasks. Save commands, logs, learned context, token usage
and per-example outputs. A different current model is a transfer experiment,
not an exact reproduction of that row.

The reference run and the changes needed for strict equivalence remain pending.
An external inference endpoint suffices; there is no gradient training job.

## ServeLearnBench

[The runnable example](examples/servelearnbench/README.md) integrates the existing
Reef method with the pinned upstream runner and a Blind baseline. Banking and
retail support is implemented; Pitch remains pending. One Qwen3-32B banking_l1
window completed: Blind 27/41 versus Reef ACE 24/41 on held-out tasks, after
84 serving episodes and 84 successful updates. See the pinned setup and limits
in [RESULTS.md](examples/servelearnbench/RESULTS.md). This does not show a gain.
The full stream and repeated trials remain pending. Scores from this integration
must be labeled Reef ACE, with its deviations above. A window subset is a
diagnostic, not the full benchmark result.

## Continual Learning Exam

Use [the upstream evaluation guide](https://github.com/haoyu-zhao/Continual-Learning-Exam/tree/eef4ae2cf5aee5055241a3ddb674c922a6f43c1b)
and pin its runtime and task revisions separately. Public task material alone
does not provide a complete scored execution. The full evaluation environment
and scoring access still need to be provisioned.

Start with the upstream Lite workload on Linux with Docker. Keep its task order,
level progression, time limits, trial/retry policy and category-level feedback.
Do not send evaluator rubrics to the reflector. Both ACE and frozen baseline
must retain the same conversation and permitted workspace history; only the
learned playbook update differs. Reuse Reef's adapter, CaptureProxy, report
samples and harness backend for the integration. No CLE runner or measured CLE
result is included yet.
