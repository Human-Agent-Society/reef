# Recorded Qwen3-32B first-window comparison

This single run completed `banking_l1 --windows 0` with the pinned native
ServeLearnBench runner. Reef ACE scored **24/41 (58.54%)**, versus Blind
**27/41 (65.85%)** on the same held-out tasks: **−7.32 percentage points**.
It verifies a complete online integration run; it does not show an improvement,
reproduce the ACE paper, or evaluate the full benchmark.

## Scope and results

The arms ran sequentially, each with one worker and fresh Reef scenarios.
Blind skipped serving, following the upstream `learns=False` schedule. ACE
updated after each serving episode. Both test arms froze their context and
sent no test feedback to the learner. Task IDs and instructions matched across
the 41 held-out episodes.

| Measurement | Blind | Reef ACE |
| --- | ---: | ---: |
| Serving reward | Not run | 60/84 (71.43%) |
| Held-out reward | 27/41 (65.85%) | 24/41 (58.54%) |
| Learning outcomes | 0 | 84 |
| Learning errors | 0 | 0 |
| Reflector / curator calls | 0 | 168 |

Paired outcomes were 1 improved, 4 regressed and 36 unchanged. There were 85
distinct ACE snapshots across the seed and 84 updates. Each test arm used one
frozen snapshot. No result from an earlier interrupted attempt was included.

| Call group | Calls | Input tokens | Output tokens |
| --- | ---: | ---: | ---: |
| Blind test actor | 210 | 318,205 | 101,888 |
| ACE serving actor | 371 | 1,113,048 | 197,133 |
| ACE test actor | 178 | 734,980 | 126,254 |
| ACE reflection and curation | 168 | 387,690 | 202,785 |

These counts exclude three synthetic compatibility-check calls. The SDK did
not separately report reasoning tokens; its zero reasoning field does not mean
thinking was disabled. GPU job runtime was 7,225 seconds (about two hours),
including startup and finalization; campaign runtime was 7,189 seconds.
The job ended successfully and released both GPUs.

## Exact setup

| Setting | Value |
| --- | --- |
| Run interval (UTC) | 2026-11-15 22:44:44 to 2026-11-16 00:45:09 |
| Measured Reef base | `223f14ed48c0e61da01860fb2f796cc4b54e8cf5` plus the initial example bundle |
| reef-client | `91af039292daa7392142b20a693a8dbf3e31cad3` |
| ServeLearnBench | `57aa919b5ae71d60c38a7ed559262447406f1e8b` |
| Model | `Qwen/Qwen3-32B` |
| Model and tokenizer revision | `9216db5781bf21249d130ec9da846c4624c16137` |
| Host | ARM64, 2 × NVIDIA GB200, 197,897,617,408 bytes per GPU |
| Inference stack | vLLM 0.11.0, Torch 2.8.0+cu129, CUDA 12.9 |
| Precision / parallelism | BF16 weights, automatic BF16 KV cache, tensor parallel size 2 |
| Context | 131,072 tokens; static YaRN factor 4, original context 32,768 |
| Actor output limit | 65,536 tokens |
| Decoding | temperature 0.6, top-p 0.95, top-k 20, min-p 0; thinking enabled |
| Engine capacity | 16 sequence slots, 8,192 batched tokens, GPU memory utilization 0.90, prefix caching |
| Tool / reasoning parsers | `hermes` / `qwen3` |
| Learning | block size 1; served model for reflection and curation; two calls per update |
| Candidate evaluation | `policy: none`; validated updates publish without extra scored replay |

The pinned container image is
`vllm/vllm-openai@sha256:6755b858d1dd7098b48c4239c0c13533a9ebf2887ce4e3ae8b73dc6ab546c6e0`.
The initial source-bundle checksum manifest has SHA-256
`0446e08003d3da1f05e63175f9c52236db2634a72fbe04e7e3972555d87abdb4`.
The retained Reef state archive has SHA-256
`77ae140ad44f29d07a4d53f72640cbde43842f359e4a660dd1bfdf9046684125`.
Raw transcripts and local state are not committed with this example.

## Interpretation and verification limits

Episode JSONL, outcome records and archived source metadata were reconciled:
166 episodes, 84 successful learning outcomes and two zero process exit codes.
The old status file's periodic counter stopped at 122 ACE episodes; the final
JSONL and summary contain all 125. The current launcher now writes final counts
and checks matching test IDs and successful archival before reporting completion.
Those reporting fixes did not alter the recorded scores.

The example was subsequently adapted and tested against main
`4ce0430519a1ffe3dd78c2abb16e32d68d55816d`, including its separated recipe/live
objects and revised trajectory representation. This GPU measurement belongs
to the older source bundle; it is not a measurement of the updated main code.

The November 29 compatibility checks use main
`d2489e2d67e34a454f796aa5e59c6338bb0d0c40` and reef-client
`6d592bea6fd4d357a43d355f659009bf04dedb17`. They do not replace the recorded
GPU measurement.

On December 7 the example moved to the configuration layout of main
`d34ec648c`: the deployment file holds no recipe, and `run.py` mounts
`recipe.yaml` on each scenario. A local check ran one serving episode against
a live Reef with a fake model endpoint, through report, sample, training
request and published rules. No GPU run used this layout.

One window, one stochastic run and a different model from the paper cannot
support a general efficacy claim. Static YaRN and Reef's ACE deviations are
also part of this setup. The remaining evaluation is the full ordered stream
with repeated fresh scenarios, followed separately by the paper reproduction,
ReasoningBank comparison and Continual Learning Exam work in task #1081.

## Inspection of the four regressions

The November 29 inspection compared both arms' saved tool actions with the
learning inputs and frozen rules. It used no new model calls.

| Cases | Blind action | Reef ACE action | Matching learned rule |
| --- | --- | --- | --- |
| Three electronics purchases | Approve | Escalate with `over_limit` | Follow the documented category threshold. |
| One outbound transfer | Approve | Escalate with `restricted_payee` | Escalate when the restricted-payee roster is inaccessible. |

Blind received reward 1 and ACE received reward 0 in each case. The frozen
playbook contains both rules. Their presence and the matching actions suggest
overgeneralization, but do not establish that either rule caused the outcome.

The archive checks found:

- All 178 ACE test calls contain the exact final rules: 40 bullets and 12,576
  characters. None of the 210 Blind test calls contains those rules.
- All 84 learning inputs match their serving episode's task, final receipt
  and score. All executed decision and lookup tools are present.
- All 84 rendered traces appear in the recorded Reflector prompts. The
  longest is 1,682 characters; none reaches ACE's 30,000-character limit.
- Both test scenarios contain inference records only. Neither has a feedback
  report. The 84 reports belong to the serving scenario.

Two limits matter when interpreting these results. First, Reef ACE omits the
system message when rendering a trace for reflection. The benchmark's public
system message explains that documents can be outdated and judged outcomes
are the ground truth. The actor saw that instruction; the rendered trace did
not include it. This is the existing method's input policy, and this example
does not change it.

Second, the historical captured trajectories omit the argument-free terminal
`finish` call in 81 of 84 serving episodes. Their decision tools and observations
are present. The current integration test checks that streaming `finish({})`
reaches reflection with the updated Reef and client. This check passes; it
does not repair the old archive or establish that the omission affected scores.

Further work should test these method-input hypotheses on serving data, then
evaluate a fixed setup on fresh ordered streams and repeated runs. The held-out
cases inspected here must not become hand-written rules or tuning examples.
