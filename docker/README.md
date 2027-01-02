# Docker

The Reef image holds Reef and its full GPU training stack (Slime, SGLang, Ray and Megatron). One container of this
image runs a whole Reef deployment. Build the image and open a shell in it, from the root of a checkout:

```bash
docker build -f docker/Dockerfile.reef -t reef .
docker run --gpus all --network host --ipc host --shm-size 32g -it --name reef-gpu \
  -v ~/models:/root/models \
  -v "$PWD":/workspace/Reef -w /workspace/Reef \
  reef bash
```

[Install Reef](https://reefinfra.ai/docs/getting-started/installation/#build-the-gpu-image-for-weight-training)
explains each flag and how to check the build. To run a recipe directory, start the shell with the command of [Run
recipe rounds from the
image](https://reefinfra.ai/docs/getting-started/installation/#run-recipe-rounds-from-the-image) instead: it also mounts
the host's Docker socket.

```text
docker/
  Dockerfile.reef           the image, with the targets reef (the default) and tttd
  Dockerfile.recipe-round   the image of the one-time sandbox of a recipe round
  patch/                    fixes to Slime and SGLang that the build applies
```

`Dockerfile.recipe-round` holds Docker and Harbor. [Run each round in a one-time
sandbox](https://reefinfra.ai/docs/user-guide/production/#run-each-round-in-a-one-time-sandbox) shows how to build an
E2B template from it.

There is no docker-compose layer. `reef serve -c <config>` derives the processes from the deployment file and starts
each one directly, with PID and log files in `reef.run-dir` (`.reef/run` by default). It starts only the processes that
the file's components and its training backend need.

## Run

In the shell of the image, or on any host with the dependencies installed, start Reef:

```bash
export REEF_TOKEN=$(openssl rand -hex 16)
reef serve -c recipes/basic/examples/arithmetic/serve-sglang.yaml
```

In a second shell with the same `REEF_TOKEN`, create a scenario. The engine starts with the model of the first
scenario:

```bash
curl http://127.0.0.1:8900/reef/scenarios -H "Authorization: Bearer $REEF_TOKEN" \
  -H "content-type: application/json" -d '{"name": "demo", "model": "Qwen/Qwen2.5-7B-Instruct"}'
```

To run only the Reef server against an already-running provider, use a config without local inference or training:

```bash
export REEF_UPSTREAM_API_KEY=sk-...    # the key of the provider that the file names
reef serve -c recipes/basic/examples/arithmetic/serve.yaml
```

### Example configs

| Config | Processes started | GPUs | Changes weights |
|---|---|---:|---:|
| `recipes/basic/examples/arithmetic/serve-sglang.yaml` | local SGLang + Reef | 1+ | no |
| `recipes/basic/examples/arithmetic/serve.yaml` | Reef proxying to an HTTP provider | none | no |
| `recipes/<recipe>/examples/<example>/serve.yaml` of a recipe that trains on Slime | Ray + inference component + Reef with Slime training | 2+ | yes |

A deployment file names components (inference, training), not processes. It names no recipe: start one on a scenario
with `reef recipe run`. `reef serve` starts each process after the processes that it depends
on are ready. [Use Reef](https://reefinfra.ai/docs/user-guide/use-reef/) trains a model from start to finish.

The rounds of a recipe directory and the Harbor tasks run in containers of their own, by default on Docker, so the shell
in the image must reach a Docker daemon. [Run recipe rounds from the
image](https://reefinfra.ai/docs/getting-started/installation/#run-recipe-rounds-from-the-image) gives the command and
the other steps. Its Docker socket gives the container full control of the host's Docker.

### Stop, and what stays

Press Ctrl-C to stop `reef serve` and the processes that it started. The state stays:

| State | Setting | Default |
|---|---|---|
| Agent records | `storage.agent-record-dir` | `.reef/agent-record` |
| Published versions | `storage.artifact-repository` | `.reef/artifacts.git` |
| PID and log files | `reef.run-dir` | `.reef/run` |

To also delete the recorded agent records, remove the agent record directory.

## Build options

TTT-Discover's Qwen3-8B LoRA experiment uses the optional `tttd` target. It
adds only the Erdős evaluator's solver dependencies for generated programs,
alongside a qualified Slime digest:

```bash
docker build -f docker/Dockerfile.reef --target tttd \
  --build-arg SLIME_IMAGE_TAG='latest@sha256:a97ec147e37bef050337a9b229036eda00b4aa9c4d02b31a0109dc850f8ca342' \
  -t reef-tttd:qwen3-8b .
```

## What the build changes

The image inherits the GPU training stack and installs Reef's exact runtime
pin from `pyproject.toml`, together with SGLang, Ray, and the training
dependencies.

The build also fixes parts of the stack. The sections below give the fixes that set a condition on your deployment.
The comments of `docker/Dockerfile.reef` explain every patch of `docker/patch/`.

### LoRA serving

Reef's serving engines run the base image's SGLang, so LoRA training
(`--megatron-lora-rank`) works on any weight-training recipe without a
separate image. The build fails if that SGLang lacks the fix for how Qwen3.5
vision-language models rotate image tokens (sgl-project/sglang#34446).

### Qwen3.5 image inputs

The build changes Slime's Qwen3.5 trainer so that its vision tower
computes the same image features as SGLang. It copies
`docker/patch/slime_qwen3_5_vision_numerics.py` into Slime and applies
`docker/patch/slime_qwen3_5_vl_vision_numerics.patch`. The features are
bit-identical to the engine's only when all of these are true:

* The engine uses the sdpa vision attention backend. On CUDA, SGLang uses
  another backend by default. Set `mm-attention-backend: sdpa` under
  `inference.options`. The engine log shows
  the backend in the line `Using <backend> as multimodal attention backend`.
* Each request has at most one image that misses the engine's embedding
  cache. The engine encodes those images of one request together, and the
  trainer encodes each image alone. The engine encodes per request only when it
  encodes images itself: with no `encoder` worker (EPD) and with
  `mm-enable-dp-encoder` off. The EPD encoder merges the images of up to
  `SGLANG_ENCODER_MAX_BATCH_SIZE` (default 8) requests in one call.
* The trainer and engine use the same SGLang revision. If you change
  `SLIME_IMAGE_TAG`, check the features again. Leave `rl_on_policy_target`
  unset. In SGLang 1.0.1 this option forces rotary frequencies to be
  computed on CPU, which can round differently from CUDA.

The vision patch accepts Transformers 5.12, 5.13 and 5.19. The image has
5.19.0 (see below). CPU tests covered SGLang 0.5.21 and 1.0.1 with
Transformers 5.19.0.

The build also applies `docker/patch/slime_thd_cp1_indices.patch`. Without it,
Slime's Qwen3.5 vision-language trainer fails in the first training step.
This happens when the context parallel size is 1 and a packed sequence has an
odd length.
THUDM/slime#2376 fixes the call site. This patch is a helper-side variant
with the same result.

### Transformers and Tokenizers

The image replaces the base's Transformers 5.12.1 and Tokenizers 0.22.2 with
5.19.0 and 0.23.2, the versions that SGLang 1.0.1 pins. Training needs
Tokenizers 0.23 or later to encode only the new text of each turn
(`copied_prompt_encoder` in `reef/core/prompt_encoding.py`). `docker/patch/sglang_transformers_5_19.patch`
adds SGLang's own changes for these versions to the base's SGLang 0.5.21. It
does not cover SGLang's diffusion models.

Qwen3.5 gets other token IDs than in earlier images for text with combining
marks, such as Hindi, Thai or Arabic with vowel signs. Transformers 5.12.1 split
such text with Qwen2's rules; 5.19.0 follows the model's `tokenizer.json`. Token
IDs that an earlier image recorded for such text differ from a new encoding.

### FlashInfer

The image replaces the base's FlashInfer with 0.7.2.post1. Versions before 0.7.0
can compute wrong attention in SGLang's default `flashinfer` backend (upstream
FlashInfer issue #2896), so rollout log-probs drift from the trained policy.
If you serve from another environment with FlashInfer older than 0.7.0, set
`attention-backend: triton` under `inference.options`.

When Slime trains on rollout log-probs, its policy loss reports the mean
per-token gap between trainer and rollout log-probs as
`train/train_rollout_logprob_abs_diff`. This value has no fixed threshold. It
grows with the entropy of the model's predictions on the sampled tokens, which
Slime reports as `train/entropy_loss`. On RTX PRO 6000 (sm_120) with
FlashInfer 0.7.0, the `recipes/sao/examples/imo_answerbench` smoke run with
Qwen2.5-1.5B-Instruct reported 0.005 to 0.019. Each value was about 0.02 to
0.04 times `train/entropy_loss`. So this value alone does not show whether an
engine has the FlashInfer bug. Check the FlashInfer version instead. The image
build fails if the installed FlashInfer lacks the fix.

### Attention backend on SM 8.x GPUs

The base image ships `flash-attn-4` (`4.0.0b19`), which has no backward pass
for compute capability 8.x GPUs (such as A40, A100, A10, and RTX 30 series;
only 9.x-12.x are supported) and fails MLIR compilation on grouped-query
attention forward passes on SM 8.x. Each Slime worker checks the capability of
its `LOCAL_RANK` CUDA device (matching Slime's `set_device`, falling back to
`torch.cuda.current_device()` if unset or invalid) before model initialization:

* When both FlashAttention-2 (`2.x`) and `flash-attn-4` are installed,
  Transformer Engine 2.18 prefers `flash-attn-4` over FlashAttention-2 unless
  `NVTE_FLASH_ATTN_V4=0` is set. With `attention-backend: auto` or `flash` (and
  `flash_attention_version` unset or `2`, and `NVTE_FLASH_ATTN_V2` not `0`):
  if `NVTE_FLASH_ATTN_V4` is already `0`, Reef leaves the backend unchanged with
  no warning; if `NVTE_FLASH_ATTN_V4` is unset, Reef sets
  `NVTE_FLASH_ATTN_V4=0` in the worker environment so Transformer Engine selects
  FlashAttention-2, and logs a warning. Set `NVTE_FLASH_ATTN_V4=0` explicitly or
  uninstall `flash-attn-4` to avoid the warning.
* When `flash-attn-4` cannot be bypassed (no FlashAttention-2 package,
  `NVTE_FLASH_ATTN_V4=1`, `NVTE_FLASH_ATTN_V2=0`, or
  `flash_attention_version=4`):
  * With Megatron's default `attention-backend: auto`, Reef switches the worker
    to `unfused` (preserving Megatron's `AttnBackend` enum type when parsed) and
    logs a warning. Set `training.options.attention-backend: unfused`
    explicitly, or uninstall `flash-attn-4` and install an sm8x FlashAttention-2
    build (or set `NVTE_FLASH_ATTN_V4=0` alongside FlashAttention-2), to avoid
    the warning.
  * With an explicit `attention-backend: flash`, the worker fails before model
    initialization with a message naming the GPU compute capability and the same
    remediation steps.

On SM 8.x, `attention-backend: fused` fails for packed/THD bfloat16 inputs on
SM 8.6, and Megatron rejects `NVTE_FLASH_ATTN=0` with `auto`. SM 9.x GPUs (for
example H100) are unaffected: Transformer Engine prefers cuDNN fused attention
on Hopper, and `flash-attn-4` also supports backward passes on 9.x-12.x.
