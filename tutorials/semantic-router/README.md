# Route requests between a student and a teacher per Scenario

Reef can choose, for each request, which of several models answers. In this tutorial an easy request goes to a small
student model, and a request that matches a rule goes to a teacher model.

- **You will:** start Reef with a Semantic Router (SR) beside it, send requests that go to the student and to the
  teacher, and change the policy while Reef runs.
- **You need:** Linux with Docker, and no GPU: a CPU stand-in replaces the models. [Requirements](#requirements) lists
  each.

`reef serve` runs one unmodified SR container next to a record-only Reef server. Clients call
Reef only. For an automatic request, Reef asks
SR which model to use, calls that model, and returns its normal JSON or SSE response with a receipt. Each Scenario has
its own targets, default target and routing rules:

- `model: auto` goes to the Scenario's default target (the student), unless
  a keyword or domain rule matches the request. It then goes to that rule's
  target (the teacher in this example). Reef asks SR through its HTTP
  routing preview and checks the answer against the manifest and the SR
  runtime it verified.
- `model: <target ID>` pins one of the Scenario's own targets. A pin never
  calls SR.

```text
client ─token, x-reef-scenario─▶ Reef (127.0.0.1:8900) ─▶ selected student or teacher service
                                   │
                                   └─ model: auto only: POST /api/v1/routing/preview ─▶ SR
```

Reef stores each request's Scenario, target, matched rule, manifest version
and SR runtime hash (`null` for a pin) in its record, and links feedback sent
to `POST /reef/report` to that record.

To run this flow with two real models on one GPU and measure the serving
pause during a policy change, see the [Qwen2.5 student and teacher example](qwen2.5/README.md).
To route student rollouts into two on-policy distillation updates with a separate
training service, see the [OPD routing feasibility test](opd/README.md).

What this covers, and what it does not:

- Reef listens on `127.0.0.1` only, runs with the local `uni` executor, and
  calls existing OpenAI-compatible Chat Completions services. It does not start
  generation models. When configured, SR loads the domain classifier.
- Routing uses a default target, keyword rules, optional rules on a
  pretrained domain classifier's prediction, and explicit pins. Every rule
  names one target (SR's static selection). Other SR policies, such as
  learned model selectors, confidence escalation, fallback or shadow
  requests, are not used.
- The service records inference and feedback. It does not train models.
- Any holder of a Reef server token may name any configured Scenario. Binding
  callers to Scenarios belongs to a gateway in front of Reef.

## Requirements

- Linux, with `docker` and `docker compose` (v2) usable by the user who runs
  `reef serve`, and `docker buildx` for the first start (step 1).
- Reef installed from this checkout in a Python 3.12 environment.
- Free loopback ports: 8900 (Reef), 50053 (SR's HTTP API) and one per model
  service (8101-8104 below).

Run every command from the repository root.

## 1. The Semantic Router image

This Reef release supports upstream commit
`c89d5d4c15117b0a7b1e09c87c6c863dd1efcb59`, unmodified, and builds its image
for you. When the manifest names no image, as the example does, the first
`reef serve` builds it with Docker Buildx straight from that commit on GitHub,
labels it, and tags it `reef-semantic-router:<commit prefix>-<recipe>`. Later
starts reuse that image; no Git checkout is needed.

The first build has these requirements and limits:

- It needs network access to GitHub, Docker Hub and the package registries the
  upstream Dockerfile uses (Debian, PyPI, crates.io, Go modules and Hugging
  Face). It also needs plenty of free disk space.
- It can take a long time.
  `reef.routing_deployment.image_build_timeout_seconds` (default 3600) bounds
  it.
- Its progress goes to `semantic-router-build.log` in the deployment's state
  directory, `${XDG_STATE_HOME:-~/.local/state}/reef/routing/<deployment_id>/`.
  Only you can read the log. Treat it as private: Docker can report proxy or
  registry details there.
- Ctrl-C ends the build command and its process group. Docker may still keep or
  finish build cache, which Reef does not remove.
- The source commit is pinned, but the upstream build uses mutable base image
  tags and resolves system and Python packages when it runs. Two cold builds
  are therefore not bit-identical, and a later cold build can fail where an
  earlier one passed.

Reef refuses a cached image whose labels name another revision or recipe;
remove it with `docker image rm` and start again. Reef removes no image itself.
After an upgrade to a Reef release that pins another commit, remove the old
`reef-semantic-router` image when no deployment uses it.

To run an image you built or pulled yourself, for example on a host without
network access, name it in the manifest's `deployment.semantic_router_image`,
either by repository digest (`repository@sha256:<64 hex digits>`) or by local
image ID (`sha256:<64 hex digits>`, from `docker image inspect --format '{{.Id}}'`).
Reef then skips the automatic cache lookup and build, but still inspects that
image as described below.

In both cases, before creating a container, including during recovery, Reef
checks that the image's `org.opencontainers.image.revision` label exactly
matches the pinned commit; a missing or different label prevents startup. The
label is the image's declared source version; it does not prove that the
binaries were built from that source. Recovery never builds: it restarts the
image the deployment started with.

## 2. Start the model services

Each target needs an OpenAI-compatible service whose `GET /v1/models` lists its
model ID and whose `POST /v1/chat/completions` answers both ordinary and
`"stream": true` requests. Reef checks every target's `/v1/models` before it
accepts requests.

To try the flow without GPUs, start the deterministic CPU stand-in four times,
once per target of [`manifest.example.yaml`](manifest.example.yaml). It runs no
model; every answer is `"<model ID> answered."`, which shows which target was
used:

```bash
for target in 8101:code-student 8102:code-teacher 8103:math-student 8104:math-teacher; do
  python tutorials/semantic-router/fake_provider.py --port "${target%%:*}" --model "${target#*:}" &
done
curl -sS http://127.0.0.1:8102/v1/models
```

They run in the background of this shell; stop them with `kill %1 %2 %3 %4`
when you are done.

## 3. Write the manifest

Copy [`manifest.example.yaml`](manifest.example.yaml) to a private location and
edit it:

- `targets` lists every model service: its `provider_model` (the model ID its
  API accepts), an immutable `revision` you choose to identify the deployment,
  its `url` without `/v1`, and `role`. Add `api_key_env` to name the
  environment variable that holds a service's API key.
- `scenarios.<name>` lists the Scenario's `targets`, its `default_target`, and
  `rules`. Each rule has a `name`, `keywords` and the `target` an automatic
  request matching a keyword uses. Optional `match: all` requires every
  keyword instead of any one, and `case_sensitive: true` stops ignoring case.
  A rule may instead name `domains`; see
  [Route by a pretrained domain classifier](#route-by-a-pretrained-domain-classifier).
  Scenarios may share a target.
- `deployment` names no image, so Reef builds it (step 1). To use your own,
  add `semantic_router_image` with a repository digest or local image ID;
  image tags without a digest are rejected.

```bash
mkdir -p ~/reef-routing && chmod 700 ~/reef-routing
cp tutorials/semantic-router/manifest.example.yaml ~/reef-routing/manifest.yaml
```

Reef records the declared `revision`; it does not check which weights a
service actually loaded. `role` describes a target and does not start
training.

## 4. Configure and start Reef

Write `~/reef-routing/reef.yaml`:

```yaml
reef:
  host: 127.0.0.1                # required: routing serves loopback only
  port: 8900
  tokens: ["${REEF_TOKEN:?}"]
  routing_manifest: /home/you/reef-routing/manifest.yaml
  routing_deployment:
    deployment_id: opd-routing   # names the SR container and its saved state
    restart_policy: fail_stop    # or bounded: up to max_restarts SR recoveries
inference:
  # Reef's launcher needs a reachable default; routed requests use the manifest's targets, and a routed scenario
  # serves the model of its default target.
  upstream_url: http://127.0.0.1:8101
```

The file has no recipe: the routed scenarios mount none, so they keep their records and train nothing.

Start it in its own terminal:

```bash
export REEF_TOKEN="$(openssl rand -hex 32)"
reef serve -c ~/reef-routing/reef.yaml
```

`reef serve` finds or builds the SR image (step 1), renders the SR
configuration, starts the SR container and the Reef server, waits until SR
runs exactly that configuration, publishes SR's runtime hash to Reef, checks
every model service and one preview per Scenario, and only then accepts
requests. Its `[reef-routing] {..., "state": "prepared"}` line names the image
(`semantic_router_image`) and the generation's `snapshot_version`. It is ready
when its log shows a line like
`[reef-routing] {..., "state": "ready"}`. During image preparation, the Reef HTTP
port is unavailable. Once the service starts listening, inference returns 503
until ready and whenever admission is paused. `GET /healthz` reports only that
the Reef process is alive.

SR's HTTP API is published on `127.0.0.1:50053` only, with two credentials that
`reef serve` generates at each start: one allows only previews, the other only
configuration and readiness. Reef's own lifecycle control uses a private Unix
socket, never `reef.port`. See the
[settings reference](../../docs/reference/configuration-settings.rst#server)
for every `routing_deployment` setting.

## 5. Send requests

In another terminal with the same `REEF_TOKEN`:

```bash
chat() {  # chat <scenario> <JSON body>
  curl -sS -i http://127.0.0.1:8900/v1/chat/completions \
    -H "Authorization: Bearer $REEF_TOKEN" -H "x-reef-scenario: $1" \
    -H 'Content-Type: application/json' -d "$2"
}

# Default: the student answers.
chat code-opd '{"model":"auto","messages":[{"role":"user","content":"Fix this loop."}]}'
# A rule keyword: the teacher answers. The keyword is part of the prompt the model sees.
chat code-opd '{"model":"auto","messages":[{"role":"user","content":"reef_teacher_required Fix this loop."}]}'
# A pin: this target answers, and SR is not asked.
chat code-opd '{"model":"code-teacher","messages":[{"role":"user","content":"Fix this loop."}]}'
# Another Scenario's target: 403 target_not_allowed, and no model is called.
chat code-opd '{"model":"math-teacher","messages":[{"role":"user","content":"Fix this loop."}]}'
# SSE: the same selection, streamed.
chat code-opd '{"model":"auto","stream":true,"messages":[{"role":"user","content":"Fix this loop."}]}'
```

With the CPU stand-in, the first and last answers contain
`"code-student answered."` and the second and third `"code-teacher answered."`.
An ordinary response carries its receipt in the `x-reef-agent-record-id`
header. A stream carries it in a `data: {"reef": {"agent_record_id": ...}}`
event just before `data: [DONE]`; Reef sends that event only after the record
is saved.

Send feedback for a receipt in the same Scenario:

```bash
curl -sS http://127.0.0.1:8900/reef/report \
  -H "Authorization: Bearer $REEF_TOKEN" -H 'x-reef-scenario: code-opd' \
  -H 'Content-Type: application/json' \
  -d '{"score": 1, "references": ["<receipt>"]}'
```

A routed Reef serves only `POST /v1/chat/completions`, `POST /reef/report` and
`GET /healthz`; other routes return 404. Apart from `model`, which Reef replaces
with the selected target's model ID, the model service receives the client's
JSON body unchanged.

## How SR checks keywords

Rules apply only to `model: auto`. Following the pinned SR source, confirmed
against the running image for the cases in parentheses:

- SR reads the latest user message that has text: string content, or the
  `text` of content parts whose type is `text`, `input_text` or missing. Earlier
  user messages are ignored (an earlier user message with the keyword selects
  the default).
- While any user message has text, system, developer and assistant messages
  and tool results are ignored (a system or developer message with the keyword
  selects the default).
- If no user message has text and none has an inline image, SR checks the
  system, developer and assistant texts together instead (a keyword in a
  system or assistant message then selects the rule). Tool results are never
  checked.
- Keywords match regardless of case (an uppercase keyword selects the rule),
  unless the rule sets `case_sensitive: true`. A keyword made of letters,
  digits or underscores matches only as a whole word.
- A rule matches when the text contains any of its keywords, or every one with
  `match: all`.
- If several rules match, the rule listed first in the manifest is used, also
  between keyword and domain rules. No match means the default target.

## Route by a pretrained domain classifier

A rule can name `domains` instead of `keywords`. SR then runs a local
pretrained classifier on the request text and the rule matches when the
classifier predicts one of its labels. The rule still names one target: this is
a trained prediction followed by a fixed mapping. It is not a learned model
selector, and it trains nothing.

Reef supports the local ModernBERT classifier layout of
[`vllm-sr/Vela-1.0-Encoder-307M-Domain`](https://huggingface.co/vllm-sr/Vela-1.0-Encoder-307M-Domain)
(Apache-2.0), tested at revision `736c049c8710e16011c0216ff1bd79c5a1c399db`.
Download its four runtime files into a private directory once; Reef and SR
never download them:

```bash
REV=736c049c8710e16011c0216ff1bd79c5a1c399db
mkdir -p ~/models/vela-domain && cd ~/models/vela-domain
for file in config.json tokenizer.json model.safetensors category_mapping.json; do
  curl -fLO "https://huggingface.co/vllm-sr/Vela-1.0-Encoder-307M-Domain/resolve/$REV/$file"
done
sha256sum config.json tokenizer.json model.safetensors category_mapping.json
cd -
```

Add the classifier to `deployment` and domain rules to the Scenarios:

```yaml
deployment:
  domain_classifier:
    model_directory: /home/you/models/vela-domain   # absolute, no symlinks
    threshold: 0.5
    files:   # the digests printed above; these are for revision 736c049c
      config.json: sha256:2741d5ac33b7c56fd3c716e6b434e4616d6f0d943b9f0634fbf3bb1e7dd8cafd
      tokenizer.json: sha256:609d8f4c067cd3950f88594c5a802616cea245823836ef5848ee4fc40aab5b6f
      model.safetensors: sha256:be89c0202dc630796e0487b2cb661103782fc2d8aa181a8f92bd67b697d089a4
      category_mapping.json: sha256:48ce5b71a0d3479e460af7e5a39dd05a7c66728380f201a1f794b335de915b1a
scenarios:
  code-opd:
    rules:
      - name: teacher_requested
        keywords: [reef_teacher_required]
        target: code-teacher
      - name: math_request          # not a label name, such as "math"
        domains: [math]
        target: code-teacher
```

- A domain rule takes `name`, `domains` and `target` only. Labels are the
  classifier's own: `biology`, `business`, `chemistry`, `computer science`,
  `economics`, `engineering`, `health`, `history`, `law`, `math`, `other`,
  `philosophy`, `physics` and `psychology`. Within one Scenario a label can
  appear in only one rule, ignoring case, because SR keeps one rule per label.
- A domain rule cannot be named like a label. SR reports a predicted label that
  no rule names under the label itself, which would match such a rule.
- Below `threshold`, preview matches no domain rule. Other matching rules or
  the Scenario default can still select a target. Each Scenario uses only its
  own rules; the same label may serve different targets in different Scenarios.
- When it renders a configuration, at startup, at each `SIGHUP` and in the
  `validate` command, Reef refuses a classifier unless each of the four files
  is a regular file reached without a symlink and has its digest, and
  `config.json` and `category_mapping.json` list the same labels in the same
  order. It then mounts only these four files, read-only, at
  `/models/reef-domain/` in the SR container, with Hugging Face offline mode
  set. Other learned SR modules stay disabled.
- Domain rules, keyword rules, defaults and target membership can change with
  `SIGHUP`. Changing the classifier's directory, files or threshold needs a
  restart.
- The digests are checked when a configuration is rendered. The read-only
  mount stops the container from changing the files, not the host: do not
  change them while the deployment runs.
- With rootless Docker or user namespace remapping, the container's mapped
  user also needs permission to read the four host files.
- The pinned SR reads at most 512 tokens of a request for this classifier and
  drops the rest, although the model accepts longer input.

### Check it end to end

[`domain_smoke.py`](domain_smoke.py) is an opt-in functional check against the
real SR; it is not run by the test suite. It needs the four CPU stand-ins of
step 2. Write the two manifests, start `reef serve` with the first one, then
run the check in another terminal with the same `REEF_TOKEN`:

```bash
python tutorials/semantic-router/domain_smoke.py manifests \
  --model-directory ~/models/vela-domain --output-directory ~/reef-routing
# Set reef.routing_manifest to ~/reef-routing/manifest.yaml, then start reef serve as in step 4.
python tutorials/semantic-router/domain_smoke.py check \
  --manifest ~/reef-routing/manifest.yaml \
  --updated-manifest ~/reef-routing/manifest.updated.yaml \
  --reef-pid <PID-of-this-reef-serve-process>
```

The generated manifests name no image, so the deployment runs the image of
step 1, and the update keeps it. Use the PID of that Reef deployment for the
check. The check sends math prompts as JSON and SSE to `code-opd`, as SSE to
`math-opd`, and biology prompts as JSON to both Scenarios. It
pins a target, checks that a pin to another Scenario's target is refused, and
checks each receipt. It then replaces the manifest with the updated one, which sends
`code-opd`'s math rule to its student, sends `SIGHUP`, and repeats the
requests. Last, it sends one feedback report per Scenario for that Scenario's
receipts and checks that a report for another Scenario's receipt is refused.
It prints each check and exits 1 if any fails. The prompts are the ones the
classifier sorted into `math` and `biology` in a direct SR probe; they test
the routing path, not the classifier's accuracy.

## Errors

Reef never retries a failed selection and never switches to another model.
Error bodies are plain text starting with a code, such as
`target_not_allowed: routing target is not available to the Scenario`.

| Status | Meaning |
| --- | --- |
| 400 | Missing `x-reef-scenario` or `model`; an unknown target; a client-sent `x-reef-routing-*`, `x-reef-sr-decision` or `x-selected-model` header; a repeated `x-reef-*` header; JSON with repeated keys or non-finite numbers; for `auto`, messages SR cannot read (`routing_input_unrepresentable`, `routing_input_rejected`). |
| 401 | Missing or wrong Reef token. |
| 403 | An unknown Scenario, or a pin to a target outside the Scenario. |
| 404 | A route a routed Reef does not serve. |
| 408 | The request body did not finish uploading within 30 seconds. |
| 413 | The body is over 64 MiB; for `auto`, the preview is over SR's 10 MiB limit: the Scenario entrypoint plus the latest user text, or plus all messages when no user message has text. The same body can still be pinned. |
| 429 | SR is already running its maximum number of previews (`preview_max_concurrency`). |
| 502 | SR answered with something Reef cannot use: a malformed or cut-off reply, or a selection that does not match the manifest and runtime. |
| 503 | Reef is not accepting requests (starting, updating, recovering or stopping); SR refused, reset or closed the connection before answering, as when it stops or restarts (`routing_unavailable`); SR runs a different runtime than Reef published (`routing_runtime_changed`); or the target is disabled. |
| 504 | SR did not answer the preview in time (`selection_timeout_seconds` plus 5 seconds). |

## Change the routing policy

To change targets, rules, a Scenario's default target or its target membership,
edit the manifest named by `reef.routing_manifest` and send `SIGHUP` to `reef serve`:

```bash
kill -HUP <reef serve PID>
```

You can add, remove, enable or disable a target, or give it another provider
model, revision or endpoint. Start a new model service before you name it. A
target's `api_key_env` must name a variable that was already set when
`reef serve` started; exporting it later in a shell does not reach the running
Reef.

Reef first checks the new manifest's providers with its own credentials. If a
credential is missing or a provider does not list its model, the update is
rejected and the current policy keeps serving. Otherwise Reef pauses admission
and waits for admitted requests to select their provider, including requests
still uploading. It updates SR in place, verifies the active runtime, publishes
the matching manifest and handlers in Reef, checks providers and Scenarios, and
reopens. New inference requests get 503 during this pause. A teacher stream
that already selected its provider can finish after the new policy starts
serving. Its receipt still names the old target and snapshot. If you replace an
endpoint, keep the old model service available for those requests and their
internal retries. An invalid or unchanged manifest is logged
(`policy_rejected`, `policy_unchanged`) and the current policy keeps serving.
If SR does not accept the update, Reef restores the previous policy and
reopens with it; if Reef cannot confirm what SR runs, or the final provider
check fails after SR switched, the deployment stays closed instead of
reopening. A `SIGHUP` sent while `reef serve` is starting is applied once it
is ready; one sent while it is stopping is ignored.

An existing deployment whose SR configuration was rendered with the old
placeholder listener and backends needs one restart to adopt the new form,
which keeps models without inference backends; after that, target changes
apply in place.

A manifest that names no image keeps the image the deployment started with: a
`SIGHUP` never builds one. Naming that same image is no change. Changes to
Scenario names, the automatic model, the image, the domain classifier or the
preview settings need a restart. Check a candidate configuration first; this
uses no Docker and changes no deployment, but cannot tell whether the image
exists or will become ready:

```bash
python -m reef.deploy.routing.cli validate --config /path/to/candidate-reef.yaml
```

For a manifest that names no image it prints `"snapshot_version": null` and
`"image_resolution_required": true`: the version names the image, which only
`reef serve` resolves and reports in its `prepared` line.

## Stop, inspect and clean up

Ctrl-C or `SIGTERM` closes admission, waits for admitted requests and record
writes (30 and 5 seconds by default), then removes the SR container and its
anonymous volumes. Model services and records are kept. If `reef serve` was
killed, the SR container can remain until the next start or an explicit
cleanup:

```bash
python -m reef.deploy.routing.cli status --deployment-id opd-routing
python -m reef.deploy.routing.cli cleanup --deployment-id opd-routing
```

Both use the same per-user ownership registry as `reef serve`
(`${XDG_STATE_HOME:-~/.local/state}/reef/routing/`). Cleanup refuses while an
owner is running and never touches containers it does not own. If a Docker
operation that creates or removes the SR container or network was interrupted,
its result is unknown and the next start refuses to proceed; cleanup keeps the
operation ID that `status` reports. An interrupted image build records no such
operation: it can leave only build cache, and the next start builds or reuses
the image as usual. Only after checking that Docker has finished a recorded
operation, acknowledge it:

```bash
python -m reef.deploy.routing.cli cleanup --deployment-id opd-routing \
  --acknowledge-unknown "<operation-id-from-status>"
```

Do not delete the registry to get past a lock or an ownership error.

## Tests without Docker

The routing, preview client, lifecycle and policy-update tests use a fake SR
preview listener and local providers, so they need neither Docker nor SR:

```bash
python -m pytest tests/routing -q
```

They check what Reef sends and records, not how the real SR answers.
