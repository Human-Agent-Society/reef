"""The harness of an evaluation rollout: a Harbor agent configuration, or a harness tree (``TreeHarness``).

Control reads the harness of an evaluation once, when it accepts the evaluation (``harbor_agent``, ``TreeHarness``),
and puts it in the payload of each rollout (``reef.core.work.evaluation.EvaluationRollout``). The rollout
worker turns a tree into the Harbor agent that runs it (``TreeHarness.agent``), with the agent's time limit from the
tree's ``env`` and the task's ``task.toml``.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from pathlib import Path
from typing import Any, cast

from reef.artifact.files import ArtifactFiles
from reef.core.evaluation.policy import PolicyHarness
from reef.core.values import strict_json_object
from reef.core.work.evaluation import (
    EvaluationRollout,
    TreeHarnessSpec,
    agent_timeout_multiplier,
    agent_timeout_seconds,
)
from reef.execution.sandbox.task_environment import package_needs_overlay, package_source
from reef.harness.adapters import get_adapter
from reef.harness.deps import DEP_MANIFEST, artifact_deps, dependency_names
from reef.harness.harbor.releases import (
    COMPOSE,
    PACKAGE,
    catalog,
    check_layout,
    combined_overlay,
    package_digest,
    release_root,
    scope_of,
    staged_package,
)
from reef.harness.harbor.rollouts import CONTEXT_ENDED_TERMINUS, DEFAULT_AGENT
from reef.harness.harbor.runner import tree_agent
from reef.harness.tree.render import render_tree
from reef.harness.tree.tree import HarnessTree

#: The limit of a tree agent's command, in seconds. Harbor's agent timeout of each task ends the run first.
TREE_AGENT_TIMEOUT_S = 24 * 3600.0


#: The ``kwargs`` of terminus-2 that a harness item, and a request that names the agent alone, can set. Each is a number
#: or a boolean (``terminus_agent``), so none can name a class that the evaluation service imports, a file, or a
#: variable of its environment. A kwarg that takes a text or an object does not belong here.
TERMINUS_OPTIONS = frozenset(
    {
        "max_turns",
        "temperature",
        "enable_summarize",
        "enable_thinking",
        "max_reply_tokens",
        "score_full_context",
    }
)
#: The largest ``max_reply_tokens``.
MAX_REPLY_TOKENS = 131_072


def terminus_agent(options: object) -> Mapping[str, object]:
    """Reef's terminus-2 configuration (``DEFAULT_AGENT``) with ``options``.

    ``options`` is a JSON object with keys of ``TERMINUS_OPTIONS`` alone, each of which can be left out; ``ValueError``
    for another value. The deployment supplies the model, the credentials and the execution settings.

    - ``max_turns`` (an integer from 1 to 1000), ``temperature`` (a number from 0 to 2) and ``enable_summarize`` (a
      boolean) are the agent's own ``kwargs``.
    - ``enable_thinking`` (a boolean) goes into the body of each model call as ``chat_template_kwargs``, as a training
      job's agent configuration writes it.
    - ``max_reply_tokens`` (an integer from 1 to ``MAX_REPLY_TOKENS``) is the ``max_tokens`` of each model call.
    - ``score_full_context`` (a boolean): when true, a run whose context is full ends, and the verifier scores what it
      left (``CONTEXT_ENDED_TERMINUS``), as in a Slime task job. It needs ``enable_summarize`` false, since a summary
      answers a full context otherwise. Without it, such a run fails and has no score.
    """
    if not isinstance(options, Mapping) or set(options) - TERMINUS_OPTIONS:
        raise ValueError(f"the kwargs of terminus-2 are an object of {', '.join(sorted(TERMINUS_OPTIONS))} alone")
    turns = options.get("max_turns", 1)
    if isinstance(turns, bool) or not isinstance(turns, int) or not 1 <= turns <= 1000:
        raise ValueError("max_turns must be an integer from 1 to 1000")
    temperature = options.get("temperature", 0)
    if isinstance(temperature, bool) or not isinstance(temperature, (float, int)) or not 0 <= temperature <= 2:
        raise ValueError("temperature must be a number from 0 to 2")
    reply_tokens = options.get("max_reply_tokens", 1)
    if (
        isinstance(reply_tokens, bool)
        or not isinstance(reply_tokens, int)
        or not 1 <= reply_tokens <= MAX_REPLY_TOKENS
    ):
        raise ValueError(f"max_reply_tokens must be an integer from 1 to {MAX_REPLY_TOKENS}")
    for name in ("enable_summarize", "enable_thinking", "score_full_context"):
        if not isinstance(options.get(name, True), bool):
            raise ValueError(f"{name} must be a boolean")
    is_full_context_scored = options.get("score_full_context", False)
    if is_full_context_scored and options.get("enable_summarize", True):
        raise ValueError("score_full_context needs enable_summarize false: a summary answers a full context otherwise")
    defaults = cast(Mapping[str, object], DEFAULT_AGENT["kwargs"])
    call_fields = dict(cast(Mapping[str, object], defaults["llm_kwargs"]))
    if "max_reply_tokens" in options:
        call_fields["max_tokens"] = reply_tokens
    if "enable_thinking" in options:
        call_fields["extra_body"] = {"chat_template_kwargs": {"enable_thinking": options["enable_thinking"]}}
    own = {name: options[name] for name in ("max_turns", "temperature", "enable_summarize") if name in options}
    kwargs = {**defaults, **own, "llm_kwargs": call_fields}
    if is_full_context_scored:
        return {"import_path": CONTEXT_ENDED_TERMINUS, "model_name": DEFAULT_AGENT["model_name"], "kwargs": kwargs}
    return {**DEFAULT_AGENT, "kwargs": kwargs}


def harbor_agent(harness: Mapping[str, Any] | None) -> Mapping[str, object]:
    """The Harbor agent configuration that runs a request's ``harness``.

    A harness that names ``terminus-2`` alone, or with ``kwargs`` of ``TERMINUS_OPTIONS`` alone, runs Reef's default
    terminus-2 configuration with them (``terminus_agent``), which points the agent at the rollout's endpoint. Any
    other harness is the agent's whole configuration, with
    ``{model}``, ``{base_url}`` and ``{api_key}`` where the runner fills them in, as Tinker's ``rollout.agent``.
    Raise ``ValueError`` for a request without a harness.
    """
    if harness is None:
        raise ValueError("a model artifact's evaluation needs a harness")
    # Harbor also accepts a class path as the agent name. Only the worker may bind a release.
    for selector in (harness.get("name"), harness.get("import_path")):
        if selector in (PACKAGE, RELEASE_AGENT, DEP_TERMINUS, DEP_CONTEXT_ENDED_TERMINUS):
            raise ValueError("a Harbor release requires a harness item")
        if isinstance(selector, str) and ("{" in selector or "}" in selector):
            raise ValueError("a Harbor agent selector must be a literal")
    options = harness.get("kwargs", {})
    if (
        harness.get("name") == DEFAULT_AGENT["name"]
        and set(harness) <= {"name", "kwargs"}
        and isinstance(options, Mapping)
        and set(options) <= TERMINUS_OPTIONS
    ):
        return terminus_agent(options)
    return harness


DEP_TERMINUS = "reef.harness.harbor.terminus:Terminus2WithDeps"
DEP_CONTEXT_ENDED_TERMINUS = "reef.harness.harbor.terminus:ContextEndedTerminus2WithDeps"


def artifact_agent(data: bytes, deps: tuple[str, ...] = ()) -> Mapping[str, object]:
    """Resolve an uploaded Harbor AgentConfig to a runnable agent with Reef's model binding.

    An item can select a built-in agent and its supported options (``terminus_agent``).
    """
    if len(data) > 16384:
        raise ValueError("agent.json exceeds 16 KiB")
    raw = strict_json_object(data)
    if raw.keys() - {"name", "kwargs"} or raw.get("name") != DEFAULT_AGENT["name"]:
        raise ValueError("agent.json requires name terminus-2 and accepts only optional kwargs")
    agent = terminus_agent(raw.get("kwargs", {}))
    if deps:
        kwargs = cast(Mapping[str, object], agent["kwargs"])
        return {
            "import_path": (
                DEP_CONTEXT_ENDED_TERMINUS if agent.get("import_path") == CONTEXT_ENDED_TERMINUS else DEP_TERMINUS
            ),
            "model_name": agent["model_name"],
            "kwargs": {**kwargs, "deps": list(deps)},
        }
    return agent


def package_deps(root: Path) -> tuple[str, ...]:
    """Read the manifest only for an application that opted into dependency handling."""
    path = root / DEP_MANIFEST
    if not path.is_file():
        raise ValueError(f"the package declares dependencies but has no {DEP_MANIFEST}")
    return artifact_deps(path.read_bytes())


def release_pin(value: object) -> tuple[str, tuple[str, ...]]:
    """A legacy digest treats every file as application data. A structured pin requires dependency setup.

    Workers that only understand a string digest reject the structured value before launching a trial.
    """
    if isinstance(value, str):
        return value, ()
    if isinstance(value, dict) and value.keys() == {"digest", "deps"} and isinstance(value["digest"], str):
        deps = dependency_names(value["deps"])
        if deps:
            return value["digest"], deps
    raise ValueError("invalid pinned Harbor release")


RELEASE_AGENT = "reef.harness.harbor.release_agent:ReleaseAgent"


def package_agent(
    files: ArtifactFiles, owner: str, sandbox: str, *, item: str | None = None, deps_manifest: bool = False
) -> Mapping[str, object]:
    """Pin a workspace-approved agent in rollout work, without carrying user settings or paths."""
    from contextlib import nullcontext

    from reef.artifact.files import directory_checksum

    scope = scope_of(owner)
    digest = None if item is not None else package_digest(files)
    release = staged_package(files) if digest is None else nullcontext(release_root(scope, digest))
    with release as root:
        project = check_layout(root)
        deps = package_deps(root) if deps_manifest else ()
        package_needs_overlay(sandbox, compose=bool(project["services"]))
        if (root / "agent.json").is_file():
            artifact_agent((root / "agent.json").read_bytes())
        digest = digest or directory_checksum(root)
        kwargs: dict[str, object] = {"scope": scope, "release": digest}
        if deps:
            kwargs["release"] = {"digest": digest, "deps": list(deps)}
        if item is not None:
            kwargs["item"] = item
        return {"name": PACKAGE, "kwargs": kwargs}


def resolve_package(
    agent: Mapping[str, object], owner: str | None, sandbox: str, task: Path
) -> tuple[Mapping[str, object], dict[str, Any] | None]:
    """Recheck the workspace grant and task before starting a trial or serving the candidate."""
    from harbor.models.task.config import TaskConfig
    from harbor.models.task.verifier_mode import task_has_any_shared_verifier

    params = agent.get("kwargs")
    if not owner or not isinstance(params, dict) or params.get("scope") != scope_of(owner):
        raise ValueError("Harbor package does not belong to this workspace")
    digest, deps = release_pin(params.get("release"))
    workspace = package_source(sandbox) == "workspace"
    if workspace != ("item" in params):
        raise ValueError("the pinned Harbor package source is no longer authorized")
    root = release_root(scope_of(owner), digest, isolated=workspace)
    compose = check_layout(root)
    if deps and package_deps(root) != deps:
        raise ValueError("the pinned dependencies differ from the Harbor release")
    config = TaskConfig.model_validate_toml((task / "task.toml").read_text(encoding="utf-8"))
    if task_has_any_shared_verifier(config):
        raise ValueError("Harbor packages require a separate verifier")
    environment = task / "environment"
    task_compose = any((environment / filename).exists() for filename in COMPOSE)
    needs_overlay = package_needs_overlay(sandbox, compose=bool(compose["services"]), task_compose=task_compose)
    overlay = compose if needs_overlay else None
    if task_compose:
        overlay = combined_overlay(environment, compose)
    if compose["services"]:
        from harbor.models.task.artifacts import sidecar_services as artifact_services

        # A task may collect files only from its own services, independent of the candidate.
        for phase in (config, *(config.steps or [])):
            sources = artifact_services(phase.artifacts)
            sources.update(hook.service for hook in phase.verifier.collect if hook.service != "main")
            if sources & compose["services"].keys():
                raise ValueError("a task cannot collect files from an application service")
    if (root / "agent.json").is_file():
        return artifact_agent((root / "agent.json").read_bytes(), deps), overlay
    if not (catalog() / "runner").is_dir():
        raise ValueError("the offline Harbor ACP runner is unavailable")
    return {
        "import_path": RELEASE_AGENT,
        "kwargs": {
            "scope": scope_of(owner),
            "release": digest,
            "evaluated_model": "{model}",
            "capture_url": "{base_url}",
            **({"deps": list(deps)} if deps else {}),
        },
    }, overlay


def reported_harness(base: str, files: Mapping[str, str], deps: tuple[str, ...]) -> PolicyHarness:
    """Retain the dependency manifest in the result only, after the adapter rendered its own files."""
    if not deps:
        return PolicyHarness(base, files)
    if DEP_MANIFEST in files:
        raise ValueError(f"the rendered harness already uses {DEP_MANIFEST}")
    return PolicyHarness(base, {**files, DEP_MANIFEST: json.dumps({"deps": deps})})


def agent_harness(agent: Mapping[str, object]) -> PolicyHarness:
    """The reported policy for ``agent`` runs. Raise ``ValueError``
    for an agent with neither a ``name`` nor an ``import_path``."""
    name = agent.get("name") or agent.get("import_path")
    if not isinstance(name, str) or not name:
        raise ValueError("a Harbor agent has a name or an import_path")
    params = agent.get("kwargs")
    if name in (DEP_TERMINUS, DEP_CONTEXT_ENDED_TERMINUS) and isinstance(params, dict):
        return reported_harness("terminus-2", {}, dependency_names(params.get("deps")))
    if name == CONTEXT_ENDED_TERMINUS:
        return PolicyHarness("terminus-2")
    if name == PACKAGE and isinstance(params, dict):
        digest, deps = release_pin(params["release"])
        return reported_harness(name, {"release.json": json.dumps({"release": digest})}, deps)
    return PolicyHarness(name)


def task_agent_timeout_seconds(task_directory: Path) -> float | None:
    """Return the positive finite ``[agent].timeout_sec`` parsed by Harbor from ``task_directory/task.toml``, or None
    when the file or timeout is absent."""
    task_file = task_directory / "task.toml"
    if not task_file.is_file():
        return None
    from harbor.models.task.config import TaskConfig

    timeout = TaskConfig.model_validate_toml(task_file.read_text(encoding="utf-8")).agent.timeout_sec
    if timeout is None or not math.isfinite(timeout) or timeout <= 0:
        return None
    return float(timeout)


class TreeHarness(TreeHarnessSpec):
    """Render a queued tree and run its agent with a worker's adapter and task directory."""

    @classmethod
    def from_spec(cls, tree: TreeHarnessSpec) -> TreeHarness:
        """Bind a serializable tree to the evaluation worker's rendering and launch operations."""
        return cls(tree.adapter, tree.api, tree.files, tree.env)

    def tree(self) -> HarnessTree:
        """The adapter sees only its own files. The queue snapshot also holds the dependency declaration."""
        return HarnessTree({path: text for path, text in self.files.items() if path != DEP_MANIFEST})

    def deps(self) -> tuple[str, ...]:
        """The artifact's explicit dependencies from its queued snapshot."""
        return artifact_deps(self.files[DEP_MANIFEST].encode()) if DEP_MANIFEST in self.files else ()

    def policy_harness(self) -> PolicyHarness:
        """The harness side of the policy: the adapter, with the tree rendered with no model binding."""
        rendered = render_tree(self.tree(), get_adapter(self.adapter))
        return reported_harness(self.adapter, rendered, self.deps())

    def agent(
        self, directory: Path, *, bridge: bool = False, task_directory: Path | None = None
    ) -> Mapping[str, object]:
        """The Harbor agent configuration that runs the tree, with its files under ``directory``. ``bridge``
        bridges the task container's loopback to the rollout's capture proxy (``tree_agent``).

        The agent's time limit starts from ``[agent].timeout_sec`` in ``task_directory/task.toml``. When ``env``
        sets ``REEF_AGENT_TIMEOUT_MULTIPLIER``, the task's limit is multiplied by it; a task without a limit stays
        without one. Then, when ``env`` sets ``REEF_AGENT_TIMEOUT_SECONDS``, that cap is the limit of a task without
        one and caps any other. A limit that either variable sets goes to Harbor's ``override_timeout_sec``, the
        command timeout and the cloud sandbox lifetime."""
        tree_dir = directory / "tree"
        self.tree().write(tree_dir)
        cap = agent_timeout_seconds(self.env)
        multiplier = agent_timeout_multiplier(self.env)
        override_timeout: float | None = None
        if cap is not None or multiplier is not None:
            task_timeout = None if task_directory is None else task_agent_timeout_seconds(task_directory)
            if task_timeout is not None and multiplier is not None:
                task_timeout *= multiplier
            if cap is not None:
                override_timeout = cap if task_timeout is None else min(task_timeout, cap)
            elif multiplier is not None:
                override_timeout = task_timeout
        command_timeout = TREE_AGENT_TIMEOUT_S if override_timeout is None else float(math.ceil(override_timeout))
        config = tree_agent(
            get_adapter(self.adapter),
            api=self.api,
            tree_dir=tree_dir,
            files_dir=directory / "rendered",
            timeout=command_timeout,
            bridge=bridge,
            env=self.env,
            deps=self.deps(),
        )
        if override_timeout is not None:
            return {**config, "override_timeout_sec": override_timeout}
        return config


def rollout_harness(rollout: EvaluationRollout) -> PolicyHarness:
    """Render the harness side of the policy for a completed rollout."""
    if rollout.tree is not None:
        return TreeHarness.from_spec(rollout.tree).policy_harness()
    if rollout.agent is None:
        raise ValueError("a rollout must name an agent or a tree")
    return agent_harness(rollout.agent)


__all__ = ["TreeHarness", "agent_harness", "artifact_agent", "harbor_agent", "rollout_harness", "terminus_agent"]
