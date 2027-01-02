"""A client's request to evaluate one artifact (``ArtifactEvaluationRequest``), and the settings of an evaluation
of an artifact that is not named yet (``ArtifactEvaluationSettings``)."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any

from reef.core.evaluation.collection import EvaluationCollection
from reef.core.labels import check_labels
from reef.protocol.samples import FILES_DIGEST_PATTERN

#: The name that an evaluation's ``sandbox`` had before the deployment's ``sandbox`` section. A queued rollout can
#: still hold it, and reads it as ``sandbox``. A client's request that names it is refused
#: (``refuse_legacy_sandbox_key``). A scenario database step renamed it in stored requests and settings.
LEGACY_SANDBOX_KEY = "environment"


def rename_legacy_sandbox_key(value: Mapping[str, Any]) -> dict[str, Any]:
    """A copy of ``value``, a queued job parameter or a Slime dataset record, with its ``LEGACY_SANDBOX_KEY`` renamed to ``sandbox``.

    A mapping that names ``sandbox`` already, or that does not name ``LEGACY_SANDBOX_KEY``, is copied unchanged. So a
    mapping that holds both keys keeps both, and its reader refuses it.
    """
    if LEGACY_SANDBOX_KEY in value and "sandbox" not in value:
        return {("sandbox" if key == LEGACY_SANDBOX_KEY else key): item for key, item in value.items()}
    return dict(value)


def refuse_legacy_sandbox_key(value: object) -> None:
    """Raise ``ValueError`` when ``value``, a client's evaluation request or settings, names ``LEGACY_SANDBOX_KEY``.
    Return None for any other value, which ``ArtifactEvaluationSettings.from_json`` then checks."""
    if isinstance(value, Mapping) and LEGACY_SANDBOX_KEY in value:
        raise ValueError(
            "an evaluation names its sandbox provider in sandbox, not environment; leave it out to use the "
            "deployment's sandbox.tasks.provider"
        )


#: The name of an environment variable that a harness item's ``env`` sets.
ENV_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


#: The Harbor agents that call no model: ``oracle`` runs the task's own solution, and ``nop`` does nothing. An
#: evaluation of one of them evaluates the tasks, not an artifact (``calls_no_model``).
MODEL_FREE_AGENTS = ("oracle", "nop")


def calls_no_model(harness: Mapping[str, Any] | None) -> bool:
    """Whether ``harness``, an ``ArtifactEvaluationRequest``'s value, is exactly ``{"name": <an agent of
    MODEL_FREE_AGENTS>}``."""
    return harness is not None and set(harness) == {"name"} and harness["name"] in MODEL_FREE_AGENTS


def harness_item(harness: Mapping[str, Any] | None) -> str | None:
    """The artifact item that ``harness``, an ``ArtifactEvaluationRequest``'s value, names; None for a Harbor agent or
    no harness."""
    return None if harness is None else harness.get("item")


def harness_item_env(harness: Mapping[str, Any] | None) -> dict[str, str]:
    """The variables that ``harness``, an ``ArtifactEvaluationRequest``'s value, gives the commands of a harness
    item's agent: its ``env``; none for no harness or a harness without one."""
    return {} if harness is None else dict(harness.get("env") or {})


def harness_item_config(harness: Mapping[str, Any] | None) -> dict[str, Mapping[str, Any]]:
    """The config that ``harness``, an ``ArtifactEvaluationRequest``'s value, merges into a harness item's tree, by
    config target: its ``config``; none for no harness or a harness without one."""
    return {} if harness is None else dict(harness.get("config") or {})


@dataclass(frozen=True)
class ArtifactEvaluationRequest:
    """A client's request to evaluate one artifact: a component of a snapshot, with the other side of its policy.

    Values: ``artifact_id`` is the non-empty ID of one of the scenario's artifacts, and ``component`` a
    non-empty name of one of its components: the evaluated artifact. Exactly one of ``harness`` and ``model`` is then
    set. Both ``artifact_id`` and ``component`` are None for an evaluation without an artifact, one of two:

    - an evaluation of the tasks alone, with no model: ``harness`` calls no model (``calls_no_model``), ``model`` is
      None, and ``log_probs`` and ``stop_when_decided`` are False.
    - an evaluation of the model that the scenario serves: ``model`` names it, ``harness`` is one that calls a model,
      and ``stop_when_decided`` is False.

    ``harness`` is the harness that runs a model artifact or the served model: a Harbor agent (an object with a
    non-empty ``name`` or ``import_path``, as ``TaskRolloutRunner``'s ``agent``), or an artifact item of a harness tree
    of the scenario's owner (an object with a non-empty ``item``, and optionally ``env``, which maps variable names to
    the values that the agent's commands get, where a value holds no ``${``, which Harbor would fill from Reef's own
    environment, and ``config``, which maps the name of each of the adapter's config targets to a JSON object that
    merges into the tree's ``config/<target>.json``). ``model`` is the non-empty name of the model that a harness
    artifact, or ``harness`` without an artifact, runs on. A client names ``active``, the model that the scenario
    serves now, and the stored request holds the name that the scenario served it under. ``task_names`` names distinct
    eval tasks, or is empty for every eval task.
    ``benchmark`` is None, or the non-empty name of the benchmark of the scenario's owner whose tasks the evaluation
    runs in place of the scenario's eval tasks. Such an evaluation never activates its artifact, because its tasks can
    be tasks that the scenario trains on. It has no ``collection``.
    ``collection`` is None, or the ``EvaluationCollection`` that the evaluation runs on; its tasks are then exactly
    ``task_names``.
    ``rollouts_per_task`` is a positive int, and ``sandbox`` a non-empty Harbor environment type: the provider of the
    task sandboxes, such as ``docker`` or ``e2b``.
    ``max_concurrent_rollouts`` is the most rollouts of the evaluation that run at once, a positive int, or None for
    no limit. ``max_failed_fraction`` is the largest fraction of failed rollouts, a number greater than 0 and less
    than 1, above which Reef stops the evaluation; None for no limit. ``log_probs`` is a bool: True asks the
    candidate's engine for the sampled tokens' log probabilities and token IDs in every model call of the
    evaluation (``ArtifactEndpoint``), so that the kept calls hold them.
    ``stop_when_decided`` is a bool (default ``False``): when ``True`` and the scenario's activation rule is
    ``EvaluatedActivation``, settlement stops the evaluation early with ``stop_reason="decided_stop"`` once
    remaining rollouts cannot satisfy the rule. Only decided failures stop execution; decided passes keep running
    so remaining rollouts contribute to the final score. Because ``RolloutScore`` permits any finite number and
    requests do not declare an enforced score bound, settlement checks only whether ``min_scored_share`` remains
    reachable (valid for all score ranges and for ``collection.average="benchmark"``). It does not assume
    ``[0, 1]`` bounds for ``min_mean_score``. An explicit ``resume()`` disables decided early stopping for that
    evaluation.
    For a pinned evaluation, ``task_digests`` holds one lowercase hex SHA-256 per accepted task, in task order.
    An unpinned request has no digests. A list view can omit them for a pinned request.
    Purpose: the evaluation service makes the request, stores it (``to_json``), and runs it.
    """

    artifact_id: str | None
    component: str | None
    harness: Mapping[str, Any] | None = None
    model: str | None = None
    task_names: tuple[str, ...] = ()
    rollouts_per_task: int = 1
    sandbox: str = "docker"
    max_concurrent_rollouts: int | None = None
    max_failed_fraction: float | None = None
    collection: EvaluationCollection | None = None
    log_probs: bool = False
    task_digests: tuple[str, ...] | None = None
    stop_when_decided: bool = False
    benchmark: str | None = None

    def __post_init__(self) -> None:
        if self.harness is not None and not isinstance(self.harness, Mapping):
            raise ValueError("an artifact evaluation's harness is a JSON object")
        if self.artifact_id is None and self.component is None:
            if self.harness is None or calls_no_model(self.harness) != (self.model is None):
                raise ValueError(
                    "an evaluation without an artifact runs a harness that calls no model, "
                    + " or ".join(json.dumps({"name": agent}) for agent in MODEL_FREE_AGENTS)
                    + ", or another harness beside the model that the scenario serves"
                )
            if self.stop_when_decided or (self.log_probs and self.model is None):
                raise ValueError(
                    "an evaluation without an artifact takes no stop_when_decided, and without a model no log_probs"
                )
            names: tuple[tuple[str, object], ...] = (("sandbox", self.sandbox),)
        else:
            if (self.harness is None) == (self.model is None):
                raise ValueError("an artifact evaluation configures exactly one of harness and model")
            names = (("artifact_id", self.artifact_id), ("component", self.component), ("sandbox", self.sandbox))
        for name, value in names:
            if not isinstance(value, str) or not value:
                raise ValueError(f"an artifact evaluation's {name} must be a non-empty string")
        if self.harness is not None:
            if "item" in self.harness:
                if (
                    not set(self.harness) <= {"item", "env", "config"}
                    or not isinstance(self.harness["item"], str)
                    or not self.harness["item"]
                ):
                    raise ValueError(
                        "an artifact evaluation's harness item is a non-empty string, with no other key but env "
                        "and config"
                    )
                config = self.harness.get("config", {})
                if not isinstance(config, Mapping) or not all(
                    isinstance(target, str) and target and isinstance(data, Mapping) for target, data in config.items()
                ):
                    raise ValueError(
                        "an artifact evaluation's harness config maps config target names to JSON objects"
                    )
                env = self.harness.get("env", {})
                if not isinstance(env, Mapping) or not all(
                    isinstance(name, str) and ENV_NAME.fullmatch(name) and isinstance(value, str) and "${" not in value
                    for name, value in env.items()
                ):
                    raise ValueError(
                        "an artifact evaluation's harness env maps variable names to text values without ${"
                    )
            elif not any(
                isinstance(self.harness.get(key), str) and self.harness[key] for key in ("name", "import_path")
            ):
                raise ValueError("an artifact evaluation's harness is a Harbor agent with a name or an import_path")
            object.__setattr__(self, "harness", MappingProxyType(dict(self.harness)))
        if self.model is not None and (not isinstance(self.model, str) or not self.model):
            raise ValueError("an artifact evaluation's model is the non-empty name of a model binding")
        if (
            not isinstance(self.task_names, tuple)
            or any(not isinstance(name, str) or not name for name in self.task_names)
            or len(set(self.task_names)) != len(self.task_names)
        ):
            raise ValueError("an artifact evaluation's task_names are distinct non-empty strings")
        if self.task_digests is not None and (
            not isinstance(self.task_digests, tuple)
            or len(self.task_digests) != len(self.task_names)
            or any(
                not isinstance(digest, str) or FILES_DIGEST_PATTERN.fullmatch(digest) is None
                for digest in self.task_digests
            )
        ):
            raise ValueError("task_digests must give one files digest per task name")
        if self.collection is not None and (
            not isinstance(self.collection, EvaluationCollection)
            or self.collection.task_names() != frozenset(self.task_names)
        ):
            raise ValueError("an artifact evaluation's collection is an EvaluationCollection of its task_names")
        count = self.rollouts_per_task
        if isinstance(count, bool) or not isinstance(count, int) or count < 1:
            raise ValueError("an artifact evaluation's rollouts_per_task is a positive integer")
        limit = self.max_concurrent_rollouts
        if limit is not None and (isinstance(limit, bool) or not isinstance(limit, int) or limit < 1):
            raise ValueError("an artifact evaluation's max_concurrent_rollouts is a positive integer or null")
        fraction = self.max_failed_fraction
        if fraction is not None and (
            isinstance(fraction, bool) or not isinstance(fraction, int | float) or not 0 < fraction < 1
        ):
            raise ValueError("an artifact evaluation's max_failed_fraction is a number between 0 and 1, or null")
        if not isinstance(self.log_probs, bool):
            raise ValueError("an artifact evaluation's log_probs is true or false")
        if not isinstance(self.stop_when_decided, bool):
            raise ValueError("an artifact evaluation's stop_when_decided is true or false")
        if self.benchmark is not None and (not isinstance(self.benchmark, str) or not self.benchmark):
            raise ValueError("an artifact evaluation's benchmark is null or a non-empty benchmark name")
        if self.benchmark is not None and self.collection is not None:
            raise ValueError("an artifact evaluation gives benchmark or collection, not both")

    def evaluated_artifact(self) -> tuple[str, str]:
        """The ID and the component of the evaluated artifact; ``ValueError`` for an evaluation without an artifact.
        The activation of an evaluated artifact reads them here."""
        if self.artifact_id is None or self.component is None:
            raise ValueError("this evaluation evaluates tasks or the served model, not an artifact")
        return self.artifact_id, self.component

    def task_digest(self, index: int) -> str | None:
        """The files digest of the task at ``index``, or None if this request has no task digests."""
        return None if self.task_digests is None else self.task_digests[index]

    def to_json(self, *, include_task_digests: bool = True) -> dict[str, Any]:
        return {
            "artifact_id": self.artifact_id,
            "component": self.component,
            "harness": None if self.harness is None else dict(self.harness),
            "model": self.model,
            "task_names": list(self.task_names),
            "rollouts_per_task": self.rollouts_per_task,
            "sandbox": self.sandbox,
            "max_concurrent_rollouts": self.max_concurrent_rollouts,
            "max_failed_fraction": self.max_failed_fraction,
            "collection": None if self.collection is None else self.collection.to_json(),
            "log_probs": self.log_probs,
            **(
                {"task_digests": list(self.task_digests)}
                if include_task_digests and self.task_digests is not None
                else {}
            ),
            **({"stop_when_decided": True} if self.stop_when_decided else {}),
            **({"benchmark": self.benchmark} if self.benchmark is not None else {}),
        }

    @classmethod
    def from_json(cls, value: object) -> ArtifactEvaluationRequest:
        """The request that ``to_json`` gave; raise ``ValueError`` for any other value. A request stored before
        ``max_concurrent_rollouts`` or ``max_failed_fraction`` existed has no such limit, one stored before
        ``collection`` existed has no collection, and older requests can omit ``log_probs``, ``task_digests`` and
        ``benchmark``."""
        keys = {"artifact_id", "component", "harness", "model", "task_names", "rollouts_per_task", "sandbox"}
        if (
            not isinstance(value, Mapping)
            or set(value)
            - {
                "max_concurrent_rollouts",
                "max_failed_fraction",
                "collection",
                "log_probs",
                "task_digests",
                "stop_when_decided",
                "benchmark",
            }
            != keys
            or not isinstance(value["task_names"], list)
            or ("task_digests" in value and not isinstance(value["task_digests"], list))
        ):
            raise ValueError(f"an artifact evaluation request is an object of {sorted(keys)}")
        return cls(
            value["artifact_id"],
            value["component"],
            value["harness"],
            value["model"],
            tuple(value["task_names"]),
            value["rollouts_per_task"],
            value["sandbox"],
            value.get("max_concurrent_rollouts"),
            value.get("max_failed_fraction"),
            None if value.get("collection") is None else EvaluationCollection.from_json(value["collection"]),
            value.get("log_probs", False),
            tuple(value["task_digests"]) if "task_digests" in value else None,
            value.get("stop_when_decided", False),
            value.get("benchmark"),
        )


@dataclass(frozen=True)
class ArtifactEvaluationSettings:
    """How to evaluate an artifact that is not named yet: an ``ArtifactEvaluationRequest`` without its
    ``artifact_id``.

    Values: ``component`` is None, for the one component of the snapshots that has a kind, or a non-empty
    component name. ``sandbox`` is None, for the deployment's ``sandbox.tasks.provider``, or meets the
    conditions of ``ArtifactEvaluationRequest``, as do ``harness``, ``model``, ``task_names``, ``rollouts_per_task``,
    ``max_concurrent_rollouts``, ``max_failed_fraction`` and ``log_probs``.
    ``collection`` is None, or the non-empty name of a collection of the scenario's owner, and then ``task_names`` is
    empty: the evaluation runs the eval tasks of the collection. ``benchmark`` is None, or the non-empty name of a
    benchmark of the scenario's owner, and then ``collection`` is None: the evaluation runs the tasks of the benchmark,
    or those of them that ``task_names`` names, whatever split the scenario uses them in, if it uses them at all.
    Without ``benchmark``, an evaluation runs tasks of the eval split only. ``num_samples`` is None, to run every task that the
    other fields select, or a positive int: the most tasks that the evaluation runs (``sampled_task_names``).
    ``sample_seed`` is None, to keep the order of the tasks, or an int: the seed of the random order that the
    evaluation runs them in.
    ``log_probs`` is whether to capture token log probabilities.
    ``supersede_older`` is whether an automatic evaluation cancels older queued or running automatic evaluations
    of the same component when a newer artifact is committed. Only a scenario's settings hold it: ``request_settings``
    refuses it in a client's request.
    ``stop_when_decided`` is a bool (default ``False``) passed through to ``ArtifactEvaluationRequest``; see
    ``ArtifactEvaluationRequest`` for supported rules, decided-failure-only stopping, scored-share checks without
    assumed score bounds, and explicit ``resume()`` override behavior.
    Optional ``expected_inputs_digest`` binds the eligible tasks and collection before sampling. A policy carries
    this condition to each automatic start. Optional ``expected_collection_revision`` binds the full ordered
    collection and requires the eval split to hold all its tasks before sampling.
    ``labels`` are labels that ``check_labels`` accepts. Each evaluation that these settings start stores them, and
    they change nothing else in it.
    Purpose: a client's evaluation request is these settings and an artifact ID, and a scenario keeps settings to
    evaluate each new artifact with; ``request`` makes the request of one artifact.
    """

    component: str | None = None
    harness: Mapping[str, Any] | None = None
    model: str | None = None
    task_names: tuple[str, ...] = ()
    rollouts_per_task: int = 1
    sandbox: str | None = None
    max_concurrent_rollouts: int | None = None
    max_failed_fraction: float | None = None
    collection: str | None = None
    num_samples: int | None = None
    sample_seed: int | None = None
    log_probs: bool = False
    supersede_older: bool = False
    stop_when_decided: bool = False
    benchmark: str | None = None
    expected_inputs_digest: str | None = None
    expected_collection_revision: str | None = None
    labels: Mapping[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "labels", check_labels(self.labels))
        if self.expected_collection_revision is not None:
            if self.collection is None:
                raise ValueError("expected_collection_revision requires a collection")
            if not isinstance(self.expected_collection_revision, str) or not FILES_DIGEST_PATTERN.fullmatch(
                self.expected_collection_revision
            ):
                raise ValueError("expected_collection_revision must be a lowercase SHA-256 hex digest")
        if self.expected_inputs_digest is not None and (
            not isinstance(self.expected_inputs_digest, str)
            or not FILES_DIGEST_PATTERN.fullmatch(self.expected_inputs_digest)
        ):
            raise ValueError("expected_inputs_digest must be a lowercase SHA-256 hex digest")
        if self.component is not None and (not isinstance(self.component, str) or not self.component):
            raise ValueError("an artifact evaluation's component is None or a non-empty string")
        count = self.num_samples
        if count is not None and (isinstance(count, bool) or not isinstance(count, int) or count < 1):
            raise ValueError("an artifact evaluation's num_samples is a positive integer or null")
        seed = self.sample_seed
        if seed is not None and (isinstance(seed, bool) or not isinstance(seed, int)):
            raise ValueError("an artifact evaluation's sample_seed is an integer or null")
        if self.collection is not None and (not isinstance(self.collection, str) or not self.collection):
            raise ValueError("an artifact evaluation's collection is None or a non-empty collection name")
        if self.collection is not None and self.task_names:
            raise ValueError("an artifact evaluation gives collection or task_names, not both")
        if self.collection is not None and self.benchmark is not None:
            raise ValueError("an artifact evaluation gives benchmark or collection, not both")
        if not isinstance(self.supersede_older, bool):
            raise ValueError("an artifact evaluation's supersede_older is a boolean")
        if not isinstance(self.stop_when_decided, bool):
            raise ValueError("an artifact evaluation's stop_when_decided is a boolean")
        # The request of any snapshot checks every other field. Settings with both sides of the policy name no artifact.
        if self.harness is not None and self.model is not None:
            checked = self.request(None, self.component, task_sandbox_provider="docker")
        else:
            checked = self.request("any", self.component or "any", task_sandbox_provider="docker")
        object.__setattr__(self, "harness", checked.harness)

    def request(
        self, artifact_id: str | None, component: str | None, *, task_sandbox_provider: str
    ) -> ArtifactEvaluationRequest:
        """The request to evaluate ``component`` of the artifact ``artifact_id`` with these settings, or the tasks
        alone or the served model when both are None, in ``sandbox``
        or, when it is None, in ``task_sandbox_provider``, the deployment's ``sandbox.tasks.provider``.
        It has no collection: the evaluation service adds the tasks of ``collection`` when it accepts the request,
        and then keeps the tasks that ``sampled_task_names`` gives."""
        return ArtifactEvaluationRequest(
            artifact_id,
            component,
            self.harness,
            self.model,
            self.task_names,
            self.rollouts_per_task,
            task_sandbox_provider if self.sandbox is None else self.sandbox,
            self.max_concurrent_rollouts,
            self.max_failed_fraction,
            log_probs=self.log_probs,
            stop_when_decided=self.stop_when_decided,
            benchmark=self.benchmark,
        )

    def sampled_task_names(
        self, task_names: Sequence[str], collection: EvaluationCollection | None = None
    ) -> tuple[str, ...]:
        """Select up to ``num_samples`` distinct ``task_names`` and return them in run order.

        Without a seed, rank by SHA-256 of each name and keep the input order. With a seed, rank by
        SHA-256 of ``"<sample_seed>:<name>"`` and use rank order. If ``collection`` uses a benchmark
        average, its tasks must match ``task_names``. Cover its benchmarks before filling the remaining
        places by rank. Raise ValueError if the coverage selection exceeds the budget.
        """
        count = len(task_names) if self.num_samples is None else min(self.num_samples, len(task_names))
        if self.sample_seed is None and count == len(task_names):
            # No sampling or seeded reordering. Ranking would hash and sort every name twice
            # across capture and revalidation, then retain them all in the original order.
            return tuple(task_names)
        prefix = "" if self.sample_seed is None else f"{self.sample_seed}:"
        ranked = sorted(task_names, key=lambda name: hashlib.sha256(f"{prefix}{name}".encode()).digest())
        if collection is not None and collection.average == "benchmark" and count < len(task_names):
            sampled = collection.covering_tasks(ranked, count)
            remaining = [name for name in ranked if name not in sampled]
            sampled.update(remaining[: count - len(sampled)])
        else:
            sampled = set(ranked[:count])
        order = task_names if self.sample_seed is None else ranked
        return tuple(name for name in order if name in sampled)

    def to_json(self) -> dict[str, Any]:
        encoded: dict[str, Any] = {
            "component": self.component,
            "harness": None if self.harness is None else dict(self.harness),
            "model": self.model,
            "task_names": list(self.task_names),
            "rollouts_per_task": self.rollouts_per_task,
            "sandbox": self.sandbox,
            "max_concurrent_rollouts": self.max_concurrent_rollouts,
            "max_failed_fraction": self.max_failed_fraction,
            "collection": self.collection,
            "num_samples": self.num_samples,
            "sample_seed": self.sample_seed,
            "log_probs": self.log_probs,
        }
        if self.expected_inputs_digest is not None:
            encoded["expected_inputs_digest"] = self.expected_inputs_digest
        if self.expected_collection_revision is not None:
            encoded["expected_collection_revision"] = self.expected_collection_revision
        if self.supersede_older:
            encoded["supersede_older"] = True
        if self.stop_when_decided:
            encoded["stop_when_decided"] = True
        if self.benchmark is not None:
            encoded["benchmark"] = self.benchmark
        if self.labels:
            # An older Reef refuses settings with a field that it does not know.
            encoded["labels"] = dict(self.labels)
        return encoded

    @classmethod
    def from_json(cls, value: object) -> ArtifactEvaluationSettings:
        """The settings of a JSON object of these fields, each left-out field at its default. A client's settings
        are checked with ``refuse_legacy_sandbox_key`` first, so that the old key gives its own error.

        Raise ``ValueError`` for a value that is not an object, has a field of another name, or has
        ``task_names`` that is not a list.
        """
        if not isinstance(value, Mapping):
            raise ValueError("artifact evaluation settings are a JSON object")
        known = {
            "component",
            "harness",
            "model",
            "task_names",
            "rollouts_per_task",
            "sandbox",
            "max_concurrent_rollouts",
            "max_failed_fraction",
            "collection",
            "num_samples",
            "sample_seed",
            "log_probs",
            "supersede_older",
            "stop_when_decided",
            "benchmark",
            "expected_inputs_digest",
            "expected_collection_revision",
            "labels",
        }
        unknown = sorted(set(value) - known)
        if unknown:
            raise ValueError(f"artifact evaluation settings take no {unknown}; they take {sorted(known)}")
        for condition in ("expected_inputs_digest", "expected_collection_revision"):
            if condition in value and value[condition] is None:
                raise ValueError(f"omit {condition} instead of sending null")
        task_names = value.get("task_names", [])
        if not isinstance(task_names, list):
            raise ValueError("task_names is a list of task names")
        return cls(
            value.get("component"),
            value.get("harness"),
            value.get("model"),
            tuple(task_names),
            value.get("rollouts_per_task", 1),
            value.get("sandbox"),
            value.get("max_concurrent_rollouts"),
            value.get("max_failed_fraction"),
            value.get("collection"),
            value.get("num_samples"),
            value.get("sample_seed"),
            value.get("log_probs", False),
            value.get("supersede_older", False),
            value.get("stop_when_decided", False),
            value.get("benchmark"),
            value.get("expected_inputs_digest"),
            value.get("expected_collection_revision"),
            value.get("labels", {}),
        )


def request_settings(body: object) -> tuple[str | None, ArtifactEvaluationSettings]:
    """The artifact ID and the settings of a client's evaluation request ``body``. The artifact ID is None when the
    body names none and its harness calls no model (``calls_no_model``), which asks for an evaluation of the tasks
    alone, or has a ``model`` beside it, which asks for one of the model that the scenario serves.

    Raise ``ValueError`` for a body that is not an object, has no non-empty ``artifact_id`` otherwise, names the old key
    ``environment`` (``refuse_legacy_sandbox_key``), names ``supersede_older``, which only automatic evaluations read,
    or has settings that ``ArtifactEvaluationSettings.from_json`` refuses.
    """
    if not isinstance(body, Mapping):
        raise ValueError("an evaluation request is a JSON object")
    artifact_id = body.get("artifact_id")
    harness = body.get("harness")
    needs_no_artifact = isinstance(harness, Mapping) and (calls_no_model(harness) or body.get("model") is not None)
    if not (artifact_id is None and needs_no_artifact) and (not isinstance(artifact_id, str) or not artifact_id):
        raise ValueError(
            "an evaluation request names a non-empty artifact_id; only the harness "
            f"{' or '.join(MODEL_FREE_AGENTS)}, or a harness beside the model that the scenario serves, runs without "
            "an artifact"
        )
    refuse_legacy_sandbox_key(body)
    if "supersede_older" in body:
        raise ValueError(
            "an evaluation request takes no supersede_older: it is a setting of automatic evaluations, in the "
            "scenario's artifact_evaluation"
        )
    return artifact_id, ArtifactEvaluationSettings.from_json(
        {key: value for key, value in body.items() if key != "artifact_id"}
    )


__all__ = [
    "LEGACY_SANDBOX_KEY",
    "MODEL_FREE_AGENTS",
    "ArtifactEvaluationRequest",
    "ArtifactEvaluationSettings",
    "calls_no_model",
    "harness_item",
    "harness_item_config",
    "harness_item_env",
    "refuse_legacy_sandbox_key",
    "rename_legacy_sandbox_key",
    "request_settings",
]
