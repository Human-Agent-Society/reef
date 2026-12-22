"""Evaluation admission, validation, and rollout queuing for ``ArtifactEvaluations``."""

from __future__ import annotations

import json
import logging
import time
import uuid
from collections.abc import Mapping
from dataclasses import asdict, replace
from typing import Any, Literal, cast

from reef.artifact.sources import ArtifactSources
from reef.control.candidates import ScenarioCandidates
from reef.control.data_access import DataAccess, DataStoreUnavailableError
from reef.control.evaluation_progress import rollout_work, template_work
from reef.control.operations import evaluation_scheduling
from reef.control.operations.collections import benchmark_task_items, collection_tasks
from reef.control.operations.evaluation_results import EvaluationResults
from reef.control.scenario.scenario import Scenario
from reef.core.evaluation.collection import EvaluationCollection
from reef.core.evaluation.policy import PolicyModel
from reef.core.evaluation.requests import (
    ArtifactEvaluationRequest,
    ArtifactEvaluationSettings,
    calls_no_model,
    harness_item,
    harness_item_config,
    harness_item_env,
)
from reef.core.serving_config import ServingConfig
from reef.core.values import deep_merge
from reef.core.work.evaluation import EVALUATIONS_QUEUE, EvaluationRollout, candidate_work
from reef.evaluation.service.harnesses import TreeHarness, artifact_agent, harbor_agent, package_agent
from reef.execution.sandbox.task_environment import package_source
from reef.harness.adapters import get_adapter
from reef.harness.adapters.descriptor import DescriptorError
from reef.harness.adapters.parts import PLACEHOLDER
from reef.harness.deps import DEP_MANIFEST, artifact_deps
from reef.harness.harbor.agent import can_run_in_task_container
from reef.harness.harbor.releases import PACKAGE, catalog
from reef.harness.tree.tree import HarnessTree
from reef.harness.tree.validate import validate_tree
from reef.protocol.base import JsonValue, ReefError
from reef.storage.data.task_collections import CollectionNotFoundError
from reef.storage.scenario.evaluations import (
    EvaluationRecipeCall,
    EvaluationStart,
    KeyedEvaluationStore,
    StoredEvaluation,
)

logger = logging.getLogger(__name__)

#: The owner that every evaluation of the work queue stores: any service instance reads its rollouts.
QUEUE_OWNER = "evaluations-queue"


class EvaluationAdmission:
    """Checks a new evaluation, stores it, and queues its first work.

    Purpose: ``accept`` is the one entry point. ``ArtifactEvaluations.start`` and
    ``AutomaticEvaluations.evaluate_new`` call it, and ``ArtifactEvaluations.configure`` calls ``checked``.

    The ScenarioCandidates in candidates reads task owners. The EvaluationResults in results settles
    each accepted evaluation. The reader and DataAccess share the same deployment and work queue.
    ``sources`` reads the harness tree of an artifact item. ``task_sandbox_provider`` is the deployment's
    ``sandbox.tasks.provider``: the sandbox of each evaluation whose settings name none.
    ``requires_prepared_templates`` is the deployment's ``evaluation.require_prepared_templates``: each new evaluation
    on e2b runs a trial only from its task's prepared templates (``EvaluationRollout.requires_prepared_templates``).
    If ``pin_task_files`` is true, Reef stores the task files digests when it accepts an evaluation. It always stores
    those of an evaluation of a named benchmark, because its workers can find a task that the scenario does not use
    only by its digest.
    """

    def __init__(
        self,
        candidates: ScenarioCandidates,
        results: EvaluationResults,
        data: DataAccess,
        *,
        task_sandbox_provider: str,
        sources: ArtifactSources,
        requires_prepared_templates: bool,
        pin_task_files: bool,
    ) -> None:
        self.candidates = candidates
        self.access = results.reads.access
        self.data = data
        self.queue = results.reads.queue
        self.results = results
        self.task_sandbox_provider = task_sandbox_provider
        self.sources = sources
        self.requires_prepared_templates = requires_prepared_templates
        self.pin_task_files = pin_task_files

    def checked(
        self,
        current: Scenario,
        artifact_id: str | None,
        settings: ArtifactEvaluationSettings,
        override: Mapping[str, JsonValue] | None = None,
    ) -> tuple[ArtifactEvaluationRequest, PolicyModel, str, dict[str, JsonValue]]:
        """The request of ``settings`` for ``artifact_id`` (None: the component's active artifact), the harness
        model, API dialect and serving settings for that request. ``ValueError`` or
        ``ReefError`` when ``current`` cannot run it."""
        kinds = {name: component.kind for name, component in current.components.components.items()}
        component = settings.component
        if component is None:
            named = [name for name, kind in kinds.items() if kind is not None]
            if len(named) != 1:
                raise ValueError(f"name the component to evaluate: the artifacts hold {sorted(named)}")
            component = named[0]
        if component not in kinds:
            raise ValueError(f"the artifacts of scenario {current.name!r} hold no component {component!r}")
        if artifact_id is None:
            artifact_id = current.artifact_selection().components[component]
        request = settings.request(artifact_id, component, task_sandbox_provider=self.task_sandbox_provider)
        kind = kinds[component]
        if kind is None:
            raise ValueError(f"component {component!r} is no side of a policy, so Reef cannot evaluate it")
        runtime = current.runtime
        refusal = current.evaluation_refusal(component)
        if refusal is not None or runtime is None:
            # A scenario without a runtime always has a refusal, which names the reason.
            raise ReefError(refusal or f"scenario {current.name!r} has no runtime")
        if request.harness is None:
            raise ValueError(f"component {component!r} is a {kind}: configure the harness that runs it")
        if calls_no_model(request.harness):
            raise ValueError(
                f"the harness {request.harness['name']!r} calls no model, so it evaluates no artifact: leave out "
                "artifact_id"
            )
        # The evaluated component alone is made local: the snapshot's other components stay in the store.
        selected, snapshot = current.resolve_artifact(artifact_id, component)
        artifact = current.components.component_artifact(snapshot, selected.component).materialize()
        fields = current.serving_config.component(component)
        if override:
            fields.update(ServingConfig({component: override}).component(component))
            runtime.serving_config(fields)
        serving_config = dict(runtime.evaluation_serving_config(artifact, fields))
        model = runtime.evaluation_model(artifact, serving_config=serving_config)
        return request, model, runtime.api, serving_config

    def benchmark_digests(self, scenario: str, benchmark: str) -> dict[str, str]:
        """The files digest of each task of ``benchmark`` of the owner of ``scenario``, by task name, in the order
        stored. Raise ``ValueError`` when the scenario has no owner, or when the owner stores no task of the
        benchmark."""
        owner = self.results.data.scenarios.scenario_owner(scenario)
        if owner is None:
            raise ValueError(f"scenario {scenario!r} has no owner, so it can use no benchmark")
        try:
            store = self.results.data.require_store()
        except DataStoreUnavailableError as exc:
            raise ValueError(str(exc)) from exc
        digests = {item.item_id: item.digest for item in benchmark_task_items(store, owner, benchmark)}
        if not digests:
            raise ValueError(f"{owner!r} stores no task of the benchmark {benchmark!r}")
        return digests

    def held_collection(self, scenario: str, name: str, held: frozenset[str]) -> EvaluationCollection:
        """The collection ``name`` of the owner of ``scenario``, with the tasks of each benchmark that are in
        ``held``: the item IDs of the tasks of the scenario's eval split. A benchmark with no such task is left out.

        Raise ``ValueError`` when the owner stores no such collection, or when no task of it is in ``held``.
        """
        owner = self.data.scenarios.scenario_owner(scenario)
        if owner is None:
            raise ValueError(f"scenario {scenario!r} has no owner, so it can use no collection")
        try:
            stored, tasks = collection_tasks(self.data.require_store(), owner, name)
        except (DataStoreUnavailableError, CollectionNotFoundError) as exc:
            raise ValueError(str(exc)) from exc
        benchmarks = tuple(
            (benchmark, in_split)
            for benchmark, item_ids in tasks.items()
            if (in_split := tuple(item_id for item_id in item_ids if item_id in held))
        )
        if not benchmarks:
            raise ValueError(f"the eval split of the imported tasks holds no task of the collection {name!r}")
        return EvaluationCollection(name, stored.average, benchmarks)

    def item_harness(
        self,
        scenario: str,
        item_id: str,
        api: str,
        env: Mapping[str, str],
        config: Mapping[str, Mapping[str, Any]],
        sandbox: str,
    ) -> TreeHarness | Mapping[str, object]:
        """Resolve the owner's harness item once, before queuing the first rollout.

        A Harbor item supplies a built-in agent config. A tree item supplies an adapter and its files,
        with optional environment variables and config overlays. Reject unsupported settings before
        starting the model. Each worker still checks its own task against the selected harness.
        """
        owner = self.data.scenarios.scenario_owner(scenario)
        if owner is None:
            raise ValueError(f"scenario {scenario!r} has no owner, so it can use no artifact item")
        try:
            item = self.data.require_store().read(owner, item_id)
        except DataStoreUnavailableError as exc:
            raise ValueError(str(exc)) from exc
        if item is None:
            raise ValueError(f"{owner!r} stores no item {item_id!r}")
        if item.kind != "artifact" or item.content is None or item.content["kind"] != "harness":
            raise ValueError(f"item {item_id!r} is not an artifact of the kind harness")
        uri, adapter = item.content["source_uri"], item.metadata.get("adapter")
        if uri is None:
            raise ValueError(
                f"artifact item {item_id!r} has no source_uri: only a published artifact can be evaluated"
            )
        if "harbor_package" in item.metadata:
            if adapter not in (None, "harbor") or env or config or api != "openai":
                raise ValueError("a Harbor package requires openai and no overrides")
            package = item.metadata["harbor_package"]
            has_manifest = package.get("deps_manifest", False) if isinstance(package, Mapping) else False
            if not isinstance(has_manifest, bool):
                raise ValueError("harbor_package.deps_manifest must be a boolean")
            if package_source(sandbox) == "workspace":
                files = self.sources.reader(uri).open_harbor_package(uri, owner)
                return package_agent(files, owner, sandbox, item=item_id, deps_manifest=has_manifest)
            catalog()
            return package_agent(self.sources.open(uri), owner, sandbox, deps_manifest=has_manifest)
        if not isinstance(adapter, str):
            raise ValueError(f"artifact item {item_id!r} names no adapter in its metadata")
        if adapter == "harbor":
            if env or config:
                raise ValueError("a Harbor agent item takes no env or config overrides")
            if api != "openai":
                raise ValueError("a Harbor agent item requires the openai API")
            files = self.sources.open(uri)
            paths = set(files.paths())
            if paths - {DEP_MANIFEST} != {"agent.json"}:
                raise ValueError(f"a Harbor agent item requires exactly one agent.json and optional {DEP_MANIFEST}")
            deps = artifact_deps(files.read_bytes(DEP_MANIFEST)) if DEP_MANIFEST in paths else ()
            return artifact_agent(files.read_bytes("agent.json"), deps)
        try:
            descriptor = get_adapter(adapter)
        except DescriptorError as exc:
            raise ValueError(str(exc)) from exc
        if not can_run_in_task_container(descriptor):
            raise ValueError(f"adapter {adapter!r} cannot run in a task's container")
        if api not in descriptor.model_binding:
            raise ValueError(f"adapter {adapter!r} cannot call this runtime's API dialect {api!r}")
        files = self.sources.open(uri)
        contents = {path: files.read_bytes(path).decode("utf-8") for path in files.paths()}
        manifest = contents.pop(DEP_MANIFEST, None)
        if manifest is not None:
            artifact_deps(manifest.encode())
        tree = HarnessTree(contents)
        validation = validate_tree(tree, descriptor)
        if not validation.passed:
            raise ValueError(f"the harness tree of item {item_id!r} fails validation: {validation.message()}")
        if config:
            configured = dict(tree.files)
            for target, data in config.items():
                path = descriptor.layout.parts["config"].path.replace(PLACEHOLDER, target)
                configured[path] = (
                    json.dumps(deep_merge(json.loads(configured.get(path, "{}")), data), indent=2) + "\n"
                )
            tree = HarnessTree(configured)
            validation = validate_tree(tree, descriptor)
            if not validation.passed:
                raise ValueError(f"the harness config fails validation: {validation.message()}")
        snapshot = dict(tree.files)
        if manifest is not None:
            snapshot[DEP_MANIFEST] = manifest
        harness = TreeHarness(adapter, api, snapshot, env)
        # Rendering now refuses a bad tree here, and not at the end of the evaluation.
        harness.policy_harness()
        return harness

    def accept(
        self,
        scenario: str,
        artifact_id: str | None,
        settings: ArtifactEvaluationSettings,
        *,
        state: Literal["queued", "running"],
        recipe_call: EvaluationRecipeCall | None = None,
        start: tuple[str, str] | None = None,
        override: Mapping[str, JsonValue] | None = None,
    ) -> StoredEvaluation:
        """Check and store the evaluation of ``artifact_id`` with ``settings``, started by ``recipe_call`` or not
        (None), and add its rollouts to the queue. When ``artifact_id`` is None, the evaluation runs the tasks alone,
        with a harness that calls no model, so it works whatever the scenario's runtime and artifacts are.

        A client's evaluation is stored ``running``; an automatic one ``queued``, until a worker takes one of its
        rollouts. On e2b, the template worker gets the owner that the scenario's record stores.
        """
        # The tasks that the evaluation can run: those of the named benchmark, else those of the eval split.
        held = {} if settings.benchmark is None else self.benchmark_digests(scenario, settings.benchmark)
        # Read the request, the serving settings and the eval split's tasks under the scenario's lock.
        with self.access.locked(scenario) as current:
            model: PolicyModel | None = None
            serving_config: dict[str, JsonValue] | None = None
            selection: dict[str, JsonValue] = {}
            api = "openai"
            if artifact_id is None:
                if override:
                    raise ValueError("an evaluation without an artifact takes no serving_config")
                request = settings.request(None, settings.component, task_sandbox_provider=self.task_sandbox_provider)
            else:
                request, model, api, serving_config = self.checked(current, artifact_id, settings, override)
                evaluated_id, component = request.evaluated_artifact()
                selection = cast(
                    dict[str, JsonValue], {**current.artifact_selection().to_dict(), component: evaluated_id}
                )
            owner = self.candidates.task_owner(scenario) if request.sandbox == "e2b" else None
            samples = (
                None
                if settings.benchmark is not None
                else self.access.registry.storage.sample_store(scenario, current.store)
            )
            # The listing reads no task files: the eval split can hold many more tasks than the evaluation runs.
            # A scenario can use a task more than once (RFC #1420): an evaluation runs it once.
            for listed in () if samples is None else samples.listed_imported_tasks():
                if listed.split == "eval":
                    held.setdefault(listed.sample_id, listed.digest)
        names, collection = self.evaluated_tasks(scenario, request.task_names, settings, held)

        # Plan the rollouts in task and repeat order.
        evaluation_id = uuid.uuid4().hex
        item = harness_item(request.harness)
        harness = (
            harbor_agent(request.harness)
            if item is None
            else self.item_harness(
                scenario,
                item,
                api,
                harness_item_env(request.harness),
                harness_item_config(request.harness),
                request.sandbox,
            )
        )
        tree = harness if isinstance(harness, TreeHarness) else None
        agent = None if isinstance(harness, TreeHarness) else harness
        if agent is not None and agent.get("name") == PACKAGE and owner is None:
            owner = self.candidates.task_owner(scenario)
        # Deferred rollouts use the task names and, when pinned, the digests recorded here.
        request = replace(
            request,
            task_names=names,
            collection=collection,
            task_digests=(
                tuple(held[name] for name in names) if self.pin_task_files or settings.benchmark is not None else None
            ),
        )
        planned_rollouts = (
            EvaluationRollout(
                scenario,
                evaluation_id,
                request.artifact_id,
                request.component,
                index,
                name,
                repeat,
                model,
                agent,
                request.sandbox,
                selection,
                tree,
                request.log_probs,
                owner=owner,
                requires_prepared_templates=self.requires_prepared_templates and request.sandbox == "e2b",
                task_digest=request.task_digest(index),
                serving_config=serving_config,
            )
            for index, name in enumerate(names)
            for repeat in range(request.rollouts_per_task)
        )

        # Store the evaluation and queue its first work.
        dedicated = serving_config is not None and serving_config.get("dedicated_evaluation") is True
        if start is not None or dedicated:
            return self.store_before_first_work(
                scenario,
                evaluation_id,
                request,
                next(planned_rollouts),
                state=state,
                recipe_call=recipe_call,
                start=start,
                dedicated=dedicated,
            )
        return self.store_after_initial_work(
            scenario, evaluation_id, request, list(planned_rollouts), state=state, recipe_call=recipe_call
        )

    def evaluated_tasks(
        self,
        scenario: str,
        requested: tuple[str, ...],
        settings: ArtifactEvaluationSettings,
        held: Mapping[str, str],
    ) -> tuple[tuple[str, ...], EvaluationCollection | None]:
        """The names of the tasks that an evaluation of ``scenario`` runs, in run order, and its collection.

        ``requested`` are the task names of the request (empty: all), ``held`` maps the name of each task of the
        eval split, or of ``settings.benchmark``, to its digest, in listing order. With ``settings.collection``, the tasks are those of the
        collection in ``held`` (``held_collection``). Else they are ``requested``, or all of ``held``. Then
        ``settings.sampled_task_names`` samples them, and the returned collection keeps only the sampled tasks.

        Raise ``ValueError`` when ``held`` lacks a requested task, when the collection fails, or when no task is
        left to evaluate on.
        """
        source = (
            "the eval split of the imported tasks"
            if settings.benchmark is None
            else f"the benchmark {settings.benchmark!r}"
        )
        unknown = sorted(set(requested) - held.keys())
        if unknown:
            raise ValueError(f"{source} holds no tasks {unknown}")
        if settings.collection is None:
            collection = None
            names = requested or tuple(held)
        else:
            collection = self.held_collection(scenario, settings.collection, frozenset(held))
            collection_names = collection.task_names()
            names = tuple(name for name in held if name in collection_names)
        if not names:
            raise ValueError(f"{source} holds no task to evaluate on")
        sampled = settings.sampled_task_names(names, collection)
        if collection is not None and len(sampled) < len(names):
            # A stored benchmark contains only the tasks that run.
            sampled_names = frozenset(sampled)
            collection = replace(
                collection,
                benchmarks=tuple(
                    (benchmark, kept)
                    for benchmark, task_names in collection.benchmarks
                    if (kept := tuple(name for name in task_names if name in sampled_names))
                ),
            )
        return sampled, collection

    def store_before_first_work(
        self,
        scenario: str,
        evaluation_id: str,
        request: ArtifactEvaluationRequest,
        first: EvaluationRollout,
        *,
        state: Literal["queued", "running"],
        recipe_call: EvaluationRecipeCall | None,
        start: tuple[str, str] | None,
        dedicated: bool,
    ) -> StoredEvaluation:
        """Store the evaluation ``evaluation_id`` of ``request``, then queue the work of its first rollout ``first``,
        and return the stored evaluation.

        This order keeps a dedicated server (``dedicated``) hidden from inference until the evaluation exists: the
        first work holds the plan until control can safely admit the first task. With a dedicated server, the
        first work is a candidate item (``candidate_work``), and ``EvaluationResults.settle_after`` ends the
        evaluation later. Else it is the first task's template item on e2b, or the first rollout.

        With ``start`` (a key of ``EvaluationStart``), the store reserves the start key and saves the first work in
        the same transaction, then marks the start complete after the queue holds it. ``NotImplementedError``
        tells that the scenario store has no ``KeyedEvaluationStore``. Without ``start``, a failed queue write fails
        the stored evaluation and raises again.
        """
        if dedicated:
            first_work = candidate_work(first)
        else:
            first_work = template_work(first) if request.sandbox == "e2b" else rollout_work(first)
        with self.access.locked(scenario) as current:
            evaluations = current.store.evaluations
            if start is None:
                stored = evaluations.create(
                    evaluation_id=evaluation_id,
                    owner=QUEUE_OWNER,
                    request=request,
                    created_at=time.time(),
                    state=state,
                    recipe_call=recipe_call,
                )
                try:
                    self.queue.append(first_work)
                except Exception as exc:
                    evaluations.fail(
                        evaluation_id, error=f"could not queue evaluation: {exc}", finished_at=time.time()
                    )
                    raise
            else:
                if not isinstance(evaluations, KeyedEvaluationStore):
                    raise NotImplementedError("the scenario store does not support evaluation start IDs")
                stored = evaluations.create(
                    evaluation_id=evaluation_id,
                    owner=QUEUE_OWNER,
                    request=request,
                    created_at=time.time(),
                    state=state,
                    recipe_call=recipe_call,
                    start=EvaluationStart(*start, json.dumps(asdict(first_work), ensure_ascii=True)),
                )
                self.queue.append(first_work)
                evaluations.complete_start(evaluation_id)
            if dedicated:
                self.results.settle_after(scenario, evaluation_id, time.time())
        return stored

    def store_after_initial_work(
        self,
        scenario: str,
        evaluation_id: str,
        request: ArtifactEvaluationRequest,
        rollouts: list[EvaluationRollout],
        *,
        state: Literal["queued", "running"],
        recipe_call: EvaluationRecipeCall | None,
    ) -> StoredEvaluation:
        """Queue the initial work of the planned ``rollouts`` of ``request``, then store the evaluation
        ``evaluation_id`` and return it.

        The rollouts go to the queue before the evaluation exists, so that no reader sees an evaluation whose
        rollouts are missing. On e2b, the initial work is the template items of the first
        ``TEMPLATE_TASKS_AHEAD`` tasks: ``EvaluationResults.settle`` adds each task's rollouts once its template
        item is final. Else it is the first ``max_concurrent_rollouts`` rollouts.

        An evaluation runs on all of its tasks or on none: when a step fails, the added items are cancelled, no
        evaluation is stored, and the error propagates.
        """
        initial_work = (
            [
                template_work(rollout)
                for rollout in rollouts[:: request.rollouts_per_task][: evaluation_scheduling.TEMPLATE_TASKS_AHEAD]
            ]
            if request.sandbox == "e2b"
            else [rollout_work(rollout) for rollout in rollouts[: request.max_concurrent_rollouts]]
        )
        added = [work.id for work in initial_work]
        try:
            self.queue.append_many(initial_work)
            with self.access.locked(scenario) as current:
                stored = current.store.evaluations.create(
                    evaluation_id=evaluation_id,
                    owner=QUEUE_OWNER,
                    request=request,
                    created_at=time.time(),
                    state=state,
                    recipe_call=recipe_call,
                )
        except BaseException as exc:
            error = f"the evaluation was not stored: {type(exc).__name__}: {exc}"
            for start_index in range(0, len(added), 1000):
                self.queue.cancel_items(EVALUATIONS_QUEUE, added[start_index : start_index + 1000], error)
            raise
        # The workers can end every rollout before the evaluation exists; the results thread then found nothing to
        # end, so end it here.
        self.results.settle(scenario, evaluation_id)
        return stored
