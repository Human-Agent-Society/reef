"""Build the live objects of a deployment from its service settings.

This module owns the object-selection helpers that ``reef.deploy.server.startup`` and
``reef.deploy.server.services`` share.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, replace

from reef.config.settings import ServiceSettings
from reef.config.training import training_deployment_for
from reef.control.scenario.live_objects import LiveObjects, harness_models
from reef.core.errors import ConfigError
from reef.deploy.server.serving import serving_runtime_config
from reef.execution.executor.config import ExecutorSettings, role_executor_settings
from reef.inference.contracts import InferenceRuntime
from reef.inference.http import InferenceProxyRuntime, resolve_proxy_runtime
from reef.inference.registry import RuntimeRegistry
from reef.train.component import build_training_component, training_backend_facts
from reef.train.harness_backend.component import HarnessTrainingComponent
from reef.train.harness_backend.facts import HARNESS_COMPONENT, HarnessFacts
from reef.train.harness_backend.settings import HarnessDeploymentSettings


def connect_weight_objects(
    settings: ServiceSettings,
    *,
    model_path: str,
    runs_training: bool,
) -> LiveObjects:
    """The runtime and the training objects of a weight-training deployment in one process.

    The result holds the facts of the selected training backend, which come from the component config alone
    (``training_backend_facts``), and the serving runtime, which comes from the deployment's ``inference``
    settings and the facts' ``artifact_format`` (``reef.deploy.server.serving``). With ``runs_training``, the
    process is a training service, and the result also holds the training component. No other process builds it:
    control reads the facts and asks the training service through the jobs queue (``reef.train.service.worker``).
    """
    backend = training_deployment_for(settings.training_backend)
    config = backend.component_config(asdict(settings))
    facts = training_backend_facts(config, model_path=model_path)
    component = build_training_component(config, model_path=model_path) if runs_training else None
    try:
        runtime = RuntimeRegistry().build(
            serving_runtime_config(settings, backend, facts.artifact_format), model_path=model_path
        )
    except BaseException:
        if component is not None:
            component.close()
        raise
    return LiveObjects(runtime=runtime, training=facts if component is None else component)


def upstream_runtime(settings: ServiceSettings) -> InferenceRuntime | None:
    """The proxy runtime ``reef.upstream_url`` names, or None when the deployment names none."""
    if not settings.upstream_url:
        return None
    return InferenceProxyRuntime(
        base_url=settings.upstream_url,
        api_key=settings.upstream_api_key or None,
        api=settings.upstream_api,
        apis=settings.upstream_apis or None,
        inference_timeout_s=settings.inference_timeout_s,
    )


def deployment_objects(settings: ServiceSettings, env: Mapping[str, str], *, runs_training: bool) -> LiveObjects:
    """The runtime and the training objects of the deployment of ``settings``, which its sections alone decide.

    A deployment with ``training.backend`` trains weights: the result holds the facts of that backend, the serving
    runtime of the ``inference`` section, and, with ``runs_training``, the training component
    (``connect_weight_objects``). Any other deployment holds the runtime of ``inference.runtime``, else the proxy
    to ``inference.upstream-url``, else the proxy that ``REEF_UPSTREAM_URL`` names in ``env``, else none. The
    harness objects come after (``harness_components``).
    """
    if settings.training_backend is not None:
        return connect_weight_objects(
            settings,
            # A deployment that names no model trains and serves each scenario's own (RFC #1972).
            model_path=settings.model_path or "",
            runs_training=runs_training,
        )
    runtime = (
        RuntimeRegistry().build(settings.inference_runtime, model_path=settings.model_path or "", environ=env)
        if settings.inference_runtime
        else upstream_runtime(settings)
    )
    return LiveObjects(runtime=resolve_proxy_runtime(env, runtime))


def deployment_harness(settings: ServiceSettings) -> HarnessDeploymentSettings | None:
    """The deployment's ``harness`` section, parsed, with its ``sandbox.harness-runs`` and ``sandbox.harness-agent``;
    ``None`` for a deployment without one, which evolves no harness. Raise ``ConfigError`` for a section that
    ``HarnessDeploymentSettings`` refuses."""
    if settings.harness_settings is None:
        return None
    try:
        section = HarnessDeploymentSettings.from_config(settings.harness_settings or {}, setting="harness")
    except ValueError as exc:
        raise ConfigError(str(exc)) from exc
    return replace(section, run_sandbox=settings.harness_run_sandbox, agent_sandbox=settings.harness_agent_sandbox)


def deployment_adapter(settings: ServiceSettings) -> str | None:
    """The adapter of the deployment's harness (``deployment_harness``), or ``None`` for a deployment that evolves
    no harness: what a process that builds no harness objects knows of the harness, such as the inference
    service."""
    harness = deployment_harness(settings)
    return None if harness is None else harness.adapter


def with_harness_components(
    live: LiveObjects,
    harness: HarnessDeploymentSettings | None,
    environ: Mapping[str, str],
    *,
    runs_training: bool,
    worker_executor: ExecutorSettings | None = None,
    model_name: str | None = None,
) -> LiveObjects:
    """``live`` with the harness objects of the deployment whose ``harness`` section is ``harness``.

    For a deployment with a ``harness`` section, the result holds the ``HarnessFacts`` of the section and the
    models of the harness runs (``reef.control.scenario.live_objects.harness_models``): the runtime of ``live``,
    named the served model ``model_name`` when the runtime names none, and the section's named models. With
    ``runs_training``, the process is a training service, and the result also holds a new
    ``HarnessTrainingComponent`` built from the section and those models
    (``HarnessTrainingComponent.from_settings``), whose run workers ``worker_executor`` places; ``environ`` holds
    the variables that its sandbox and its agent's isolation read, and the one that
    ``harness.multimodal.api-key-env`` names. No other process builds the component. For ``harness`` None,
    the result is ``live``. The served endpoint must be in ``live`` before the call, because the
    models read it once. A deployment that also trains weights names the harness component in the evaluation calls.

    Raise ``ConfigError`` for a ``harness`` section that names no usable executor, agent, multimodal gateway or
    model. The training service builds the job objects of each job's harness settings when the job runs
    (``HarnessTrainingComponent.job_objects``).
    """
    if harness is None:
        return live
    # A deployment that also trains weights keeps each component in its own directory: the evaluation calls name
    # the harness component, so that the snapshot's hooks for it stay out.
    component = None if live.training_facts is None else HARNESS_COMPONENT
    models = harness_models(harness, live, environ, model_name=model_name, component=component)
    built = (
        HarnessTrainingComponent.from_settings(harness, models, environ=environ, worker_executor=worker_executor)
        if runs_training
        else None
    )
    return replace(
        live, harness=built if built is not None else HarnessFacts.from_settings(harness), harness_models=models
    )


def harness_components(
    live: LiveObjects, settings: ServiceSettings, environ: Mapping[str, str], *, runs_training: bool
) -> LiveObjects:
    """``live`` with the harness objects of the deployment of ``settings`` (``with_harness_components``): its ``harness`` section (``deployment_harness``), the run workers that
    ``execution.evolution`` places, and the served model's name ``reef.model_path``."""
    return with_harness_components(
        live,
        deployment_harness(settings),
        environ,
        runs_training=runs_training,
        worker_executor=role_executor_settings(settings.execution_config, "evolution"),
        model_name=settings.model_path or None,
    )


def composes_components(settings: ServiceSettings) -> bool:
    """Whether the deployment of ``settings`` declares several components: it trains weights
    (``training.backend``) and evolves a harness (a ``harness`` section). Its harness runs then call this Reef,
    so that they sample the snapshot that the scenario serves."""
    return settings.training_backend is not None and settings.harness_settings is not None
