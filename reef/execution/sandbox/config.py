"""Build the executor a deployment selected; the only place that names an executor kind."""

from __future__ import annotations

import os
import sys
from collections.abc import Iterator, Mapping
from dataclasses import replace
from pathlib import Path
from typing import ClassVar

from reef.core.plugin_references import PluginConfigError
from reef.core.plugins import import_plugin_class, resolve_plugin_class
from reef.execution.sandbox.bwrap import BwrapExecutor
from reef.execution.sandbox.process import LocalExecutor, ProgramExecutor, SandboxExecutor, SandboxUnavailableError
from reef.execution.sandbox.remote import RemoteExecutor, deployment_owner
from reef.execution.sandbox.seatbelt import SeatbeltExecutor
from reef.protocol.base import ReefError


class RemoteExecutors(Mapping[str, type[RemoteExecutor]]):
    """Built-in executor classes by provider name. Looking up a class imports only that provider."""

    references: ClassVar[Mapping[str, str]] = {
        "e2b": "reef.execution.sandbox.e2b.executor:E2BExecutor",
        "modal": "reef.execution.sandbox.modal.executor:ModalExecutor",
        "boxd": "reef.execution.sandbox.boxd:BoxdExecutor",
    }

    def __iter__(self) -> Iterator[str]:
        return iter(self.references)

    def __len__(self) -> int:
        return len(self.references)

    def __contains__(self, key: object) -> bool:
        return key in self.references

    def __getitem__(self, name: str) -> type[RemoteExecutor]:
        return import_plugin_class(
            self.references[name],
            RemoteExecutor,
            setting="cloud sandbox",  # type: ignore[type-abstract]
        )


#: The cloud sandbox providers, by the name a deployment selects.
REMOTE_EXECUTORS: Mapping[str, type[RemoteExecutor]] = RemoteExecutors()


def host_sandbox() -> type[SandboxExecutor]:
    """The local sandbox this host runs: Seatbelt on macOS, else bubblewrap."""
    return SeatbeltExecutor if sys.platform == "darwin" else BwrapExecutor


def selects_remote_executor(kind: object) -> bool:
    """Whether ``kind`` selects a cloud sandbox provider: a key of ``REMOTE_EXECUTORS``, or a
    ``package.module:ClassName`` reference, the third rule of ``reef.core.plugin_references.plugin_class_reference``."""
    return isinstance(kind, str) and (kind in REMOTE_EXECUTORS or ":" in kind)


def remote_executor_class(kind: str, *, setting: str) -> type[RemoteExecutor]:
    """The ``RemoteExecutor`` subclass that ``kind`` selects: the class of a key of ``REMOTE_EXECUTORS``, or the
    concrete subclass that a ``package.module:ClassName`` reference names.

    Raise ``PluginConfigError``, which names ``setting``, as ``reef.core.plugins.resolve_plugin_class`` does: for an
    unknown name, a reference that does not import, and a class that is not a concrete ``RemoteExecutor``.
    """
    return resolve_plugin_class(
        kind,
        builtins=REMOTE_EXECUTORS,
        base=RemoteExecutor,  # type: ignore[type-abstract]  # the base is a value; the result is concrete
        setting=setting,
    )


def remote_executor(
    kind: str,
    section: Mapping[str, object],
    environ: Mapping[str, str],
    *,
    timeout_s: float | None = None,
    owner_anchor: Path | None = None,
) -> RemoteExecutor:
    """The cloud sandbox executor of provider ``kind``, from the provider's options in ``section``.

    ``kind`` selects the provider's class as ``remote_executor_class`` does.

    ``section`` may hold other settings of its caller: only ``kind``'s own options
    (``RemoteExecutor.provider_options``) and the shared ``forward_ports`` and ``env_from`` are read. ``timeout_s``
    sets how long one run may take; ``owner_anchor``, a deployment's state directory, names the deployment on its
    sandboxes so a restart stops the ones a previous run left. Raise ``SandboxUnavailableError`` for an unknown
    ``kind`` or a malformed option; the caller preflights the result.
    """
    try:
        executor_class = remote_executor_class(kind, setting="cloud sandbox")
    except PluginConfigError as exc:
        raise SandboxUnavailableError(str(exc)) from exc
    shared = executor_class.provider_options | {"forward_ports", "env_from"}
    executor = executor_class.from_config({key: value for key, value in section.items() if key in shared}, environ)
    if timeout_s is not None:
        executor = replace(executor, timeout_s=timeout_s)
    if owner_anchor is not None:
        executor = replace(executor, owner=deployment_owner(owner_anchor))
    return executor


def round_executor_class(sandbox: Mapping[str, object]) -> type[RemoteExecutor]:
    """The provider class that ``sandbox``, the deployment's ``sandbox.recipe-rounds``, selects.

    ``provider`` is a cloud sandbox: ``e2b``, or the ``package.module:ClassName`` reference of another
    ``RemoteExecutor`` subclass. The class limits the network of a running sandbox
    (``RemoteExecutor.limits_network``), and reads the other keys, its ``provider_options``. The option
    ``image_option`` must be set: these sandboxes need an image with Docker and Harbor, and Reef builds none. Raise
    ``PluginConfigError`` for every other value. The check reads no credential and starts no sandbox.
    """
    setting = "sandbox.recipe-rounds"
    kind = sandbox.get("provider")
    if kind is None:
        raise PluginConfigError(f"{setting} needs a provider: e2b or 'package.module:ClassName'")
    if kind in ("none", "host"):
        raise PluginConfigError(
            f"{setting}.provider {kind} does not start a sandbox for each round: use e2b or "
            "'package.module:ClassName', or leave out the section to run the rounds in sandbox.tasks.provider"
        )
    if not selects_remote_executor(kind):
        raise PluginConfigError(f"unknown {setting}.provider {kind!r}; use e2b or 'package.module:ClassName'")
    executor_class = remote_executor_class(str(kind), setting=f"{setting}.provider")
    if not executor_class.limits_network:
        raise PluginConfigError(
            f"{setting}.provider {kind} cannot limit the network of a running sandbox, which each round needs"
        )
    unknown = sorted(set(sandbox) - {"provider"} - executor_class.provider_options)
    if unknown:
        raise PluginConfigError(
            f"{setting} takes provider and the options of {kind}, {sorted(executor_class.provider_options)}, "
            f"not {unknown}"
        )
    if executor_class.image_option and not str(sandbox.get(executor_class.image_option) or "").strip():
        raise PluginConfigError(
            f"{setting} needs {executor_class.image_option}: an image with Docker and Harbor, built from "
            "docker/Dockerfile.recipe-round"
        )
    return executor_class


def round_executor(sandbox: Mapping[str, object], environ: Mapping[str, str], *, owner_anchor: Path) -> RemoteExecutor:
    """Build the executor whose sandboxes run the recipe rounds, from the deployment's ``sandbox.recipe-rounds``.

    ``round_executor_class`` states what ``sandbox`` holds. ``owner_anchor`` is a directory that only the round worker
    of this deployment uses: it names the deployment on the sandboxes, so a restart stops the ones that a previous
    process left. Raise ``PluginConfigError`` for a refused section.
    """
    executor_class = round_executor_class(sandbox)
    options = {key: value for key, value in sandbox.items() if key != "provider"}
    executor = executor_class.from_config(options, environ)
    return replace(executor, owner=deployment_owner(owner_anchor))


def build_executor(
    sandbox: Mapping[str, object] | None, *, environ: Mapping[str, str] | None = None
) -> ProgramExecutor:
    """Build the run sandbox that ``sandbox``, the deployment's ``sandbox.harness-runs``, selects.

    ``provider`` is ``none`` (default: on the Reef host, without isolation), ``host`` (the host's sandbox,
    ``host_sandbox``: bubblewrap on Linux, Seatbelt on macOS), or a cloud sandbox: ``e2b``, ``modal``, ``boxd``, or the
    ``package.module:ClassName`` reference of another ``RemoteExecutor`` subclass (``remote_executor_class``). The
    provider reads its options, the other keys of ``sandbox``, with its ``from_config``. Raise ``PluginConfigError``
    for a reference that names no usable class, and ``ReefError`` for another unknown provider. The executor is
    preflighted at build so a hosted deployment that requires the sandbox fails to start, not at the first run. The
    caller binds the result to the program it runs with :meth:`ProgramExecutor.for_program`.
    """
    sandbox = sandbox or {}
    if not isinstance(sandbox, Mapping):
        raise ReefError("sandbox.harness-runs must be a mapping")
    kind = sandbox.get("provider", "none")
    values = os.environ if environ is None else environ
    options = {key: value for key, value in sandbox.items() if key != "provider"}
    if kind == "none":
        if options:
            raise ReefError(f"sandbox.harness-runs.provider none takes no options, not {sorted(options)}")
        return LocalExecutor()
    executor: ProgramExecutor
    if selects_remote_executor(kind):
        executor = remote_executor_class(str(kind), setting="sandbox.harness-runs.provider").from_config(
            options, values
        )
    elif kind == "host":
        executor = host_sandbox().from_config(options, values)
    else:
        kinds = ", ".join(f"'{name}'" for name in ("none", "host", *sorted(REMOTE_EXECUTORS)))
        raise ReefError(
            f"unknown sandbox.harness-runs.provider {kind!r}; use one of {kinds} or 'package.module:ClassName'"
        )
    executor.preflight()
    return executor
