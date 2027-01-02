"""``harness.agent`` and ``sandbox.harness-agent``: which coding agent a method runs, where, and for how long.

``agent_settings`` reads the section once per deployment; ``AgentSettings.bind``
binds it to the agent's program once per scenario, as the evaluation's
executor is bound to the harness's.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from reef.core.config import folded_keys
from reef.execution.sandbox.config import REMOTE_EXECUTORS, host_sandbox, remote_executor, selects_remote_executor
from reef.execution.sandbox.process import LocalExecutor, ProgramExecutor, SandboxUnavailableError
from reef.harness.adapters import get_adapter
from reef.harness.runs.vendor_install import AdapterProgram
from reef.train.harness_backend.contract import AgentExecution

logger = logging.getLogger(__name__)

#: The adapter a method's agent runs on when ``harness.agent.adapter`` names none.
DEFAULT_ADAPTER = "pi"
#: How long one agent run may take when ``harness.agent.timeout-s`` says nothing.
DEFAULT_TIMEOUT_S = 1800.0
#: The keys of ``harness.agent``. The agent's sandbox and its options are in ``sandbox.harness-agent``.
AGENT_KEYS = frozenset({"adapter", "binary", "timeout_s"})


@dataclass(frozen=True)
class AgentSettings:
    """``harness.agent``, read: which coding agent a method runs, where, and for how long.

    Values: ``adapter`` names the agent's harness adapter. ``executor`` is
    the agent's isolation, not yet bound to the adapter's program.
    ``timeout_s`` > 0 bounds one run. ``binary`` is the agent's binary,
    ``None`` for the adapter's pinned install.
    Purpose: ``agent_settings`` reads it from the deployment, and the harness
    training component binds it for each scenario.
    """

    adapter: str
    executor: ProgramExecutor
    timeout_s: float
    binary: str | None = None

    def __post_init__(self) -> None:
        if self.timeout_s <= 0:
            raise ValueError("harness.agent.timeout-s must be positive")

    def bind(self) -> AgentExecution:
        """The agent's execution: the executor bound to the adapter's program and preflighted. The binary is
        resolved, and installed when it is missing, on the Reef host, or named in a cloud sandbox's image."""
        descriptor = get_adapter(self.adapter)
        executor, binary = self.executor.for_program(AdapterProgram(descriptor), binary=self.binary)
        executor.preflight()
        return AgentExecution(descriptor, executor, binary, self.timeout_s)


def agent_program(section: object) -> tuple[str, str | None, float]:
    """The adapter, the binary (None for the pinned one) and the time limit in seconds that ``section``
    (``harness.agent``) names, with the defaults of the omitted keys.

    A key takes hyphens or underscores. Raise ``ValueError`` for a bad value, a key outside ``AGENT_KEYS``, and a key
    in both spellings. It builds no sandbox and does not look for the binary.
    """
    values = folded_keys(section, setting="harness.agent")
    unknown = sorted(set(values) - AGENT_KEYS)
    if unknown:
        raise ValueError(
            f"harness.agent takes adapter, binary and timeout-s, not {', '.join(unknown).replace('_', '-')}: the "
            "agent's sandbox and its options are in sandbox.harness-agent"
        )
    adapter = values.get("adapter", DEFAULT_ADAPTER)
    binary = values.get("binary")
    if not isinstance(adapter, str) or not adapter.strip():
        raise ValueError("harness.agent.adapter must name an adapter")
    if binary is not None and (not isinstance(binary, str) or not binary.strip()):
        raise ValueError("harness.agent.binary must be the path of the agent's binary when it is set")
    timeout_s = values.get("timeout_s", DEFAULT_TIMEOUT_S)
    if isinstance(timeout_s, bool) or not isinstance(timeout_s, (int, float)) or timeout_s <= 0:
        raise ValueError("harness.agent.timeout-s must be a positive number")
    return adapter, binary, float(timeout_s)


def agent_settings(
    section: Any, sandbox: Mapping[str, Any] | None, environ: Mapping[str, str], *, state_dir: Path
) -> AgentSettings | None:
    """``harness.agent`` as the agent's adapter, binary and time limit, and ``sandbox`` (``sandbox.harness-agent``)
    as its isolation; ``None`` runs no agent.

    ``adapter`` (default ``pi``) is any adapter that takes a text prompt, and ``binary`` names its binary in place of
    the pinned install. ``sandbox.provider`` chooses the isolation:

    - ``host`` jails the agent in the host's sandbox (``host_sandbox``): bubblewrap on Linux, which gives it the
      internet but no host port but the gateway's, and Seatbelt on macOS, where the host's LAN addresses stay
      reachable. It refuses to start where the host has no sandbox.
    - A cloud sandbox (``e2b``, ``modal``, ``boxd``, or the ``package.module:ClassName`` reference of another
      ``RemoteExecutor`` subclass, with that provider's options beside ``provider``; its image is the adapter's
      pinned binary, built on first use, unless an option names one) runs it where it reaches the gateway through a
      tunnel and nothing else of the host. It carries the deployment that ``state_dir`` names, so a later start
      stops the sandboxes that a stopped run left.
    - ``none`` runs it unisolated with the Reef server's privileges, and must be chosen.

    Without ``sandbox`` or its ``provider``, the agent runs in the host's sandbox where the host has one, and is off
    where it has none. No ``section`` runs no agent. Raise ValueError for a section that ``agent_program`` refuses, for
    a bad ``sandbox``, for options without a cloud provider, and for ``egress_hosts`` or ``limits`` with a cloud provider
    that does not implement them.
    """
    if section is None:
        return None
    adapter, binary, timeout_s = agent_program(section)
    if sandbox is not None and not isinstance(sandbox, Mapping):
        raise ValueError("sandbox.harness-agent must be a mapping")
    options = {key: value for key, value in (sandbox or {}).items() if key != "provider"}
    provider = str((sandbox or {}).get("provider") or "").strip()
    if selects_remote_executor(provider):
        try:
            remote = remote_executor(provider, options, environ, timeout_s=timeout_s, owner_anchor=state_dir)
            refused = [
                key for key in ("egress_hosts", "limits") if options.get(key) and key not in remote.provider_options
            ]
            if refused:
                raise ValueError(
                    f"sandbox.harness-agent.provider {provider} does not implement {' or '.join(refused)}"
                )
            remote.preflight()
        except SandboxUnavailableError as exc:
            raise ValueError(f"sandbox.harness-agent.provider is {provider}, but {exc}") from exc
        return AgentSettings(adapter, remote, timeout_s, binary)
    if options:
        raise ValueError(f"sandbox.harness-agent takes options only with a cloud provider, not {sorted(options)}")
    if provider == "none":
        logger.warning(
            "sandbox.harness-agent.provider is none: the agent runs with the Reef server's own privileges and full "
            "network access, fed text from clients; use it only where you trust every client"
        )
        return AgentSettings(adapter, LocalExecutor(), timeout_s, binary)
    if provider not in ("", "host"):
        choices = ", ".join(f"'{name}'" for name in ("host", "none", *sorted(REMOTE_EXECUTORS)))
        raise ValueError(f"sandbox.harness-agent.provider must be one of {choices}, or 'package.module:ClassName'")
    executor = host_sandbox()(network="isolated")
    try:
        executor.preflight()
    except SandboxUnavailableError as exc:
        if provider:
            raise ValueError(f"sandbox.harness-agent.provider is host, but {exc}") from exc
        logger.warning(
            "the agent is off: %s. Set sandbox.harness-agent.provider: none to run the agent without isolation", exc
        )
        return None
    return AgentSettings(adapter, executor, timeout_s, binary)


__all__ = ["AGENT_KEYS", "DEFAULT_ADAPTER", "AgentSettings", "agent_program", "agent_settings"]
