"""Modal sandbox creation errors for Reef trials. Harbor loads this adapter for Modal environments.

Trial configs name its class ``reef.execution.sandbox.modal.trial:ModalTrialEnvironment``. This module imports Modal's
SDK (``reef-infra[modal]``).
"""

from __future__ import annotations

from typing import Any, override

from harbor.environments.modal import ModalEnvironment, ModalOptions
from harbor.models.task.config import NetworkMode, NetworkPolicy
from modal import Sandbox
from modal.exception import InvalidError, ResourceExhaustedError

from reef.execution.sandbox.process import SandboxCapacityError, SandboxRequestError


class TrialOptions(ModalOptions):
    """Reef's installed agent can require an offline phase outside the task's declared phases."""

    offline_agent: bool = False


class ModalTrialEnvironment(ModalEnvironment):
    """A Harbor Modal environment that distinguishes temporary capacity shortages from rejected sandbox requests.

    Trials record the exception type. Only errors during creation carry the special meaning for the rollout queue.
    """

    options_model = TrialOptions

    def __init__(self, *args: Any, offline_agent: bool = False, **kwargs: Any) -> None:
        # Harbor chooses Modal's network API at construction. Advertise the extra transition without
        # changing the actual policies that Harbor applies to setup or to a separate verifier.
        if offline_agent:
            phases = kwargs.get("phase_network_policies") or ()
            kwargs["phase_network_policies"] = [*phases, NetworkPolicy(network_mode=NetworkMode.NO_NETWORK)]
        super().__init__(*args, **kwargs)
        if self.extra_docker_compose_paths and not self._vm_runtime_enabled:
            raise ValueError("Harbor application services require Modal VM network isolation")

    @override
    async def _create_sandbox(
        self,
        *,
        entrypoint: list[str] | None = None,
        experimental_options: dict[str, Any] | None = None,
    ) -> Sandbox:
        try:
            return await super()._create_sandbox(entrypoint=entrypoint, experimental_options=experimental_options)
        except ResourceExhaustedError as exc:
            raise SandboxCapacityError(f"Modal has no resources for the sandbox now: {exc}") from exc
        except InvalidError as exc:
            raise SandboxRequestError(f"Modal refused the sandbox's request: {exc}") from exc


__all__ = ["ModalTrialEnvironment"]
