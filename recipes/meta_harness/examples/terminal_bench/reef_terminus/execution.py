"""Where a terminus task may run.

One extension can define an Agent subclass of Harbor's Terminus2, which runs
as Python in the outer runner. Execution requires Reef's sandbox around the
runner and a remote Harbor environment for the terminal task
(``REMOTE_TASK_ENVIRONMENTS``): the task container alone does not isolate
evolved Python in the outer runner.
"""

from __future__ import annotations

from collections.abc import Mapping

from reef_terminus.tree import ENVIRONMENT_ENV, TerminusTreeError, extension_source

from reef.execution.sandbox.process import ProgramExecutor, ProgramLaunchError, SandboxExecutor
from reef.execution.sandbox.remote import REMOTE_TASK_ENVIRONMENTS
from reef.harness.adapters.descriptor import ExecutionValidator


class TerminusExecutionValidator(ExecutionValidator):
    def __call__(self, files: Mapping[str, str], executor: ProgramExecutor) -> None:
        """Refuse unisolated Python and local Docker nested in Reef's jail."""
        try:
            extension = extension_source(files)
        except TerminusTreeError as exc:
            raise ProgramLaunchError(str(exc)) from exc
        remote = " or ".join(sorted(REMOTE_TASK_ENVIRONMENTS))
        if isinstance(executor, SandboxExecutor):
            environment = executor.env.get(ENVIRONMENT_ENV, "")
            credentials = REMOTE_TASK_ENVIRONMENTS.get(environment)
            if credentials is None:
                raise ProgramLaunchError(
                    "terminus Docker cannot run under sandbox.harness-runs.provider: host; set "
                    f"REEF_TERMINUS_ENVIRONMENT to a remote task environment ({remote}) and include it in "
                    "sandbox.harness-runs.env_from"
                )
            if not executor.egress_hosts or not all(executor.env.get(name) for name in credentials):
                raise ProgramLaunchError(
                    f"sandboxed terminus on {environment} requires egress_hosts and "
                    f"{', '.join(credentials)} in sandbox.harness-runs.env_from"
                )
        elif extension is not None:
            raise ProgramLaunchError(
                f"terminus extension requires sandbox.harness-runs.provider: host with remote tasks ({remote})"
            )
