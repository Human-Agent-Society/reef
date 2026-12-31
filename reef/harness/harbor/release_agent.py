"""Run an approved local project through Harbor's installed ACP agent, without a git fetch or public network."""

from __future__ import annotations

import asyncio
import shlex
import shutil
from pathlib import Path, PurePosixPath
from typing import Any, override
from urllib.parse import urlsplit

from harbor.agents.installed.acp import AcpAgent, DistributionKind
from harbor.environments.base import BaseEnvironment
from harbor.models.agent.acp_source import AcpAgentSource, AcpSourceManifest
from harbor.models.agent.context import AgentContext
from harbor.models.task.config import NetworkMode, NetworkPolicy

from reef.artifact.files import directory_checksum
from reef.harness.harbor.agent import BridgedAgent
from reef.harness.harbor.deps import DEP_PATH
from reef.harness.harbor.releases import catalog, release_root
from reef.harness.harbor.uv_runtime import UV_VERSION, uv_archive, uv_build_name, uv_cache_directory


class ReleaseAgent(AcpAgent, BridgedAgent):
    """Harbor's ACP client with a local, verified checkout and an offline installer.

    Values: scope and release identify the deployment copy. The evaluated model and the loopback URL
    belong to this trial. Harbor gets no provider credentials.
    Purpose: let Harbor own ACP initialization, sessions, events and trajectory conversion.
    """

    def __init__(self, *, scope: str, release: str, evaluated_model: str, capture_url: str, **kwargs: Any):
        url = urlsplit(capture_url)
        if not url.port or capture_url != f"http://127.0.0.1:{url.port}":
            raise ValueError("an ACP release requires the local capture proxy")
        self.bridge_port = url.port
        self.scope = scope
        self.release = release
        self.evaluated_model = evaluated_model
        # Harbor requires a source URI even for a local checkout. This reserved domain is never contacted.
        source = AcpAgentSource(repo_url="https://reef.invalid/local-release", ref=release)
        super().__init__(source=source, permission_mode="deny", **kwargs)

    @override
    async def _fetch_source(self, source: AcpAgentSource, checkout_dir: Path) -> str:
        """Stage only the authorized copy. Check the staged bytes before Harbor reads its manifest."""
        root = release_root(self.scope, self.release)
        await asyncio.to_thread(shutil.copytree, root, checkout_dir, dirs_exist_ok=True, symlinks=True)
        if directory_checksum(checkout_dir) != self.release:
            raise ValueError("Harbor release changed during staging")
        return self.release

    @override
    def _source_provenance(self) -> dict[str, Any]:
        """Record a release digest rather than claiming a git revision."""
        return {"release": self.release, "manifest_sha256": self._computed_manifest_sha256}

    @override
    def _build_source_launcher_script(self, manifest: AcpSourceManifest, remote_project: PurePosixPath) -> str:
        """Give the project the same OpenAI-compatible binding as a Python tree."""
        script = super()._build_source_launcher_script(manifest, remote_project)
        if "set -eu\n" not in script:
            raise ValueError("unsupported Harbor ACP launcher")
        binding = (
            f"export OPENAI_BASE_URL=http://127.0.0.1:{self.bridge_port}/v1 OPENAI_API_KEY=reef "
            f"OPENAI_MODEL={shlex.quote(self.evaluated_model)}\n"
        )
        if self.deps:
            binding += DEP_PATH + "\n"
        return script.replace("set -eu\n", "set -eu\n" + binding, 1)

    @staticmethod
    async def require_offline(environment: BaseEnvironment) -> None:
        """A service project already has an internal network. Isolate standalone code before it runs."""
        if not environment.extra_docker_compose_paths:
            await environment.set_network_policy(NetworkPolicy(network_mode=NetworkMode.NO_NETWORK))

    @override
    async def install(self, environment: BaseEnvironment) -> None:
        """Supply Reef's checked uv archive and deployment-provided runner wheels to the sandbox."""
        await self.require_offline(environment)
        machine = await environment.exec(command="uname -m")
        name = uv_build_name(UV_VERSION, machine.stdout or "")
        archive = await asyncio.to_thread(uv_archive, name, uv_cache_directory())
        await environment.upload_file(archive, "/installed-agent/uv.tar.gz")
        await environment.upload_dir(catalog() / "runner", "/installed-agent/wheels")
        await super().install(environment)

    @override
    def _build_dependencies_command(self, kind: DistributionKind) -> str:
        """Provision the ACP runner from local wheels. Harbor then syncs the project's frozen lock."""
        return f"""set -eu
cd /installed-agent
tar xzf uv.tar.gz --strip-components=1
export UV_OFFLINE=1 UV_PYTHON_DOWNLOADS=never
./uv venv --python 3.12 {self._RUNNER_VENV_PATH}
./uv pip install --python {self._RUNNER_VENV_PATH}/bin/python --no-index --find-links wheels agent-client-protocol==0.12.1
cat > {self._RUNNER_VENV_PATH}/bin/uv <<'RUN'
#!/bin/sh
export UV_FIND_LINKS=/installed-agent/wheels UV_PYTHON_DOWNLOADS=never
exec /installed-agent/uv --offline "$@"
RUN
chmod 755 {self._RUNNER_VENV_PATH}/bin/uv
"""

    @override
    async def run(self, instruction: str, environment: BaseEnvironment, context: AgentContext) -> None:
        """Keep the Reef model bridge alive for the ACP session only."""
        await self.require_offline(environment)
        async with self.bridged(environment):
            await super().run(instruction, environment, context)
