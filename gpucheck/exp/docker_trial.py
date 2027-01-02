"""Pod only: a Harbor task environment in a directory of this host, because a Runpod pod has no Docker.

It stands in for reef/execution/sandbox/docker_trial.py. Container paths map to a directory of the trial. It isolates
nothing: the experiment's agent and verifier are its own code.
"""

import asyncio
import os
import shutil
import tempfile
from pathlib import Path

from harbor.environments.base import BaseEnvironment, ExecResult
from harbor.environments.capabilities import EnvironmentCapabilities, EnvironmentResourceCapabilities


class DockerTrialEnvironment(BaseEnvironment):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.root = Path(tempfile.mkdtemp(prefix="trial-"))

    @staticmethod
    def type():
        return "docker"

    @classmethod
    def preflight(cls, kwargs=None):
        return None

    @classmethod
    def resource_capabilities(cls):
        return EnvironmentResourceCapabilities(cpu_limit=True, memory_limit=True, fractional_cpus=True)

    @property
    def capabilities(self):
        return EnvironmentCapabilities()

    def _validate_definition(self):
        return None

    def local(self, path):
        return self.root / str(path).lstrip("/")

    async def start(self, force_build):
        for name in ("logs/agent", "logs/verifier", "logs/artifacts", "tests", "workspace"):
            (self.root / name).mkdir(parents=True, exist_ok=True)

    async def stop(self, delete):
        shutil.rmtree(self.root, ignore_errors=True)

    async def upload_file(self, source_path, target_path):
        target = self.local(target_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(source_path, target)

    async def upload_dir(self, source_dir, target_dir):
        shutil.copytree(source_dir, self.local(target_dir), dirs_exist_ok=True)

    async def download_file(self, source_path, target_path):
        Path(target_path).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(self.local(source_path), target_path)

    async def download_dir(self, source_dir, target_dir):
        shutil.copytree(self.local(source_dir), target_dir, dirs_exist_ok=True)

    async def exec(self, command, cwd=None, env=None, timeout_sec=None, user=None):
        for name in ("/logs", "/tests", "/workspace"):
            command = command.replace(name, str(self.root) + name)
        process = await asyncio.create_subprocess_exec(
            "bash", "-c", command, cwd=self.root, env={**os.environ, **(env or {}), "ROOT": str(self.root)},
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
        )
        out, err = await asyncio.wait_for(process.communicate(), timeout_sec)
        return ExecResult(stdout=out.decode(), stderr=err.decode(), return_code=process.returncode)
