"""Test doubles for the generator: a Harbor task document and a service in memory. Also the state of a task
generator in a SQLite scenario storage."""

from __future__ import annotations

import base64
import gzip
import io
import json
import shutil
import tarfile
from collections.abc import Mapping, Sequence
from pathlib import Path

from reef.core.tasks.harbor import (
    HarborTask,
    HarborTaskConflictError,
    HarborTaskError,
    read_harbor_task,
    write_harbor_task,
)
from reef.protocol.samples.generator import DesignerRequest, OracleResult, RolloutTurn, TaskRollout
from reef.samples.generated_tasks.settings import StoredGeneratorState
from reef.samples.generated_tasks.training import TASK_STORE_NAME
from reef.samples.generator.client import (
    DuplicateTaskError,
    Generator,
    GeneratorError,
    ProposedTask,
    TaskNameConflictError,
    WrittenTask,
)
from reef.samples.generator.harbor import content_hash
from reef.storage.sql.scenario.sqlite import SQLiteScenarioStorage

DOCUMENT = {
    "instruction": (
        "A service on this machine writes the port it listens on under /var/run. Find that file and write the "
        "port number, and nothing else, to /workspace/port.txt."
    ),
    "environment": {
        "Dockerfile": "FROM python:3.12-slim\nRUN apt-get update && apt-get install -y tmux && echo 8471 > /var/run/app.port\nWORKDIR /workspace\n"
    },
    "tests": {
        "test.sh": '#!/bin/sh\nmkdir -p /logs/verifier\ntest "$(cat /workspace/port.txt)" = 8471 && echo 1 > /logs/verifier/reward.txt || echo 0 > /logs/verifier/reward.txt\n'
    },
    "solution": {"solve.sh": "#!/bin/sh\ncat /var/run/app.port > /workspace/port.txt\n"},
    "hint": "Look under /var/run for what the service left behind.",
}


def task_for(name: str, record_id: str, port: int, *, skill: str | None = None, hint: bool = True) -> HarborTask:
    """A valid Harbor task; ``port`` makes its content, and so its digest, distinct."""
    document = json.loads(json.dumps(DOCUMENT).replace("8471", str(port)))
    solution = dict(document["solution"])
    if hint:
        solution["hint.txt"] = document["hint"] + "\n"
    parts = name.split("-")
    metadata: dict[str, object] = (
        {"generation": int(parts[1]), "index": int(parts[2]), "step": 0}
        if len(parts) >= 3 and parts[1].isdigit() and parts[2].isdigit()
        else {}
    )
    if skill is not None:
        metadata["skill"] = skill
    files = {"instruction.md": document["instruction"] + "\n"}
    for directory, tree in (
        ("tests", document["tests"]),
        ("environment", document["environment"]),
        ("solution", solution),
    ):
        files.update({f"{directory}/{path}": text for path, text in tree.items()})
    return HarborTask(
        name=name,
        files=files,
        metadata=metadata,
        source_agent_record_ids=(record_id,),
    )


def staged_digest(path: Path) -> str | None:
    """The digest of a staged task, None for a copy that cannot be read, as the service treats one."""
    try:
        return read_harbor_task(path).digest
    except HarborTaskError:
        return None


def rollout_reward(rewards: float | Sequence[float], index: int) -> float:
    """The reward of a task's rollout ``index``: one reward for every rollout, or the rewards in turn."""
    if isinstance(rewards, (int, float)):
        return float(rewards)
    return float(rewards[index % len(rewards)])


def rollout_turn(model: str | None, rollout: int, artifact_id: str | None = None) -> RolloutTurn:
    """One answered model call of a rollout, with the training block the service returns; it names the artifact
    ``artifact_id`` that answered, when one is given."""
    training: dict[str, object] = {
        "tokens": [1, 2, 3, rollout],
        "loss_mask": [1, 1],
        "rollout_log_probs": [-0.1, -0.2],
    }
    if artifact_id is not None:
        training["artifact_id"] = artifact_id
    return RolloutTurn(
        request={"model": model or "served", "messages": [{"role": "user", "content": f"solve {rollout}"}]},
        response={"choices": [{"message": {"role": "assistant", "content": "done"}}], "training": training},
    )


class StandInGenerator(Generator):
    """A generator in memory: scripted refusals, checks and rewards; tasks written under a root."""

    def __init__(
        self,
        root: Path,
        *,
        refusals: Mapping[int, str] | None = None,
        same_port: bool = False,
        is_solvable: bool = True,
        rewards: Mapping[str, float | Sequence[float]] | None = None,
        rollout_error: str = "",
        fail_after: int | None = None,
        taken: Sequence[str] = (),
        check_fail_after: int | None = None,
    ) -> None:
        self.root = root
        self.refusals = dict(refusals or {})
        self.same_port = same_port
        # Names no write ever takes, the way a directory that is no task of reef's holds one.
        self.taken = set(taken)
        self.is_solvable = is_solvable
        self.rewards = dict(rewards or {"plain": 0.25, "hint": 0.75})
        self.rollout_error = rollout_error
        #: The artifact that answers each rollout call; None names none.
        self.artifact_id: str | None = None
        self.fail_after = fail_after
        self.check_fail_after = check_fail_after
        self.proposals: list[dict[str, object]] = []
        self.writes: list[str] = []
        self.checks: list[Path] = []
        self.rollout_requests: list[dict[str, object]] = []
        self.reports: list[dict[str, object]] = []
        self.deleted: list[str] = []
        self.rollouts = 0
        self.task_rollouts: dict[str, int] = {}

    async def propose(
        self, request: DesignerRequest, *, scenario, generation, index, tags, model=None
    ) -> ProposedTask:
        self.proposals.append(
            {
                "request": request,
                "scenario": scenario,
                "generation": generation,
                "index": index,
                "tags": dict(tags),
                "model": model,
            }
        )
        if self.fail_after is not None and len(self.proposals) > self.fail_after:
            raise GeneratorError("the generator went away")
        record_id = f"designer-{len(self.proposals)}"
        if index in self.refusals:
            return ProposedTask(record_id=record_id, task=None, refusal=self.refusals[index])
        name = f"harbor-{generation:05d}-{index:03d}" + (f"-{request.skill}" if request.skill else "")
        port = 8471 if self.same_port else 8471 + len(self.proposals)
        return ProposedTask(record_id=record_id, task=task_for(name, record_id, port, skill=request.skill), refusal="")

    async def report_proposal(self, record_id, *, scenario, score, metadata) -> str:
        self.reports.append({"record_id": record_id, "scenario": scenario, "score": score, "metadata": dict(metadata)})
        return f"report-{len(self.reports)}"

    async def write_task(self, task: HarborTask) -> WrittenTask:
        self.writes.append(task.name)
        staged = self.root / task.name
        if (staged / "task.toml").is_file() and staged_digest(staged) == task.digest:
            return WrittenTask(path=staged, name=task.name, digest=task.digest, created=False)
        known = (
            {
                content_hash(read_harbor_task(entry))
                for entry in self.root.iterdir()
                if entry.is_dir() and (entry / "task.toml").is_file()
            }
            if self.root.is_dir()
            else set()
        )
        if content_hash(task) in known:
            raise DuplicateTaskError("duplicate of a task already under the root")
        if task.name in self.taken:
            raise TaskNameConflictError(f"a different task holds the name {task.name}: it is not a task reef wrote")
        try:
            path = write_harbor_task(task, self.root)
        except HarborTaskConflictError as exc:
            raise TaskNameConflictError(f"a different task holds the name {task.name}: {exc}") from exc
        return WrittenTask(path=path, name=task.name, digest=task.digest)

    async def delete_task(self, name: str) -> None:
        self.deleted.append(name)
        shutil.rmtree(self.root / name, ignore_errors=True)

    async def check(self, task_path: Path) -> OracleResult:
        self.checks.append(task_path)
        if self.check_fail_after is not None and len(self.checks) > self.check_fail_after:
            raise GeneratorError("job 7 failed: OracleUnavailableError: the harbor command line is not installed")
        if self.is_solvable:
            return OracleResult(is_solvable=True, reason="", oracle_reward=1.0, nop_reward=0.0)
        return OracleResult(is_solvable=False, reason="the oracle scored 0", oracle_reward=0.0)

    async def run_rollouts(self, task_path, *, scenario, arm, count, extra_instruction_files, tags, model=None):
        self.rollout_requests.append(
            {
                "task": task_path.name,
                "arm": arm,
                "count": count,
                "extra": tuple(extra_instruction_files),
                "tags": dict(tags),
                "model": model,
            }
        )
        rows = []
        for _ in range(count):
            self.rollouts += 1
            index = self.task_rollouts.get(task_path.name, 0)
            self.task_rollouts[task_path.name] = index + 1
            reward = None if self.rollout_error else rollout_reward(self.rewards[arm], index)
            rows.append(
                TaskRollout(
                    task_path=task_path,
                    name=task_path.name,
                    rollout_id=f"rollout-{self.rollouts}",
                    reward=reward,
                    rewards={} if reward is None else {"reward": reward},
                    error=self.rollout_error,
                    receipts=(),
                    failed_calls=0,
                    report_agent_record_ids=(),
                    trial_uri=None,
                    turns=() if self.rollout_error else (rollout_turn(model, self.rollouts, self.artifact_id),),
                )
            )
        return tuple(rows)


def generator_state(directory: Path, scenario: str = "tasks") -> StoredGeneratorState:
    """The generator state of ``scenario`` in a SQLite scenario storage under ``directory``.

    Each call opens the storage again, so a second call reads what the first one wrote, as a restart does.
    """
    session = SQLiteScenarioStorage(directory).open(scenario)
    return StoredGeneratorState(session.tasks.open(TASK_STORE_NAME))


def packed(root: Path, *names: str, port: int = 9000, mtime: int = 0, **files: str) -> str:
    """The base64 tar.gz of one Harbor task for each name, packed at ``mtime``; ``files`` maps a path of the archive to
    more text."""
    buffer = io.BytesIO()
    with (
        gzip.GzipFile(fileobj=buffer, mode="wb", mtime=mtime) as unpacked,
        tarfile.open(fileobj=unpacked, mode="w") as tar,
    ):

        def stamped(info: tarfile.TarInfo) -> tarfile.TarInfo:
            info.mtime = mtime
            return info

        for name in names:
            tar.add(write_harbor_task(task_for(name, "record-1", port), root / str(port)), name, filter=stamped)
        for path, text in files.items():
            info = tarfile.TarInfo(path)
            info.size = len(text)
            tar.addfile(info, io.BytesIO(text.encode()))
    return base64.b64encode(buffer.getvalue()).decode()
