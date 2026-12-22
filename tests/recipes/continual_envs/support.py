"""Records of live traffic and a generation service in memory, for the tests of the continual-environments recipe."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path

from tests.support.task_service_stubs import task_for

from recipes.beta.continual_envs.generation_service import (
    GenerationRefusedError,
    GenerationRun,
    GenerationService,
    PublishedTask,
)
from reef.core.tasks.harbor import write_harbor_task
from reef.protocol.base import JsonValue
from reef.protocol.records import AgentRecord, RequestType

SCENARIO = "traffic"


def call(record_id: str, messages: list[dict[str, str]]) -> AgentRecord:
    """An inference record of a chat call with ``messages``, as Reef stores it."""
    return AgentRecord.create(
        scenario=SCENARIO,
        request_type=RequestType.INFERENCE,
        agent_record_id=record_id,
        payload={
            "model": "policy",
            "messages": messages,
            "metadata": {"tags": {"source": "traffic"}},
            "artifact_id": "artifact-1",
            "response": {"choices": [{"message": {"role": "assistant", "content": f"reply of {record_id}"}}]},
        },
    )


def report(record_id: str, references: tuple[str, ...], score: float | None) -> AgentRecord:
    """A report of a session: the judge's score and feedback, and metadata that must not reach the generation run."""
    payload: dict[str, object] = {"feedback": "the agent stopped early", "metadata": {"verifier": "hidden"}}
    if score is not None:
        payload["score"] = score
    return AgentRecord.create(
        scenario=SCENARIO,
        request_type=RequestType.REPORT,
        agent_record_id=record_id,
        payload=payload,
        references=references,
    )


def session(name: str, score: float | None, turns: int = 2) -> tuple[AgentRecord, ...]:
    """The records of one session as a round carries them: its calls, then its report on the last call."""
    calls = tuple(
        call(f"{name}-call-{turn}", [{"role": "user", "content": f"task {name}"}] * (turn + 1))
        for turn in range(turns)
    )
    return (*calls, report(f"{name}-report", (calls[-1].agent_record_id,), score))


class MemoryGenerationService(GenerationService):
    """A generation service that keeps its runs in memory.

    Each started run ends after ``polls_to_end`` reads and publishes one task for each record folder of
    its source, whose source record is that folder. With ``publish_per_read``, a running run publishes so many more
    of its tasks at each read, else all of them at once. ``end_state`` is the state that a run ends in; a run that
    ended keeps its end state. A run's progress is its reads, or always the same with ``stalled``. A start with a
    request ID that an earlier start had gives the run of that start (``receipts``), as the Platform does, and is
    refused (409) when its body differs. Each task
    is the build item of its name, and its receipt has the digest ``"a" * 64``.
    """

    def __init__(
        self,
        *,
        polls_to_end: int = 1,
        end_state: str = "finished",
        publish_per_read: int | None = None,
        stalled: bool = False,
    ) -> None:
        self.polls_to_end = polls_to_end
        self.end_state = end_state
        self.publish_per_read = publish_per_read
        self.stalled = stalled
        self.started: list[dict[str, JsonValue]] = []
        self.cancelled: list[str] = []
        self.receipts: dict[str, str] = {}
        self.tasks: dict[str, tuple[str, ...]] = {}
        self.sources: dict[str, str] = {}
        self.reads: dict[str, int] = {}
        self.ended: dict[str, str] = {}

    async def start(
        self,
        *,
        request_id: str,
        spec: str,
        generator: str,
        sources: Sequence[Mapping[str, JsonValue]],
        params: Mapping[str, JsonValue],
        targets: Mapping[str, JsonValue],
    ) -> GenerationRun:
        if request_id in self.receipts:
            run_id = self.receipts[request_id]
            (first,) = [started for started in self.started if started["request_id"] == request_id]
            if (first["spec"], first["generator"], first["sources"], first["params"]) != (
                spec,
                generator,
                [dict(source) for source in sources],
                dict(params),
            ):
                raise GenerationRefusedError("POST", "/runs", 409, "the request ID has another body")
            return GenerationRun(run_id, self.ended.get(run_id, "queued"), "", 100.0)
        run_id = f"run-{len(self.started) + 1}"
        self.receipts[request_id] = run_id
        self.started.append(
            {
                "request_id": request_id,
                "spec": spec,
                "generator": generator,
                "sources": [dict(s) for s in sources],
                "params": dict(params),
            }
        )
        (source,) = sources
        files = source["files"]
        folders = sorted({path.split("/", 1)[0] for path in files}) if isinstance(files, dict) else []
        self.tasks[run_id] = tuple(f"fail-{len(self.sources) + index:012x}__task" for index in range(len(folders)))
        self.sources.update(zip(self.tasks[run_id], folders, strict=True))
        self.reads[run_id] = 0
        return GenerationRun(run_id, "queued", "", 100.0)

    async def run(self, run_id: str) -> GenerationRun:
        self.reads[run_id] += 1
        if run_id not in self.ended and self.reads[run_id] >= self.polls_to_end:
            self.ended[run_id] = self.end_state
        state = self.ended.get(run_id, "running")
        progress = "same" if self.stalled else str(self.reads[run_id])
        return GenerationRun(run_id, state, "a stage failed" if state == "failed" else "", 100.0, progress)

    async def cancel(self, run_id: str) -> None:
        self.cancelled.append(run_id)
        self.ended[run_id] = "cancelled"

    async def published_tasks(self, run_id: str, stage: str) -> tuple[PublishedTask, ...]:
        names = self.tasks[run_id]
        if self.publish_per_read is not None and run_id not in self.ended:
            names = names[: self.publish_per_read * self.reads[run_id]]
        return tuple(PublishedTask(run_id, stage, name, name, "a" * 64) for name in names)

    async def download_task(self, published: PublishedTask, directory: Path) -> Path:
        name = published.name
        task = task_for(name, self.sources[name], 9000 + len(name))
        return write_harbor_task(task, directory)
