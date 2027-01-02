"""Session state kept across turns by the resident native harness."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from reef.harness.runners.native import SESSION_VERSION, TOOL_OUTPUT_DIR, Session, _Loop
from reef.harness.runners.native.enforce import Enforcer
from reef.harness.runners.native.graph import Run
from reef.harness.runners.native.host import NativeHost
from reef.harness.runners.native.serve_types import ServeSession
from reef.harness.runs.model_binding import ModelBinding


class TurnHost(ABC):
    """The active harness and the server's opportunity to change it between model steps."""

    @property
    @abstractmethod
    def host(self) -> NativeHost: ...

    @abstractmethod
    def between_steps(self, run: Run) -> None: ...


class ServeLoop(_Loop):
    """One session's loop in the serve form: a queued mount lands and the wall clock is checked before each step."""

    def __init__(
        self,
        server: TurnHost,
        session: Session,
        root: Path,
        session_dir: Path,
        header: Mapping[str, Any],
        enforcer: Enforcer,
    ) -> None:
        super().__init__(session, root, session_dir, header, enforcer=enforcer)
        self.server = server

    def before_step(self, run: Run) -> None:
        self.server.between_steps(run)


@dataclass
class Conversation:
    """The stable session identity and history. The first turn creates the loop and run together."""

    id: str
    dir: Path
    loop: ServeLoop | None = None
    run: Run | None = None

    def begin(
        self,
        prompt: str,
        workdir: Path,
        session: ServeSession,
        *,
        native: Path,
        binding: ModelBinding,
        artifact_id: str | None,
        enforcer: Enforcer,
        server: TurnHost,
    ) -> Run:
        """Keep the transcript and refresh host, output paths and step counters for this turn."""
        host = server.host
        loop, run = self.loop, self.run
        if loop is None or run is None:
            header = {
                "version": SESSION_VERSION,
                "model": binding.model,
                "base_url": binding.base_url,
                "cwd": str(workdir),
                "enforcement": enforcer.mode,
                "mode": "serve",
                "session": self.id,
                "artifact_id": artifact_id,
            }
            loop = ServeLoop(server, session, native, self.dir, header, enforcer)
            run = Run(loop, prompt, binding, host, workdir, session=session)
            tools, hooks, module = run.tools, run.hooks, host.loop
            session.write(
                "session",
                {
                    **header,
                    "task": prompt,
                    "agent": "root",
                    "turn": 1,
                    "tools": sorted(tools),
                    "capabilities": {name: list(tools[name].capabilities) for name in sorted(tools)},
                    "hooks": {hook.name: event for event, listeners in hooks.items() for hook in listeners},
                    "graph": host.graph("main").source,
                    "loop": None if module is None else module.name,
                    "agents": sorted(host.agents),
                },
            )
            self.loop, self.run = loop, run
        else:
            loop.session = session
            run.session = session
            # A mount between turns built a new host; the held run reads it from this turn on.
            run.host = host
            run.turn += 1
            run.prompt = prompt
            run.answer = ""
            run.workdir = workdir
            run.messages.append({"role": "user", "content": prompt})
            run.step, run.tool_calls, run.tool_errors, run.step_open, run.last = 0, 0, 0, False, {}
        # Steps restart at 1 each turn, so each turn gets its own directory for complete tool outputs.
        loop.TOOL_OUTPUT_DIR = f"{TOOL_OUTPUT_DIR}/t{run.turn}"
        session.write("turn/start", {"turn": run.turn, "prompt": prompt, "cwd": str(workdir)})
        return run
