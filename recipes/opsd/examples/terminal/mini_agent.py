"""mini-swe-agent as a Harbor agent that runs outside the task container.

Harbor's own integration of mini-swe-agent installs the package inside every task container at the start of every
trial. With many trials at once those downloads fail often. Here the package runs in the process that runs the
trial, and only the commands go into the task container:

- the agent loop, the prompts and the templates are the package's own ``DefaultAgent``, ``LitellmModel`` and
  ``config/mini.yaml``, unchanged;
- ``HarborEnv.execute`` sends each command into the task container through Harbor (``bash -c``, stdout and stderr
  merged, the package's limit of 30 s for a command), and returns the result in the format of the package's own
  environments;
- the model is reached through LiteLLM at ``api_base``, which ``run.py`` binds to Reef's capture proxy.

The keyword arguments of the agent (``AgentConfig.kwargs``): ``api_base``, ``api_key``, ``command_timeout``
(default: the package's 30), ``step_limit`` (default: mini.yaml's, 0 for none) and ``model_kwargs`` (more LiteLLM
arguments). The module needs the ``mini-swe-agent`` package, version 2.
"""

from __future__ import annotations

import asyncio
import shlex
import threading
import time
from pathlib import Path
from typing import Any

import minisweagent
import yaml
from harbor.agents.base import BaseAgent
from harbor.environments.base import BaseEnvironment
from harbor.models.agent.context import AgentContext
from minisweagent.agents.default import AgentConfig, DefaultAgent
from minisweagent.exceptions import LimitsExceeded, Submitted
from minisweagent.models.litellm_model import LitellmModel

MINI_YAML = Path(minisweagent.__file__).parent / "config" / "mini.yaml"
OWN_KWARGS = ("api_base", "api_key", "command_timeout", "step_limit", "model_kwargs")
# exit states of the agent that are outcomes of the policy; anything else is a failure of the run (model endpoint...)
POLICY_EXITS = (
    "Submitted",
    "LimitsExceeded",
    "TimeExceeded",
    "RepeatedFormatError",
    "ContextWindowExceededError",
    "Cancelled",
)


class MiniAgentRunError(RuntimeError):
    """The agent ended for a reason that is not an outcome of the policy (model endpoint, harness)."""


def cancelled_exit() -> LimitsExceeded:
    return LimitsExceeded(
        {"role": "exit", "content": "Cancelled", "extra": {"exit_status": "Cancelled", "submission": ""}}
    )


class HarborEnv:
    """The `Environment` of mini-swe-agent, executing in the task container of a Harbor trial."""

    def __init__(self, environment: BaseEnvironment, loop, *, uname: dict, env: dict, timeout: int, has_timeout: bool):
        self.environment = environment
        self.loop = loop
        self.uname = uname
        self.config = {"cwd": "", "env": dict(env), "timeout": int(timeout)}
        self.has_timeout = has_timeout
        self.stopped = threading.Event()
        self.pending = None
        self.n_timeouts = 0

    def execute(self, action: dict, cwd: str = "", *, timeout: int | None = None) -> dict[str, Any]:
        if self.stopped.is_set():
            raise cancelled_exit()
        command = action.get("command", "")
        t = int(timeout or self.config["timeout"])
        # The limit is enforced inside the container (`timeout` kills the process group of the command); Harbor's own
        # limit is a backstop, because ending the exec client does not end the process in the container.
        inner = f"bash -c {shlex.quote(command)} </dev/null 2>&1"
        wrapped = f"timeout -k 5 {t} {inner}" if self.has_timeout else inner
        t0 = time.time()
        try:
            self.pending = asyncio.run_coroutine_threadsafe(
                self.environment.exec(command=wrapped, cwd=cwd or None, env=self.config["env"], timeout_sec=t + 20),
                self.loop,
            )
            res = self.pending.result(timeout=t + 60)
            out = (res.stdout or "") + (res.stderr or "")
            rc = res.return_code
            timed_out = rc in (124, 137) and time.time() - t0 >= t - 1
        except Exception:  # Harbor's backstop limit, or the exec failed
            if self.stopped.is_set():
                raise cancelled_exit() from None
            out, rc, timed_out = "", -1, True
        finally:
            self.pending = None
        if timed_out:
            self.n_timeouts += 1
            msg = f"Command '{command}' timed out after {t} seconds"
            output = {
                "output": out,
                "returncode": -1,
                "exception_info": f"An error occurred while executing the command: {msg}",
                "extra": {"exception_type": "TimeoutExpired", "exception": msg},
            }
        else:
            output = {"output": out, "returncode": rc, "exception_info": ""}
        self.check_finished(output)
        return output

    def check_finished(self, output: dict):
        """As in the package's environments: the submit command ends the run."""
        lines = output.get("output", "").lstrip().splitlines(keepends=True)
        if lines and lines[0].strip() == "COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT" and output["returncode"] == 0:
            submission = "".join(lines[1:])
            raise Submitted(
                {
                    "role": "exit",
                    "content": submission,
                    "extra": {"exit_status": "Submitted", "submission": submission},
                }
            )

    def get_template_vars(self, **kwargs) -> dict[str, Any]:
        return {**self.config, **self.uname, **kwargs}

    def serialize(self) -> dict:
        return {"info": {"config": {"environment": self.config, "environment_type": f"{__name__}.HarborEnv"}}}

    def stop(self):
        self.stopped.set()
        if self.pending is not None:
            self.pending.cancel()


class StoppableAgent(DefaultAgent):
    """DefaultAgent that stops asking the model once the trial was cancelled (agent time limit of the task)."""

    stopped: threading.Event

    def query(self) -> dict:
        if self.stopped.is_set():
            raise cancelled_exit()
        return super().query()


class MiniAgent(BaseAgent):
    @staticmethod
    def name() -> str:
        return "mini-swe-agent-host"

    def version(self) -> str:
        return minisweagent.__version__

    def __init__(self, logs_dir: Path, model_name: str | None = None, **kwargs: Any) -> None:
        self.own = {k: kwargs.pop(k) for k in OWN_KWARGS if k in kwargs}
        super().__init__(logs_dir=logs_dir, model_name=model_name, **kwargs)
        self.uname: dict = {}
        self.has_timeout = True

    async def setup(self, environment: BaseEnvironment) -> None:
        # what platform.uname() returns inside the container (the instance template prints it), and whether the
        # image has `timeout` (coreutils or busybox)
        r = await environment.exec(
            command="uname -s; uname -n; uname -r; uname -v; uname -m; command -v timeout >/dev/null && echo T1 || echo T0",
            timeout_sec=30,
        )
        lines = (r.stdout or "").strip().splitlines()
        if r.return_code != 0 or len(lines) < 6:
            raise RuntimeError(f"mini-swe-agent setup: uname failed (exit {r.return_code}): {(r.stdout or '')[-300:]}")
        self.uname = dict(zip(("system", "node", "release", "version", "machine"), lines[:5], strict=True))
        self.uname["processor"] = ""
        self.has_timeout = lines[5].strip() == "T1"

    async def run(self, instruction: str, environment: BaseEnvironment, context: AgentContext) -> None:
        loop = asyncio.get_running_loop()
        cfg = yaml.safe_load(MINI_YAML.read_text())
        agent_cfg = {
            k: v for k, v in cfg["agent"].items() if k in AgentConfig.model_fields
        }  # `mode` is interactive-only
        if self.own.get("step_limit") is not None:
            agent_cfg["step_limit"] = int(self.own["step_limit"])
        mcfg = cfg["model"]
        model = LitellmModel(
            model_name=self.model_name,
            model_kwargs={
                **mcfg.get("model_kwargs", {}),
                "api_base": self.own.get("api_base"),
                "api_key": self.own.get("api_key"),
                "timeout": 7200,
                **(self.own.get("model_kwargs") or {}),
            },
            observation_template=mcfg["observation_template"],
            format_error_template=mcfg["format_error_template"],
            cost_tracking="ignore_errors",
        )
        env = HarborEnv(
            environment,
            loop,
            uname=self.uname,
            env=cfg["environment"]["env"],
            timeout=int(self.own.get("command_timeout") or 30),
            has_timeout=self.has_timeout,
        )
        agent = StoppableAgent(model, env, **agent_cfg, output_path=self.logs_dir / "trajectory.json")
        agent.stopped = env.stopped
        done: asyncio.Future = loop.create_future()

        def work():
            try:
                res: Any = agent.run(instruction)
            except BaseException as e:  # the agent has already written its exit message
                res = e
            loop.call_soon_threadsafe(lambda: done.done() or done.set_result(res))

        # a daemon thread: when the trial is cancelled, a model call in flight must not keep the process alive
        threading.Thread(target=work, daemon=True, name="mini-swe-agent").start()
        status = "Cancelled"
        try:
            res = await done
            status = type(res).__name__ if isinstance(res, BaseException) else str(res.get("exit_status") or "")
        finally:
            env.stop()
            context.metadata = {
                **(context.metadata or {}),
                "n_episodes": agent.n_calls,
                "exit_status": status,
                "command_timeouts": env.n_timeouts,
                "mini_version": minisweagent.__version__,
            }
        if status not in POLICY_EXITS:
            # not an outcome of the policy (model endpoint, harness): the trial must not count as a failed attempt
            raise MiniAgentRunError(f"mini-swe-agent ended with {status}: {str(res)[:500]}")
