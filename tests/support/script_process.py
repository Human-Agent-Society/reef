"""Run a Python script in a process of its own, without the start of a new interpreter.

``run_script`` stands for ``subprocess.run([sys.executable, *arguments], capture_output=True, text=True)``. The start of
an interpreter with the imports of a recipe's script takes longer than the script, and a test of the rounds runs ten
scripts. So each test process keeps two servers: interpreters that imported these modules and fork one child for each
script. A child has its own memory, environment, output and exit code, so it can be killed and leaves nothing.

A ``time.sleep`` of a script ends after ``LONGEST_SLEEP_SECONDS``: the scripts sleep only between two tries of a call or
two looks at a result.

The two servers take turns and have different hash seeds. An attempt that runs again so sees another order of a set, as
in a new interpreter.
"""

from __future__ import annotations

import atexit
import contextlib
import json
import os
import signal
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Mapping, Sequence
from pathlib import Path

LONGEST_SLEEP_SECONDS = 0.05
#: The environment of this process before any test changed it, with which the servers start.
FIRST_ENVIRON = dict(os.environ)
#: What the scripts of the recipes import. A server that lacks one imports it in each child.
PRELOADED = (
    "base64",
    "concurrent.futures",
    "fnmatch",
    "http.client",
    "importlib.util",
    "random",
    "reef_client.provider_protocol",
    "reef_client.recipe",
    "runpy",
    "statistics",
    "tomllib",
    "traceback",
    "unicodedata",
    "uuid",
    "yaml",
)


class ScriptServer:
    """One interpreter that forks a child for each script. ``run`` runs one script at a time."""

    def __init__(self, hash_seed: int) -> None:
        self.hash_seed = hash_seed
        # macOS stops a forked child that reads its proxy settings, unless this is set.
        environ = {**FIRST_ENVIRON, "PYTHONHASHSEED": str(hash_seed), "OBJC_DISABLE_INITIALIZE_FORK_SAFETY": "YES"}
        self.process = subprocess.Popen(
            [sys.executable, __file__],
            env=environ,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
            start_new_session=True,
        )
        self.lock = threading.Lock()

    def answer(self) -> int:
        """The next number that the server gives: the ID of a child, or its exit code."""
        assert self.process.stdout is not None
        line = self.process.stdout.readline()
        if not line:
            raise RuntimeError("the script server ended")
        return int(line)

    def start(self, request: Mapping[str, object]) -> int:
        """Send ``request``, and return the ID of the child that runs it."""
        assert self.process.stdin is not None
        self.process.stdin.write(json.dumps(request) + "\n")
        self.process.stdin.flush()
        return self.answer()

    def run(
        self, arguments: Sequence[str], env: Mapping[str, str], timeout: float, first_paths: Sequence[str] = ()
    ) -> subprocess.CompletedProcess[str]:
        """Run the script of ``arguments``. ``first_paths`` come before the import path; the ``sitecustomize`` module of
        one runs before the script. An error of the call itself ends the server."""
        with self.lock, tempfile.TemporaryDirectory(prefix="script-output-") as directory:
            outputs = [Path(directory) / name for name in ("stdout", "stderr")]
            request = {
                "arguments": list(arguments),
                "env": dict(env),
                "cwd": os.getcwd(),
                "outputs": list(map(str, outputs)),
                "first_paths": list(first_paths),
            }
            try:
                child = self.start(request)
            except BaseException:
                self.close()
                raise
            is_late = threading.Event()

            def kill() -> None:
                is_late.set()
                with contextlib.suppress(ProcessLookupError):
                    os.kill(child, signal.SIGKILL)

            timer = threading.Timer(timeout, kill)
            timer.start()
            try:
                code = self.answer()
            except BaseException:
                # Nobody would read the answer of this script: the next call would take it for its own.
                kill()
                self.close()
                raise
            finally:
                timer.cancel()
            stdout, stderr = (path.read_text() for path in outputs)
            if is_late.is_set():
                raise subprocess.TimeoutExpired(list(arguments), timeout, stdout, stderr)
            return subprocess.CompletedProcess(list(arguments), code, stdout, stderr)

    def close(self) -> None:
        # The group of the server holds the script that it runs.
        if self.process.poll() is None:
            os.killpg(self.process.pid, signal.SIGKILL)
        self.process.wait()


servers: list[ScriptServer] = []


def run_script(
    arguments: Sequence[str], *, env: Mapping[str, str], timeout: float
) -> subprocess.CompletedProcess[str]:
    """Run ``python <arguments>`` with the environment ``env``: a script with its arguments, or ``-c`` and a program."""
    path, server_path = env.get("PYTHONPATH", ""), FIRST_ENVIRON.get("PYTHONPATH", "")
    if not path.endswith(server_path):
        # The servers imported their modules from another path.
        command = [sys.executable, *arguments]
        return subprocess.run(command, env=dict(env), capture_output=True, text=True, timeout=timeout, check=False)
    if not servers:
        servers.extend(map(ScriptServer, (1, 2)))
        for server in servers:
            atexit.register(server.close)
    servers.reverse()
    if servers[0].process.poll() is not None:
        servers[0] = ScriptServer(servers[0].hash_seed)
        atexit.register(servers[0].close)
    # A test can put directories before the path, such as one with a ``sitecustomize`` module.
    first = [entry for entry in path.removesuffix(server_path).split(os.pathsep) if entry]
    return servers[0].run(arguments, env, timeout, first)


def run_child(request: Mapping[str, object]) -> int:
    """Run the script of ``request`` in this process, as an interpreter runs it, and return its exit code."""
    import importlib.util
    import runpy
    import traceback

    arguments = list(map(str, request["arguments"]))  # type: ignore[call-overload]
    os.environ.clear()
    os.environ.update(request["env"])  # type: ignore[call-overload]
    sys.dont_write_bytecode = bool(os.environ.get("PYTHONDONTWRITEBYTECODE"))
    os.chdir(str(request["cwd"]))
    files = [os.open(path, os.O_WRONLY | os.O_CREAT) for path in request["outputs"]]  # type: ignore[attr-defined]
    for opened, standard in zip((os.open(os.devnull, os.O_RDONLY), *files), (0, 1, 2), strict=True):
        os.dup2(opened, standard)
        os.close(opened)
    first_paths = [str(entry) for entry in request["first_paths"]]  # type: ignore[attr-defined]
    sys.path[:0] = first_paths
    sleep = time.sleep
    time.sleep = lambda seconds: sleep(min(seconds, LONGEST_SLEEP_SECONDS))  # type: ignore[assignment]
    try:
        for custom in (Path(entry) / "sitecustomize.py" for entry in first_paths):
            if custom.is_file():
                spec = importlib.util.spec_from_file_location("sitecustomize", custom)
                module = importlib.util.module_from_spec(spec)  # type: ignore[arg-type]
                sys.modules["sitecustomize"] = module
                spec.loader.exec_module(module)  # type: ignore[union-attr]
                # A fresh interpreter imports sitecustomize once, from the first matching path.
                break
        if arguments[0] == "-c":
            sys.argv = ["-c", *arguments[2:]]
            sys.path.insert(0, "")
            exec(compile(arguments[1], "<string>", "exec"), {"__name__": "__main__"})
        else:
            sys.argv = arguments
            sys.path.insert(0, str(Path(arguments[0]).resolve().parent))
            runpy.run_path(arguments[0], run_name="__main__")
    except SystemExit as exc:
        if exc.code is None or isinstance(exc.code, int):
            return exc.code or 0
        print(exc.code, file=sys.stderr)
        return 1
    except BaseException:
        traceback.print_exc()
        return 1
    return 0


def serve() -> None:
    """Fork a child for each line of the standard input, a request as ``ScriptServer.run`` writes it. Write the ID of
    the child, and then its exit code."""
    # The scripts do not see the directory of this file.
    sys.path.pop(0)
    for name in PRELOADED:
        with contextlib.suppress(ImportError):
            __import__(name)
    answers = os.fdopen(os.dup(1), "w")
    requests = os.fdopen(os.dup(0))
    for line in requests:
        child = os.fork()
        if child == 0:
            requests.close()
            answers.close()
            code = 1
            # The imports of the server registered functions for its own end.
            atexit._clear()
            try:
                code = run_child(json.loads(line))
                # As an interpreter ends: first the threads, then the exit functions.
                threading._shutdown()
                atexit._run_exitfuncs()
            finally:
                sys.stdout.flush()
                sys.stderr.flush()
                os._exit(code & 0xFF)
        answers.write(f"{child}\n")
        answers.flush()
        answers.write(f"{os.waitstatus_to_exitcode(os.waitpid(child, 0)[1])}\n")
        answers.flush()


if __name__ == "__main__":
    serve()
