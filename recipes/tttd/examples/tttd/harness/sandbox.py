"""Isolated subprocess execution for generated discovery programs.

Generic sandbox machinery: write a Python source to a temp directory, import
it in a child process, invoke an entrypoint with pickled kwargs, and return
the result as bounded data. Includes CPU affinity leasing and memory limits.

Used by :class:`~harness.scorer.ProgramScorer` for direct host-side scoring,
and by the SAO benchmark's scripted executor for fast unit tests.
"""

from __future__ import annotations

import contextlib
import os
import pickle
import signal
import subprocess
import sys
import tempfile
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from . import _result_codec


@dataclass(frozen=True)
class ProgramExecution:
    result: Any
    stdout: str
    stderr: str


class ProgramExecutionError(RuntimeError):
    """A generated program failed, timed out, or returned no result."""


def execute_program(
    source: str,
    *,
    entrypoint: str = "run",
    timeout_s: float = 1_100,
    max_cpus: int = 1,
    max_memory_bytes: int = 16 * 2**30,
    work_dir: str | Path | None = None,
    entrypoint_kwargs: dict[str, Any] | None = None,
) -> ProgramExecution:
    """Invoke the entrypoint in a child with caller-supplied kwargs.

    Results can contain plain scalars, lists, tuples, string-keyed dictionaries,
    and supported NumPy arrays. Arbitrary Python objects cannot cross back.
    """
    if not source.strip():
        raise ValueError("program source must be non-empty")
    if timeout_s <= 0:
        raise ValueError("timeout_s must be positive")
    if max_cpus < 1:
        raise ValueError("max_cpus must be positive")
    if max_memory_bytes < 1:
        raise ValueError("max_memory_bytes must be positive")
    if not entrypoint.isidentifier():
        raise ValueError("entrypoint must be a Python identifier")

    parent = None if work_dir is None else Path(work_dir)
    if parent is not None:
        parent.mkdir(parents=True, exist_ok=True)

    with (
        tempfile.TemporaryDirectory(prefix="reef-tttd-program-", dir=parent) as temporary,
        tempfile.TemporaryFile(dir=temporary) as result_file,
    ):
        root = Path(temporary)
        program_path = root / "program.py"
        runner_path = root / "runner.py"
        program_path.write_text(source, encoding="utf-8")

        threads = str(max_cpus)
        environment = {
            "PATH": os.environ.get("PATH", "/usr/local/bin:/usr/bin:/bin"),
            "HOME": str(root),
            "TMPDIR": str(root),
            "PYTHONDONTWRITEBYTECODE": "1",
            "OMP_NUM_THREADS": threads,
            "MKL_NUM_THREADS": threads,
            "OPENBLAS_NUM_THREADS": threads,
            "NUMEXPR_NUM_THREADS": threads,
            "VECLIB_MAXIMUM_THREADS": threads,
            "BLIS_NUM_THREADS": threads,
        }
        if "LD_LIBRARY_PATH" in os.environ:
            environment["LD_LIBRARY_PATH"] = os.environ["LD_LIBRARY_PATH"]
        with _lease_cpus(max_cpus) as cpu_affinity:
            runner_path.write_text(
                _runner_source(
                    program_path,
                    result_file.fileno(),
                    entrypoint,
                    cpu_affinity,
                    entrypoint_kwargs or {},
                    max_memory_bytes,
                ),
                encoding="utf-8",
            )
            process = subprocess.Popen(
                [sys.executable, str(runner_path)],
                cwd=root,
                env=environment,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                start_new_session=True,
                pass_fds=(result_file.fileno(),),
            )
            try:
                stdout_bytes, stderr_bytes = process.communicate(timeout=timeout_s)
            except subprocess.TimeoutExpired as exc:
                _terminate_process_group(process)
                raise ProgramExecutionError(f"program timed out after {timeout_s:g} seconds") from exc

        stdout = stdout_bytes.decode(errors="replace")
        stderr = stderr_bytes.decode(errors="replace")
        if process.returncode != 0:
            detail = stderr[-2_000:].strip()
            raise ProgramExecutionError(
                f"program exited with code {process.returncode}" + (f": {detail}" if detail else "")
            )
        try:
            ok, value = _result_codec.read_result(result_file)
        except Exception as exc:
            raise ProgramExecutionError(f"cannot read program result: {exc}") from exc
        if not ok:
            raise ProgramExecutionError(f"program execution failed: {value}")
        return ProgramExecution(value, stdout, stderr)


def _runner_source(
    program_path: Path,
    result_fd: int,
    entrypoint: str,
    cpu_affinity: tuple[int, ...],
    entrypoint_kwargs: dict[str, Any],
    max_memory_bytes: int,
) -> str:
    try:
        serialized_kwargs = pickle.dumps(entrypoint_kwargs)
    except Exception as exc:
        raise ValueError(f"entrypoint_kwargs must be pickle-serializable: {exc}") from exc
    return f"""\
import importlib.util
import os
import pickle
import runpy
import traceback

try:
    if {cpu_affinity!r} and hasattr(os, "sched_setaffinity"):
        os.sched_setaffinity(0, {set(cpu_affinity)!r})
except Exception:
    pass

try:
    import resource
    resource.setrlimit(resource.RLIMIT_AS, ({max_memory_bytes!r}, {max_memory_bytes!r}))
except Exception:
    pass

write_result = runpy.run_path({str(Path(_result_codec.__file__).resolve())!r})["write_result"]
with os.fdopen({result_fd!r}, "wb") as result_file:
    try:
        # These kwargs come from the supervising caller, not the candidate.
        kwargs = pickle.loads({serialized_kwargs!r})
        spec = importlib.util.spec_from_file_location("reef_tttd_generated_program", {str(program_path)!r})
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        value = getattr(module, {entrypoint!r})(**kwargs)
        write_result(result_file, True, value)
    except BaseException:
        write_result(result_file, False, traceback.format_exc()[-2000:])
"""


_CPU_CONDITION = threading.Condition()
#: The CPUs that no lease holds, under ``"available"``, set from the affinity of the process at the first lease.
_CPU_POOL: dict[str, set[int]] = {}


@contextlib.contextmanager
def _lease_cpus(max_cpus: int):
    if not hasattr(os, "sched_getaffinity"):
        yield ()
        return

    allowed = set(os.sched_getaffinity(0))
    requested = min(max_cpus, len(allowed))
    with _CPU_CONDITION:
        available = _CPU_POOL.setdefault("available", set(allowed))
        while len(available) < requested:
            _CPU_CONDITION.wait()
        leased = tuple(sorted(available)[:requested])
        available.difference_update(leased)
    try:
        yield leased
    finally:
        with _CPU_CONDITION:
            available.update(leased)
            _CPU_CONDITION.notify_all()


def _terminate_process_group(process: subprocess.Popen[bytes]) -> None:
    with contextlib.suppress(ProcessLookupError):
        os.killpg(process.pid, signal.SIGTERM)
    try:
        process.wait(timeout=1)
        return
    except subprocess.TimeoutExpired:
        pass
    with contextlib.suppress(ProcessLookupError):
        os.killpg(process.pid, signal.SIGKILL)
    process.wait()
