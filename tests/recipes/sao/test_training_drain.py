"""Training drains must fail, rather than report success with unfinished steps."""

import importlib.util
import runpy
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

EXAMPLE = Path(__file__).resolve().parents[3] / "recipes/sao/examples/imo_answerbench"
CEOBENCH_DIR = EXAMPLE.parent / "ceobench"


@pytest.mark.parametrize("filename", ["run.py", "stream.py"])
def test_training_drain_timeout(filename, monkeypatch):
    if filename == "run.py":
        # run.py drives reef-eval's Lab at import; the source suite does not install reef-eval.
        pytest.importorskip("reef_eval")
    monkeypatch.syspath_prepend(str(EXAMPLE))
    # Both example harnesses use the self-contained package name `harness`.
    for name in list(sys.modules):
        if name == "harness" or name.startswith("harness."):
            monkeypatch.delitem(sys.modules, name)
    spec = importlib.util.spec_from_file_location("imo_drain", EXAMPLE / filename)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    clock = iter([0, 0, 2])
    monkeypatch.setattr(module, "time", SimpleNamespace(time=lambda: next(clock), sleep=lambda _: None))
    monkeypatch.setattr(module, "TRAIN_DRAIN_TIMEOUT_S", 1)
    if filename == "stream.py":
        monkeypatch.setattr(module, "training_step_count", lambda: 0)
    else:
        monkeypatch.setattr(module, "training_step_count", lambda: 0)
    with pytest.raises(TimeoutError, match="0/1"):
        module.wait_for_training(1)


#: One finished step (three commits) whose weights the engines serve.
SERVED = {
    "commit_number": 3,
    "finished_jobs": 1,
    "served_artifact_id": "weights-1",
    "artifacts": {"weights": {"active": "weights-1", "training_start": "weights-0"}},
}
#: The same step while the engines still answer from the weights before it.
LOADING = {**SERVED, "served_artifact_id": "weights-0"}


@pytest.fixture(params=["imo_answerbench/run.py", "imo_answerbench/stream.py"])
def drain_module(request, monkeypatch):
    """Each example's drain, loaded as its own module: the three share the count they wait on."""
    path = Path(__file__).resolve().parents[3] / "recipes/sao/examples" / request.param
    monkeypatch.syspath_prepend(str(path.parent))
    for name in list(sys.modules):
        if name == "harness" or name.startswith("harness."):
            monkeypatch.delitem(sys.modules, name)
    spec = importlib.util.spec_from_file_location("drain_module", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_a_step_counts_only_while_its_weights_are_served(drain_module):
    assert drain_module.trained_steps(SERVED) == 1


def test_a_step_whose_weights_are_still_loading_does_not_count(drain_module):
    assert drain_module.trained_steps(LOADING) == 0


def test_the_step_before_the_loading_one_still_counts(drain_module):
    two_finished = {**LOADING, "finished_jobs": 2, "commit_number": 6}
    assert drain_module.trained_steps(two_finished) == 1


def test_a_scenario_without_a_job_loop_counts_one_step_per_commit(drain_module):
    assert drain_module.trained_steps({"commit_number": 4}) == 4


def test_a_scenario_the_status_does_not_list_has_trained_nothing(drain_module):
    assert drain_module.trained_steps(None) == 0


def test_ceobench_reads_the_same_count_from_the_status(monkeypatch):
    from tests.recipes.sao.test_ceobench_harness import load_modules

    report = load_modules(monkeypatch).report
    assert report.trained_steps(SERVED) == 1
    assert report.trained_steps(LOADING) == 0


def test_ceobench_entrypoint_counts_only_served_steps(monkeypatch):
    """The entrypoint carries its own copy of the rule, because it must run without the harness on sys.path."""
    reef_eval = SimpleNamespace(Lab=lambda path: SimpleNamespace(run=None))
    monkeypatch.setitem(sys.modules, "reef_eval", _LabModule(reef_eval))
    for key, value in {
        "REEF_SERVICE_URL": "http://127.0.0.1:1/",
        "REEF_SCENARIO": "ceobench-drain-test",
        "REEF_TOKEN": "reef-local",
        "CEOBENCH_SEED": "43",
        "CEOBENCH_DAYS": "14",
    }.items():
        monkeypatch.setenv(key, value)
    globals_ = runpy.run_path(str(CEOBENCH_DIR / "run.py"))
    assert globals_["trained_steps"](SERVED) == 1
    assert globals_["trained_steps"](LOADING) == 0


class _LabModule(ModuleType):
    """A ``reef_eval`` whose ``Lab`` records nothing and returns one finished trial."""

    def __init__(self, _):
        super().__init__("reef_eval")

    class Lab:
        def __init__(self, path):
            self.path = path

        async def run(self, task, agent, tags=None):
            return SimpleNamespace(rewards={"reward": 0.9}, tags={})


FAILED = {
    **SERVED,
    "last_training_commit": {"metrics": {"training_job": {"event": "failed", "error": "checkpoint storage is full"}}},
}


def test_a_failed_job_is_not_a_trained_step(drain_module):
    """`finished_jobs` counts a failed job, and a failed job publishes no weights, so it must not count."""
    assert drain_module.failed_step(FAILED) == "checkpoint storage is full"
    assert drain_module.trained_steps(FAILED) == 0


def test_a_finished_job_reports_no_failure(drain_module):
    finished = {**SERVED, "last_training_commit": {"metrics": {"training_job": {"event": "finished"}}}}
    assert drain_module.failed_step(finished) is None
    assert drain_module.trained_steps(finished) == 1
