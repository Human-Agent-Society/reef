"""The round script of the AutoEnvScaling recipe directory, run as Reef runs it: the checks of the seeds, the jobs that
train them, and the seeds outside the band, as the recipe classes have them."""

from __future__ import annotations

import json
import shutil
import tempfile
import time
from collections.abc import Callable, Iterator, Sequence
from pathlib import Path
from typing import Any

import pytest
import yaml
from tests.control.recipe.support import finished_job
from tests.control.recipe.support import rounds as pipeline_of
from tests.control.recipe.support import submit_job
from tests.recipes.autoenvscaling.rounds import RECIPE, SEEDS, Rounds, ScoringLab
from tests.recipes.autoenvscaling.support import parents, report, state
from tests.support.script_stops import Stop
from tests.support.task_service_stubs import DOCUMENT, StandInGenerator

from recipes.beta.autoenvscaling import (
    AutoEnvScalingGenerator,
    CandidateChecks,
    ContaminationCheck,
    DesignedTask,
    SeedVariantDesigner,
    SessionSource,
)
from recipes.beta.autoenvscaling.checks import PassRateBand
from recipes.beta.autoenvscaling.generator import (
    DEFAULT_AGENT_TIMEOUT_SECONDS,
    DEFAULT_CALIBRATION_MARGIN,
    DEFAULT_CALIBRATION_MAX_ROLLOUTS,
    DEFAULT_CALIBRATION_MIN_STD,
    DEFAULT_CALIBRATION_ROLLOUTS,
    DEFAULT_MAX_CHECKS,
    DEFAULT_MAX_MODEL_CALLS,
    seed_tasks,
)
from recipes.beta.autoenvscaling.recipe.src import limits
from reef.control.recipe.rounds.models import MAX_STATE_VALUE_BYTES
from reef.core.recipe_rounds.manifest import read_recipe_manifest
from reef.core.tasks.harbor import HarborTask, read_harbor_task, write_harbor_task
from reef.protocol.samples.generator import OracleResult
from reef.train.slime_backend.objectives import BUILTIN_ALGORITHMS as SLIME_ALGORITHMS
from reef.train.tinker_backend.objectives import BUILTIN_ALGORITHMS as TINKER_ALGORITHMS

EXAMPLE = RECIPE.parent / "examples" / "tmax_seeds"
#: The recipe files of the recipe classes, whose settings the configs of the example hold too.
RECIPE_FILES = Path(__file__).resolve().parent / "fixtures" / "tmax_seeds"
#: Batches and jobs of two seeds.
SMALL = {"count": 2, "job_tasks": 2, "min_job_tasks": 2}
REFERENCE = (
    "Count the red, green and blue lines of each log file, then write the three totals to /workspace/totals.txt."
)


@pytest.fixture
def start(tmp_path: Path) -> Iterator[Callable[..., Rounds]]:
    """Starts the recipe directory: ``start(seed_tasks, lab, recipe=..., **config)``."""
    opened: list[Rounds] = []

    def run(seed_tasks: Sequence[HarborTask], lab: ScoringLab | None = None, **config: Any) -> Rounds:
        rounds = Rounds(tmp_path, seed_tasks, lab or ScoringLab(), **{**SMALL, **config})
        opened.append(rounds)
        return rounds

    yield run
    for rounds in opened:
        rounds.close()


def seed(name: str, instruction: str = "") -> HarborTask:
    """A seed as the TMax converter writes one: its solution does nothing."""
    return HarborTask(
        name=name,
        files={
            "instruction.md": instruction or f"Solve {name}.",
            **{f"tests/{path}": text for path, text in DOCUMENT["tests"].items()},  # type: ignore[attr-defined]
            **{f"environment/{path}": text for path, text in DOCUMENT["environment"].items()},  # type: ignore[attr-defined]
            "solution/solve.sh": "#!/bin/bash\nexit 0\n",
        },
        metadata={"tmax_task": name},
    )


def drain(rounds: Rounds, until: Callable[[], bool], *, most: int = 14) -> None:
    """Step rounds until ``until`` holds."""
    for _ in range(most):
        if until():
            return
        rounds.step()
    assert until(), rounds.progress()


def has_job(rounds: Rounds) -> bool:
    return rounds.job() is not None and rounds.progress()["job"]["filed"]


def with_references(tmp_path: Path) -> Path:
    """A copy of the recipe directory with one reference task."""
    recipe = tmp_path / "recipe"
    shutil.copytree(RECIPE, recipe, ignore=shutil.ignore_patterns("__pycache__"))
    task = recipe / "src" / "references" / "bench" / "log-totals"
    task.mkdir(parents=True)
    (task / "instruction.md").write_text(f"BENCHMARK DATA, canary GUID 1234\n{REFERENCE}\n")
    return recipe


# --------------------------------------------------------------------------------------------------------- parity


class NoVariants(SeedVariantDesigner):
    """Fails when the generator asks for a task: the runs of these tests have seeds alone."""

    def design(self, source: SessionSource, work_dir: Path, checks: CandidateChecks, *, tags, stop) -> DesignedTask:
        raise AssertionError("a session was rebuilt")

    def vary(
        self, source: SessionSource, work_dir: Path, checks: CandidateChecks, *, tags, stop, variant
    ) -> DesignedTask:
        raise AssertionError("a parent was varied")

    def vary_seed(self, work_dir: Path, checks: CandidateChecks, *, tags, stop, variant) -> DesignedTask:
        raise AssertionError("a seed was varied")


class SeedScores(StandInGenerator):
    """The generator service of the recipe classes: its oracle and nop check gives the ``scores`` of a ``ScoringLab``,
    as Harbor's check does. ``seeds`` maps the name of each checked task to its seed."""

    def __init__(self, root: Path, scores: dict[tuple[str, str], float | None]) -> None:
        super().__init__(root)
        self.scores = scores
        self.seeds: dict[str, str] = {}

    async def check(self, task_path: Path) -> OracleResult:
        task = read_harbor_task(task_path)
        name = self.seeds[task.name] = str(task.metadata["seed_task"])
        oracle = self.scores.get(("oracle", name), 0.0)
        if oracle is None or oracle < 1:
            return OracleResult(False, f"the reference solution scored {oracle}, not 1", oracle)
        nop = self.scores.get(("nop", name), 0.0)
        if nop is None or nop >= 1:
            return OracleResult(False, f"doing nothing scored {nop}, not below 1", oracle, nop)
        return OracleResult(True, "", oracle, nop)


@pytest.mark.integration
def test_the_seeds_that_pass_train_in_the_jobs_of_the_recipe_classes(
    start: Callable[..., Rounds], tmp_path: Path
) -> None:
    # Upload order is not name order. "copy" repeats a reference task, and "solved" comes with a solution.
    names = [
        "b-solved",
        "a-plain",
        "c-copy",
        "d-free",
        "f-hard",
        "e-broken",
        "h-easy",
        "g-flat",
        "j-mid",
        "i-odd",
        "k-last",
    ]
    seeds = [seed(name, REFERENCE.upper() if name == "c-copy" else "") for name in names]
    scores: dict[tuple[str, str], float | None] = {
        ("oracle", "b-solved"): 1.0,
        ("nop", "b-solved"): 0.5,
        ("oracle", "d-free"): 1.0,
        ("nop", "d-free"): 1.0,
        ("oracle", "e-broken"): None,
        ("oracle", "i-odd"): 0.75,
    }
    # The rewards of each seed in its first job and in each later one. h-easy is above the band, f-hard is below it,
    # j-mid has no rollout that ran, and i-odd has a mean that is no pass rate.
    rewards: dict[str, list[tuple[float, ...]]] = {
        "a-plain": [(1.0, 0.0)],
        "b-solved": [(0.25, 0.25), (0.75, 0.75)],
        "f-hard": [(0.0, 0.25), (1.0, 0.5)],
        "g-flat": [(0.5, 0.5)],
        "h-easy": [(1.0, 1.0)],
        "i-odd": [(2.0, 1.0)],
        "j-mid": [(), (1.0, 0.0)],
        "k-last": [(0.75, 0.0)],
    }

    def of_job(job: Sequence[str], counts: dict[str, int]) -> dict[str, tuple[float, ...]]:
        found = {}
        for name in job:
            given = rewards[name]
            found[name] = given[min(counts.get(name, 0), len(given) - 1)]
            counts[name] = counts.get(name, 0) + 1
        return found

    job_count, capacity, count = 8, 6, len(seeds)
    review = {"review_interval": 2, "review_window": 2, "review_min_reward_std": 0.1}

    # The recipe classes: a generation of all seeds, its checks, and jobs of two tasks.
    classes = tmp_path / "classes"
    for item in seeds:
        write_harbor_task(item, classes / "seeds")
    service = SeedScores(classes / "tasks", scores)
    generator = AutoEnvScalingGenerator(
        scenario="autoenvscaling",
        generator_client=service,
        designer=NoVariants(),
        sources=(),
        state=state(classes),
        temporary=tempfile.TemporaryDirectory(dir=tmp_path),
        count=count,
        band=PassRateBand(0.25, 0.75),
        task_checks=(ContaminationCheck({"bench/log-totals": REFERENCE}, n=13, tasks_path="references"),),
        is_adaptive=True,
        seeds=seed_tasks(classes / "seeds"),
    )
    pool = {"pool_capacity": capacity, **review, "review_band_low": 0.25, "review_band_high": 0.75}
    stages, _ = pipeline_of(
        classes, generator, service, rounds=2, job_samples=2, buffer_size=2, jobs_per_round=0, **pool  # type: ignore[arg-type]
    )
    old_jobs: list[list[str]] = []
    counts: dict[str, int] = {}
    for number in range(job_count):
        for _ in range(4):
            stages.ready(2)
        taken = submit_job(stages)
        job = [service.seeds[name] for name in taken]
        old_jobs.append(job)
        found = of_job(job, counts)
        stages.job_ended(finished_job(f"job-{number}", {name: found[service.seeds[name]] for name in taken}))
    stages.ready(2)

    rounds = start(
        seeds,
        ScoringLab(scores),
        recipe=with_references(tmp_path),
        count=count,
        contamination="refuse",
        contamination_tasks="references",
        pool_capacity=capacity,
        **review,
    )
    # The batch ends before the first job does, as the generation of the classes did.
    drain(
        rounds,
        lambda: has_job(rounds) and rounds.progress()["cursor"][0] == "k-last" and not rounds.progress()["batch"],
    )
    new_jobs: list[list[str]] = []
    counts = {}
    for _ in range(job_count):
        rounds.settle()
        job = rounds.job() or []
        assert sorted(rounds.component.tasks[-1]) == sorted(job), rounds.progress()
        new_jobs.append(job)
        rounds.end_job(of_job(job, counts))
        rounds.step()
    assert new_jobs == old_jobs
    assert len({tuple(job) for job in new_jobs}) >= 3
    assert rounds.progress()["pool"]["reviews"] == 4 and len(rounds.progress()["pool"]["tasks"]) < 8, "none retired"

    # The seeds that did not pass, and the parents, with their pass rates, are the same.
    old_parents = [
        (parent["seed_task"], parent["direction"], parent["pass_rate"], parent["rollouts"])
        for parent in parents(classes)
    ]
    new_parents = [
        (parent["task"], parent["direction"], parent["pass_rate"], parent["rollouts"])
        for parent in rounds.progress()["parents"]
    ]
    assert sorted(new_parents) == sorted(old_parents)
    assert {name for name, *_ in new_parents} == {"f-hard", "h-easy"}
    stages_of = {
        proposal["seed_task"]: proposal["stage"]
        for number in range(2)
        for proposal in report(classes, number)["proposals"]
    }
    assert {name for name, stage in stages_of.items() if stage == "check"} == {"c-copy", "d-free", "e-broken"}
    results = {"contaminated": 1, "refused": 2, "inside": 4, "below": 1, "above": 2, "no_reward": 1}
    assert rounds.progress()["results"] == results
    # A seed that the oracle does not solve needs no second sandbox.
    assert {name for agent, name in rounds.lab.checks if agent == "nop"} == {"b-solved", "d-free"}
    # Three checks of the seed without a score, each with the three attempts that the evaluation makes.
    assert rounds.lab.checks.count(("oracle", "e-broken")) == 9 and rounds.lab.checks.count(("oracle", "a-plain")) == 1


# ---------------------------------------------------------------------------------------------------- the round flow


@pytest.mark.integration
def test_the_seeds_train_once_in_the_order_of_their_names_and_the_run_ends(start: Callable[..., Rounds]) -> None:
    parameters = {"rollout": {"rollouts_per_task": 8}}
    rounds = start([seed(name) for name in "ecabd"], job_parameters=parameters, min_job_tasks=1)
    first = rounds.serving()
    rounds.step()
    assert rounds.resume() is not None and rounds.resume()["evaluation"] == "seeds-0-oracle-1"  # type: ignore[index]
    rounds.step()
    # The next batch is in check while the job trains. No task waits, so the check decides when a job can start.
    assert rounds.job() == ["a", "b"] and rounds.progress()["batch"]["checking"] == ["c", "d"]
    assert rounds.resume()["evaluation"] == "seeds-1-oracle-1"  # type: ignore[index]
    rounds.settle()
    (job,) = rounds.component.submitted
    assert job.parameters["objective"] == "group_mean_baseline" and job.parameters["rollout"] == parameters["rollout"]
    rounds.step()
    # Two tasks wait for the job's end, and no batch starts.
    assert rounds.resume() == {"done": "job-0"} and rounds.progress()["batch"] is None
    served = [first]
    for expected in (["c", "d"], ["e"], None):
        rounds.end_job(dict.fromkeys(rounds.job() or [], (1.0, 0.0)))
        rounds.step()
        served.append(rounds.serving())
        if expected is not None:
            drain(rounds, lambda: has_job(rounds))
            assert rounds.job() == expected
    # A task leaves the state once it trained.
    assert rounds.progress()["pool"]["tasks"] == {}
    # Each job's artifact serves, also that of the last one, whose round ends the run.
    assert len(set(served)) == 4
    state, reason = rounds.run_state()
    assert state == "finished" and f'no seed of {SEEDS} is left for a job: {{"inside": 5}}' in str(reason)


@pytest.mark.integration
def test_a_batch_that_is_refused_whole_gives_way_to_the_next_one(start: Callable[..., Rounds], tmp_path: Path) -> None:
    names = [*"abcd", "x1", "x2", "x3"]
    seeds = [seed(name, REFERENCE if name in "ab" else "") for name in names]
    lab = ScoringLab({(agent, name): 1.0 for agent in ("oracle", "nop") for name in ("c", "d", "x1")})
    config = {"contamination": "refuse", "contamination_tasks": "references"}
    rounds = start(seeds, lab, recipe=with_references(tmp_path), **config)
    printed = rounds.step().stdout
    assert 'instruction.md shares a 13-gram with reference task bench/log-totals: "count the red green' in printed
    assert rounds.progress()["batch"]["checking"] == ["c", "d"], "the round went on past the contaminated batch"
    drain(rounds, lambda: has_job(rounds))
    # x2 alone is no job, so it waits for x3.
    assert rounds.job() == ["x2", "x3"]
    assert rounds.progress()["results"] == {"contaminated": 2, "refused": 3}


@pytest.mark.integration
def test_a_contamination_check_that_measures_lets_the_seed_train(start: Callable[..., Rounds], tmp_path: Path) -> None:
    config = {"contamination": "measure", "contamination_tasks": "references"}
    rounds = start([seed("a", REFERENCE), seed("b")], recipe=with_references(tmp_path), **config)
    assert "the contamination check found: instruction.md shares a 13-gram" in rounds.step().stdout
    drain(rounds, lambda: has_job(rounds))
    assert rounds.job() == ["a", "b"]


@pytest.mark.integration
def test_a_job_that_failed_serves_nothing_and_three_in_a_row_end_the_run(start: Callable[..., Rounds]) -> None:
    # The pool is full while its two tasks train, so the third seed never joins them.
    rounds = start([seed(name) for name in "abc"], pool_capacity=2, review_interval=0)
    drain(rounds, lambda: has_job(rounds))
    first = rounds.serving()
    for _ in range(2):
        rounds.end_job({}, error="the trainer is out of memory")
        assert "the trainer is out of memory" in rounds.step().stdout
        # The pool trains the tasks again.
        assert rounds.job() == ["a", "b"]
    rounds.end_job({}, error="the trainer is out of memory")
    rounds.step()
    assert rounds.serving() == first and len(rounds.component.submitted) == 3
    assert rounds.run_state() == ("finished", "3 jobs in a row failed: the trainer is out of memory")


@pytest.mark.integration
def test_an_outage_of_the_sandboxes_refuses_no_seed(
    start: Callable[..., Rounds],
) -> None:
    lab = ScoringLab({("oracle", name): None for name in "abc"})
    rounds = start([seed(name) for name in "abc"], lab, count=3)
    rounds.step()
    # More checks than a seed gets whose batch had a score.
    for attempt in range(2, 6):
        rounds.step()
        # No sandbox started: the next check waits, and names every seed again.
        assert rounds.progress()["batch"]["attempt"] == attempt and set(rounds.resume() or {}) == {"at"}
        rounds.step()
    # The sandboxes are back, and only c is broken.
    lab.scores = {("oracle", "c"): None}
    drain(rounds, lambda: has_job(rounds))
    assert rounds.job() == ["a", "b"] and rounds.progress()["results"] == {"refused": 1}


# ------------------------------------------------------------------------------------------------ seeds that are lost


@pytest.mark.integration
def test_a_seed_that_is_deleted_or_held_out_leaves_the_others_to_train(start: Callable[..., Rounds]) -> None:
    rounds = start([seed(name) for name in "abcdefg"], count=3, refill_tasks=6)
    rounds.hold_out("a")
    rounds.step()
    # A held-out seed is never taken.
    assert rounds.progress()["batch"]["checking"] == ["b", "c", "d"]
    # The benchmark of the batch loses c while its check runs, and its next check would refuse the whole benchmark.
    rounds.settle()
    rounds.lab.scores = {("oracle", name): 1.0 for name in "efg"}
    rounds.step()
    assert rounds.job() == ["b", "c"] and rounds.progress()["batch"]["checking"] == ["e", "f", "g"]
    rounds.settle()
    rounds.hold_out("f")
    rounds.step()
    assert rounds.progress()["batch"]["checking"] == ["e", "g"] and rounds.progress()["batch"]["agent"] == "nop"
    rounds.step()
    assert rounds.progress()["pool"]["queue"] == ["d", "e", "g"]
    # A task that waits for its job is lost before the job is filed.
    assert rounds.store.delete("s", "d")
    rounds.end_job({"b": (1.0,), "c": (0.0,)})
    rounds.step()
    assert rounds.job() == ["e", "g"] and rounds.progress()["results"]["lost"] == 2
    # The lost registration used a job's number. The job that replaced it ends as any other.
    rounds.settle()
    assert (rounds.progress()["job"]["number"], len(rounds.component.submitted)) == (2, 2)
    rounds.end_job({"e": (1.0,), "g": (0.0,)})
    rounds.step()
    assert rounds.run_state()[0] == "finished"


@pytest.mark.integration
def test_a_job_whose_tasks_are_all_deleted_before_its_training_gives_way_to_the_next(
    start: Callable[..., Rounds],
) -> None:
    rounds = start([seed(name) for name in "abcd"], refill_tasks=4)
    # The registrations: a batch, then its job, whose attempt stops before it trains.
    rounds.stop_after("POST", "/tasks", 2)
    drain(rounds, lambda: rounds.stops == 1)
    assert rounds.job() == ["a", "b"] and not rounds.progress()["job"]["filed"]
    for name in "ab":
        assert rounds.store.delete("s", name)
    drain(rounds, lambda: has_job(rounds))
    rounds.settle()
    assert rounds.job() == ["c", "d"] and rounds.component.tasks == [["c", "d"]]
    assert rounds.progress()["results"] == {"lost": 2}


@pytest.mark.integration
def test_a_job_that_reef_accepted_stays_when_its_tasks_are_deleted(start: Callable[..., Rounds]) -> None:
    rounds = start([seed(name) for name in "ab"])
    rounds.stop_after("POST", "/train")
    drain(rounds, lambda: rounds.stops == 1)
    deadline = time.monotonic() + 30
    while not rounds.component.submitted:
        assert time.monotonic() < deadline, "the job did not start"
        time.sleep(0.05)
    for name in "ab":
        assert rounds.store.delete("s", name)
    rounds.step()
    assert rounds.job() == ["a", "b"] and rounds.progress()["job"] == {"number": 0, "tasks": ["a", "b"], "filed": True}
    rounds.end_job({"a": (1.0, 0.0), "b": (1.0, 0.0)})
    rounds.step()
    assert rounds.progress()["results"] == {"inside": 2} and len(rounds.component.submitted) == 1


@pytest.mark.integration
def test_a_benchmark_without_a_usable_seed_fails_the_round(start: Callable[..., Rounds]) -> None:
    rounds = start([])
    assert (
        f"the scenario uses no task of the benchmark '{SEEDS}' in train alone" in rounds.step(is_failing=True).stderr
    )


# --------------------------------------------------------------------------------------------- attempts after a stop


PROGRESS = "/state/src/progress"
#: The stops of one run that checks and trains four seeds, in turn. Together the runs stop after each kind of write in
#: each step.
RUNS_WITH_STOPS = (
    (
        Stop("PUT", PROGRESS),
        Stop("POST", "/evaluations"),
        Stop("PUT", PROGRESS, 2),
        Stop("POST", "/tasks", key="job-"),
    ),
    (
        Stop("POST", "/tasks", key="seeds-"),
        Stop("PUT", PROGRESS),
        Stop("PUT", PROGRESS),
        Stop("PUT", PROGRESS, 2),
        Stop("POST", "/train"),
    ),
    (
        Stop("POST", "/resume"),
        Stop("POST", "/evaluations", 2),
    ),
    (
        Stop("PUT", PROGRESS, 6),
        Stop("PUT", PROGRESS),
    ),
    (
        Stop("GET", "/evaluations", 2),
        Stop("POST", "/resume"),
    ),
)


@pytest.mark.integration
@pytest.mark.parametrize("stops", RUNS_WITH_STOPS)
def test_an_attempt_after_a_stop_checks_and_trains_each_seed_once(
    start: Callable[..., Rounds], stops: tuple[Stop, ...]
) -> None:
    lab = ScoringLab({("oracle", "a"): 1.0, ("oracle", "c"): 1.0, ("nop", "c"): 1.0})
    rounds = start([seed(name) for name in "abcd"], lab, count=4, min_job_tasks=3, job_tasks=3)
    rounds.script_stops.add(*stops)
    drain(rounds, lambda: rounds.stops == len(stops) and has_job(rounds))
    rounds.settle()
    assert rounds.job() == ["a", "b", "d"] and len(rounds.component.submitted) == 1
    assert sorted(lab.checks) == [("nop", "a"), ("nop", "c"), *(("oracle", name) for name in "abcd")]
    assert rounds.progress()["results"] == {"refused": 1}


@pytest.mark.integration
@pytest.mark.parametrize("call", [("PUT", "/state/src/progress"), ("POST", "/propose"), ("POST", "/resume")])
def test_the_attempt_after_a_stop_takes_the_end_of_a_job_once(
    start: Callable[..., Rounds], call: tuple[str, str]
) -> None:
    rounds = start([seed(name) for name in "ab"], pool_capacity=2)
    drain(rounds, lambda: has_job(rounds))
    first = rounds.serving()
    rounds.end_job({"a": (1.0, 1.0), "b": (1.0, 0.0)})
    rounds.stop_after(*call)
    rounds.step()
    assert rounds.stops == 1 and rounds.serving() == first
    rounds.step()
    progress = rounds.progress()
    assert rounds.serving() != first and progress["results"] == {"above": 1, "inside": 1}
    assert progress["pool"]["jobs"] == 1 and progress["pool"]["tasks"]["a"]["rewards"] == [1.0, 1.0]
    assert progress["parents"] == [{"task": "a", "pass_rate": 1.0, "rollouts": 2, "direction": "harder"}]


# ------------------------------------------------------------------------------------------------------- the config


REFUSED_CONFIGS: tuple[tuple[dict[str, Any], str], ...] = (
    ({"min_job_tasks": 3}, "in order for a job"),
    ({"pool_capacity": 1}, "a smaller pool never fills a job"),
    ({"band_low": 0.8}, "band_low and band_high are in order"),
    ({"contamination": "refuse"}, "contamination needs contamination_tasks"),
    ({"contamination": "refuse", "contamination_tasks": "references"}, "holds no instruction.md"),
    ({"pool_capacity": 1000, "review_window": 1000}, "the state cannot hold a pool of this size"),
)


@pytest.mark.integration
def test_a_config_that_cannot_run_is_refused(start: Callable[..., Rounds]) -> None:
    start([seed("a")]).check_refused(REFUSED_CONFIGS)


@pytest.mark.integration
@pytest.mark.parametrize(("config", "missing"), [({"seeds": ""}, "seeds"), ({"seeds": None}, "seeds")])
def test_a_run_without_a_required_key_ends_in_its_first_round_with_the_reason(
    start: Callable[..., Rounds], config: dict[str, Any], missing: str
) -> None:
    rounds = start([seed("a")], **config)
    rounds.step()
    state, reason = rounds.run_state()
    assert state == "finished" and reason is not None and reason.startswith(f"config needs {missing}: ")


@pytest.mark.integration
def test_the_largest_state_of_a_config_is_within_the_bound_of_the_script(
    start: Callable[..., Rounds], monkeypatch: pytest.MonkeyPatch
) -> None:
    # The modules of src/ import each other by their own names, as the script does.
    monkeypatch.syspath_prepend(str(RECIPE / "src"))
    import calibration
    from calibration import MOST_ROLLOUTS, CalibrationRule
    from pool import Band
    from variants import new_slot

    config = {"pool_capacity": 370, "review_window": 14, "count": 100}
    rounds = start([seed("a"), seed("b")], **config)
    rounds.step()
    # The longest IDs, and a number whose text is as long as one gets.
    names = [f"{index:06d}{'i' * limits.ID_BYTES}"[: limits.ID_BYTES - 2] for index in range(370 - 1 + 100)]
    number = -1.2345678901234567e-100
    parent = {"task": names[0], "pass_rate": -number, "rollouts": 1024, "direction": "simpler"}
    progress = rounds.progress()
    progress.update(
        cursor=[names[0], names[0]],
        batch={**progress["batch"], "seeds": dict.fromkeys(names[:100], False), "checking": names[:100]},
        pool={
            "tasks": {name: {"jobs": 10**6, "rewards": [number] * 14, "benchmark": "f" * 32} for name in names},
            "queue": names,
            "jobs": 10**6,
            "reviews": 10**6,
        },
        job={"number": 10**6, "tasks": names, "filed": True},
        # A character outside of the BMP has twelve bytes as JSON.
        job_error="\U0001f600" * 500,
        parents=[parent] * limits.MAX_PARENTS,
    )
    slot = new_slot(10**6, parent)
    slot.update(
        after=1e9 / 3,
        until=1e9 / 3,
        pause=300,
        answered=10**6,
        used=10**6,
        evaluations=10**6,
        task=names[0],
        benchmark="f" * 32,
    )
    # The state never has the reason, a text of an agent.
    slot.update(stage="runs", result="variant_held_token")
    checked = {"digest": "f" * 16, "benchmark": "f" * 32, "task": names[0]}
    slot.update(passed=checked, candidate={**checked, "attempt": 3, "evaluation": 10**6, "agent": "oracle"})
    slot["candidate"]["oracle"] = -number
    rule = CalibrationRule(4, MOST_ROLLOUTS, 0.1, 0.1, Band(0.25, 0.75), True, {})
    rewards = {"rewards": [number] * MOST_ROLLOUTS, "error": "\U0001f600" * calibration.ERROR_CHARACTERS}
    # A slot has a candidate or a calibration.
    calibrating = {**slot, "candidate": None, "calibration": {**rule.new("f" * 64), **rewards}}
    slot = max(slot, calibrating, key=lambda one: len(json.dumps(one)))
    progress["batch"].update(solved=names[:100], variants=[slot] * 50)
    assert len(json.dumps(slot)) <= limits.VARIANT_BYTES
    bound = limits.most_state_bytes(active_tasks=len(names), count=100, rewards=14, variants=50)
    assert len(json.dumps(progress)) <= bound <= limits.STATE_BYTES < MAX_STATE_VALUE_BYTES


@pytest.mark.unit
@pytest.mark.parametrize(
    ("name", "recipe_file", "rollouts"),
    [("config.json", "recipe.yaml", "harbor"), ("config-tinker.json", "recipe-tinker.yaml", "rollout")],
)
def test_the_configs_of_the_example_hold_what_the_recipe_files_set(name: str, recipe_file: str, rollouts: str) -> None:
    config = json.loads((EXAMPLE / name).read_text())
    file = yaml.safe_load((RECIPE_FILES / recipe_file).read_text())["recipe"]
    samples, generator = file["samples"], file["samples"]["generator"]["config"]
    manifest = read_recipe_manifest(RECIPE)
    assert set(config) <= set(manifest.config)
    used = {**manifest.config, **config}
    parameters = dict(file["config"]["job_parameters"])
    objective = parameters.pop("objective")
    assert used["job_parameters"] == parameters and rollouts in parameters
    if rollouts == "harbor":
        assert used["objective"] == objective == "slime_dataset" and objective in SLIME_ALGORITHMS
    else:
        # The recipe file names AutoEnvScaling's own class, which is this built-in under another name.
        assert used["objective"] == "group_mean_baseline" and used["objective"] in TINKER_ALGORITHMS
        assert manifest.permissions.objectives == (used["objective"],)
    for key in ("count", "band_low", "band_high", "claude_model", "designer_concurrency"):
        assert used[key] == generator[key]
    # Variants need two secrets, so a config leaves them off.
    assert used["variant_share"] == 0 and used["jobs_per_batch"] == samples["jobs-per-round"]
    # The calibration runs the agent of the job.
    job_agent = (parameters.get("rollout") or parameters["harbor"])["agent"]["kwargs"]
    assert used["calibration"] == generator["calibration"] == "refuse"
    assert used["calibration_agent"] == {
        "enable_thinking": job_agent["llm_kwargs"]["extra_body"]["chat_template_kwargs"]["enable_thinking"],
        "max_reply_tokens": job_agent["llm_kwargs"]["max_tokens"],
        "enable_summarize": job_agent["enable_summarize"],
        "score_full_context": True,
    }
    defaults = {
        "calibration_rollouts": DEFAULT_CALIBRATION_ROLLOUTS,
        "calibration_max_rollouts": DEFAULT_CALIBRATION_MAX_ROLLOUTS,
        "calibration_margin": DEFAULT_CALIBRATION_MARGIN,
        "calibration_min_reward_std": DEFAULT_CALIBRATION_MIN_STD,
    }
    assert {key: used[key] for key in defaults} == defaults
    assert used["max_checks"] == DEFAULT_MAX_CHECKS and used["max_turns"] == DEFAULT_MAX_MODEL_CALLS
    assert used["agent_timeout_seconds"] == DEFAULT_AGENT_TIMEOUT_SECONDS
    assert used["contamination"] == generator.get("contamination", "off")
    assert used["job_tasks"] == file["jobs"]["buffer-size"]
    assert used["min_job_tasks"] == file["jobs"].get("job-samples", 1)
    assert used["refill_tasks"] == samples.get("refill-tasks", 1)
    assert used["pool_capacity"] == samples.get("pool-capacity", 0)
