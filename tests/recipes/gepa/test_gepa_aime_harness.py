"""Deterministic coverage for the GEPA AIME example.

Nothing here calls a model or launches Pi: the scorer and the feedback hook run
on synthetic run results, and the driver's record lookup and
report run against a real embedded Reef server with a stubbed inference
backend, exactly as the campaign driver's suite does.
"""

from __future__ import annotations

import importlib
import json
import os
import pickle
import sys
import urllib.request
from pathlib import Path
from types import SimpleNamespace

import pytest
from tests.support.harness_jobs import TreeArtifacts, objects_of
from tests.support.harness_service import job_backend, seed_root
from tests.support.records import memory_records
from tests.support.serving import wait_for_serving
from tests.support.trainers import recipe_trainer

from reef.core.evaluation import PolicyHarness, RolloutRequest
from reef.harness import TaskResult
from reef.harness.adapters import get_adapter
from reef.harness.runs.model_binding import ModelBinding
from reef.harness.tree import HarnessTree
from reef.train.backend import ComponentArtifacts


def run_requests(evaluator, *pairings):
    """One run request for each ``(files, task)``, on the evaluator's adapter and served model."""
    return [
        RolloutRequest(PolicyHarness(evaluator.descriptor.name, files), evaluator.policy_model, task)
        for files, task in pairings
    ]


REPO_ROOT = Path(__file__).resolve().parents[3]
EXAMPLE_DIR = REPO_ROOT / "recipes" / "gepa" / "examples" / "aime"


def purge_example_modules() -> None:
    # Every example names its package ``harness`` and its driver ``run``:
    # drop any cached import so this file's syspath entry wins, and drop
    # ours again afterwards so a sibling suite never inherits it.
    for name in [name for name in sys.modules if name in {"harness", "run"} or name.startswith("harness.")]:
        del sys.modules[name]


@pytest.fixture
def load(monkeypatch, tmp_path):
    """Import an example module fresh, and leave no trace for the next suite.

    The driver writes the seed it builds under ``REEF_WORK``, so the work directory is the test's own.
    """
    monkeypatch.setenv("REEF_WORK", str(tmp_path / "work"))
    monkeypatch.syspath_prepend(str(EXAMPLE_DIR))
    purge_example_modules()
    yield importlib.import_module
    purge_example_modules()


def read_in_place(monkeypatch, driver, files) -> None:
    """Make the driver read ``files``, configs by file name, in place of the example's files of those names."""
    read = driver.load_config
    monkeypatch.setattr(driver, "load_config", lambda path: files[path.name] if path.name in files else read(path))


def artifacts_of(recipe) -> ComponentArtifacts:
    """A commit history whose head is the recipe's seed, as a new scenario's root snapshot is."""
    return ComponentArtifacts(TreeArtifacts(recipe.seed), "harness")


@pytest.fixture
def aime(load):
    module = load("harness.aime")
    module.ANSWERS.clear()
    module.CONTEXTS.clear()
    return module


def pi_run(answer: str, *, exit_code: int = 0, residue: tuple[str, ...] = ()) -> TaskResult:
    trajectory = ({"message": {"role": "assistant", "content": [{"type": "text", "text": answer}]}},)
    return TaskResult(exit_code, "", "", trajectory, residue)


# The scorer and the feedback hook ----------------------------------------


@pytest.mark.parametrize(
    ("response", "score"),
    [("work\n### 17", 1.0), ("### 17\nmore text", 1.0), ("The answer is 17", 0.0), ("### 16", 0.0)],
)
def test_scorer_matches_the_upstream_expected_string(aime, response, score):
    aime.register([{"input": "problem", "answer": "### 17"}])

    assert aime.evaluate("problem", pi_run(response)) == score


@pytest.mark.parametrize(("exit_code", "residue"), [(1, ()), (0, ("pi-agent/stray.json",))])
def test_a_dirty_run_scores_zero_however_it_answered(aime, exit_code, residue):
    aime.register([{"input": "problem", "answer": "### 17"}])

    assert aime.evaluate("problem", pi_run("### 17", exit_code=exit_code, residue=residue)) == 0.0


def test_an_unregistered_task_refuses_rather_than_scoring_zero(aime):
    with pytest.raises(RuntimeError, match="no AIME answer is registered"):
        aime.evaluate("never seen", pi_run("### 17"))


def test_scorer_snapshot_and_feedback_survive_serialization_without_registry(aime):
    aime.register([{"input": "problem", "answer": "### 17", "additional_context": {"solution": "explanation"}}])
    scorer = aime.AIMEScorer(aime.ANSWERS, aime.CONTEXTS)
    aime.CONTEXTS["problem"]["solution"] = "changed"
    evaluate, feedback = pickle.loads(pickle.dumps((scorer.score, scorer.feedback)))
    aime.ANSWERS.clear()
    aime.CONTEXTS.clear()
    assert evaluate("problem", pi_run("### 17")) == 1.0
    assert "solution: explanation" in feedback("problem", "wrong", 0.0)
    assert evaluate("problem", pi_run("### 17", exit_code=1)) == 0.0
    assert evaluate("problem", pi_run("### 17", residue=("stray",))) == 0.0
    with pytest.raises(RuntimeError, match="no AIME answer is registered"):
        evaluate("unknown", pi_run("### 17"))


def test_the_example_config_loads_the_built_in_gepa_method(load):
    """recipe.yaml names the harness recipe, the built-in method gepa and GEPA's validation pass, and no job size:
    the method's minibatch_size gives it."""
    import yaml

    from reef.control.recipe.harness import HarnessEvolutionRecipe
    from reef.train.harness_backend.methods.gepa import GEPA
    from reef.train.jobs.traces import TraceJobData

    section = yaml.safe_load((EXAMPLE_DIR / "recipe.yaml").read_text(encoding="utf-8"))["recipe"]
    assert section["implementation"] == "reef.control.recipe.harness:HarnessEvolutionRecipe" and "jobs" not in section
    evolution = section["config"]["evolution"]
    assert evolution["method"]["module"] == "gepa"
    assert {key: evolution["evaluation"][key] for key in ("policy", "statistic")} == {
        "policy": "compare",
        "statistic": "mean",
    }

    driver = load("run")
    _, recipe, live = driver.load_recipe(["problem"], api_key="dummy", trainset_size=45)
    assert type(recipe) is HarnessEvolutionRecipe
    assert type(objects_of(driver.harness_component(live)).method) is GEPA
    # One job is one minibatch: the job stage takes the method's minibatch_size.
    job_stage = recipe.stages().jobs
    assert (job_stage.plugin_class, job_stage.config) == (TraceJobData, {"job_samples": 3})
    # The validation pass keeps a candidate by its mean score: Reef's compare policy on the mean.
    assert (recipe.evaluation_settings.policy, recipe.evaluation_settings.statistic) == ("compare", "mean")
    assert recipe.publication_policy() is None


def test_driver_preserves_executor_profiles(load, monkeypatch, tmp_path):
    driver = load("run")
    config = driver.load_config(EXAMPLE_DIR / "serve.yaml")
    config["executors"] = {"cpu-pool": {"backend": "mp", "workers": 2}}
    config["execution"] = {"evolution": "cpu-pool"}
    read_in_place(monkeypatch, driver, {"serve.yaml": config})
    _, _, live = driver.load_recipe(["problem"], api_key="dummy", trainset_size=45)
    assert driver.harness_component(live).worker_executor.backend == "mp"
    # One --seed drives both draws, and the method plans over the training split.
    settings = objects_of(driver.harness_component(live)).method.settings
    assert (settings.seed, settings.trainset_size) == (0, 45)


def test_default_driver_pool_uses_a_stable_answer_snapshot(load, monkeypatch, tmp_path):

    driver = load("run")
    driver.aime.register([{"input": "problem", "answer": "### 17"}])
    config = driver.load_config(EXAMPLE_DIR / "serve.yaml")
    assert config["execution"]["evolution"]["backend"] == "auto"
    config["execution"]["evolution"]["workers"] = 1
    read_in_place(monkeypatch, driver, {"serve.yaml": config})
    monkeypatch.setattr("reef.evaluation.harness.runner.run_task", lambda *args, **kwargs: pi_run("### 17"))
    _, recipe, live = driver.load_recipe(["problem"], api_key="dummy", trainset_size=45)
    records = memory_records("test")
    trainer = recipe_trainer(recipe, live, "test", records, artifacts=artifacts_of(recipe), root=seed_root(recipe))
    try:
        evaluator = job_backend(trainer).evaluator
        assert evaluator.worker_pool.selection.settings.backend == "uni"
        rows = evaluator.run_rollouts(run_requests(evaluator, ({}, "problem"), ({}, "problem")))
        assert [row.score.value for row in rows] == [1.0, 1.0]
        # A later registration does not reach the snapshot the recipe scores with.
        driver.aime.register([{"input": "problem", "answer": "### 18"}])
        assert evaluator.run_rollouts(run_requests(evaluator, ({}, "problem")))[0].score.value == 1.0
    finally:
        trainer.close()


@pytest.mark.parametrize(
    "executor",
    [
        "auto",
        "uni",
        "mp",
        pytest.param(
            "ray",
            marks=pytest.mark.skipif(os.environ.get("REEF_TEST_RAY") != "1", reason="opt-in real Ray integration"),
        ),
    ],
)
def test_driver_evaluates_with_isolated_workers(load, monkeypatch, tmp_path, executor):

    monkeypatch.setenv("REEF_GEPA_EXECUTOR", executor)
    monkeypatch.setenv("REEF_GEPA_WORKERS", "1" if executor == "uni" else "2")
    monkeypatch.setenv("REEF_WORK", str(tmp_path))
    monkeypatch.setenv("RAY_ADDRESS", "local")
    if executor == "ray":
        pytest.importorskip("ray")
    driver = load("run")
    driver.aime.register([{"input": "problem", "answer": "### 17"}])
    binary = tmp_path / "fake-pi"
    binary.write_text(
        f"#!{sys.executable}\n"
        "import os\nfrom pathlib import Path\n"
        "root = Path(os.environ['PI_CODING_AGENT_SESSION_DIR'])\n"
        "root.mkdir(parents=True, exist_ok=True)\n"
        "(root / 'session.jsonl').write_text('{\"type\":\"agent_end\"}\\n')\n"
        "print('### 17')\n"
    )
    binary.chmod(0o755)
    monkeypatch.setenv("REEF_PI_BINARY", str(binary))
    _, recipe, live = driver.load_recipe(["problem"], api_key="dummy", trainset_size=45)
    # Validation workers use the runtime's upstream, not the loopback service
    # used by the driver's minibatch and held-out passes.
    assert driver.harness_component(live).models.served().base_url == driver.aime.OPENAI_BASE_URL
    driver.aime.ANSWERS.clear()
    records = memory_records("test")
    with driver.worker_runtime(recipe, live):
        trainer = recipe_trainer(
            recipe, live, "isolated", records, artifacts=artifacts_of(recipe), root=seed_root(recipe)
        )
        try:
            evaluator = job_backend(trainer).evaluator
            assert evaluator.worker_pool.selection.settings.backend == ("mp" if executor == "auto" else executor)
            rows = evaluator.run_rollouts(run_requests(evaluator, ({}, "problem"), ({}, "problem")))
            assert [row.score.value for row in rows] == [1.0, 1.0]
            with pytest.raises(Exception, match="no AIME answer is registered"):
                evaluator.run_rollouts(run_requests(evaluator, ({}, "unknown")))
        finally:
            trainer.close()


def test_driver_binds_the_example_hooks_to_one_snapshot_and_keeps_other_hooks(load, monkeypatch):
    from reef.evaluation.harness import VerifierRewardScorer
    from reef.train.harness_backend.methods.gepa import ScoreFeedback

    driver = load("run")
    _, _, live = driver.load_recipe(["problem"], api_key="dummy", trainset_size=45)
    component = driver.harness_component(live)
    assert (
        isinstance(objects_of(component).scorer, driver.aime.AIMEScorer)
        and objects_of(component).method.feedback is objects_of(component).scorer
    )
    recipe_file = driver.load_config(EXAMPLE_DIR / "recipe.yaml")
    evolution = recipe_file["recipe"]["config"]["evolution"]
    evolution["evaluation"]["scorer"] = "reef.evaluation.harness:VerifierRewardScorer"
    evolution["method"]["config"]["feedback"] = "reef.train.harness_backend.methods.gepa:ScoreFeedback"
    read_in_place(monkeypatch, driver, {"recipe.yaml": recipe_file})
    _, _, live = driver.load_recipe(["problem"], api_key="dummy", trainset_size=45)
    component = driver.harness_component(live)
    assert isinstance(objects_of(component).scorer, VerifierRewardScorer) and isinstance(
        objects_of(component).method.feedback, ScoreFeedback
    )


@pytest.mark.parametrize("already_initialized", [False, True])
def test_worker_runtime_owns_only_its_own_ray_session(load, monkeypatch, already_initialized):
    monkeypatch.setenv("REEF_GEPA_EXECUTOR", "ray")
    driver = load("run")
    _, recipe, live = driver.load_recipe(["problem"], api_key="dummy", trainset_size=45)
    calls = []
    fake_ray = SimpleNamespace(
        is_initialized=lambda: already_initialized,
        init=lambda **kwargs: calls.append(("init", kwargs)),
        shutdown=lambda: calls.append(("shutdown", None)),
    )
    monkeypatch.setitem(sys.modules, "ray", fake_ray)
    with pytest.raises(RuntimeError, match="campaign failed"), driver.worker_runtime(recipe, live):
        raise RuntimeError("campaign failed")
    assert calls == (
        []
        if already_initialized
        else [("init", {"runtime_env": {"py_modules": [driver.harness]}}), ("shutdown", None)]
    )


def test_local_worker_runtime_does_not_require_ray(load, monkeypatch):
    monkeypatch.setenv("REEF_GEPA_EXECUTOR", "auto")
    driver = load("run")
    _, recipe, live = driver.load_recipe(["problem"], api_key="dummy", trainset_size=45)
    monkeypatch.setitem(sys.modules, "ray", None)
    with driver.worker_runtime(recipe, live):
        pass


def test_feedback_reproduces_the_upstream_evaluator_wording(aime):
    aime.register(
        [
            {"input": "with context", "answer": "### 42", "additional_context": {"solution": "full solution"}},
            {"input": "no context", "answer": "### 42"},
        ]
    )

    assert aime.feedback("with context", "### 42", 1.0) == (
        "The generated response is correct. The response include the correct answer '### 42'"
    )
    assert aime.feedback("no context", "The answer is 41", 0.0) == (
        "The generated response is incorrect. The correct answer is '### 42'. "
        "Ensure that the correct answer is included in the response exactly as it is."
    )
    assert aime.feedback("with context", "The answer is 41", 0.0) == (
        "The generated response is incorrect. The correct answer is '### 42'. "
        "Ensure that the correct answer is included in the response exactly as it is."
        " Here is some additional context that might be helpful:\nsolution: full solution"
    )


# The pinned dataset -------------------------------------------------------


def test_dataset_loader_rejects_same_size_content_drift(aime, monkeypatch):
    datasets = pytest.importorskip("datasets")  # the pinned loader's only dependency; absent from a bare checkout

    def load_dataset(name, *args, **kwargs):
        if name == "AI-MO/aimo-validation-aime":
            return [{"problem": f"source-{index}", "solution": "solution", "answer": 1} for index in range(90)]
        return [{"problem": f"test-{index}", "answer": 1} for index in range(30)]

    monkeypatch.setattr(datasets, "load_dataset", load_dataset)

    with pytest.raises(RuntimeError, match="content changed"):
        aime.load_aime_splits()


def test_the_pins_a_report_names_stay_exact(aime):
    assert aime.PI_VERSION == "0.84.2"
    assert aime.TASK_MODEL == "gpt-4.1-mini-2025-04-14"
    assert aime.REFLECTION_MODEL == "gpt-5-2025-08-07"
    assert aime.SEARCH_BUDGET == 150
    assert aime.PI_TASK_MAX_TOKENS == 16_384
    assert aime.AIME_SPLIT_SIZES == {"train": 45, "validation": 45, "test": 150}
    assert aime.AIME_DATASET_SHA256 == "74e81306a9a1debadd64c49a4ab3588615f7bb698b695a59c17c65dd3b895185"


# The example's own wiring -------------------------------------------------


def test_the_seed_tree_carries_the_quickstart_envelope():
    import yaml

    evolution = yaml.safe_load((EXAMPLE_DIR / "recipe.yaml").read_text(encoding="utf-8"))["recipe"]["config"][
        "evolution"
    ]
    seed = HarnessTree.read(EXAMPLE_DIR / evolution["seed"])

    assert sorted(seed.files) == ["config/primary.json", "extensions/reef-quickstart-system.ts", "rules.md"]
    assert seed.files["rules.md"].startswith("You are a helpful assistant.")
    assert json.loads(seed.files["config/primary.json"]) == {"defaultTools": []}
    extension = seed.files["extensions/reef-quickstart-system.ts"]
    assert 'pi.on("before_agent_start"' in extension
    assert 'pi.on("before_provider_request"' in extension
    # The extension reads the rules file instead of embedding its text, so the
    # envelope stays fixed while the evolving rules underneath it change.
    assert "rules.md" in extension and "You are a helpful assistant" not in extension


def test_run_files_render_the_served_tree_with_the_transient_binding(load):
    driver = load("run")
    served = HarnessTree({"rules.md": "rules\n", "config/primary.json": json.dumps({"defaultTools": []})})

    merged = driver.run_files(served, ModelBinding("http://service.test", "task-model", "k"), get_adapter("pi"))

    assert merged["plugin/rules.md"] == "rules\n"
    # The served tree's own settings stay in the package; the endpoint goes to pi's own directory.
    assert json.loads(merged["plugin/settings.json"])["defaultTools"] == []
    assert json.loads(merged["pi-agent/settings.json"])["defaultModel"] == "reef/task-model"
    assert json.loads(merged["pi-agent/models.json"])["providers"]["reef"]["baseUrl"] == "http://service.test/v1"


# The driver against the embedded service ----------------------------------


def stub_backend():
    from reef.inference.interfaces import InferenceHandler

    class StubModel(InferenceHandler):
        async def inference(self, artifact, path, payload):
            del artifact, path, payload
            return {"choices": [{"message": {"role": "assistant", "content": "### 42"}}]}

    return StubModel()


def test_driver_reports_each_problem_against_its_recorded_request(load, monkeypatch, tmp_path):
    """The record path end to end on the real service: a run's model call
    is recorded against the served composition, the driver finds it by problem
    text, and the report references it. Two of the three reports leave the
    batch open, so no training step runs and no Pi binary is needed."""
    from reef_client import ReefClient

    monkeypatch.setenv("REEF_MODEL", "task-model")
    driver = load("run")
    problems = ["Find n such that ...", "Let ABC be a triangle ..."]
    recipe_name, recipe, live = driver.load_recipe(problems, api_key="dummy", trainset_size=45)
    service = driver.RunService(
        scenario="gepa-test",
        recipe_name=recipe_name,
        recipe=recipe,
        live=live,
        run_dir=tmp_path / "run",
        upstream_url="http://127.0.0.1:9",
        upstream_key="dummy",
        port=0,
        inference_handler=stub_backend(),
    )
    service.start()
    try:
        client = ReefClient(service.base_url, timeout_s=60.0)
        manifest = driver.pull_tree(client, service, tmp_path / "served")
        # The served source tree is the seed: no rendered file, and so no provider endpoint.
        assert manifest["files"] == dict(recipe.seed.files)
        assert HarnessTree.read(tmp_path / "served") == recipe.seed
        # The driver plans from the history where the scenario's backend writes it; before any step the archive
        # holds the seed alone, charged GEPA's seed validation.
        backend = job_backend(
            service.dispatcher.get_or_create_scenario(service.scenario).trainer, dispatcher=service.dispatcher
        )
        assert service.history().root == backend.history.root
        archive = driver.committed_archive(service, problems, recipe.seed, 0)
        assert (len(archive.candidates), archive.served, archive.metric_calls) == (1, 0, len(problems))

        floor = driver.max_sequence(service.records(), service.scenario)
        references = []
        wait_for_serving(service.dispatcher, service.scenario)
        for problem in problems:
            # What a Pi run does: an OpenAI-compatible call with no reef
            # headers, which the service stamps with this run's scenario.
            request = urllib.request.Request(
                f"{service.base_url}/v1/chat/completions",
                data=json.dumps({"model": "task-model", "messages": [{"role": "user", "content": problem}]}).encode(),
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(request, timeout=30) as response:
                assert json.load(response)["choices"][0]["message"]["content"] == "### 42"
            record = driver.find_task_record(service.records(), service.scenario, problem, after_sequence=floor)
            assert record is not None
            references.append(record.agent_record_id)

        assert len(set(references)) == len(problems)  # each problem found its own request
        for index, reference in enumerate(references):
            driver.report(
                service,
                client,
                {"agent_record_id": f"gepa-0-{index}", "score": 1.0, "references": [reference]},
            )
        # A replayed round re-reports the same id with different content: the
        # 409 means already reported, and the driver moves on.
        driver.report(service, client, {"agent_record_id": "gepa-0-0", "score": 0.0, "references": [references[0]]})
        assert service.training_step() == 0  # two of three reports: the batch is still open
    finally:
        service.stop()


def test_a_zero_padded_gold_matches_a_bare_integer_answer(aime):
    """The pinned train split stores 20 of 90 answers zero-padded (033, 004,
    ...); a numerically-correct bare answer must still score (#1477)."""
    aime.register([{"input": "problem", "answer": "### 072"}])

    assert aime.evaluate("problem", pi_run("work\n### 72")) == 1.0
    assert aime.evaluate("problem", pi_run("### 072")) == 1.0


def test_a_prefix_number_does_not_match_a_shorter_gold(aime):
    """### 0335 must not score a gold of ### 033 — the old substring mode
    leaked it (#1477)."""
    aime.register([{"input": "problem", "answer": "### 033"}])

    assert aime.evaluate("problem", pi_run("### 0335")) == 0.0


def test_a_response_without_the_marker_still_scores_zero(aime):
    aime.register([{"input": "problem", "answer": "### 17"}])

    assert aime.evaluate("problem", pi_run("The answer is 17")) == 0.0


def test_the_last_answer_line_wins(aime):
    """The skill seed asks for the final value on the last answer line."""
    aime.register([{"input": "problem", "answer": "### 42"}])

    assert aime.evaluate("problem", pi_run("### 16\nrethinking...\n### 42")) == 1.0
    assert aime.evaluate("problem", pi_run("### 42\nrethinking...\n### 16")) == 0.0


@pytest.mark.parametrize(
    ("gold", "response", "score"),
    [
        ("### 17", "### 17.5", 0.0),
        ("### 1/2", "### 1/20", 0.0),
        ("### 1/2", "### 1/2", 1.0),
        ("### 17", "### 17 is the answer", 1.0),
    ],
)
def test_a_non_integer_answer_matches_only_its_own_token(aime, gold, response, score):
    aime.register([{"input": "problem", "answer": gold}])

    assert aime.evaluate("problem", pi_run(response)) == score


def test_an_empty_answer_marker_does_not_hide_the_next_answer(aime):
    """An empty ``###`` line must not consume the next line's marker."""
    aime.register([{"input": "problem", "answer": "### 42"}])

    assert aime.evaluate("problem", pi_run("###\n### 42")) == 1.0
    assert aime.evaluate("problem", pi_run("### \n### 42")) == 1.0
