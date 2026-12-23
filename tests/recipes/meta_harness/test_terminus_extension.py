"""An extension of the terminus adapter, a subclass of Terminus 2, from a method's proposal to its publication."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from tests.support.harness_jobs import configured_live, rebuilt_recipe
from tests.support.harness_service import drive_job, harness_dispatcher, report_once
from tests.support.strategies import resolve_task_scorer

from reef.control.recipe.loading import build_recipe
from reef.control.scenario.live_objects import LiveObjects
from reef.core.plugins import class_reference
from reef.harness.tree.tree import HarnessTree
from reef.inference.http import InferenceProxyRuntime
from reef.train.harness_backend.contract import HarnessAlgorithm, HarnessJob

SEED = HarnessTree({"rules.md": "Answer carefully.\n"})
EXTENSION = """\
from harbor.agents.terminus_2 import Terminus2


class Agent(Terminus2):
    def _get_completion_confirmation_message(self, terminal_output: str) -> str:
        return super()._get_completion_confirmation_message(terminal_output) + " Check the result first."
"""


class ProposeExtension(HarnessAlgorithm):
    """A method that proposes the seed with ``EXTENSION``."""

    def run(self, job: HarnessJob) -> None:
        job.workspace.write_tree(HarnessTree({**SEED.files, "extensions/agent.py": EXTENSION}))


def test_terminus_extension_uses_shared_recipe_run_runner_and_publication(tmp_path, monkeypatch) -> None:
    # Replace only process launch and the remote trial. Rendering, model
    # binding, Harbor's agent contract, scoring, selection and commit are real.
    pytest.importorskip("reef_eval")
    pytest.importorskip("harbor")
    from harbor.agents.terminus_2 import Terminus2
    from harbor.models.trial.config import TrialConfig
    from harbor.utils.import_path import import_class
    from reef_terminus import runner

    from reef.execution.sandbox.bwrap import BwrapExecutor
    from reef.execution.sandbox.process import ISOLATION_ENV, ProcessOutcome

    launches, agents = [], []
    monkeypatch.setattr(Terminus2, "_get_completion_confirmation_message", lambda self, output: "stock")

    class Lab:
        def __init__(self, trials):
            self.trials = trials

        async def run(self, task, agent, **overrides):
            config = TrialConfig.model_validate(
                {"task": {"name": task}, "agent": agent, "trials_dir": self.trials, **overrides}
            )
            assert config.environment.type.value == "e2b"
            assert config.agent.model_name == "served-model"
            assert config.agent.kwargs["llm_kwargs"]["api_key"] == "dummy"
            assert config.extra_instruction_paths[0].read_text() == SEED.files["rules.md"]
            agents.append(config.agent)
            if config.agent.import_path:
                cls = import_class(config.agent.import_path)
                assert issubclass(cls, Terminus2)
                message = cls._get_completion_confirmation_message(object.__new__(cls), "output")
                assert message == "stock Check the result first."
            return SimpleNamespace(rewards={"accuracy": float(bool(config.agent.import_path))}, tags={}, uri=None)

    def launch(self, argv, *, root, workspace, env, timeout, writable_paths, readonly_paths):
        launches.append(root)
        assert argv[0] == "reef-terminus" and timeout == 17
        assert set(writable_paths) == {root / "terminus/sessions", root / "terminus/trials"}
        assert root / "terminus/config.json" in readonly_paths
        with monkeypatch.context() as context:
            for key, value in {**env, **self.env, ISOLATION_ENV: "bwrap"}.items():
                context.setenv(key, value)
            return ProcessOutcome(runner.run(argv[-1]), "", "")

    monkeypatch.setattr("reef_eval.Lab", Lab)
    monkeypatch.setattr("reef.execution.sandbox.config.host_sandbox", lambda: BwrapExecutor)
    monkeypatch.setattr(BwrapExecutor, "preflight", lambda self: None)
    monkeypatch.setattr(BwrapExecutor, "launch", launch)
    SEED.write(tmp_path / "seed")
    config = {
        "implementation": "reef.control.recipe.harness:HarnessEvolutionRecipe",
        "model": {"path": "served-model"},
        "harness": {"adapter": "terminus", "state_dir": str(tmp_path / "harness")},
        "evolution": {
            "seed": str(tmp_path / "seed"),
            "method": {"module": class_reference(ProposeExtension)},
            "evaluation": {
                "tasks": ["test/hello-world"],
                "scorer": "reef.evaluation.harness.scoring:VerifierRewardScorer",
                "policy": "compare",
                "statistic": "mean",
                "task_timeout_s": 17,
                "forbid_residue": True,
            },
        },
    }
    run_sandbox = {
        "provider": "host",
        "egress_hosts": ["api.e2b.dev"],
        "env_from": ["REEF_TERMINUS_ENVIRONMENT", "E2B_API_KEY"],
    }
    environ = {"REEF_TERMINUS_ENVIRONMENT": "e2b", "E2B_API_KEY": "test-only"}
    recipe = build_recipe(config["implementation"], environ, config=config)
    runtime = InferenceProxyRuntime(
        model_path="served-model", base_url="http://127.0.0.1:9", api_key="dummy", api="openai"
    )
    recipe, live = rebuilt_recipe(
        recipe,
        configured_live(
            recipe,
            LiveObjects(runtime=runtime),
            environ,
            config["harness"],
            sandbox={"harness_runs": run_sandbox},
        ),
        scorer=resolve_task_scorer(lambda task, result: result.trajectory[0]["reward"]),
    )
    dispatcher = harness_dispatcher(tmp_path, recipe, live, hold_local_cycles=True)
    try:
        scenario = dispatcher.lifecycle.registry.get_or_create("terminus")
        report_once(scenario, "1")
        assert drive_job(scenario).metrics["selected"] is True
        assert next((tmp_path / "repository").rglob("extensions/agent.py")).read_text() == EXTENSION
    finally:
        dispatcher.close()
    assert len(agents) == len(launches) == 2
    assert sum(bool(agent.import_path) for agent in agents) == 1
    assert all(not root.exists() for root in launches)
