"""The Meta-Harness package's own material: the Terminal-Bench search's selected harness on the terminus adapter,
and the agent folder that runs the upstream proposer as a method made of prompts."""

from __future__ import annotations

from pathlib import Path

import pytest
from tests.support.harness_jobs import configured_live, rebuilt_recipe
from tests.support.harness_methods import SEED, QueueChat, meta_harness_sections, proposal_reply, served_runtime
from tests.support.harness_service import drive_job, harness_dispatcher, report_once
from tests.support.strategies import resolve_task_scorer

from reef.control.recipe.loading import build_recipe
from reef.control.scenario.live_objects import LiveObjects
from reef.harness.tree.tree import HarnessTree
from reef.train.harness_backend.agent.method import AgentMethod

#: The Meta-Harness package of the cookbook: its README, the agent folder, the example and the results.
RECIPE = Path(__file__).resolve().parents[3] / "recipes" / "meta_harness"


def test_terminus_extension_uses_shared_recipe_run_runner_and_publication(tmp_path, monkeypatch) -> None:
    # Replace only process launch and the remote trial. Rendering, model
    # binding, Harbor's agent contract, scoring, selection and commit are real.
    pytest.importorskip("reef_eval")
    pytest.importorskip("harbor")
    from types import SimpleNamespace

    from harbor.agents.terminus_2 import Terminus2
    from harbor.models.trial.config import TrialConfig
    from harbor.utils.import_path import import_class
    from reef_terminus import runner

    from reef.execution.sandbox.bwrap import BwrapExecutor
    from reef.execution.sandbox.process import ISOLATION_ENV, ProcessOutcome

    code = (RECIPE / "results" / "reef_harness.py").read_text()
    proposed = HarnessTree({**SEED.files, "extensions/agent.py": code})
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
                assert "MANDATORY FALSIFICATION CHECKPOINT" in cls._get_completion_confirmation_message(
                    object.__new__(cls), "output"
                )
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
    config = meta_harness_sections(tmp_path, adapter="terminus")
    evolution = config["evolution"]
    config["harness"].pop("binary")
    run_sandbox = {
        "provider": "host",
        "egress_hosts": ["api.e2b.dev"],
        "env_from": ["REEF_TERMINUS_ENVIRONMENT", "E2B_API_KEY"],
    }
    evolution["evaluation"].update(task_timeout_s=17, forbid_residue=True, tasks=["test/hello-world"])
    environ = {"REEF_TERMINUS_ENVIRONMENT": "e2b", "E2B_API_KEY": "test-only"}
    recipe = build_recipe(config["implementation"], environ, config=config)
    recipe, live = rebuilt_recipe(
        recipe,
        configured_live(
            recipe,
            LiveObjects(runtime=served_runtime()),
            environ,
            config["harness"],
            sandbox={"harness_runs": run_sandbox},
        ),
        scorer=resolve_task_scorer(lambda task, result: result.trajectory[0]["reward"]),
        models={"proposer": QueueChat(proposal_reply(SEED, proposed))},
    )
    dispatcher = harness_dispatcher(tmp_path, recipe, live, hold_local_cycles=True)
    try:
        scenario = dispatcher.lifecycle.registry.get_or_create("terminus-meta")
        report_once(scenario, "1")
        assert drive_job(scenario).metrics["selected"] is True
        assert next((tmp_path / "repository").rglob("extensions/agent.py")).read_text() == code
    finally:
        dispatcher.close()
    assert len(agents) == len(launches) == 2
    assert sum(bool(agent.import_path) for agent in agents) == 1
    assert all(not root.exists() for root in launches)


def test_the_agent_folder_is_the_upstream_proposer_as_a_method_made_of_prompts() -> None:
    """agent/ holds a prompt for the deployment's coding agent and no tree of its own: the search is the history."""
    folder = RECIPE / "agent"
    method = AgentMethod.from_config({"prompts": str(folder), "model": "proposer"})
    assert "{history}" in method.start and method.resume is None and method.tree == HarnessTree({})
