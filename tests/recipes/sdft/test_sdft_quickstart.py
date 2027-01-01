"""The SDFT recipe directory and its quickstart: what Reef makes of the reports with a demonstration, without a GPU.

The recipe's script writes the teacher request of each report and trains the ``sdft`` objective. The page "Evolve a
model" (``docs/user-guide/evolve-your-model.rst``) shows the values that these tests check.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from tests.support.config_helpers import load_deployment
from tests.support.records import inference, report
from tests.support.round_scripts import ServedReef, registered_trajectories, run_round

from reef.config.parsing import service_config_from_mapping

REPO_ROOT = Path(__file__).resolve().parents[3]
SDFT = REPO_ROOT / "recipes" / "sdft"
RECIPE = SDFT / "recipe"
QUICKSTART = SDFT / "examples" / "quickstart"


@pytest.mark.integration
def test_the_quickstart_s_config_trains_one_job_of_four_demonstrated_answers(reef: ServedReef, tmp_path: Path) -> None:
    for index in range(4):
        answer = {"role": "assistant", "content": f"It is {index + 30}."}
        called = inference(
            f"i{index}",
            scenario="s",
            messages=[{"role": "user", "content": f"What is {index} + 30?"}],
            response={"choices": [{"message": answer, "finish_reason": "stop"}]},
        )
        reef.dispatcher.records.accept_record(called)
        demonstration = {"teacher_context": f"Answer: {index + 30}"}
        reef.dispatcher.records.accept_record(report(f"r{index}", f"i{index}", scenario="s", metadata=demonstration))
    config = json.loads((QUICKSTART / "config.json").read_text())
    run_id = run_round(tmp_path, reef, "sdft", config)

    made = {
        trajectory["trajectory_id"]: trajectory
        for trajectory in registered_trajectories(reef, run_id, "round-0-reports-0")
    }
    assert sorted(made) == ["i0", "i1", "i2", "i3"]
    assert [(step["source"], step["message"]) for step in made["i0"]["steps"]] == [
        ("user", "What is 0 + 30?"),
        ("agent", "It is 30."),
    ]
    (teacher,) = made["i0"]["extra"]["reef"]["teacher"]["messages"]
    assert teacher["content"].startswith("What is 0 + 30?\n\n") and "\nAnswer: 30\n" in teacher["content"]
    # One job of the sdft objective trains them, with the algorithm options and the Slime options of the run's config.
    assert len(reef.wait_for_job().samples) == 4
    (job,) = reef.component.submitted
    asked = config["job_parameters"]
    assert {name: job.parameters[name] for name in ("objective", *asked)} == {"objective": "sdft", **asked}


@pytest.mark.unit
def test_the_quickstart_keeps_recipe_directories_and_gives_the_rounds_its_address(monkeypatch) -> None:
    monkeypatch.setenv("REEF_TOKEN", "test-token")
    settings = service_config_from_mapping(load_deployment(QUICKSTART / "serve.yaml"))
    assert settings.recipe_sources is not None
    assert settings.recipe_api_url == "http://host.docker.internal:8900"


@pytest.mark.unit
def test_last_loss_follows_the_commit_cursor_and_keeps_a_loss_from_an_earlier_page(monkeypatch) -> None:
    import runpy
    from unittest.mock import Mock

    import reef_client

    client = Mock()
    client.get.return_value = {"state": "ready"}
    client.inference_with_record.return_value = ({"choices": [{"message": {"content": "ok"}}]}, "id")
    monkeypatch.setattr(reef_client, "ReefClient", lambda *args, **kwargs: client)
    monkeypatch.setenv("REEF_TOKEN", "test-token")
    monkeypatch.setenv("SDFT_STEPS", "0")
    last_loss = runpy.run_path(str(QUICKSTART / "client.py"))["last_loss"]
    client.get.side_effect = [
        {"commits": [{"metrics": {"train/loss": 1}}], "next_after_commit_number": 50},
        {"commits": [{"metrics": {"train/loss": 0}}], "next_after_commit_number": 100},
        {"commits": [{"metrics": None}], "next_after_commit_number": None},
    ]
    assert last_loss() == 0
    assert [call.args[0].split("?")[-1] for call in client.get.call_args_list[-2:]] == [
        "after_commit_number=50",
        "after_commit_number=100",
    ]
