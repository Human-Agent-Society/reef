"""The SDFT recipe directory and its quickstart: what Reef makes of the reports with a demonstration, without a GPU.

The recipe's script writes the teacher request of each report and trains the ``sdft`` objective. The page "Evolve a
model" (``docs/user-guide/evolve-your-model.rst``) shows the values that these tests check.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

from reef.config.parsing import service_config_from_mapping
from tests.support.config_helpers import load_deployment
from tests.support.records import inference, report
from tests.support.round_scripts import ServedReef, registered_trajectories, run_round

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


@pytest.mark.integration
def test_the_quickstart_round_uses_the_address_and_directory_from_the_deployed_config(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("REEF_TOKEN", "test-token")
    settings = service_config_from_mapping(load_deployment(QUICKSTART / "serve.yaml"))
    assert settings.recipe_sources is not None
    assert settings.recipe_api_url == "http://host.docker.internal:8900"

    assert settings.recipe_sources["module"] == "reef.plugins.recipe_host:DirectorySources"
    assert Path(settings.recipe_sources["config"]["path"]).name == "recipe-sources"
    alternate = tmp_path / "serve.yaml"
    alternate.write_text((QUICKSTART / "serve.yaml").read_text().replace("8900", "9001"))
    settings2 = service_config_from_mapping(load_deployment(alternate))
    assert settings2.recipe_api_url == f"http://host.docker.internal:{settings2.port}"
    assert settings2.recipe_sources == settings.recipe_sources
    assert settings.port == 8900


@pytest.mark.property
@settings(max_examples=30, deadline=None)
@given(pages=st.lists(st.lists(st.one_of(st.none(), st.integers(-10, 10)), max_size=5), min_size=1, max_size=6))
@example(pages=[[1], [0], [None]])
@example(pages=[[], [None], []])
def test_the_newest_reported_loss_is_independent_of_commit_page_boundaries(pages) -> None:
    import runpy
    from unittest.mock import Mock

    import reef_client

    client = Mock()
    client.get.return_value = {"state": "ready"}
    client.inference_with_record.return_value = ({"choices": [{"message": {"content": "ok"}}]}, "id")
    with pytest.MonkeyPatch.context() as monkeypatch:
        monkeypatch.setattr(reef_client, "ReefClient", lambda *args, **kwargs: client)
        monkeypatch.setenv("REEF_TOKEN", "test-token")
        monkeypatch.setenv("SDFT_STEPS", "0")
        last_loss = runpy.run_path(str(QUICKSTART / "client.py"))["last_loss"]

    losses = [loss for page in pages for loss in page if loss is not None]
    endpoint = "/reef/scenarios/sdft-quickstart/commits"
    for partition in (pages, [[item for page in pages for item in page]]):
        client.get.reset_mock()
        client.get.side_effect = [
            {
                "commits": [{"metrics": None if loss is None else {"train/loss": loss}} for loss in page],
                "next_after_commit_number": 50 * i if i < len(partition) else None,
            }
            for i, page in enumerate(partition, 1)
        ]
        assert last_loss() == (losses[-1] if losses else None)
        assert [call.args[0] for call in client.get.call_args_list] == [endpoint] + [
            f"{endpoint}?after_commit_number={50 * i}" for i in range(1, len(partition))
        ]
