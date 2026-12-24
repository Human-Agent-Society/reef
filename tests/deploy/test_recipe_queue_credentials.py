"""A deployment loads its recipes without the credentials of the work queue. This test ends with the recipe classes."""

from __future__ import annotations

from pathlib import Path

import pytest

from reef.config.settings import ServiceSettings
from reef.control.recipe.base import Recipe
from reef.deploy.server import startup_recipes


CLIENT_ENV = {
    "REEF_QUEUE_URL": "https://data.example.test/reef",
    "REEF_QUEUE_DEPLOYMENT": "example-deployment",
    "REEF_QUEUE_TOKEN": "private-queue-token",
}


def test_recipe_loading_and_stages_do_not_receive_queue_credentials(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    environment = {
        **CLIENT_ENV,
        "REEF_QUEUE_TOKENS": '{"control":"server-role-secret"}',
        "MODEL_API_KEY": "recipe-provider-secret",
    }
    loader = startup_recipes.DeploymentRecipes(service_settings(tmp_path), environment)
    received: list[dict[str, str]] = []

    def load_recipe(recipe, settings, environ):
        received.append(dict(environ))
        return Recipe()

    monkeypatch.setattr(startup_recipes, "recipe_of", load_recipe)
    loader.load({"implementation": "recipe"})
    assert received == [dict(loader.stage_environ())]
    assert "REEF_QUEUE_TOKEN" not in received[0]
    assert "REEF_QUEUE_TOKENS" not in received[0]
    assert received[0]["MODEL_API_KEY"] == "recipe-provider-secret"
    assert environment["REEF_QUEUE_TOKEN"] == CLIENT_ENV["REEF_QUEUE_TOKEN"]
    assert environment["REEF_QUEUE_TOKENS"] == '{"control":"server-role-secret"}'
    environment["REEF_QUEUE_TOKEN"] = "changed-after-loading"
    assert "changed-after-loading" not in repr(loader)


def service_settings(directory: Path) -> ServiceSettings:
    return ServiceSettings(
        agent_record_dir=str(directory / "records"),
        task_file_dir=str(directory / "tasks"),
        artifact_work_dir=str(directory / "work"),
        artifact_cache_dir=str(directory / "cache"),
        artifact_backend={
            "module": "tests.support.artifact_backend_plugin:MemoryArtifactBackend",
            "config": {"label": "queue-transport"},
        },
        tokens=("public-service-token",),
    )
