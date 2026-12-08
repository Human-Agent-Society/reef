from __future__ import annotations

from reef.control.recipe.config import load_recipe_config


def test_recipe_loader_preserves_environment_references(tmp_path, monkeypatch) -> None:
    path = tmp_path / "demo.yaml"
    path.write_text(
        "recipe:\n  implementation: reef.control.recipe.harness:HarnessEvolutionRecipe\n"
        "  config:\n    evolution:\n      tasks: ['Print ${MODEL_ID} and ${UNSET_VAR}']\n"
        "inference:\n  upstream-model: ${MODEL_ID}\n"
    )
    monkeypatch.setenv("MODEL_ID", "process-model")

    config = load_recipe_config(path)

    assert config["model"]["path"] == "${MODEL_ID}"
    assert config["evolution"]["tasks"] == ["Print ${MODEL_ID} and ${UNSET_VAR}"]
