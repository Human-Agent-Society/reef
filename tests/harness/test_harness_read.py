from __future__ import annotations

from contextlib import closing

import pytest
from tests.support.coordination import memory_coordination
from tests.support.fixed_recipe import FixedRecipe
from tests.support.harness_jobs import configured_live, evolution_config
from tests.support.runtime_stubs import DeclaredFacts

from reef.artifact.artifact import Artifact, ArtifactNotFoundError
from reef.artifact.backend import DefaultStart
from reef.artifact.components import ScenarioComponents
from reef.artifact.memory import InMemoryRepositoryBackend
from reef.control.assembly import assemble_dispatcher
from reef.control.dispatcher import Dispatcher
from reef.control.operations.harness import harness_manifest
from reef.control.recipe.base import Recipe
from reef.control.recipe.harness import HarnessEvolutionRecipe
from reef.control.recipe.loading import load_recipe
from reef.control.scenario.live_objects import LiveObjects, harness_adapter
from reef.core.errors import ScenarioNotFoundError
from reef.harness.adapters import get_adapter
from reef.harness.tree.render import render_tree
from reef.harness.tree.tree import HarnessTree
from reef.storage.sql.scenario.sqlite import SQLiteScenarioStorage
from reef.train.harness_backend.facts import HarnessFacts

#: The files pi reads for a tree that holds only ``rules.md`` with the text ``rule``: its package and empty configs.
PI_RULES_RENDER = render_tree(HarnessTree({"rules.md": "rule"}), get_adapter("pi"))
#: The facts of a deployment that evolves a pi harness: what its component serves is the subject here.
PI_FACTS = HarnessFacts(get_adapter("pi"))


def pull_delivery(rules: str | None) -> LiveObjects:
    """The live objects of a pull-delivery deployment that declares a pi harness, which no job trains: a new
    scenario's root holds ``rules.md`` with the text ``rules``, or no file when ``rules`` is ``None``."""
    start = DefaultStart(files={} if rules is None else {"rules.md": rules})
    return LiveObjects(harness=DeclaredFacts(PI_FACTS.component_spec(), start, name="harness"))


def _dispatcher(tmp_path, *, recipe, live: LiveObjects | None = None) -> Dispatcher:
    dispatcher = assemble_dispatcher(
        InMemoryRepositoryBackend.factory(directory=tmp_path / "repository"),
        live=live,
        local_artifact_dir=tmp_path / "local",
        scenario_storage=SQLiteScenarioStorage(None),
        coordination=memory_coordination(),
        recipes=FixedRecipe(recipe),
    ).start()
    dispatcher.lifecycle.registry.get_or_create("delivery")
    return dispatcher


def test_the_manifest_serves_the_artifact_rendered_or_as_its_source_tree(tmp_path) -> None:
    with closing(_dispatcher(tmp_path, recipe=Recipe(), live=pull_delivery("rule"))) as dispatcher:
        rendered = harness_manifest(dispatcher, "delivery")
        assert rendered["files"] == PI_RULES_RENDER
        assert rendered["artifact_id"]
        assert not {"release_id", "parent_release_id", "content_id"} & rendered.keys()
        source = harness_manifest(dispatcher, "delivery", form="source")
        assert source["files"] == {"rules.md": "rule"} and source["artifact_id"] == rendered["artifact_id"]
        with pytest.raises(ValueError, match="form must be 'rendered', 'source' or 'client'"):
            harness_manifest(dispatcher, "delivery", form="tree")


def test_current_files_rejects_a_weights_scenario_without_materializing(tmp_path, monkeypatch) -> None:
    with closing(_dispatcher(tmp_path, recipe=Recipe())) as dispatcher:

        def fail_materialize(ref):
            raise AssertionError("weights artifact must not be materialized for a files read")

        monkeypatch.setattr(
            dispatcher.lifecycle.registry.get_or_create("delivery").repository, "materialize", fail_materialize
        )
        with pytest.raises(ArtifactNotFoundError, match="its recipe trains no harness"):
            harness_manifest(dispatcher, "delivery")


def test_current_files_never_creates_a_scenario(tmp_path) -> None:
    with (
        closing(_dispatcher(tmp_path, recipe=Recipe(), live=pull_delivery("x"))) as dispatcher,
        pytest.raises(ScenarioNotFoundError, match="unknown scenario 'unknown'"),
    ):
        harness_manifest(dispatcher, "unknown")


def test_manifest_error_distinguishes_a_scenario_without_a_published_tree(tmp_path) -> None:
    # A scenario exists and its recipe has a harness components, but its snapshot holds no tree yet. The message must
    # tell the operator that nothing has been published, not that the components is missing.
    with (
        closing(_dispatcher(tmp_path, recipe=Recipe(), live=pull_delivery(None))) as dispatcher,
        pytest.raises(ArtifactNotFoundError, match="holds no harness tree"),
    ):
        harness_manifest(dispatcher, "delivery")


def test_harness_components_render_the_source_tree_for_their_adapter(tmp_path) -> None:
    root = tmp_path / "artifact"
    root.mkdir()
    (root / "rules.md").write_text("rule", encoding="utf-8")
    components = ScenarioComponents({"harness": PI_FACTS.component_spec()})
    assert components.files_component is not None
    assert components.read_files(Artifact.local(root)) == PI_RULES_RENDER
    empty = tmp_path / "empty"
    empty.mkdir()
    assert components.read_files(Artifact.local(empty)) is None


def test_harness_components_ignore_repository_bookkeeping(tmp_path) -> None:
    """Backend files at the tree root are neither served nor rendered.

    The git-lfs backend commits reef-artifact.json and .gitattributes into
    every version; treating them as harness content would fail every tree
    pulled from a durable repository, since neither is a path of the layout.
    """
    root = tmp_path / "artifact"
    root.mkdir()
    (root / "rules.md").write_text("rule", encoding="utf-8")
    (root / "reef-artifact.json").write_text("{}", encoding="utf-8")
    (root / ".gitattributes").write_text("* text", encoding="utf-8")
    components = ScenarioComponents({"harness": PI_FACTS.component_spec()})
    assert components.files_component is not None
    assert components.read_files(Artifact.local(root)) == PI_RULES_RENDER


def test_scenario_list_names_the_harness_adapter(dispatcher_stack, tmp_path) -> None:
    (tmp_path / "harness").mkdir()
    (tmp_path / "weights").mkdir()
    claude = load_recipe(
        HarnessEvolutionRecipe, {"model": {"path": "small"}, **evolution_config(adapter="claude")}, {}
    )
    harness = dispatcher_stack.enter_context(
        _dispatcher(tmp_path / "harness", recipe=claude, live=configured_live(claude, harness={"adapter": "claude"}))
    )
    weights = dispatcher_stack.enter_context(_dispatcher(tmp_path / "weights", recipe=Recipe()))
    assert [(row["scenario"], row["adapter"]) for row in harness.scenarios.list()] == [("delivery", "claude")]
    assert all("adapter" not in row for row in weights.scenarios.list())
    # A registered scenario that is not in memory, as while it loads or after its preload failed, names it too.
    harness.lifecycle.registry.get_or_create("waiting")
    harness.lifecycle.registry.remove("waiting")
    assert [(row["scenario"], row["loaded"], row["adapter"]) for row in harness.scenarios.list()] == [
        ("delivery", True, "claude"),
        ("waiting", False, "claude"),
    ]


def test_a_deployment_names_the_adapter_of_its_harness_section() -> None:
    config = {"model": {"path": "small"}, **evolution_config(adapter="claude")}
    built = load_recipe(HarnessEvolutionRecipe, config, {})
    assert harness_adapter(configured_live(built, harness={"adapter": "claude"})) == "claude"
    assert harness_adapter(LiveObjects()) is None
