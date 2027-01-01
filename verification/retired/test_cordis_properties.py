"""Exercise Cordis reconciliation and publication before Reef replaced entries with file trees."""

import copy
import importlib
import math
import sys
from dataclasses import dataclass, field
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

from verification.retired.snapshot import functions, source

BACKEND = "reef/train/cordis_backend/backend.py"
names = st.from_regex("[a-z][a-z0-9]{1,9}", fullmatch=True)


@pytest.fixture(scope="module")
def compose():
    """Import the historical package, including the loader and its live event hooks."""
    revision = "5bc5c250f3e3709607a74f0eb7e7d07a7b8c5909"
    with TemporaryDirectory() as tmp:
        package = Path(tmp) / "retired_cordis"
        package.mkdir()
        for stem in ("__init__", "context", "events", "fiber", "loader", "reflect", "registry", "service", "utils"):
            path = f"reef/train/cordis_backend/compose/{stem}.py"
            (package / f"{stem}.py").write_text(source(revision, path), encoding="utf-8")
        with patch.object(sys, "path", [tmp, *sys.path]):
            loader = importlib.import_module("retired_cordis.loader")
        try:
            yield loader
        finally:
            for module in tuple(sys.modules):
                if module == "retired_cordis" or module.startswith("retired_cordis."):
                    del sys.modules[module]


# Fixes: 5bc5c250f, f41b9e244
@settings(max_examples=24, deadline=None)
@given(st.lists(st.tuples(st.integers(0, 6), st.integers(0, 7)), min_size=1, max_size=14))
@example([(0, 3), (3, 0), (0, 2), (3, 1)])
def test_reordering_a_group_survives_a_forced_reconciliation(compose, moves):
    """Move existing entries to any position. The group, its plugin and each entry must agree."""

    def plugin(ctx, config):
        pass

    loader = compose.Loader(compose.Context(), {"skill": plugin}.get)
    order = [f"item{i}" for i in range(7)]
    children = tuple({"id": identifier, "name": "skill", "config": {"title": identifier}} for identifier in order)
    loader.create({"id": "group", "group": True, "config": children})
    group = loader.resolve("group")
    for old, new in moves:
        identifier = order.pop(old)
        order.insert(new, identifier)
        loader.update(identifier, {}, "group", new, move=True)
        loader.update("group", {})
        rows = group.options["config"]
        assert rows is group.subgroup.data is group.fiber.config
        assert [row["id"] for row in rows] == order
        assert all(loader.resolve(row["id"]).options is row for row in rows)
    loader.root.stop()


# Fixes: c641bc6e0
@settings(max_examples=14, deadline=None)
@given(names, names, st.booleans())
def test_an_entry_update_may_change_the_body_but_not_the_kind(kind, content, same_kind):
    cordis = functions(
        "c641bc6e0d20610db707c013cb4c7c5f826c5cc4",
        BACKEND,
        ("CordisBackend",),
        TrainingBackend=object,
        FiberState=SimpleNamespace(ACTIVE="active"),
        MutationError=ValueError,
    )
    loader = Mock()
    loader.resolve.return_value = SimpleNamespace(
        options={"name": kind}, disabled=False, fiber=SimpleNamespace(error=None, state="active")
    )
    backend = object.__new__(cordis.CordisBackend)
    backend._loader = loader
    options = {"name": kind if same_kind else kind + "-other", "config": {"text": content}}
    mutation = SimpleNamespace(id="item", op="update", options=options)
    if same_kind:
        backend._apply(mutation)
        loader.update.assert_called_once_with("item", options)
    else:
        with pytest.raises(ValueError, match="cannot change the entry's kind"):
            backend._apply(mutation)
        loader.update.assert_not_called()


# Fixes: 07dfa883e, 6fa31dc5f
@settings(max_examples=15, deadline=None)
@given(st.integers(1, 200), st.lists(names, unique=True, min_size=1, max_size=7))
def test_durable_commit_restores_a_detached_tree_and_discards_only_its_own_render(step, identifiers):
    """No other render of an overlapping step is discarded. Later edits leave the commit untouched."""
    cordis = functions(
        "07dfa883e34e6d4c7528e7f697fa7a872d928758",
        BACKEND,
        ("CordisBackend",),
        CandidateBackend=type("CandidateBackend", (), {}),
        ProposalValidator=type("ProposalValidator", (), {}),
        StepRecords=type("StepRecords", (), {}),
        StepProgressReader=type("StepProgressReader", (), {}),
        copy=copy,
        EVALUATION_SIDES=(),
    )
    rendered, other = Mock(), Mock()
    live = Mock()
    backend = SimpleNamespace(
        _loader=SimpleNamespace(root=live), _rendered_publications={step: rendered, step + 1: other}
    )
    entries = [{"id": name, "config": {"title": name}} for name in identifiers]
    state = {"steps": step, "entries": entries}
    cordis.CordisBackend.commit_applied(backend, state)
    live.update.assert_called_once_with(entries)
    live.update.call_args.args[0][0]["config"]["title"] = "edited"
    assert state["entries"][0]["config"]["title"] == identifiers[0]
    cordis.CordisBackend.commit_applied(backend, state)
    rendered.discard.assert_called_once_with()
    other.discard.assert_not_called()
    assert backend._rendered_publications == {step + 1: other}


# Fixes: a9a9ae211
@settings(max_examples=14, deadline=None)
@given(names, st.integers(1, 600), st.integers(1, 6))
def test_cordis_recipe_passes_the_desired_executor_and_run_limits_to_its_backend(name, timeout, repeats):
    factory = Mock()
    trainer = Mock()
    recipe = functions(
        "a9a9ae2112ca62991e892897f68f1c75aa73d7c9",
        "reef/train/cordis_backend/recipe.py",
        ("CordisRecipe",),
        Recipe=object,
        dataclass=dataclass,
        field=field,
        config_field=lambda value: value,
        ScoreComparisonSelector=Mock,
        CordisBackend=factory,
        get_adapter=Mock(),
        Trainer=trainer,
        DefaultCandidateEvaluationPlugin=Mock(),
    )
    executor = SimpleNamespace(name=name)
    options = Mock(executor=executor, episode_timeout_s=timeout, episode_repeats=repeats)
    recipe.CordisRecipe.build(options, "demo", Mock())
    assert factory.call_args.kwargs["executor"] is executor
    assert factory.call_args.kwargs["episode_timeout_s"] == timeout
    assert factory.call_args.kwargs["episode_repeats"] == repeats
    assert trainer.build.call_args.kwargs["training_backend"] is factory.return_value


# Fixes: 40d4c6ccb
@settings(max_examples=10, deadline=None)
@given(names, st.lists(st.tuples(names, st.booleans()), max_size=5))
@example("pi", [("skill", True), ("command", False)])
@example("pi", [])
def test_fresh_recipe_serves_the_enabled_seed_and_the_configured_model_before_any_training(model, entries):
    renderer = Mock(return_value={"rules.md": "Use the seed."})
    recipe = functions(
        "40d4c6ccb8f5e84e30a46e03b67198ef914d894a",
        "reef/train/cordis_backend/recipe.py",
        ("CordisRecipe",),
        Recipe=object,
        dataclass=dataclass,
        field=field,
        config_field=lambda value: value,
        ScoreComparisonSelector=Mock,
        render_composition=renderer,
        get_adapter=lambda name: name,
        create_harness_surface=lambda **kwargs: kwargs,
    ).CordisRecipe
    seed = tuple(
        {"name": name, "config": {"index": i}, "disabled": disabled} for i, (name, disabled) in enumerate(entries)
    )
    instance = SimpleNamespace(seed=seed, adapter="pi", model_name=model)
    surface = recipe.build_surface(instance, "demo")
    assert surface == {"seed_entries": seed, "served_model": model}
    files = recipe.base_artifact_files(instance)
    if not entries:
        assert files is None
        renderer.assert_not_called()
    else:
        assert files == {"rules.md": "Use the seed."}
        enabled = tuple((name, {"index": i}) for i, (name, disabled) in enumerate(entries) if not disabled)
        renderer.assert_called_once_with(enabled, "pi")


# Fixes: ceefbabbd
@settings(max_examples=12, deadline=None)
@given(names, st.booleans(), st.sampled_from(["error", "complete", None]))
@example("helper", True, None)
@example("helper", False, "complete")
def test_cordis_distinguished_a_failed_turn_from_a_real_zero_score(agent, sub_error, root_reason):
    """This historical policy ranked errors below zero. Current harness scoring has since changed."""
    backend = functions(
        "ceefbabbd917ccd8d99420b7bd60509247f2e49c",
        BACKEND,
        ("CordisBackend", "_stage_path", "_ScoredEpisode"),
        TrainingBackend=object,
        Mapping=dict,
        math=math,
        dataclass=dataclass,
        field=field,
        FailureObservation=SimpleNamespace,
        _agent_work=lambda trajectory: {},
    ).CordisBackend
    trajectory = []
    if sub_error:
        trajectory.extend(
            [
                {"type": "session", "data": {"agent": f"agent-{agent}"}},
                {"type": "turn/end", "data": {"reason": {"kind": "error", "error": {"code": "child"}}}},
            ]
        )
    trajectory.append({"type": "session", "data": {"agent": "root"}})
    if root_reason:
        trajectory.append({"type": "turn/end", "data": {"reason": {"kind": root_reason, "error": {"code": "parent"}}}})
    instance = Mock()
    instance._score_episode.return_value = 0
    result = SimpleNamespace(trajectory=trajectory, residue=(), exit_code=0)
    score = backend._score_result(instance, result, "example")
    if root_reason == "error" or (root_reason is None and sub_error):
        assert score.score is None and score.failure.stage == "graph"
        assert score.failure.cause == ("parent" if root_reason else f"agent agent-{agent}: child")
        instance._score_episode.assert_not_called()
    else:
        assert score.score == 0.0 and score.failure is None
        instance._score_episode.assert_called_once_with("example", result)
