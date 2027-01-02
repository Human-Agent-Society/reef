"""The one plugin form: a class reference, an optional config mapping, and ``from_config``."""

from __future__ import annotations

import logging
from types import SimpleNamespace

import pytest

from reef.core import plugin_references
from reef.core.plugins import (
    ConfiguredPlugin,
    PluginConfigError,
    PluginReference,
    import_plugin_class,
    resolve_plugin_class,
    warn_older_plugin_class,
)
from reef.evaluation.harness.scoring import TaskScorer, VerifierRewardScorer

MODULE = "tests.core.test_plugins"


class FixedScore(TaskScorer):
    def __init__(self, value: float = 0.0) -> None:
        self.value = value

    @classmethod
    def from_config(cls, config):
        return cls(float(config.get("value", 0.0)))

    def score(self, task, result):
        return self.value


class NeedsArgument(TaskScorer):
    def __init__(self, value: float) -> None:
        self.value = value

    def score(self, task, result):
        return self.value


class AbstractScorer(TaskScorer):
    pass


def plain_function(task, result):
    return 1.0


@pytest.mark.integration
def test_reference_configuration_and_built_plugins_agree_when_scoring():
    target = f"{MODULE}:FixedScore"
    for value in (-1.5, 0.0, 0.5, 3.0):
        spec = {"module": target, "config": {"value": value}}
        scorer = TaskScorer.from_setting(spec, setting="evaluation.scorer")
        assert isinstance(scorer, FixedScore)
        assert scorer.score(None, None) == value
        assert TaskScorer.from_setting(scorer, setting="evaluation.scorer") is scorer
    assert TaskScorer.from_setting(target, setting="evaluation.scorer").score(None, None) == 0.0

    # Resolving an entry point must not call the plugin's constructor.
    reference = TaskScorer.reference(f"{MODULE}:NeedsArgument", setting="evaluation.scorer")
    assert reference == PluginReference(NeedsArgument)
    assert reference.plugin_class(1).score(None, None) == 1
    verifier = VerifierRewardScorer.from_config({})
    assert isinstance(verifier, ConfiguredPlugin)
    assert TaskScorer.from_setting(verifier, setting="evaluation.scorer") is verifier
    with pytest.raises(PluginConfigError, match="VerifierRewardScorer takes no config, got threshold"):
        VerifierRewardScorer.from_config({"threshold": 1})


@pytest.mark.integration
@pytest.mark.parametrize(
    ("setting", "match"),
    [
        (None, r"must be 'package\.module:ClassName' or a mapping"),
        ("no-colon", r"must be 'package\.module:ClassName'"),
        (f"{MODULE}:Missing", r"cannot import evaluation\.scorer"),
        (f"{MODULE}:plain_function", r"must name a class that inherits TaskScorer"),
        ("reef.train.harness_backend.contract:HarnessAlgorithm", r"must name a class that inherits TaskScorer"),
        (f"{MODULE}:AbstractScorer", r"names an abstract class"),
        ({"module": f"{MODULE}:FixedScore", "extra": 1}, r"unknown key\(s\) extra"),
        ({"module": f"{MODULE}:FixedScore", "config": []}, r"evaluation\.scorer\.config must be a mapping"),
    ],
)
def test_an_unusable_setting_is_refused(setting, match) -> None:
    with pytest.raises(PluginConfigError, match=match):
        TaskScorer.reference(setting, setting="evaluation.scorer")
    with pytest.raises(PluginConfigError, match=match):
        TaskScorer.from_setting(setting, setting="evaluation.scorer")


@pytest.mark.integration
def test_a_name_resolves_as_a_built_in_then_an_entry_point_then_a_reference(monkeypatch, tmp_path) -> None:
    metadata = tmp_path / "scorers-1.0.dist-info"
    metadata.mkdir()
    (metadata / "METADATA").write_text("Name: scorers\nVersion: 1.0\n")
    (metadata / "entry_points.txt").write_text(
        f"[reef.test_scorers]\nfixed = {MODULE}:NeedsArgument\ninstalled = {MODULE}:NeedsArgument\n"
    )
    monkeypatch.syspath_prepend(str(tmp_path))

    def resolved(name: str) -> type[TaskScorer]:
        return resolve_plugin_class(
            name,
            builtins={"fixed": FixedScore, "lazy": f"{MODULE}:FixedScore"},
            entry_point_group="reef.test_scorers",
            base=TaskScorer,
            setting="scorer",
        )

    # A built-in name wins over an entry point of the same name.
    assert resolved("fixed") is FixedScore and resolved("lazy") is FixedScore
    assert resolved("installed") is NeedsArgument
    assert resolved(f"{MODULE}:NeedsArgument") is NeedsArgument
    assert resolved("installed")(2.5).score(None, None) == 2.5


@pytest.mark.property
@pytest.mark.parametrize(
    "name, match",
    [
        ("other", "unknown scorer 'other'; use one of: fixed, an installed reef.test_scorers entry point, 'pack"),
        ("twice", "ambiguous scorer 'twice': 2 reef.test_scorers entry points"),
        (f"{MODULE}.FixedScore", "unknown scorer"),
        ("", "scorer must be a non-empty string"),
    ],
)
def test_a_name_that_selects_no_class_is_refused(monkeypatch, name, match) -> None:
    point = SimpleNamespace(value=f"{MODULE}:FixedScore")
    monkeypatch.setattr(
        plugin_references, "entry_points", lambda *, group, name: (point, point) if name == "twice" else ()
    )
    for builtins in ({"fixed": FixedScore}, {"fixed": f"{MODULE}:FixedScore"}):
        with pytest.raises(PluginConfigError, match=match):
            resolve_plugin_class(
                name,
                builtins=builtins,
                entry_point_group="reef.test_scorers",
                base=TaskScorer,
                setting="scorer",
            )


@pytest.mark.integration
def test_older_plugin_reference_warns_once_and_resolves_current_class(caplog: pytest.LogCaptureFixture) -> None:
    older_scorer = "reef.evaluation.harness:VerifierRewardScorer"
    current_scorer = "reef.evaluation.harness.scoring:VerifierRewardScorer"
    warn_older_plugin_class.cache_clear()
    try:
        with caplog.at_level(logging.WARNING, logger="reef.core.plugins"):
            for target in (older_scorer, current_scorer, older_scorer):
                assert import_plugin_class(target, TaskScorer, setting="scorer") is VerifierRewardScorer
                instance = TaskScorer.from_setting({"module": target}, setting="scorer")
                assert isinstance(instance, VerifierRewardScorer)
            assert len(caplog.records) == 1
            first = caplog.records[0]
            assert first.levelno == logging.WARNING
            assert older_scorer in first.getMessage()
            assert current_scorer in first.getMessage()

            caplog.clear()
            assert import_plugin_class(current_scorer, TaskScorer, setting="scorer") is VerifierRewardScorer
            assert caplog.records == []
    finally:
        warn_older_plugin_class.cache_clear()
