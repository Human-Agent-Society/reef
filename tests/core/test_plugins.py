"""The one plugin form: a class reference, an optional config mapping, and ``from_config``."""

from __future__ import annotations

import logging
from types import SimpleNamespace

import pytest

from reef.core import plugins
from reef.core.plugins import (
    ConfiguredPlugin,
    PluginConfigError,
    PluginReference,
    import_plugin_class,
    resolve_plugin_class,
    warn_older_plugin_class,
)
from reef.evaluation.harness.scoring import TaskScorer, VerifierRewardScorer
from reef.samples.base import NoSamples, Samples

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


@pytest.mark.unit
def test_a_setting_is_a_class_reference_or_a_mapping_with_the_config_of_from_config() -> None:
    reference = f"{MODULE}:FixedScore"
    for setting, value in ((reference, 0.0), ({"module": reference, "config": {"value": 0.5}}, 0.5)):
        scorer = TaskScorer.from_setting(setting, setting="evolution.evaluation.scorer")
        assert isinstance(scorer, FixedScore) and scorer.value == value


@pytest.mark.unit
def test_a_reference_is_checked_without_building_the_plugin() -> None:
    reference = TaskScorer.reference(f"{MODULE}:NeedsArgument", setting="evolution.evaluation.scorer")
    assert reference == PluginReference(NeedsArgument)


@pytest.mark.unit
def test_python_callers_may_pass_a_built_instance() -> None:
    scorer = VerifierRewardScorer()
    assert TaskScorer.from_setting(scorer, setting="evolution.evaluation.scorer") is scorer


@pytest.mark.unit
def test_the_default_from_config_refuses_config() -> None:
    with pytest.raises(PluginConfigError, match="VerifierRewardScorer takes no config, got threshold"):
        VerifierRewardScorer.from_config({"threshold": 1})
    assert isinstance(VerifierRewardScorer.from_config({}), ConfiguredPlugin)


@pytest.mark.unit
@pytest.mark.parametrize(
    ("setting", "match"),
    [
        (None, r"must be 'package\.module:ClassName' or a mapping"),
        ("no-colon", r"must be 'package\.module:ClassName'"),
        (f"{MODULE}:Missing", r"cannot import evolution\.evaluation\.scorer"),
        (f"{MODULE}:plain_function", r"must name a class that inherits TaskScorer"),
        ("reef.train.harness_backend.contract:HarnessAlgorithm", r"must name a class that inherits TaskScorer"),
        (f"{MODULE}:AbstractScorer", r"names an abstract class"),
        ({"module": f"{MODULE}:FixedScore", "extra": 1}, r"unknown key\(s\) extra"),
        ({"module": f"{MODULE}:FixedScore", "config": []}, r"evolution\.evaluation\.scorer\.config must be a mapping"),
    ],
)
def test_an_unusable_setting_is_refused(setting, match) -> None:
    with pytest.raises(PluginConfigError, match=match):
        TaskScorer.from_setting(setting, setting="evolution.evaluation.scorer")


@pytest.mark.unit
def test_a_name_resolves_as_a_built_in_then_an_entry_point_then_a_reference(monkeypatch) -> None:
    def installed(*, group, name):
        assert group == "reef.test_scorers"
        return (SimpleNamespace(value=f"{MODULE}:NeedsArgument"),) if name in ("installed", "fixed") else ()

    monkeypatch.setattr(plugins, "entry_points", installed)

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


@pytest.mark.unit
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
    monkeypatch.setattr(plugins, "entry_points", lambda *, group, name: (point, point) if name == "twice" else ())
    with pytest.raises(PluginConfigError, match=match):
        resolve_plugin_class(
            name,
            builtins={"fixed": FixedScore},
            entry_point_group="reef.test_scorers",
            base=TaskScorer,
            setting="scorer",
        )


@pytest.mark.unit
def test_older_plugin_reference_warns_once_and_resolves_current_class(caplog: pytest.LogCaptureFixture) -> None:
    older_scorer = "reef.evaluation.harness:VerifierRewardScorer"
    current_scorer = "reef.evaluation.harness.scoring:VerifierRewardScorer"
    older_samples = "reef.samples:NoSamples"
    current_samples = "reef.samples.base:NoSamples"
    warn_older_plugin_class.cache_clear()
    try:
        with caplog.at_level(logging.WARNING, logger="reef.core.plugins"):
            assert import_plugin_class(older_scorer, TaskScorer, setting="scorer") is VerifierRewardScorer
            assert import_plugin_class(older_scorer, TaskScorer, setting="scorer") is VerifierRewardScorer
            assert len(caplog.records) == 1
            first = caplog.records[0]
            assert first.levelno == logging.WARNING
            assert older_scorer in first.getMessage()
            assert current_scorer in first.getMessage()

            assert import_plugin_class(older_samples, Samples, setting="samples") is NoSamples
            assert len(caplog.records) == 2
            second = caplog.records[1]
            assert second.levelno == logging.WARNING
            assert older_samples in second.getMessage()
            assert current_samples in second.getMessage()

            caplog.clear()
            assert import_plugin_class(current_scorer, TaskScorer, setting="scorer") is VerifierRewardScorer
            assert caplog.records == []
    finally:
        warn_older_plugin_class.cache_clear()
