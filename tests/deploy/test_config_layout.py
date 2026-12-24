"""Configuration file layout and native backend transport public contracts."""

from __future__ import annotations

import argparse
import dataclasses
import importlib
import re
from pathlib import Path

import pytest
import yaml

from reef.config.layout import (
    RECIPE_SECTIONS,
    component_config_arguments,
    name_recipe_classes,
    normalize_component_config,
    normalize_component_layout,
    translate_layout,
    translate_references,
)
from reef.config.loading import load_config
from reef.config.parsing import (
    check_component_sections,
    mounted_recipe_settings,
    normalize_service_config,
    service_config_from_mapping,
)
from reef.control.recipe.base import Recipe, WeightTrainingRecipe
from reef.control.recipe.stages import PipelineSettings
from reef.core.activation import ActivationRule
from reef.core.errors import DeployConfigError
from reef.core.plugins import import_plugin_class
from reef.deploy import orchestrator
from reef.deploy.cli import _apply_overrides, _parse_overrides
from reef.evaluation.activation import (
    AlwaysActivate,
    EvaluationActivation,
    activation_reference,
    build_activation_rule,
)
from reef.protocol.reports import Report

REPO_ROOT = Path(__file__).resolve().parents[2]
from reef.execution.executor.arguments import native_arguments


def test_public_layout_and_cli_preserve_values_and_opaque_options():
    config = translate_layout(
        {
            "reef": {"port": 8000, "tokens": ["001"]},
            "inference": {
                "options": {"mem_fraction_static": 0.8, "trust-remote-code": True},
            },
            "training": {"options": {"lr": 1e-6, "optimizer": "adam"}},
            "storage": {"agent-record-dir": ".reef/data"},
        }
    )
    overrides = _parse_overrides(
        [
            "--reef.port",
            "9000",
            "--inference.options.mem-fraction-static",
            "0.6",
            "--inference.options.trust-remote-code",
            "false",
            "--training.options.lr",
            "2e-6",
        ]
    )
    config = normalize_service_config(_apply_overrides(config, overrides))
    settings = service_config_from_mapping(config)
    assert settings.port == 9000 and settings.tokens == ("001",)
    assert settings.agent_record_dir == ".reef/data"
    assert native_arguments(settings.inference_options) == ["--mem-fraction-static=0.6"]
    assert native_arguments(settings.training_backend_options) == ["--lr=2e-6", "--optimizer=adam"]


def test_request_handler_configuration_is_independent_of_native_backend_selection():
    config = translate_layout(
        {
            "inference": {
                "backend": "sglang",
                "handler-factory": "example.handlers:InitialHandler",
                "handler-config": {"tool_call_parser": "qwen25"},
                "options": {"mem-fraction-static": 0.8},
            },
        }
    )
    overrides = _parse_overrides(
        [
            "--inference.handler-factory",
            "example.handlers:SelectedHandler",
            "--inference.handler-config",
            '{"tool_call_parser": "qwen3"}',
        ]
    )
    normalized = normalize_service_config(_apply_overrides(config, overrides))
    settings = service_config_from_mapping(yaml.safe_load(yaml.safe_dump(normalized)))

    assert settings.inference_backend == "sglang"
    assert settings.inference_options == {"mem-fraction-static": 0.8}
    assert settings.inference_handler_factory == "example.handlers:SelectedHandler"
    assert settings.inference_handler_config == {"tool_call_parser": "qwen3"}


@pytest.mark.parametrize(
    "value, message",
    [
        ({"service": {}}, "unknown config sections: service"),
        ({"services": []}, "unknown config sections: services"),
        ({"infernce": {}}, "unknown config sections"),
        ({"implementation": "recipe"}, "unknown config sections"),
        ({"reef": {"recipe": "recipe"}}, r"unknown config fields: reef\.recipe"),
        ({"inference": {"model-pth": {}}}, "unknown config fields"),
        ({"inference": {"backend-factory": "example.Factory"}}, "unknown config fields"),
        ({"inference": {"backend-config": {}}}, "unknown config fields"),
        ({"reef": "oops"}, "must be an object"),
        ({"inference": {"upstream-url": "a", "upstream_url": "b"}}, "duplicate"),
    ],
)
def test_invalid_layout_fails(value, message):
    with pytest.raises(DeployConfigError, match=message):
        translate_layout(value)


def test_component_yaml_spelling_and_public_references():
    config = translate_layout(
        {
            "reef": {"port": 9001},
            "execution": {"evolution": {"backend": "uni", "resources": {"cpus-per-worker": 0.5}}},
            "inference": {"options": {"custom": "${reef.port}"}},
        }
    )
    arguments = component_config_arguments(config)
    config = normalize_component_layout(config, arguments)
    config = normalize_component_config(normalize_service_config(config), arguments)
    assert config["execution"]["evolution"]["resources"]["cpus_per_worker"] == 0.5
    assert translate_references(config, arguments)["reef"]["inference_options"]["custom"] == "9001"


def test_native_options_reach_the_backend_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument("--lr", type=float)
    parser.add_argument("--use-critic", action="store_true")
    parser.add_argument("--layers", nargs="+", type=int)
    parser.add_argument("--metadata")
    parser.add_argument("--model")
    arguments = native_arguments(
        {"lr": 1e-6, "use_critic": True, "layers": [1, 2], "metadata": {"key": "value"}, "model": "001"}
    )
    parsed = parser.parse_args(arguments)
    assert parsed.lr == 1e-6 and parsed.use_critic and parsed.layers == [1, 2]
    assert parsed.metadata == '{"key": "value"}' and parsed.model == "001"
    with pytest.raises(SystemExit):
        parser.parse_args(native_arguments({"unknown": 1}))


@pytest.mark.parametrize("options", [{"tp_size": 2}, {"model-path": "other"}, {"port": 8000}])
def test_managed_options_cannot_be_overridden(options):
    with pytest.raises(DeployConfigError, match="managed by Reef"):
        native_arguments(options, reserved={"tp-size", "model-path", "port"})


def test_native_option_aliases_and_object_replacement():
    config = {"reef": {"inference_options": {"mem_fraction_static": 0.8, "other": 2}}}
    result = _apply_overrides(config, {"inference.options.mem-fraction-static": "0.6"})
    assert result["reef"]["inference_options"] == {"mem-fraction-static": "0.6", "other": 2}
    replaced = normalize_service_config(_apply_overrides(result, {"inference.options": "{}"}))
    assert replaced["reef"]["inference_options"] == {}
    with pytest.raises(DeployConfigError, match="duplicate"):
        native_arguments({"foo_bar": 1, "foo-bar": 2})


def test_files_reject_repeated_yaml_keys_with_their_lines(tmp_path):
    path = tmp_path / "config.yaml"
    path.write_text("reef:\n  port: 8000\n  port: 9000\ninference:\n  options:\n    lr: 1\n    lr: 2\n")
    with pytest.raises(
        DeployConfigError, match=r"reef\.port \(lines 2 and 3\); inference\.options\.lr \(lines 6 and 7\)"
    ):
        load_config(path)


@pytest.mark.parametrize(
    "section, field",
    [("reef", "port"), ("reef", "host"), ("inference", "timeout-s"), ("training", "ready-timeout")],
)
def test_null_is_rejected_where_the_field_is_not_optional(tmp_path, section, field):
    raw = {section: {field: None}}
    with pytest.raises(DeployConfigError, match=rf"{section}\.{field} does not accept null"):
        orchestrator.resolve_deployment_config(raw, None, tmp_path / "config.yaml")


def test_null_is_kept_for_optional_fields(tmp_path):
    raw = {"inference": {"upstream-url": "http://localhost:8000", "upstream-api-key": None}}
    config, _ = orchestrator.resolve_deployment_config(raw, None, tmp_path / "config.yaml")
    assert config["reef"]["upstream_api_key"] is None


def test_a_local_engine_without_a_model_starts_with_the_first_scenarios_model(tmp_path):
    raw = {"inference": {"backend": "vllm", "tensor-parallel-size": 2, "options": {"max-model-len": 4096}}}
    config, _ = orchestrator.resolve_deployment_config(raw, None, tmp_path / "config.yaml")
    runtime = config["reef"]["runtime"]
    # The deployment starts only the Reef server; the inference worker starts the engine with a scenario's model.
    assert [process["name"] for process in config["processes"]] == ["reef"]
    assert runtime["type"] == "local_engine" and runtime["health_path"] == "/health"
    command = runtime["command"]
    assert command[command.index("--model") + 1] == "{model_path}"
    assert command[command.index("--served-model-name") + 1] == "{served_model_name}"
    assert command[command.index("--tensor-parallel-size") + 1] == "2" and "--max-model-len=4096" in command
    assert runtime["base_url"] == f"http://127.0.0.1:{command[command.index('--port') + 1]}"
    assert not {"upstream_url", "model_path"} & config["reef"].keys()


@pytest.mark.parametrize(
    "inference, name",
    [
        ({"model-path": "org/model"}, "inference.model-path"),
        ({"model_path": "org/model"}, "inference.model-path"),
        ({"upstream-model": "demo"}, "inference.upstream-model"),
        ({"upstream_model": "demo"}, "inference.upstream-model"),
        ({"remote": {"url": "https://host", "model-path": "org/model"}}, "inference.remote.model-path"),
        ({"remote": {"url": "https://host", "model_path": "org/model"}}, "inference.remote.model-path"),
    ],
)
def test_a_deployment_file_that_names_a_model_is_refused_because_each_scenario_names_its_own(inference, name):
    with pytest.raises(DeployConfigError, match=rf"^{re.escape(name)} was removed: each scenario names its model"):
        translate_layout({"inference": inference})


@pytest.mark.parametrize(
    "flag", ["inference.model-path", "inference.model_path", "inference.upstream-model", "inference.remote.model-path"]
)
def test_a_flag_that_names_the_deployments_model_is_refused(tmp_path, flag):
    raw = {"inference": {"upstream-url": "http://localhost:8000"}}
    with pytest.raises(DeployConfigError, match=rf"^--{re.escape(flag)} was removed: each scenario names its model"):
        orchestrator.resolve_deployment_config(raw, {flag: "org/model"}, tmp_path / "config.yaml")


@pytest.mark.parametrize(
    ("flag", "replacement"),
    [
        ("reef.token", "set reef.tokens to a list of bearer tokens"),
        ("harness.executor", "set sandbox.harness-runs.provider"),
        # A flag below a section that moved is refused as well.
        ("harness.sandbox.egress-hosts", "set sandbox.harness-runs, beside its provider"),
        ("harness.agent.sandbox", "set sandbox.harness-agent.provider"),
        ("generator.environment", "set sandbox.tasks.provider"),
    ],
)
def test_a_flag_of_a_setting_that_moved_names_the_new_setting_as_the_file_does(tmp_path, flag, replacement):
    raw = {"inference": {"upstream-url": "http://localhost:8000"}}
    with pytest.raises(DeployConfigError, match=rf"^--{re.escape(flag)} moved: {re.escape(replacement)}"):
        orchestrator.resolve_deployment_config(raw, {flag: "x"}, tmp_path / "config.yaml")


@pytest.mark.parametrize("flag", ["recipe.jobs.job-samples", "recipe.samples.window", "pipeline.jobs.module"])
def test_a_recipe_flag_is_refused_with_the_name_as_typed(tmp_path, flag):
    raw = {"inference": {"upstream-url": "http://localhost:8000"}}
    with pytest.raises(DeployConfigError, match=rf"^--{re.escape(flag)} sets a recipe"):
        orchestrator.resolve_deployment_config(raw, {flag: "8"}, tmp_path / "config.yaml")


@pytest.mark.parametrize(
    ("flag", "value", "message"),
    [
        # Conversion of one value, null, and a check of ServiceSettings: each names the public setting.
        ("storage.work_max_attempts", "x", "storage.work-max-attempts must be a valid int"),
        ("storage.work-max-attempts", "null", "storage.work-max-attempts must be a valid int"),
        ("storage.work-max-attempts", "0", "storage.work-max-attempts must be at least 1"),
        (
            "storage.agent-record-retention-max-bytes",
            "0",
            "storage.agent-record-retention-max-bytes must be a positive integer",
        ),
        ("storage.artifact-backend", "plain", "storage.artifact-backend must be git_lfs"),
        ("storage.record-database-url", "x", "storage.record-database-url and storage.record-database-schema require"),
        ("evaluation.max-sandboxes", "0", "evaluation.max-sandboxes must be a positive integer"),
        ("reef.recipe-api-url", "x", "reef.recipe-api-url must be an absolute http or https URL"),
        ("reef.console-origins", "[x]", "reef.console-origins must contain exact"),
        ("reef.routing-deployment", "{sr-cpus: 0}", "reef.routing-deployment.sr-cpus must be finite and positive"),
    ],
)
@pytest.mark.parametrize("port", [0, 8900])
def test_a_refused_value_is_named_by_its_public_setting_and_the_file(tmp_path, port, flag, value, message):
    path = tmp_path / "serve.yaml"
    path.write_text(yaml.safe_dump({"reef": {"port": port}, "inference": {"upstream-url": "http://localhost:8000"}}))
    with pytest.raises(DeployConfigError) as refused:
        orchestrator.load_deployment(str(path), {flag: value})
    # Port 0 names a refused address alone, not the value of another setting.
    assert str(refused.value).startswith(f"config {path.resolve()}: ") and message in str(refused.value)


def named_model(name, **entry):
    """The section of a deployment file with the one model ``name`` in ``inference.models``."""
    return {"inference": {"models": {name: {"model": "m", **entry}}}}


@pytest.mark.parametrize(
    ("section", "message"),
    [
        (
            {"harness": {"models": {"t": {"url": "http://u", "model": "m", "api-key-name": "K"}}}},
            "harness.models.t does not take api-key-name; it takes api, api-key, api-key-env, ",
        ),
        ({"harness": {"model-metadata": {"m": {"context-window": 1}}}}, "model metadata requires context-window and"),
        ({"observability": {"wandb": {"group": "g"}}}, "observability.wandb does not take group; it takes "),
        ({"observability": {"tracing": {"url": "u"}}}, "observability.tracing does not take url; it takes "),
        (
            {"harness": {"agent": {"timeout-ss": 30}}},
            "harness.agent takes adapter, binary and timeout-s, not timeout-ss",
        ),
        ({"harness": {"agent": {"timeout-s": 30, "timeout_s": 30}}}, "harness.agent names timeout-s twice"),
        (
            named_model("gpt-5.6", url="http://u"),
            "inference.models names a model 'gpt-5.6'; a name has letters, digits, '_' and '-'",
        ),
        (named_model("a/b", url="http://u"), "inference.models names a model 'a/b'; a name has letters, digits"),
        (named_model("active", url="http://u"), "inference.models may not name a model 'active'"),
        (named_model("served", url="http://u"), "inference.models may not name a model 'served'"),
        (named_model("judge"), "inference.models.judge"),
        (named_model("judge", url="u"), "inference.models.judge.url must be an absolute http or https URL"),
        (named_model("judge", url="http://u", api="soap"), "inference.models.judge"),
        (named_model("judge", url="http://u", token="t"), "inference.models.judge"),
        (named_model("judge", url="http://u", **{"timeout-s": 0}), "inference.models.judge"),
        (named_model("judge", url="http://u", **{"timeout-s": float("inf")}), "inference.models.judge"),
        ({"harness": {"multimodal": {"preset": "nope"}}}, "harness.multimodal.preset must be one of"),
        ({"harness": {"multimodal": {"url": "gw.example"}}}, "harness.multimodal.url must be an absolute http"),
    ],
)
def test_a_key_that_no_component_reads_stops_the_deployment_before_any_process_starts(
    tmp_path, monkeypatch, section, message
):
    def must_not_start(*args, **kwargs):
        raise AssertionError("the deployment started")

    monkeypatch.setattr(orchestrator, "_Stack", must_not_start)
    path = tmp_path / "serve.yaml"
    inference = {"upstream-url": "http://localhost:8000", **section.get("inference", {})}
    path.write_text(yaml.safe_dump({**section, "inference": inference}))
    with pytest.raises(DeployConfigError) as refused:
        orchestrator._run_orchestrator(str(path))
    assert str(refused.value).startswith(f"config {path.resolve()}: {message}")


def test_the_check_of_the_named_models_reads_no_environment(tmp_path):
    """The process that serves inference reads the variable of a key, which can be another process."""
    section = named_model("my-judge", url="https://provider.test", **{"api-key-env": "NO_SUCH_VARIABLE"})
    section["inference"]["upstream-url"] = "http://localhost:8000"
    settings = service_config_from_mapping(orchestrator.resolve_config(section, {}, tmp_path / "serve.yaml").config)
    check_component_sections(settings)
    assert settings.inference_models == section["inference"]["models"]


def test_an_operation_that_reads_no_component_section_does_not_check_it(tmp_path):
    """The standalone inference service, the generator and the router renderer resolve the file alone."""
    path = tmp_path / "serve.yaml"
    raw = {
        "inference": {"upstream-url": "http://localhost:8000"},
        "observability": {"wandb": {"group": "g"}},
        "harness": {"agent": {"timeout-ss": 30}},
    }
    path.write_text(yaml.safe_dump(raw))
    assert orchestrator.load_deployment(str(path), None).resolved["observability"] == raw["observability"]
    assert orchestrator.load_service_settings(path).wandb_config == {"group": "g"}


@pytest.mark.parametrize(
    ("section", "flag", "value", "resolved"),
    [
        (
            {"harness": {"models": {"teacher": {"url": "http://u", "model": "m", "timeout-s": 30}}}},
            "harness.models.teacher.timeout_s",
            "60",
            {"models": {"teacher": {"url": "http://u", "model": "m", "timeout-s": 60}}},
        ),
        # The spelling of a parent key matches too, and the name of a model keeps its own.
        (
            {"harness": {"model-metadata": {"my-model": {"context-window": 1, "reasoning": True}}}},
            "harness.model_metadata.my-model.context_window",
            "2",
            {"model-metadata": {"my-model": {"context-window": 2, "reasoning": True}}},
        ),
        (
            {"harness": {"models": {"my-model": {"url": "http://u"}}}},
            "harness.models.my_model.url",
            "http://v",
            {"models": {"my-model": {"url": "http://u"}, "my_model": {"url": "http://v"}}},
        ),
        ({"harness": {"agent": {"timeout_s": 30}}}, "harness.agent.timeout-s", "60", {"agent": {"timeout_s": 60}}),
        ({"harness": {"state-dir": "a"}}, "harness.state_dir", "b", {"state-dir": "b"}),
        (
            {"harness": {"multimodal": {"api-key-env": "A"}}},
            "harness.multimodal.api_key_env",
            "B",
            {"multimodal": {"api-key-env": "B"}},
        ),
        ({"generator": {"tasks-root": "a"}}, "generator.tasks_root", "b", {"tasks-root": "b"}),
        (
            {"observability": {"wandb": {"group-prefix": "a"}}},
            "observability.wandb.group_prefix",
            "b",
            {"wandb": {"group-prefix": "b"}},
        ),
        (
            {"observability": {"tracing": {"headers": {"x-team": "a"}}}},
            "observability.tracing.headers.x_team",
            "b",
            {"tracing": {"headers": {"x-team": "a", "x_team": "b"}}},
        ),
    ],
)
def test_a_flag_replaces_the_files_value_in_either_spelling_and_keeps_the_users_names(
    tmp_path, section, flag, value, resolved
):
    raw = {"inference": {"upstream-url": "http://localhost:8000"}, **section}
    config = orchestrator.resolve_config(raw, {flag: value}, tmp_path / "serve.yaml").config
    (name,) = section
    assert config[name] == resolved


def test_a_routing_flag_replaces_the_files_value_in_the_other_spelling(tmp_path):
    raw = {
        "inference": {"upstream-url": "http://localhost:8000"},
        "reef": {"routing-deployment": {"sr-cpus": 1}},
    }
    settings = service_config_from_mapping(
        orchestrator.resolve_config(raw, {"reef.routing-deployment.sr_cpus": "2"}, tmp_path / "serve.yaml").config
    )
    assert settings.routing_deployment.sr_cpus == 2


def test_a_flag_of_a_named_model_replaces_the_files_value_and_keeps_the_name(tmp_path):
    raw = named_model("my-judge", url="http://u", **{"timeout-s": 30})
    raw["inference"]["upstream-url"] = "http://localhost:8000"
    resolved = orchestrator.resolve_config(raw, {"inference.models.my-judge.timeout_s": "60"}, tmp_path / "serve.yaml")
    settings = service_config_from_mapping(resolved.config)
    assert settings.inference_models == {"my-judge": {"model": "m", "url": "http://u", "timeout-s": 60}}


def test_a_flag_does_not_hide_a_key_that_the_file_names_twice(tmp_path):
    raw = {
        "inference": {"upstream-url": "http://localhost:8000"},
        "reef": {"routing-deployment": {"sr-cpus": 1, "sr_cpus": 1}},
    }
    with pytest.raises(DeployConfigError, match="names sr-cpus twice, in both spellings"):
        orchestrator.resolve_config(raw, {"reef.routing-deployment.sr-cpus": "2"}, tmp_path / "serve.yaml")


def mounted(recipe):
    """The settings of the recipe object ``recipe`` that a scenario mounts."""
    return mounted_recipe_settings(recipe)


def test_a_mounted_recipe_refuses_null_for_a_field_that_takes_no_null():
    recipe = {"implementation": "reef.plugins.samples:WeightTrainingRecipe", "config": {"training-mode": None}}
    with pytest.raises(DeployConfigError, match="does not accept null"):
        mounted(recipe)


def test_a_deployment_file_holds_no_recipe_section(tmp_path):
    for section in RECIPE_SECTIONS:
        raw = {"inference": {"upstream-url": "http://localhost:8000"}, section: {}}
        with pytest.raises(
            DeployConfigError, match=rf"the deployment file holds no recipe: remove its {section} section"
        ):
            orchestrator.resolve_deployment_config(raw, None, tmp_path / "config.yaml")


@pytest.mark.parametrize(
    ("section", "replacement"),
    [
        ({"harness": {"executor": "local"}}, "harness.executor moved: set sandbox.harness-runs.provider"),
        ({"harness": {"sandbox": {"limits": {}}}}, "harness.sandbox moved: set sandbox.harness-runs"),
        ({"harness": {"agent": {"sandbox": "bwrap"}}}, "harness.agent.sandbox moved: set sandbox.harness-agent"),
        ({"generator": {"tasks-root": "/tmp/t", "environment": "e2b"}}, "generator.environment moved"),
    ],
)
def test_a_setting_that_moved_to_the_sandbox_section_is_refused(tmp_path, section, replacement):
    raw = {"inference": {"upstream-url": "http://localhost:8000"}, **section}
    with pytest.raises(DeployConfigError, match=replacement):
        orchestrator.resolve_deployment_config(raw, None, tmp_path / "config.yaml")


def test_the_sandbox_section_reaches_the_service_settings(tmp_path):
    raw = {
        "inference": {"upstream-url": "http://localhost:8000"},
        "sandbox": {
            "tasks": {"provider": "e2b"},
            "harness-runs": {"provider": "host", "egress_hosts": ["api.e2b.dev"]},
            "harness-agent": {"provider": "none"},
        },
    }
    resolved, _ = orchestrator.resolve_deployment_config(raw, None, tmp_path / "config.yaml")
    settings = service_config_from_mapping(resolved)
    assert settings.task_sandbox_provider == "e2b"
    assert settings.harness_run_sandbox == {"provider": "host", "egress_hosts": ["api.e2b.dev"]}
    assert settings.harness_agent_sandbox == {"provider": "none"}
    provider = {"inference": {"upstream-url": "http://localhost:8000"}}
    defaults = service_config_from_mapping(
        orchestrator.resolve_deployment_config(provider, None, tmp_path / "c.yaml")[0]
    )
    assert (defaults.task_sandbox_provider, defaults.harness_run_sandbox, defaults.harness_agent_sandbox) == (
        "docker",
        {},
        None,
    )


@pytest.mark.parametrize(
    "key",
    ["recipe.implementation", "recipe.jobs.job-samples", "activation.module", "pipeline.jobs.config.job_samples"],
)
def test_reef_serve_refuses_an_override_of_a_recipe_section(tmp_path, key):
    raw = {"inference": {"upstream-url": "http://localhost:8000"}}
    with pytest.raises(DeployConfigError, match="the deployment file holds none"):
        orchestrator.resolve_deployment_config(raw, {key: "x"}, tmp_path / "config.yaml")


def test_a_deployment_file_refuses_a_reference_to_a_recipe_value(tmp_path):
    raw = {
        "training": {"backend": "slime", "options": {"n-samples-per-prompt": "${recipe.samples.rollouts-per-group}"}},
    }
    with pytest.raises(DeployConfigError, match="refers to a recipe"):
        orchestrator.resolve_deployment_config(raw, None, tmp_path / "config.yaml")


def test_recipe_config_refuses_the_removed_artifact_cadence():
    # The training backend's saves decide which versions become artifacts; no recipe setting does.
    recipe = {
        "implementation": "reef.plugins.samples:WeightTrainingRecipe",
        "config": {"checkpoint-every-n-versions": 1},
    }
    with pytest.raises(DeployConfigError, match=r"unknown recipe\.config field: checkpoint_every_n_versions"):
        mounted(recipe)


def test_recipe_config_refuses_a_stage_setting():
    # The training backend owns batch_size; the recipe config has no such field.
    recipe = {"implementation": "reef.plugins.samples:WeightTrainingRecipe", "config": {"batch-size": 4}}
    with pytest.raises(DeployConfigError, match=r"unknown recipe\.config field: batch_size"):
        mounted(recipe)


def test_the_recipe_object_holds_the_settings_of_the_recipe_s_stages_and_algorithm():
    recipe = {
        "implementation": "reef.plugins.samples:WeightTrainingRecipe",
        "samples": {"max-artifact-lag": 2},
        "jobs": {"job-samples": 4},
        "algorithm": {"lambda-alpha": 0.5},
        "pipeline": {"samples": {"module": "reef.samples.scored_rollout:ScoredRolloutSamples"}},
    }
    settings = mounted(recipe)
    # The pipeline section names the samples class; the jobs stage names the recipe's own class (RFC #1861).
    assert settings.pipeline_settings == {
        "samples": {"module": "reef.samples.scored_rollout:ScoredRolloutSamples", "config": {"max-artifact-lag": 2}},
        "jobs": {"module": "reef.train.jobs.distill:DistillJobData", "config": {"job-samples": 4}},
    }
    assert settings.algorithm_options == {"lambda-alpha": 0.5}

    recipe["pipeline"] = {"jobs": {"config": {"job-samples": 2}}}
    with pytest.raises(DeployConfigError, match=r"recipe\.jobs and pipeline\.jobs\.config both set"):
        mounted(recipe)


def test_a_mounted_recipe_refuses_the_older_key_recipe_objective():
    # recipe.objective was the older key of recipe.algorithm (removed by RFC #1918).
    recipe = {"implementation": "reef.plugins.samples:WeightTrainingRecipe", "objective": {"lambda-alpha": 0.5}}
    with pytest.raises(DeployConfigError, match=r"recipe\.objective"):
        mounted(recipe)


@pytest.mark.parametrize(
    ("guide", "least_blocks"),
    [("user-guide/production.rst", 4), ("developer-guide/production-interfaces.rst", 7)],
)
def test_the_settings_that_the_production_guide_shows_are_settings_of_reef(guide, least_blocks):
    """Each YAML block of "Run Reef in production" and of "Production interfaces" holds only sections and keys that
    the deployment layout takes, or, for a block of recipe sections alone, that a recipe object takes. A block that
    shows a harness adapter's descriptor is no deployment file."""
    from pathlib import Path

    from tests.support.guide_code_blocks import code_blocks, holds, stripped_lines

    root = Path(__file__).resolve().parents[2]
    descriptors = [
        stripped_lines(path.read_text(encoding="utf-8"))
        for path in (root / "reef" / "harness" / "adapters").glob("*/adapter.yaml")
    ]
    blocks = [
        block
        for block in code_blocks((root / "docs" / guide).read_text(encoding="utf-8"), "yaml")
        if not any(holds(descriptor, stripped_lines(block)) for descriptor in descriptors)
    ]
    assert len(blocks) >= least_blocks
    for block in blocks:
        # The layout refuses a section or a key that no setting declares.
        layout = yaml.safe_load(block)
        translate_layout(layout, recipe=set(layout) <= set(RECIPE_SECTIONS))
    with pytest.raises(DeployConfigError, match=r"unknown config fields: storage\.record-store"):
        translate_layout({"storage": {"record-store": "postgres"}})


def test_automatic_stack_rejects_unused_training_options(tmp_path):
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump({"training": {"options": {"lr": 1e-6}}}))
    with pytest.raises(DeployConfigError, match="select a weight-training recipe"):
        orchestrator._run_orchestrator(str(path))


def test_whole_native_object_then_leaf_override_and_flag_values():
    config = _apply_overrides({}, {"inference.options": '{"max-tokens": 10}', "inference.options.max-tokens": "20"})
    assert native_arguments(config["reef"]["inference_options"]) == ["--max-tokens=20"]
    with pytest.raises(DeployConfigError, match="cannot contain flags"):
        native_arguments({"layers": ["--port=123"]})


def test_public_references_keep_opaque_key_spelling():
    config = {"reef": {"inference_options": {"custom-key": 2}}, "reference": "${inference.options.custom-key}"}
    assert translate_references(config, ())["reference"] == "${reef.inference_options.custom-key}"


def test_shipped_reef_yamls_use_the_public_layout():
    root = Path(__file__).resolve().parents[2]
    configs = []
    for directory in ("recipes", "tutorials", "tests/packaging"):
        for path in (root / directory).rglob("*.yaml"):
            if "work" in path.relative_to(root).parts:
                continue
            text = path.read_text()
            if not re.search(r"(?m)^(reef|recipe|implementation):", text):
                continue
            configs.append(path)
            # A recipe file holds recipe sections and its scenario's model alone; a scenario mounts it.
            layout = yaml.safe_load(text)
            recipe = set(layout) <= {*RECIPE_SECTIONS, "model"}
            translate_layout(
                {key: value for key, value in layout.items() if not recipe or key != "model"}, recipe=recipe
            )
    assert len(configs) >= 15


def test_declared_recipe_sections_support_leaf_overrides():
    config = {
        "reef": {
            "recipe": "reef.control.recipe.harness:HarnessEvolutionRecipe",
            "data": {"training_mode": "auto"},
            "evolution": {"adapter": "pi", "evaluation": {"tasks": ["one"], "repeats": 2}},
        }
    }
    arguments = component_config_arguments(config)
    result = _apply_overrides(
        config,
        {"recipe.config.evolution.evaluation.repeats": "4", "recipe.config.training-mode": "manual"},
        arguments=arguments,
    )
    assert result["reef"]["evolution"] == {"adapter": "pi", "evaluation": {"tasks": ["one"], "repeats": 4}}
    assert result["reef"]["data"]["training_mode"] == "manual"
    assert config["reef"]["evolution"]["evaluation"]["repeats"] == 2


@pytest.mark.parametrize("num_gpus,tp,valid", [(2, 2, True), (4, 2, False), (0, 1, False)])
def test_standalone_inference_capacity_is_one_engine(tmp_path, num_gpus, tp, valid):
    raw = {
        "inference": {
            "backend": "sglang",
            "num-gpus": num_gpus,
            "tensor-parallel-size": tp,
        },
    }
    if not valid:
        with pytest.raises(DeployConfigError, match="must equal"):
            orchestrator.resolve_deployment_config(raw, None, tmp_path / "c")
        return
    config, _ = orchestrator.resolve_deployment_config(raw, None, tmp_path / "c")
    command = config["reef"]["runtime"]["command"]
    assert command[command.index("--tp") + 1] == str(tp)


def test_provider_without_local_model_rejects_gpu_request(tmp_path):
    raw = {
        "inference": {
            "upstream-url": "http://localhost:8000",
            "num-gpus": 1,
        },
    }
    with pytest.raises(DeployConfigError, match=r"engine settings require --inference\.backend"):
        orchestrator.resolve_deployment_config(raw, None, tmp_path / "c")


def test_the_evaluation_section_sets_the_agent_host_of_a_task_container() -> None:
    resolved = translate_layout({"reef": {"tokens": ["t"]}, "evaluation": {"agent_host": "10.0.0.5"}})

    assert service_config_from_mapping(resolved).evaluation_agent_host == "10.0.0.5"


@pytest.mark.parametrize(("sandboxes", "valid"), [(32, True), (0, False), (True, False)])
def test_the_evaluation_section_sets_the_sandboxes_that_one_process_holds_at_once(sandboxes, valid) -> None:
    resolved = translate_layout({"reef": {"tokens": ["t"]}, "evaluation": {"max_sandboxes": sandboxes}})

    if not valid:
        with pytest.raises(ValueError, match=r"evaluation\.max-sandboxes"):
            service_config_from_mapping(resolved)
        return
    assert service_config_from_mapping(resolved).evaluation_max_sandboxes == sandboxes


@pytest.mark.parametrize(("limit", "valid"), [(None, True), (64, True), (0, False), (True, False)])
def test_the_inference_section_sets_the_most_provider_connections_of_a_service(limit, valid) -> None:
    resolved = translate_layout({"reef": {"tokens": ["t"]}, "inference": {"connection_limit": limit}})

    if not valid:
        with pytest.raises(ValueError, match=r"inference\.connection-limit"):
            service_config_from_mapping(resolved)
        return
    assert service_config_from_mapping(resolved).inference_connection_limit == limit


@pytest.mark.parametrize(("on_stop", "valid"), [(None, True), ("requeue", True), ("finish", True), ("drain", False)])
def test_the_evaluation_section_sets_what_a_stopping_process_does_with_its_rollouts(on_stop, valid) -> None:
    evaluation = {} if on_stop is None else {"on_stop": on_stop}
    resolved = translate_layout({"reef": {"tokens": ["t"]}, "evaluation": evaluation})

    if not valid:
        with pytest.raises(ValueError, match=r"evaluation\.on-stop must be one of requeue, finish"):
            service_config_from_mapping(resolved)
        return
    assert service_config_from_mapping(resolved).evaluation_on_stop == (on_stop or "requeue")


@pytest.mark.parametrize(
    ("evaluation", "error"),
    [
        ({"on_stop": "finish", "finish_timeout_s": 600}, None),
        ({"on_stop": "finish", "finish_timeout_s": 0}, r"evaluation\.finish-timeout-s is a number of seconds"),
        ({"finish_timeout_s": 600}, r"evaluation\.finish-timeout-s needs evaluation\.on-stop: finish"),
    ],
)
def test_the_evaluation_section_limits_how_long_a_stopping_process_finishes_rollouts(evaluation, error) -> None:
    resolved = translate_layout({"reef": {"tokens": ["t"]}, "evaluation": evaluation})

    if error is not None:
        with pytest.raises(ValueError, match=error):
            service_config_from_mapping(resolved)
        return
    assert service_config_from_mapping(resolved).evaluation_finish_timeout_s == 600.0
    overrides = _parse_overrides(["--evaluation.on-stop", "finish", "--evaluation.finish-timeout-s", "600"])
    from_cli = normalize_service_config(_apply_overrides(translate_layout({"reef": {"tokens": ["t"]}}), overrides))
    assert service_config_from_mapping(from_cli).evaluation_finish_timeout_s == 600.0
    default = service_config_from_mapping(translate_layout({"reef": {"tokens": ["t"]}}))
    assert default.evaluation_finish_timeout_s is None


@pytest.mark.parametrize(("archive_bytes", "valid"), [(2 * 1024**3, True), (0, False), (True, False)])
def test_the_data_section_sets_the_largest_task_archive_body(archive_bytes, valid) -> None:
    resolved = translate_layout({"reef": {"tokens": ["t"]}, "data": {"max-task-archive-bytes": archive_bytes}})

    if not valid:
        with pytest.raises(ValueError, match=r"data\.max-task-archive-bytes"):
            service_config_from_mapping(resolved)
        return
    assert service_config_from_mapping(resolved).max_task_archive_bytes == archive_bytes
    default = service_config_from_mapping(translate_layout({"reef": {"tokens": ["t"]}}))
    assert default.max_task_archive_bytes == 512 * 1024**2


@pytest.mark.parametrize(("jobs", "valid"), [(4, True), (0, False), (True, False)])
def test_the_training_section_sets_the_jobs_that_one_process_runs_at_once(jobs, valid) -> None:
    resolved = translate_layout({"reef": {"tokens": ["t"]}, "training": {"max_jobs": jobs}})

    if not valid:
        with pytest.raises(ValueError, match=r"training\.max-jobs"):
            service_config_from_mapping(resolved)
        return
    assert service_config_from_mapping(resolved).training_max_jobs == jobs
    assert service_config_from_mapping(translate_layout({"reef": {"tokens": ["t"]}})).training_max_jobs == 1


def test_the_training_section_names_a_training_manager_plugin() -> None:
    reference = "tests.train.test_manager:TrainThenFail"
    resolved = translate_layout({"reef": {"tokens": ["t"]}, "training": {"manager": reference}})
    assert service_config_from_mapping(resolved).training_manager == reference
    assert service_config_from_mapping(translate_layout({"reef": {"tokens": ["t"]}})).training_manager is None
    with pytest.raises(ValueError, match=r"training\.manager"):
        service_config_from_mapping(translate_layout({"reef": {"tokens": ["t"]}, "training": {"manager": 3}}))


def test_the_evaluation_section_names_a_trial_observer_plugin() -> None:
    observer = "tests.support.rollout_worker:ReadingObserver"
    resolved = translate_layout({"reef": {"tokens": ["t"]}, "evaluation": {"trial_observer": observer}})
    assert service_config_from_mapping(resolved).evaluation_trial_observer == observer

    resolved = translate_layout({"reef": {"tokens": ["t"]}, "evaluation": {"trial_observer": "json:loads"}})
    with pytest.raises(
        ValueError, match=r"evaluation\.trial-observer .* must name a class that inherits TrialObserver"
    ):
        service_config_from_mapping(resolved)


def test_the_evaluation_section_names_a_task_template_builder_plugin() -> None:
    assert (
        service_config_from_mapping(translate_layout({"reef": {"tokens": ["t"]}})).evaluation_task_template_builder
        is None
    )
    builder = "reef.evaluation.service.task_templates:DockerfileTemplateBuilder"
    resolved = translate_layout({"reef": {"tokens": ["t"]}, "evaluation": {"task_template_builder": builder}})
    assert service_config_from_mapping(resolved).evaluation_task_template_builder == builder

    resolved = translate_layout({"reef": {"tokens": ["t"]}, "evaluation": {"task_template_builder": "json:loads"}})
    with pytest.raises(
        ValueError,
        match=r"evaluation\.task-template-builder .* must name a class that inherits TaskTemplateBuilder",
    ):
        service_config_from_mapping(resolved)


def test_task_file_pinning_requires_a_boolean_in_service_settings() -> None:
    default = service_config_from_mapping(translate_layout({"reef": {"tokens": ["t"]}}))
    assert default.evaluation_pin_task_files is False
    assert dataclasses.replace(default, evaluation_pin_task_files=True).evaluation_pin_task_files is True
    with pytest.raises(ValueError, match=r"evaluation\.pin-task-files must be true or false"):
        dataclasses.replace(default, evaluation_pin_task_files="false")


def test_the_evaluation_section_requires_prepared_templates_only_when_it_says_so() -> None:
    default = service_config_from_mapping(translate_layout({"reef": {"tokens": ["t"]}}))
    assert default.evaluation_require_prepared_templates is False
    resolved = translate_layout({"reef": {"tokens": ["t"]}, "evaluation": {"require_prepared_templates": True}})
    assert service_config_from_mapping(resolved).evaluation_require_prepared_templates is True
    resolved = translate_layout({"reef": {"tokens": ["t"]}, "evaluation": {"require_prepared_templates": "sometimes"}})
    with pytest.raises(ValueError, match=r"evaluation\.require-prepared-templates"):
        service_config_from_mapping(resolved)
    with pytest.raises(ValueError, match=r"evaluation\.require-prepared-templates must be true or false"):
        dataclasses.replace(default, evaluation_require_prepared_templates="yes")


def recipe_classes_of_the_repository() -> list[type[Recipe]]:
    """The recipe classes of ``reef.control.recipe.harness`` and of each cookbook ``recipe.py``."""
    modules = [
        "reef.control.recipe.harness",
        *(
            ".".join(path.relative_to(REPO_ROOT).with_suffix("").parts)
            for path in (REPO_ROOT / "recipes").rglob("recipe.py")
        ),
    ]
    classes: list[type[Recipe]] = []
    for name in modules:
        module = importlib.import_module(name)
        classes.extend(
            value
            for value in vars(module).values()
            if isinstance(value, type) and issubclass(value, Recipe) and value.__module__ == name
        )
    return classes


@pytest.mark.parametrize("recipe_type", recipe_classes_of_the_repository(), ids=lambda recipe: recipe.__qualname__)
def test_the_named_classes_and_rule_are_the_ones_the_recipe_builds(recipe_type):
    named = name_recipe_classes({"reef": {"recipe": f"{recipe_type.__module__}:{recipe_type.__qualname__}"}})
    stages = PipelineSettings.from_setting(named["pipeline"], spec=recipe_type.pipeline_spec(), environ={})
    assert stages == PipelineSettings.from_setting(None, spec=recipe_type.pipeline_spec(), environ={})
    report = named.get("report")
    assert (None if report is None else import_plugin_class(report, Report, setting="report")) is recipe_type.report
    rule = build_activation_rule(activation_reference(named["activation"]))
    evaluation = recipe_type.evaluation if issubclass(recipe_type, WeightTrainingRecipe) else AlwaysActivate
    if issubclass(evaluation, ActivationRule):
        assert type(rule) is evaluation
    else:
        assert isinstance(rule, EvaluationActivation) and type(rule.evaluation) is evaluation
    # The deployment names no algorithm: each job's parameters name it.
    assert "training_objectives" not in named["reef"]


def test_each_component_of_a_composite_names_its_stage_classes_and_a_deployment_names_none(tmp_path):
    recipe = {
        "implementation": "reef.control.recipe.composite:CompositeRecipe",
        "config": {
            "components": {
                "weights": {
                    "implementation": "reef.plugins.samples:WeightTrainingRecipe",
                    "report": "reef.plugins.samples:TeacherContextReport",
                    "config": {"pipeline": {"jobs": {"config": {"job_samples": 8}}}},
                },
                "records": {"implementation": "recipe"},
            }
        },
    }
    components = mounted(recipe).recipe_config["components"]
    assert components["weights"]["report"] == "reef.plugins.samples:TeacherContextReport"
    assert "report" not in components["records"]
    # A stage that the component leaves out is its class's own: a weight recipe's are NoSamples and DistillJobData.
    assert components["weights"]["config"]["pipeline"] == {
        "samples": {"module": "reef.samples.base:NoSamples"},
        "jobs": {"module": "reef.train.jobs.distill:DistillJobData", "config": {"job_samples": 8}},
    }
    assert components["records"]["config"]["pipeline"] == {
        "samples": {"module": "reef.samples.base:NoSamples"},
        "jobs": {"module": "reef.train.jobs.base:NoJobData"},
    }
    # A deployment holds no recipe, so it names no stage.
    inference = {"upstream-url": "http://127.0.0.1:9"}
    assert (
        "pipeline" not in orchestrator.resolve_config({"inference": inference}, None, tmp_path / "config.yaml").config
    )


def test_recipe_report_names_the_report_type_that_replaces_the_recipe_s():
    recipe = {
        "implementation": "reef.plugins.samples:WeightTrainingRecipe",
        "report": "reef.plugins.samples:ScoredRolloutReport",
    }
    assert mounted(recipe).report_setting == "reef.plugins.samples:ScoredRolloutReport"
