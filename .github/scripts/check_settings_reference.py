#!/usr/bin/env python3
"""Keep ``docs/reference/configuration-settings.rst`` equal to the settings that the code declares.

The page lists every setting of the deployment file and of the recipe file, in two parts: its key, type, default
and the ``help`` text of its declaration. This script writes the page from the declarations, so the page cannot
differ from the code.

Run ``python .github/scripts/check_settings_reference.py --write`` after you add or change a setting.
Without ``--write``, the script fails when the page is stale, or when a settings class under ``reef`` is
neither on the page nor in ``EXCLUDED``.
"""

from __future__ import annotations

import argparse
import dataclasses
import importlib
import json
import pkgutil
import re
import sys
import types
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Union, get_args, get_origin, get_type_hints

import reef
from reef.artifact.git_lfs import GitLFSSettings
from reef.artifact.sources import S3ReaderSettings
from reef.config.layout import deployment_config_arguments, public_name, translate_layout
from reef.config.settings import recipe_config_arguments, service_config_arguments
from reef.control.recipe.base import WeightTrainingRecipe
from reef.deploy.generator import GeneratorSettings
from reef.deploy.hinter import HinterSettings
from reef.evaluation.harness.settings import EvaluationSettings
from reef.execution.executor.config import ExecutorSettings, WorkerResources
from reef.inference.http import InferenceProxySettings
from reef.inference.local_engine import LocalEngineSettings
from reef.inference.remote.config import RemoteInferenceSettings
from reef.inference.tinker import TinkerInferenceSettings
from reef.observability.tracing import TracingSettings
from reef.observability.wandb import WandbSettings
from reef.routing.managed.settings import RoutingDeploymentSettings
from reef.samples.distill import DemonstrationSettings, DistillSamplesSettings, HintSettings
from reef.samples.generated_tasks.samples import GeneratedTaskSettings
from reef.samples.grid import GridSettings
from reef.samples.sft import SFTSettings
from reef.samples.trajectories import TrajectorySettings
from reef.storage.sql.data.store import PostgresDataStoreSettings
from reef.storage.sql.scenario.postgres import PostgresStorageSettings
from reef.train.harness_backend.agent.method import AgentMethodSettings
from reef.train.harness_backend.methods.ace import ACESettings
from reef.train.harness_backend.methods.gepa import GEPASettings
from reef.train.harness_backend.methods.meta_harness import MetaHarnessSettings
from reef.train.harness_backend.methods.reasoning_bank import ReasoningBankSettings
from reef.train.harness_backend.settings import EvolutionSettings, HarnessDeploymentSettings
from reef.train.jobs.base import JobsSettings
from reef.train.jobs.grid import SiblingDemonstrationSettings
from reef.train.jobs.traces import TraceJobDataSettings
from reef.train.spindle_backend.settings import SpindleFullSettings
from reef.train.tinker_backend.settings import TinkerServiceSettings, TinkerSettings

ROOT = Path(__file__).resolve().parents[2]
PAGE = ROOT / "docs" / "reference" / "configuration-settings.rst"
COMMAND = "python .github/scripts/check_settings_reference.py --write"

TYPE_NAMES = {
    "str": "string",
    "int": "integer",
    "float": "number",
    "bool": "boolean",
    "strings": "list",
    "object": "object",
    "plugin": "plugin",
    "plugins": "plugin list",
}


@dataclass(frozen=True)
class Table:
    """One block of rows: the settings of ``settings_type`` under the config path ``prefix``.

    ``condition`` is the sentence that says when the keys apply; empty for keys that always apply.
    With ``own_fields_only``, the block leaves out the fields that ``settings_type`` inherits, because
    another block lists them. ``omitted`` names the fields that a config cannot set, each with the reason.
    ``undeclared`` gives the help of a field that the class reads by hand and so declares without one.
    With ``underscores``, the keys keep the underscores of the field names, for a section that refuses hyphens.
    """

    prefix: str
    settings_type: type
    condition: str = ""
    own_fields_only: bool = False
    omitted: Mapping[str, str] = dataclasses.field(default_factory=dict)
    undeclared: Mapping[str, str] = dataclasses.field(default_factory=dict)
    underscores: bool = False


@dataclass(frozen=True)
class Section:
    """One section of a part of the page: the top-level keys whose first segment is in ``names``, then ``tables``."""

    title: str
    names: tuple[str, ...]
    intro: str
    tables: tuple[Table, ...] = ()


@dataclass(frozen=True)
class Part:
    """One part of the page: the settings of one file, ``title``, in ``sections``. ``intro`` says what the file is."""

    title: str
    intro: str
    sections: tuple[Section, ...]


MANAGED_TIMEOUTS = {
    "inference_timeout_s": "Reef fills it from inference.timeout-s",
    "train_timeout_s": "Reef fills it from training.timeout-s",
}

DEPLOYMENT_FILE_SECTIONS = (
    Section(
        "Server",
        ("reef",),
        "The Reef server: its address, authentication and scenario limits.",
        (
            Table(
                "reef.routing-deployment",
                RoutingDeploymentSettings,
                "The Semantic Router of a deployment with ``reef.routing-manifest``.",
                undeclared={
                    "restart_backoff_seconds": (
                        "Seconds to wait before each recovery attempt, as a list. Later attempts reuse the last value."
                    )
                },
            ),
        ),
    ),
    Section(
        "Storage",
        ("storage", "data"),
        "Deployment storage. Select a built-in backend name or a plugin with ``module`` and ``config``.",
        (
            Table("storage.artifact-backend.config", GitLFSSettings, "With ``module: git_lfs``."),
            Table("storage.record-backend.config", PostgresStorageSettings, "With ``module: postgres``."),
            Table("storage.data-store.config", PostgresDataStoreSettings, "With ``module: postgres``."),
            Table(
                "storage.artifact-sources[].config",
                S3ReaderSettings,
                "With ``module: reef.artifact.sources:S3Reader``.",
            ),
        ),
    ),
    Section(
        "Inference",
        ("inference",),
        "Request providers and engines that serve trained weights.",
        (
            Table(
                "inference.remote",
                RemoteInferenceSettings,
                "The remote inference component that runs the engines.",
            ),
            Table("inference.runtime", InferenceProxySettings, "With ``inference.runtime.type: inference_proxy``."),
            Table("inference.runtime", TinkerInferenceSettings, "With ``inference.runtime.type: tinker``."),
            Table(
                "inference.runtime",
                LocalEngineSettings,
                "With ``inference.runtime.type: local_engine``, which ``reef serve`` writes for ``inference.backend`` "
                "on a deployment that trains no weights.",
            ),
        ),
    ),
    Section(
        "Training",
        ("training", "teacher"),
        "Training backend and teacher engine.",
        (
            Table(
                "training.options",
                TinkerServiceSettings,
                "With ``training.backend: tinker`` or ``spindle_full``. Slime takes its own native flags here.",
                omitted=MANAGED_TIMEOUTS,
            ),
            Table("training.options", TinkerSettings, "With ``training.backend: tinker``.", own_fields_only=True),
            Table(
                "training.options",
                SpindleFullSettings,
                "With ``training.backend: spindle_full``.",
                own_fields_only=True,
            ),
        ),
    ),
    Section(
        "Harness",
        ("harness",),
        "The harness that every scenario of the deployment evolves: the adapter, the models and the "
        "coding agent. With this section, the deployment has a harness component, and a training service builds "
        "the harness training component from it.",
        (Table("harness", HarnessDeploymentSettings),),
    ),
    Section(
        "Sandboxes",
        ("sandbox",),
        "Where tasks and agents run, one subsection for each purpose. Each subsection names a ``provider``, and a "
        "harness subsection holds that provider's options beside it.",
    ),
    Section(
        "Evaluation",
        ("evaluation", "task-import"),
        "Evaluation service and Harbor task imports.",
    ),
    Section(
        "Generator",
        ("generator",),
        "The generator process, which writes, checks and runs Harbor tasks.",
        (Table("generator", GeneratorSettings),),
    ),
    Section(
        "Hinter",
        ("hinter",),
        "The hinter engines: a frozen model that a recipe's script asks for hints. No training job reads them.",
        (Table("hinter", HinterSettings),),
    ),
    Section(
        "Executors",
        (),
        "``execution.<role>`` selects a worker executor:\n\n"
        "- ``services``: the Reef server and the other processes that ``reef serve`` starts, except the "
        "generator.\n"
        "- ``training``: Slime training workers.\n"
        "- ``rollout``: serving engines.\n"
        "- ``generator``: the generator process.\n"
        "- ``evolution``: harness evaluation workers.\n\n"
        "Select a backend name, ``package.module:ClassName``, a profile under ``executors``, or an object "
        "with the keys below. Profiles accept the same keys.",
        (
            Table("execution.<role>", ExecutorSettings),
            Table("execution.<role>.resources", WorkerResources),
        ),
    ),
    Section(
        "Observability",
        ("observability",),
        "Experiment tracking and record tracing.",
        (
            Table("observability.wandb", WandbSettings, "These keys take underscores only.", underscores=True),
            Table("observability.tracing", TracingSettings, "These keys take underscores only.", underscores=True),
        ),
    ),
)

RECIPE_FILE_SECTIONS = (
    Section(
        "Recipe",
        ("recipe", "activation", "pipeline"),
        "Recipe selection, artifact activation and pipeline stages.",
        (
            Table("recipe.config", WeightTrainingRecipe, "Every recipe has ``training-mode``."),
            Table(
                "recipe.jobs",
                JobsSettings,
                "Every built-in jobs class that trains on records.",
            ),
            Table(
                "recipe.jobs",
                TraceJobDataSettings,
                "The jobs classes ``TraceJobData`` and ``TrainTaskJobData`` of harness evolution.",
                own_fields_only=True,
            ),
            Table(
                "recipe.jobs",
                SiblingDemonstrationSettings,
                "The jobs class ``SiblingDemonstrationJobData`` of a sampling grid.",
                own_fields_only=True,
            ),
            Table("recipe.samples", TrajectorySettings, "The samples class ``TrajectorySamples``."),
            Table("recipe.samples", DistillSamplesSettings, "The samples class ``DistillSamples``."),
            Table(
                "recipe.samples",
                DemonstrationSettings,
                "The samples class ``DemonstrationSamples``, with the keys of ``DistillSamples``.",
                own_fields_only=True,
            ),
            Table(
                "recipe.samples",
                HintSettings,
                "The samples class ``HintSamples``, with the keys of ``DistillSamples``.",
                own_fields_only=True,
            ),
            Table("recipe.samples", GridSettings, "The samples class ``GridSamples``."),
            Table("recipe.samples", SFTSettings, "The samples class ``SFTSamples``."),
            Table("recipe.samples", GeneratedTaskSettings, "The samples class ``GeneratedTaskSamples``."),
        ),
    ),
    Section(
        "Harness evolution",
        (),
        "The keys of ``recipe.config.evolution`` for ``reef.control.recipe.harness:HarnessEvolutionRecipe``: what each job "
        "of the recipe runs with. The deployment file's ``harness`` section gives the harness that the recipe evolves.",
        (
            Table("recipe.config.evolution", EvolutionSettings),
            Table("recipe.config.evolution.evaluation", EvaluationSettings),
            Table(
                "recipe.config.evolution.method.config",
                AgentMethodSettings,
                "With ``method.module: reef.train.harness_backend.agent.method:AgentMethod``.",
            ),
            Table("recipe.config.evolution.method.config", ACESettings, "With the built-in ``method.module: ace``."),
            Table("recipe.config.evolution.method.config", GEPASettings, "With the built-in ``method.module: gepa``."),
            Table(
                "recipe.config.evolution.method.config",
                MetaHarnessSettings,
                "With the built-in ``method.module: meta_harness``.",
            ),
            Table(
                "recipe.config.evolution.method.config",
                ReasoningBankSettings,
                "With the built-in ``method.module: reasoning_bank``.",
            ),
        ),
    ),
)

PARTS = (
    Part(
        "Deployment file",
        "The settings of the deployment file, such as ``serve.yaml``, which ``reef serve`` reads once at startup. "
        "A ``reef serve`` flag uses the same path, such as ``--inference.backend``. See `The deployment file "
        "<configuration.rst>`__ for the sections and the value syntax.",
        DEPLOYMENT_FILE_SECTIONS,
    ),
    Part(
        "Recipe file",
        "The settings of the recipe file, such as ``recipe.yaml``, which a scenario mounts with ``reef scenario "
        "mount``. A ``reef serve`` flag does not set them. See `The recipe file <../user-guide/recipes/recipe-file.rst>`__ for "
        "the sections and for mounting.",
        RECIPE_FILE_SECTIONS,
    ),
)

#: Top-level keys whose default the deploy layer takes from another key. The declared default applies only to
#: a Python caller that builds the settings itself, so the page names the other key.
DERIVED_DEFAULTS = {"inference.retry-timeout-s": "``inference.timeout-s``"}

#: Settings classes that the page does not list, each with the reason.
EXCLUDED = {
    "reef.config.settings.ServiceSettings": "its fields are the top-level keys, listed by their public paths",
    "reef.config.settings.RecipeSettings": "its fields are the top-level keys of the recipe file, by public paths",
    "reef.config.layout.DeploymentSettings": "its fields are top-level keys of the reef section",
    "reef.control.recipe.base.Recipe": "listed with WeightTrainingRecipe, which inherits its fields",
    "reef.samples.assembly.SampleAssemblySettings": "the base of DistillSamplesSettings",
    "reef.inference.remote.runtime.RemoteServingRuntimeSettings": "Reef builds this config from the inference section",
    "reef.integration.tinker.weights.TinkerSamplerWeightsSettings": "the Tinker backend builds this config",
}


class SettingsReferenceError(RuntimeError):
    """The page is stale, or a settings class is neither listed nor excluded."""


def default_text(default: object) -> str:
    if default is dataclasses.MISSING:
        return "required"
    if default is None:
        return "unset"
    if isinstance(default, bool):
        return "true" if default else "false"
    if isinstance(default, float) and default.is_integer():
        return str(int(default))
    if isinstance(default, str):
        # A text of several lines stays on the row's one line, as a quoted string with its line breaks escaped.
        return json.dumps(default) if "\n" in default else default or "empty"
    if isinstance(default, (tuple, list, dict)):
        return json.dumps(default)
    return str(default)


def escaped(text: str) -> str:
    """Help text is plain text: stop reStructuredText from reading markup in it."""
    text = re.sub(r"([\\*`|])", r"\\\1", text)
    return re.sub(r"(?<=\w)_(?=\W|$)", r"\\_", text)


def row(key: str, type_name: str, default: object, help_text: str, env: str | None = None) -> list[str]:
    """One row of a config block; ``default`` is ``dataclasses.MISSING`` for a required setting."""
    description = escaped(" ".join(help_text.split()))
    if not description:
        raise SettingsReferenceError(f"{key} has no help text; give its declaration one")
    if env:
        description += f" Environment fallback: ``{env}``."
    return [f"   ``{key}`` : {type_name} : {default_text(default)}", f"       {description}", ""]


def type_name(annotation: object) -> str:
    """The type of a setting as the page names it; the same names as ``TYPE_NAMES`` gives a declared kind."""
    members = [member for member in get_args(annotation) if member is not type(None)]
    if get_origin(annotation) in (Union, types.UnionType):
        if members == [str, Mapping[str, Any]]:
            return "plugin"
        return type_name(members[0])
    origin = get_origin(annotation) or annotation
    if origin is Literal:
        return type_name(type(members[0]))
    if origin in (tuple, list):
        return "plugin list" if members and get_origin(members[0]) in (Union, types.UnionType) else "list"
    if origin in (Mapping, dict):
        return "object"
    names = {str: "string", int: "integer", float: "number", bool: "boolean"}
    if origin not in names:
        raise SettingsReferenceError(f"no type name for the annotation {annotation!r}")
    return names[origin]


def table_rows(table: Table) -> list[str]:
    """The rows of the fields of ``table.settings_type`` that a config can set, in declaration order.

    A field belongs when it declares a setting or ``table.undeclared`` names it.
    """
    hints = get_type_hints(table.settings_type)
    own = vars(table.settings_type).get("__annotations__", {})
    fields = {field.name: field for field in dataclasses.fields(table.settings_type)}
    unknown = (set(table.omitted) | set(table.undeclared)) - set(fields)
    if unknown:
        raise SettingsReferenceError(
            f"{table.settings_type.__name__} has no field {', '.join(sorted(unknown))}; correct the Table"
        )
    rows = []
    for field in fields.values():
        declared = "config_help" in field.metadata
        if not (declared or field.name in table.undeclared) or field.name in table.omitted:
            continue
        if table.own_fields_only and field.name not in own:
            continue
        default = field.default
        if default is dataclasses.MISSING and field.default_factory is not dataclasses.MISSING:
            default = field.default_factory()
        rows += row(
            f"{table.prefix}.{field.name if table.underscores else field.name.replace('_', '-')}",
            type_name(hints[field.name]),
            default,
            field.metadata["config_help"] if declared else table.undeclared[field.name],
            field.metadata.get("config_env"),
        )
    return rows


def lookup(config: object, path: tuple[str, ...]) -> object:
    node = config
    for part in path:
        if not isinstance(node, dict) or part not in node:
            return dataclasses.MISSING
        node = node[part]
    return node


def top_level_rows() -> dict[str, list[str]]:
    """The rows of the top-level keys, by first segment, in declaration order."""
    seeds = translate_layout({})
    rows: dict[str, list[str]] = {}
    for argument in (*service_config_arguments(), *recipe_config_arguments(), *deployment_config_arguments()):
        key = public_name(argument)
        default = lookup(seeds, argument.path)
        if default is dataclasses.MISSING and not argument.required:
            default = argument.default
        default = DERIVED_DEFAULTS.get(key, default)
        rows.setdefault(key.split(".")[0], []).extend(
            row(key, TYPE_NAMES[argument.kind], default, argument.help, argument.env)
        )
    return rows


def render() -> str:
    top_level = top_level_rows()
    unlisted = set(top_level) - {name for part in PARTS for section in part.sections for name in section.names}
    if unlisted:
        raise SettingsReferenceError(f"no section lists the top-level keys of: {', '.join(sorted(unlisted))}")
    lines = [
        ".. This page is generated. Do not edit it. Change the ``help`` of the setting, then run:",
        f"   {COMMAND}",
        "",
        "Settings reference",
        "==================",
        "",
        (
            "The settings of the two configuration files, with their types and defaults. The deployment file "
            "configures Reef itself; the recipe file configures how one scenario learns."
        ),
        "",
        "Keys accept hyphens or underscores unless stated otherwise.",
        "",
        "- ``unset``: no value supplied. The description explains the resulting behavior.",
        "- ``object``: nested keys or backend options.",
        "- ``plugin``: a built-in name, ``package.module:ClassName``, or an object with ``module`` and ``config``.",
        "",
    ]
    for part in PARTS:
        lines += [part.title, "-" * len(part.title), "", part.intro, ""]
        for section in part.sections:
            lines += [section.title, "~" * len(section.title), "", section.intro, ""]
            section_rows = [line for name in section.names for line in top_level.get(name, [])]
            if section_rows:
                lines += [".. container:: config", "", *section_rows]
            for table in section.tables:
                label = f"**{table.prefix}.** {table.condition}".rstrip()
                lines += [label, "", ".. container:: config", "", *table_rows(table)]
    return "\n".join(lines).rstrip() + "\n"


def declared_settings_classes() -> set[str]:
    """Every dataclass under ``reef`` that declares a setting itself; a module that cannot import is skipped."""
    found = set()
    for info in pkgutil.walk_packages(reef.__path__, "reef."):
        try:
            module = importlib.import_module(info.name)
        except ImportError:
            continue
        for value in vars(module).values():
            if not isinstance(value, type) or not dataclasses.is_dataclass(value) or value.__module__ != info.name:
                continue
            own = vars(value).get("__annotations__", {})
            if any("config_help" in field.metadata and field.name in own for field in dataclasses.fields(value)):
                # The class's own name: an older name of the class in the same module is the same class.
                found.add(f"{info.name}.{value.__name__}")
    return found


def check_coverage() -> None:
    listed = set()
    for section in (section for part in PARTS for section in part.sections):
        for table in section.tables:
            listed.add(f"{table.settings_type.__module__}.{table.settings_type.__name__}")
    missing = declared_settings_classes() - listed - set(EXCLUDED)
    if missing:
        raise SettingsReferenceError(
            "these settings classes are not on the settings reference page; add a Table to a Section of PARTS, "
            f"or a reason to EXCLUDED: {', '.join(sorted(missing))}"
        )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="Write the page instead of checking it.")
    arguments = parser.parse_args()
    try:
        check_coverage()
        text = render()
        if arguments.write:
            PAGE.write_text(text, encoding="utf-8")
        elif not PAGE.is_file() or PAGE.read_text(encoding="utf-8") != text:
            raise SettingsReferenceError(f"{PAGE.relative_to(ROOT)} is stale; run: {COMMAND}")
    except SettingsReferenceError as error:
        print(f"settings reference: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
