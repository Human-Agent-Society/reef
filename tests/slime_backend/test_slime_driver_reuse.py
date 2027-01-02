"""Which job options let a Slime job keep the workers of the last one."""

from __future__ import annotations

import io
import itertools
import os
import sys
from argparse import Namespace
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import pytest
import yaml

pytest.importorskip("ray", reason="requires the optional Ray runtime")

from reef.protocol.samples import TaskSample
from reef.protocol.training.job_data import JobData
from reef.storage.durable_files import write_json
from reef.train.slime_backend import arguments as argument_module
from reef.train.slime_backend import driver
from reef.train.slime_backend.jobs import DRIVER_FILE, ROLE_CONFIG_FILE, objective_loss_family
from reef.train.slime_backend.objectives.sdft.algorithm import SdftAlgorithm
from reef.train.slime_backend.parameters import SlimeJobParameters
from reef.train.slime_backend.reef_adapters.arguments import SlimeArguments
from reef.train.slime_backend.reef_adapters.preflight import configure_critic_args_hook
from reef.train.slime_backend.reef_adapters.train_groups import role_arguments
from reef.train.slime_backend.rollout_group import SERVING_FILE
from reef.train.slime_backend.settings import settings_to_json
from tests.support.grouped_pg import PgAlgorithm
from tests.support.job_data import job_data_ref
from tests.support.objectives import SLIME_ALGORITHMS
from tests.support.slime_driver import SETTINGS, ScriptedComponent, continuing_job, ended, ran, sft_job
from tests.support.slime_driver_checks import (
    Component,
    Runner,
    driver_events,
    finished_and_continuing_jobs,
    replace_runner,
    write_actor_overrides,
)
from tests.support.slime_stack import parameters, worker_args

pytestmark = pytest.mark.usefixtures("exit_calls")


def keep_weights(actor, rollout_data):
    """A worker function that a deployment provides; no test calls it on a worker."""


class InheritedTeacherAlgorithm(SdftAlgorithm):
    """A provided algorithm that keeps the worker functions of the built-in ``sdft``."""


class ProvidedTeacherAlgorithm(SdftAlgorithm):
    """The built-in ``sdft`` with a provided function before the training."""

    before_train = f"{__name__}:keep_weights"


class ProvidedStartAlgorithm(PgAlgorithm):
    """The test family ``pg`` with a provided function at the worker's start."""

    at_worker_start = f"{__name__}:keep_weights"


@pytest.mark.property
def test_reuse_requires_known_worker_functions_and_no_extra_weights_with_or_without_a_session(tmp_path, parsed):
    previous, following = finished_and_continuing_jobs(Component(SETTINGS))
    (tmp_path / "add").mkdir()
    sources = (JobData("tasks", (TaskSample(tmp_path / "add"),)), JobData("dataset"))
    families = (
        *((name, {}, True) for name in ("sft", "pg", "sao", "slime_dataset", "sdft", "sdpo", "opsd", "openclawrl")),
        ("opd", {"teacher-checkpoint": "/models/teacher"}, True),
        (f"{__name__}:InheritedTeacherAlgorithm", {}, True),
        (f"{__name__}:ProvidedTeacherAlgorithm", {}, False),
        (f"{__name__}:ProvidedStartAlgorithm", {}, False),
    )
    for serving, old_actor, updates in itertools.product((False, True), repeat=3):
        arguments = list(SETTINGS.arguments)
        if old_actor:
            arguments.append("--keep-old-actor")
        if updates:
            arguments.append("--ref-update-interval=4")
        settings = replace(SETTINGS, arguments=tuple(arguments))
        component = Component(settings)
        for job in (previous, following):
            write_json(component.job_directory(job.job_id) / DRIVER_FILE, settings_to_json(settings))
        if serving:
            write_json(component.root / SERVING_FILE, {"session": "rollout:abc", "lease": "0" * 32})
        for objective, options, known in families:
            chosen = {"objective": SLIME_ALGORITHMS.get(objective, objective), "algorithm_options": options}
            expected = known and not (old_actor or updates)
            before = replace(previous, parameters=chosen)
            for data in sources if objective == "slime_dataset" else ():
                candidate = replace(following, data=job_data_ref(data), parameters=chosen)
                assert component.can_keep_workers(candidate) is expected
                assert component.continues_job(before, candidate) is expected
            after = replace(following, parameters=chosen)
            assert component.can_keep_workers(after) is expected, (objective, serving, arguments)
            assert component.continues_job(before, after) is expected, (objective, serving, arguments)


@pytest.mark.integration
@pytest.mark.parametrize("weights_only", [False, True])
def test_both_roles_must_save_their_optimizer_state_as_the_deployment_does(role_config, monkeypatch, weights_only):
    def configure(args, family, arguments):
        args.use_critic, args.no_save_optim = True, weights_only
        return args, None

    monkeypatch.setattr(argument_module, "loss_family_arguments", configure)
    component = Component(replace(SETTINGS, arguments=(*SETTINGS.arguments, f"--megatron-config-path={role_config}")))
    # Both roles share one checkpoint record. Try each way to inherit, enable or disable saving it.
    for actor, critic in itertools.product((None, False, True), repeat=2):
        roles = [
            {"name": role, "role": role, "overrides": {} if value is None else {"no_save_optim": value}}
            for role, value in (("actor", actor), ("critic", critic))
        ]
        role_config.write_text(yaml.safe_dump({"megatron": roles}))
        consistent = all(value is None or value == weights_only for value in (actor, critic))
        # A fresh optimizer always requires new workers. Restoring one also requires a saved optimizer.
        for load, resumable in ((None, True), (False, False), (True, not weights_only)):
            job = replace(sft_job(component), parameters={**parameters("sao"), "load_optimizer_state": load})
            directory = component.job_directory(job.job_id)
            files = component.prepare_driver_files(job)
            # Change the deployment between preparation and publication. Only a new attempt should see it.
            write_actor_overrides(role_config, {"no_save_optim": not weights_only if consistent else weights_only})
            component.write_driver_files(job, directory, files)
            assert component.can_keep_workers(job) is (consistent and resumable), (actor, critic, load)
            component.write_driver_files(job, directory, component.prepare_driver_files(job))
            assert component.can_keep_workers(job) is (not consistent and resumable), (actor, critic, load)
            role_config.write_text(yaml.safe_dump({"megatron": roles}))


class ProvidedCriticAlgorithm(PgAlgorithm):
    """A provided family that requires optimizer state for its critic."""

    def configure_critic_args(self, critic_args):
        critic_args.reef_load_optimizer_state = True


@pytest.mark.property
def test_only_active_custom_critic_hooks_prevent_reuse(parsed, monkeypatch):
    def configure(args, family, arguments):
        args.use_critic, args.custom_critic_args_hook_path = use_critic, hook
        # As loss_family_arguments does: Reef's own hook takes the place of the deployment's.
        configure_critic_args_hook(args)
        return args, None

    previous, following = finished_and_continuing_jobs(Component(SETTINGS))
    monkeypatch.setattr(argument_module, "loss_family_arguments", configure)
    provided = f"{__name__}:ProvidedCriticAlgorithm"
    objectives = ("sao", SLIME_ALGORITHMS["pg"], provided, "sft")
    # The deployment hook need not exist. A reuse decision must never execute it.
    for use_critic, hook in itertools.product((False, True), (None, "deployment.hooks.configure_critic")):
        component = Component(SETTINGS)
        for objective, load in itertools.product(objectives, (None, False, True)):
            chosen = {**parameters(objective), "load_optimizer_state": load}
            before, after = (replace(job, parameters=chosen) for job in (previous, following))
            custom = hook is not None or objective == provided
            expected = load is not False and not (use_critic and custom)
            assert component.can_keep_workers(after) is expected, (objective, load, use_critic, hook)
            assert component.continues_job(before, after) is expected


@pytest.mark.property
def test_worker_hooks_prevent_reuse_even_when_combined(parsed, monkeypatch):
    channels = (
        "reef_chained_megatron_init_path",
        "reef_chained_before_train_step_hook_path",
        "custom_megatron_init_path",
        "custom_megatron_before_train_step_hook_path",
        "custom_megatron_before_log_prob_hook_path",
        "rollout_data_postprocess_path",
    )
    hooks = {}

    def configure(args, family, arguments):
        return SlimeArguments(**{**vars(args), **hooks}), None

    monkeypatch.setattr(argument_module, "loss_family_arguments", configure)
    component = Component(SETTINGS)
    previous, following = finished_and_continuing_jobs(component)
    for width in range(len(channels) + 1):
        for names in itertools.combinations(channels, width):
            hooks = dict.fromkeys(names, "deployment.hooks.keep_state")
            # Each deployment caches parsed options independently.
            assert Component(SETTINGS).continues_job(previous, following) is (not names), names
    # A plain job after the customized ones can still resume.
    hooks.clear()
    assert component.continues_job(previous, following)


@pytest.mark.property
@pytest.mark.parametrize("role", ["actor", "critic"])
def test_actor_and_critic_reuse_follow_the_jobs_snapshot_of_stateful_overrides(role_config, monkeypatch, role):
    def configure(args, family, arguments):
        args.use_critic = True
        return args, None

    monkeypatch.setattr(argument_module, "loss_family_arguments", configure)
    component = Component(replace(SETTINGS, arguments=(*SETTINGS.arguments, f"--megatron-config-path={role_config}")))
    job = replace(sft_job(component), parameters=parameters("sao"))
    directory = component.job_directory(job.job_id)
    # Reusing a process may change learning rates, but cannot rerun initialization or clear hook state.
    safe = {"lr": 3e-6, "no_load_optim": False, "finetune": False, "no_load_rng": False}
    stateful = [
        {"no_load_optim": True},
        {"no_load_rng": True},
        {"finetune": True},
        {"load": "/models/checkpoint"},
        {"ckpt_step": 3},
        *(
            {name: "deployment.hooks.keep_state"}
            for name in (
                "custom_megatron_init_path",
                "reef_chained_megatron_init_path",
                "custom_megatron_before_train_step_hook_path",
                "reef_chained_before_train_step_hook_path",
                "custom_megatron_before_log_prob_hook_path",
                "rollout_data_postprocess_path",
            )
        ),
    ]
    if role == "actor":
        stateful.extend(({"keep_old_actor": True}, {"ref_update_interval": 4}))
    else:
        stateful.extend(({"reef_load_optimizer_state": True}, {"reef_load_optimizer_state": False}))

    for override in [{}, *stateful]:
        roles = [
            {"name": name, "role": name, "overrides": {**safe, **(override if name == role else {})}}
            for name in ("actor", "critic")
        ]
        role_config.write_text(yaml.safe_dump({"megatron": roles}))
        component.write_driver_files(job, directory, component.prepare_driver_files(job))
        # After preparation the deployment file says the opposite. The driver can only see the snapshot.
        write_actor_overrides(role_config, {} if override else {"no_load_optim": True})
        assert component.can_keep_workers(job) is (not override), (role, override)
    assert not component.args.keep_old_actor and component.args.ref_update_interval is None
    assert component.args.no_load_optim and component.args.no_load_rng and component.args.finetune


@pytest.mark.integration
def test_live_driver_tracks_prepared_overrides_across_continuations_restarts_and_archive(role_config, monkeypatch):
    settings = replace(SETTINGS, arguments=(*SETTINGS.arguments, f"--megatron-config-path={role_config}"))
    component = ScriptedComponent(settings)
    driver_command = component.driver_command

    def change_then_start(directory):
        # The deployment file changes between job preparation and the driver's first read.
        write_actor_overrides(role_config, {"lr": 3e-6, "no_load_optim": True})
        return driver_command(directory)

    monkeypatch.setattr(component, "driver_command", change_then_start)
    component.start_jobs()
    try:
        initial, changed = {"lr": 1e-6}, {"lr": 2e-6}
        standalone = {**changed, "no_load_optim": True}
        history = (initial, initial, changed, changed, standalone, changed)
        pids = []
        for index, overrides in enumerate(history):
            write_actor_overrides(role_config, overrides)
            prepared = role_config.read_text()
            job_id = f"job-{index}"
            job = continuing_job(component, f"job-{index - 1}", job_id) if index else sft_job(component)
            status = ended(component, job)
            assert status.state == "finished", status.error
            directory = component.job_directory(job_id)
            assert (directory / ROLE_CONFIG_FILE).read_text() == prepared
            reused = index in (1, 3)
            if reused:
                assert "driver_started" not in status.metrics
            else:
                assert status.metrics["driver_started"] == 1
                assert (directory / "parsed-role-config").read_text() == prepared
            if overrides == standalone:
                assert component.driver_owner.idle_driver is None
            else:
                idle = component.driver_owner.idle_driver
                assert idle is not None and idle.job.job_id == job_id
                assert (idle.process.pid in pids) is reused
                pids.append(idle.process.pid)
        assert [event for _, event in driver_events(component)] == [
            "start",
            "train job-0",
            "train job-1",
            "close",
            "start",
            "train job-2",
            "train job-3",
            "close",
            "start",
            "train job-4",
            "close",
            "start",
            "train job-5",
        ]
        component.archive_scenario("s")
        assert component.driver_owner.idle_driver is None
        with pytest.raises(ProcessLookupError):
            os.kill(pids[-1], 0)
    finally:
        component.close()


@pytest.mark.property
def test_role_snapshots_refresh_both_workers_and_disappear_when_a_custom_config_can_replace_them(
    role_config, tmp_path, monkeypatch
):
    def write_rates(actor: float, critic: float) -> str:
        rates = {"actor": actor, "critic": critic}
        roles = [{"name": role, "role": role, "overrides": {"lr": rate}} for role, rate in rates.items()]
        role_config.write_text(yaml.safe_dump({"megatron": roles}))
        return role_config.read_text()

    arguments = (*SETTINGS.arguments, f"--megatron-config-path={role_config}")
    component = Component(replace(SETTINGS, arguments=arguments))
    job, directory = sft_job(component), component.job_directory("job-0")
    component.submit(job)
    calls: dict[str, Any] = {}
    replace_runner(monkeypatch, lambda settings, serving: Runner(settings, calls, serving))
    monkeypatch.setattr(sys, "stdin", io.StringIO(""))
    flag = "--megatron-config-path="
    custom = tmp_path / "custom.yaml"
    custom.write_text(yaml.safe_dump({"megatron_config_path": str(role_config)}))
    snapshot = directory / ROLE_CONFIG_FILE
    for actor, critic in itertools.product((1e-6, 2e-6), (3e-6, 4e-6)):
        prepared = write_rates(actor, critic)
        component.write_driver_files(job, directory, component.prepare_driver_files(job))
        changed = write_rates(2e-6 if actor == 1e-6 else 1e-6, 4e-6 if critic == 3e-6 else 3e-6)
        calls.clear()
        driver.main([str(directory)])
        paths = [argument.removeprefix(flag) for argument in calls["settings"].arguments if argument.startswith(flag)]
        assert paths[0] == str(role_config) and paths[-1] == str(snapshot)
        args = worker_args(tmp_path, megatron_config_path=paths[-1])
        assert [role_arguments(args, role).lr for role in ("actor", "critic")] == [actor, critic]
        assert role_config.read_text() == changed and snapshot.read_text() == prepared

        # Reattempting a job must remove the previous copy both with a custom config and without a role file.
        if actor == 1e-6:
            settings = replace(SETTINGS, arguments=(*arguments, f"--custom-config-path={custom}"))
        else:
            settings = SETTINGS
        restarted = Component(settings)
        restarted.write_driver_files(job, directory, restarted.prepare_driver_files(job))
        write_actor_overrides(role_config, {"no_load_optim": True})
        assert not snapshot.exists()
        assert restarted.can_keep_workers(job) is (settings == SETTINGS)


@dataclass(frozen=True)
class OldActorOptions:
    """The options of ``OldActorAlgorithm``."""

    old_actor: bool = False


class OldActorAlgorithm(PgAlgorithm):
    """The test family ``pg`` with an option that turns on Slime's old actor."""

    settings_type = OldActorOptions

    def configure_backend_args(self, args: Namespace) -> None:
        args.keep_old_actor = args.pg_old_actor


@pytest.mark.property
def test_algorithm_old_actor_and_deployment_reference_updates_independently_prevent_reuse(parsed, monkeypatch):
    def configure(args, family, arguments):
        options, _ = family.parse_driver_options(arguments)
        family.apply_driver_options(args, options)
        family.configure_backend_args(args)
        return args, None

    # What loss_family_arguments does with the algorithm's options, without its import of Megatron's LoRA stack.
    monkeypatch.setattr(argument_module, "loss_family_arguments", configure)
    previous, following = finished_and_continuing_jobs(Component(SETTINGS))
    for updates in ((), ("--ref-update-interval=4",)):
        component = Component(replace(SETTINGS, arguments=(*SETTINGS.arguments, *updates)))
        for old_actor in (False, True, False):
            chosen = {"objective": f"{__name__}:OldActorAlgorithm", "algorithm_options": {"old-actor": old_actor}}
            before, after = (replace(job, parameters=chosen) for job in (previous, following))
            expected = not (old_actor or updates)
            assert component.can_keep_workers(after) is expected
            assert component.continues_job(before, after) is expected
            assert not component.args.keep_old_actor


class SiblingRoleConfigAlgorithm(PgAlgorithm):
    """The test family ``pg`` with its own file of ``--megatron-config-path`` beside the deployment's. No test writes
    the file: only the driver needs it."""

    def configure_backend_args(self, args: Namespace) -> None:
        deployment = Path(args.megatron_config_path or "/models/megatron.yaml")
        args.megatron_config_path = str(deployment.with_name("algorithm.yaml"))


class NoRoleConfigAlgorithm(PgAlgorithm):
    """The test family ``pg`` without the deployment's file of ``--megatron-config-path``."""

    def configure_backend_args(self, args: Namespace) -> None:
        args.megatron_config_path = None


class SameRoleConfigAlgorithm(PgAlgorithm):
    """The test family ``pg`` with a function that could choose another file, and here keeps the deployment's."""

    def configure_backend_args(self, args: Namespace) -> None:
        pass


@pytest.mark.property
def test_algorithm_role_selection_is_independent_of_deployment_file_contents_and_stale_copies(
    role_config, monkeypatch
):
    def configure(args, family, arguments):
        family.configure_backend_args(args)
        return args, None

    monkeypatch.setattr(argument_module, "loss_family_arguments", configure)
    calls: dict[str, Any] = {}
    replace_runner(monkeypatch, lambda settings, serving: Runner(settings, calls, serving))
    monkeypatch.setattr(sys, "stdin", io.StringIO(""))
    algorithms = ("SiblingRoleConfigAlgorithm", "NoRoleConfigAlgorithm", "SameRoleConfigAlgorithm")
    for index, (algorithm, deployment) in enumerate(itertools.product(algorithms, ("none", "present", "deleted"))):
        settings = SETTINGS
        if deployment != "none":
            settings = replace(SETTINGS, arguments=(*SETTINGS.arguments, f"--megatron-config-path={role_config}"))
        component = Component(settings)
        if deployment == "present":
            write_actor_overrides(role_config, {"lr": 1e-6})
        else:
            role_config.unlink(missing_ok=True)
        job = replace(sft_job(component, f"job-{index}"), parameters=parameters(f"{__name__}:{algorithm}"))
        directory = component.job_directory(job.job_id)
        component.submit(job)
        # The driver must never discover a copy left by an earlier attempt.
        (directory / ROLE_CONFIG_FILE).write_text("stale")
        component.write_driver_files(job, directory, component.prepare_driver_files(job))
        assert not (directory / ROLE_CONFIG_FILE).exists()
        selected = role_config if deployment != "none" else None
        if algorithm == "SiblingRoleConfigAlgorithm":
            selected = (selected or Path("/models/megatron.yaml")).with_name("algorithm.yaml")
        elif algorithm == "NoRoleConfigAlgorithm":
            selected = None
        assert component.can_keep_workers(job) is (deployment == "none" and selected is None)
        calls.clear()
        driver.main([str(directory)])
        assert calls["closed"] and calls["job"].job_id == job.job_id
        args, _, _ = argument_module.job_slime_arguments(
            calls["settings"],
            objective_loss_family(job.parameters["objective"]),
            SlimeJobParameters.from_parameters(job.parameters),
        )
        assert args.megatron_config_path == (None if selected is None else str(selected))

    # The subprocess must also finish and leave no idle driver when the algorithm picks another path.
    component = Component(replace(SETTINGS, arguments=(*SETTINGS.arguments, f"--megatron-config-path={role_config}")))
    try:
        job = replace(sft_job(component, "fresh"), parameters=parameters(f"{__name__}:SiblingRoleConfigAlgorithm"))
        status = ran(component, job)
        assert status.state == "finished", status.error
        assert component.driver_owner.idle_driver is None
    finally:
        component.close()


@pytest.mark.property
def test_only_refreshing_the_job_copy_can_change_reuse_for_built_in_and_external_algorithms(role_config):
    component = Component(replace(SETTINGS, arguments=(*SETTINGS.arguments, f"--megatron-config-path={role_config}")))
    for objective in ("sao", SLIME_ALGORITHMS["pg"]):
        job = replace(sft_job(component), parameters=parameters(objective))
        directory = component.job_directory(job.job_id)
        for unsafe in (False, True, False):
            write_actor_overrides(role_config, {"no_load_optim": True} if unsafe else {})
            prepared = role_config.read_bytes()
            files = component.prepare_driver_files(job)
            write_actor_overrides(role_config, {} if unsafe else {"no_load_optim": True})
            component.write_driver_files(job, directory, files)
            assert (directory / ROLE_CONFIG_FILE).read_bytes() == prepared
            assert component.can_keep_workers(job) is not unsafe
