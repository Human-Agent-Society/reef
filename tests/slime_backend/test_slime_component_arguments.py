"""Options of a Slime job: loss families, teachers, critics, references, environment and retention."""

from __future__ import annotations

from copy import copy
from dataclasses import replace
from itertools import product
from pathlib import Path
from types import SimpleNamespace

import pytest
from hypothesis import example, given
from hypothesis import settings as hypothesis_settings
from hypothesis import strategies as st

pytest.importorskip("ray", reason="requires the optional Ray runtime")

from reef.storage.data.training_job import TrainingJob
from reef.train.slime_backend import arguments as argument_module
from reef.train.slime_backend import component as slime_component
from reef.train.slime_backend.objectives.base import LOSS_TERM_OPTIONS
from reef.train.slime_backend.objectives.distill import algorithm as distill_algorithm
from reef.train.slime_backend.objectives.loss_families import BUILTIN_LOSS_FAMILIES, resolve_loss_family
from reef.train.slime_backend.objectives.native import SLIME_SYNC_ROLLOUT_PATH, TASK_ASYNC_ROLLOUT_PATH
from reef.train.slime_backend.parameters import SlimeJobParameters
from reef.train.slime_backend.reef_adapters import startup
from reef.train.slime_backend.reef_adapters.training_job.retention import RetentionSettings, retention_options
from reef.train.slime_backend.runner import start_slime_runner
from reef.train.slime_backend.settings import SlimeSettings
from tests.support.grouped_pg import PG_FAMILY
from tests.support.job_data import job_data_ref
from tests.support.objectives import SLIME_ALGORITHMS
from tests.support.slime_component_jobs import (
    REWARD_OBJECTIVE,
    first_job,
    sao_backend_args,
    settings,
    start_args,
    worker_launch,
)
from tests.support.slime_stack import batch_for, parameters


@pytest.mark.property
@hypothesis_settings(max_examples=8, deadline=None)
@given(objectives=st.lists(st.sampled_from(["sft", REWARD_OBJECTIVE]), min_size=1, max_size=5))
@example(objectives=["sft", REWARD_OBJECTIVE])
@example(objectives=[REWARD_OBJECTIVE, "sft", REWARD_OBJECTIVE])
def test_consecutive_drivers_cannot_leak_the_previous_jobs_loss_family(objectives):
    with worker_launch() as (root, calls, _):
        expected = {
            "sft": ("sft", "sft_loss", "reef.train.slime_backend.objectives.sft:SftAlgorithm"),
            REWARD_OBJECTIVE: ("pg", "policy_loss", REWARD_OBJECTIVE),
        }
        for objective in objectives:
            runner = start_slime_runner(settings(), *first_job(root, objective=objective))
            runner.close()
            family, loss, ref = expected[objective]
            assert runner.algorithm.loss_family == runner.args.loss_family == family
            assert (runner.args.loss_type, runner.args.loss_family_ref) == (loss, ref)
            assert calls["job_args"] is runner.args
            assert calls["args"].loss_family is None
        assert calls["events"] == ["start", "close"] * len(objectives)


@pytest.mark.property
@hypothesis_settings(max_examples=10, deadline=None)
@given(alpha=st.floats(0.1, 10), spelling=st.sampled_from(["lambda_alpha", "lambda-alpha"]))
@example(alpha=2.0, spelling="lambda_alpha")
def test_sao_options_are_normalized_before_parsing_and_conflicts_fail_before_launch(alpha, spelling):
    with worker_launch() as (tmp_path, build_calls, _):
        for name, value in vars(sao_backend_args(loss_type="policy_loss")).items():
            setattr(build_calls["args"], name, value)
        # training.options can also set a flag of the family; the job's parameters give the algorithm's options.
        job, directory = first_job(tmp_path, objective=SLIME_ALGORITHMS["sao"])
        job = replace(job, parameters={**job.parameters, "algorithm_options": {spelling: alpha}})
        runner = start_slime_runner(settings("--sao-length-adaptive-lambda"), job, directory)
        runner.close()
        assert (runner.args.loss_family, runner.args.sao_lambda_alpha, runner.args.sao_length_adaptive_lambda) == (
            "sao",
            alpha,
            True,
        )
        # Reef's retention options and the family's flags never reach Slime's parser.
        assert build_calls["arguments"] == ["--seq-length=4096"]
        with pytest.raises(ValueError, match="both set sao-lambda-alpha"):
            start_slime_runner(settings("--sao-lambda-alpha=0.1"), job, directory)
        assert build_calls["events"] == ["start", "close"]


@pytest.mark.property
@hypothesis_settings(max_examples=10, deadline=None)
@given(batch=st.integers(1, 1024), rate=st.floats(1e-8, 1e-3))
@example(batch=8, rate=1e-05)
def test_job_options_reach_the_driver_once_and_duplicate_flags_never_relaunch_workers(batch, rate):
    with worker_launch() as (tmp_path, build_calls, _):
        job, directory = first_job(tmp_path, objective=REWARD_OBJECTIVE)
        job = replace(job, parameters={**job.parameters, "options": {"global-batch-size": batch, "lr": str(rate)}})
        start_slime_runner(settings(), job, directory).close()
        assert build_calls["arguments"] == ["--seq-length=4096", f"--global-batch-size={batch}", f"--lr={rate}"]
        # The deployment's arguments and the job's options set each flag once.
        with pytest.raises(ValueError, match=r"the job's options and training\.options both set lr"):
            start_slime_runner(settings("--lr=1e-06"), job, directory)
        assert build_calls["events"] == ["start", "close"]


@pytest.mark.property
@hypothesis_settings(max_examples=10, deadline=None)
@given(port=st.integers(1024, 65535), timeout=st.integers(1, 600).map(float))
@example(port=30001, timeout=60.0)
def test_teacher_arguments_are_prefixed_once_and_conflicting_sources_never_reach_the_family(port, timeout):
    with worker_launch() as (_, _, monkeypatch):
        received: list[tuple[str, list[str]]] = []

        def apply(args, family, arguments):
            received.append((family, arguments))
            return args, None

        monkeypatch.setattr(argument_module, "loss_family_arguments", apply)
        teacher = {
            "teacher-url": f"http://teacher:{port}",
            "teacher-model-path": "/models/teacher",
            "teacher-timeout": timeout,
        }
        opd = resolve_loss_family(SLIME_ALGORITHMS["opd"])

        def opd_parameters(**algorithm_options: object) -> SlimeJobParameters:
            return SlimeJobParameters.from_parameters(
                {"objective": SLIME_ALGORITHMS["opd"], "algorithm_options": algorithm_options}
            )

        argument_module.job_slime_arguments(settings(teacher_options=teacher), opd, opd_parameters())
        [(family, arguments)] = received
        assert family is opd
        assert arguments[-3:] == [
            f"--opd-teacher-url=http://teacher:{port}",
            "--opd-teacher-model-path=/models/teacher",
            f"--opd-teacher-timeout={timeout}",
        ]
        # The teacher section replaces the family's own teacher options.
        with pytest.raises(ValueError, match=r"remove them from training\.options"):
            argument_module.job_slime_arguments(
                settings("--opd-teacher-checkpoint=/models/other", teacher_options=teacher), opd, opd_parameters()
            )
        # The teacher section also replaces the job's own teacher options.
        with pytest.raises(ValueError, match=r"remove them from the job's algorithm_options"):
            argument_module.job_slime_arguments(
                settings(teacher_options=teacher), opd, opd_parameters(**{"teacher-checkpoint": "/models/other"})
            )
        assert len(received) == 1


@pytest.mark.property
def test_overlapping_rollouts_correct_for_old_weights_unless_the_job_or_its_loss_does() -> None:
    """A trajectory job of the same deployment runs no task, so it keeps its own loss."""
    family = resolve_loss_family(SLIME_ALGORITHMS["sft"])
    for path, harbor, option, compares, loss, centers in product(
        (SLIME_SYNC_ROLLOUT_PATH, TASK_ASYNC_ROLLOUT_PATH),
        ({}, {"harbor": {}}),
        (None, False, True),
        (False, True),
        (None, "ppo", "reinforce"),
        (False, True),
    ):
        with worker_launch() as (_, build_calls, patch):
            patch.setattr(argument_module, "loss_family_arguments", lambda args, family, arguments: (args, None))
            patch.setattr(argument_module, "check_centered_correction", lambda args: None)
            args = build_calls["args"]
            args.rollout_function_path = path
            args.use_tis = option is True
            args.use_rollout_logprobs, args.pg_loss_type, args.use_score_centering = compares, loss, centers
            options = {} if option is None else {"use-tis": option}
            job = SlimeJobParameters.from_parameters({"objective": "sft", "options": options, **harbor})
            parsed, _, _ = argument_module.job_slime_arguments(settings(), family, job)
            overlaps = path == TASK_ASYNC_ROLLOUT_PATH and bool(harbor)
            needed = not compares or loss == "reinforce" or centers
            assert parsed.use_tis is (option is True or (option is None and overlaps and needed))


@pytest.mark.parametrize(
    "wrong", [{"custom_tis_function_path": "mine.weights"}, {"tis_clip": 0.0}, {"tis_clip_low": 3.0}]
)
def test_overlapping_rollouts_refuse_a_correction_that_score_centering_cannot_use(wrong) -> None:
    pytest.importorskip("slime.utils.score_centering", reason="requires Slime")
    family = resolve_loss_family(SLIME_ALGORITHMS["sft"])
    with worker_launch() as (_, build_calls, patch):
        patch.setattr(argument_module, "loss_family_arguments", lambda args, family, arguments: (args, None))
        args = build_calls["args"]
        args.rollout_function_path, args.use_score_centering = TASK_ASYNC_ROLLOUT_PATH, True
        right = {"use_tis": False, "custom_tis_function_path": None, "tis_clip_low": 0.0, "tis_clip": 2.0}
        vars(args).update(right | wrong)
        job = SlimeJobParameters.from_parameters({"objective": "sft", "harbor": {}})
        with pytest.raises(ValueError, match="use-tis: false"):
            argument_module.job_slime_arguments(settings(), family, job)
        args.use_tis = False
        declined = SlimeJobParameters.from_parameters(
            {"objective": "sft", "harbor": {}, "options": {"use-tis": False}}
        )
        assert argument_module.job_slime_arguments(settings(), family, declined)[0].use_tis is False
        vars(args).update(right)
        assert argument_module.job_slime_arguments(settings(), family, job)[0].use_tis is True


@pytest.mark.property
@given(task_jobs=st.lists(st.booleans(), min_size=1, max_size=5))
@hypothesis_settings(max_examples=20, deadline=None)
def test_a_job_is_checked_as_the_kind_of_job_it_is_whichever_came_before(task_jobs: list[bool]) -> None:
    """Only a task job gets the importance sampling of overlapping rollouts, and with it the checks of that option."""
    family = resolve_loss_family(SLIME_ALGORITHMS["sft"])
    with worker_launch() as (root, build_calls, patch):
        patch.setattr(argument_module, "loss_family_arguments", lambda args, family, arguments: (args, None))
        patch.setattr(argument_module, "prepare_slime_arguments", lambda *_, **__: (copy(build_calls["args"]), None))
        build_calls["args"].rollout_function_path = TASK_ASYNC_ROLLOUT_PATH
        component = checked_component(root, settings())
        for is_task in task_jobs:
            job = SlimeJobParameters.from_parameters({"objective": "sft", **({"harbor": {}} if is_task else {})})
            assert component.loss_family_args(family, job).use_tis is is_task


@pytest.mark.property
@given(
    objective=st.sampled_from(["sft", "sdft", "openclawrl", "tttd", "sao", PG_FAMILY]),
    option=st.sampled_from(sorted(LOSS_TERM_OPTIONS)),
    coefficient=st.sampled_from([0, "0.0", 0.01, "0.3"]),
    is_on=st.booleans(),
)
@example(objective="sft", option="entropy-coef", coefficient=0.01, is_on=True)
@example(objective="sao", option="kl-coef", coefficient="0.3", is_on=True)
@example(objective="openclawrl", option="use-tis", coefficient=0, is_on=True)
@hypothesis_settings(max_examples=40, deadline=None)
def test_a_job_is_refused_exactly_when_it_turns_on_a_term_that_its_loss_ignores(
    objective: str, option: str, coefficient: object, is_on: bool
) -> None:
    trained = {"tttd": {"kl-coef"}, "openclawrl": {"entropy-coef", "use-kl-loss"}}
    trained |= {"sao": {"entropy-coef", "use-kl-loss", "use-tis"}, PG_FAMILY: set(LOSS_TERM_OPTIONS)}
    value = coefficient if option.endswith("coef") else is_on
    family = resolve_loss_family(SLIME_ALGORITHMS.get(objective, objective))
    with worker_launch() as (root, build_calls, patch):
        args = build_calls["args"]
        setattr(args, option.replace("-", "_"), float(value) if option.endswith("coef") else value)
        patch.setattr(argument_module, "loss_family_arguments", lambda args, family, arguments: (args, None))
        component = checked_component(root, settings())
        try:
            job = TrainingJob(
                "job-0",
                "slime",
                component.base_start,
                job_data_ref(batch_for(0)),
                {"objective": SLIME_ALGORITHMS.get(objective, objective), "options": {option: value}},
                scenario="s",
            )
            if value and float(value) and option not in trained.get(objective, set()):
                with pytest.raises(ValueError, match=f"{family.loss_family}.* does not train with {option}"):
                    component.check_job(job)
            else:
                component.check_job(job)
        finally:
            component.close()


def test_every_bundled_algorithm_says_which_loss_terms_it_trains() -> None:
    for name in BUILTIN_LOSS_FAMILIES:
        trained = resolve_loss_family(name).trained_loss_terms(
            SimpleNamespace(custom_advantage_function_path=None, advantage_estimator="grpo")
        )
        assert trained is not None and trained <= LOSS_TERM_OPTIONS, name


def checked_component(tmp_path: Path, deployment: SlimeSettings) -> slime_component.SlimeTrainingComponent:
    """The component of ``deployment``, whose options name the model of ``worker_args``."""
    model = f"--hf-checkpoint={tmp_path / 'model'}"
    return slime_component.SlimeTrainingComponent(replace(deployment, arguments=(*deployment.arguments, model)))


@pytest.mark.property
@hypothesis_settings(max_examples=5, deadline=None)
@given(steps=st.integers(1, 8), count=st.integers(1, 4))
@example(steps=2, count=1)
def test_critic_requirements_are_rechecked_for_each_job_and_deployment(steps, count):
    with worker_launch() as (tmp_path, build_calls, _):
        for name, value in vars(sao_backend_args(loss_type="policy_loss", critic_steps_per_actor=steps)).items():
            setattr(build_calls["args"], name, value)
        build_calls["args"].use_critic = False
        component = checked_component(tmp_path, settings())
        try:
            sao = TrainingJob(
                "job-0",
                "slime",
                component.base_start,
                job_data_ref(batch_for(0)),
                parameters(SLIME_ALGORITHMS["sao"]),
                scenario="s",
            )
            with pytest.raises(ValueError, match=r"'sao' of the job's objective cannot run .* requires a value model"):
                component.check_job(sao)
            # A family that needs no critic runs with the same arguments.
            for index in range(count):
                component.check_job(replace(sao, job_id=f"sft-{index}", parameters=parameters("sft")))
            with pytest.raises(ValueError, match="requires a value model"):
                component.check_job(sao)
        finally:
            component.close()
        build_calls["args"].use_critic = True
        component = checked_component(tmp_path, settings())
        try:
            component.check_job(sao)
        finally:
            component.close()


@pytest.mark.property
@hypothesis_settings(max_examples=5, deadline=None)
@given(batch=st.integers(1, 128), rollouts=st.integers(1, 32))
@example(batch=2, rollouts=10)
def test_job_validation_does_not_leak_startup_defaults_or_a_failed_parse(batch, rollouts):
    with worker_launch() as (tmp_path, build_calls, _):
        component = checked_component(tmp_path, settings())
        try:
            # The startup parse holds stand-ins for the flags that Slime requires and each job sets.
            assert build_calls["arguments"][:2] == list(argument_module.STARTUP_JOB_ARGUMENTS)
            job = TrainingJob(
                "job-0",
                "slime",
                component.base_start,
                job_data_ref(batch_for(0)),
                {**parameters("sft"), "options": {"global-batch-size": batch, "num-rollout": rollouts}},
                scenario="s",
            )
            component.check_job(job)
            assert build_calls["arguments"][-3:] == [
                "--rollout-num-gpus=0",
                f"--global-batch-size={batch}",
                f"--num-rollout={rollouts}",
            ]
            assert "--rollout-batch-size=1" not in build_calls["arguments"]
            # A job whose options Slime refuses fails its check, before a driver starts.

            def refuse(arguments):
                raise ValueError("Slime's parser refused the arguments: --rollout-batch-size is required")

            with pytest.MonkeyPatch.context() as patch:
                patch.setattr(startup, "parse_slime_args", refuse)
                with pytest.raises(ValueError, match="--rollout-batch-size is required"):
                    component.check_job(replace(job, parameters={**job.parameters, "options": {"lr": "1e-5"}}))
            component.check_job(
                replace(job, parameters={**job.parameters, "options": {"global-batch-size": batch + 1}})
            )
            assert build_calls["arguments"][-1] == f"--global-batch-size={batch + 1}"
            assert f"--num-rollout={rollouts}" not in build_calls["arguments"]
        finally:
            component.close()


@pytest.mark.property
@hypothesis_settings(max_examples=5, deadline=None)
@given(coef=st.floats(0.01, 1), name=st.text("abcdefgh", min_size=1, max_size=8))
@example(coef=0.1, name="reference")
def test_kl_uses_exactly_one_reference_with_or_without_a_deployment_model(coef, name):
    with worker_launch() as (tmp_path, build_calls, _):
        """Slime refuses a KL term whose reference model is no directory; each job's driver names the scenario's model."""
        build_calls["args"].hf_checkpoint = None
        component = slime_component.SlimeTrainingComponent(settings())
        stand_in = f"--ref-load={component.root}"
        try:
            job = TrainingJob(
                "job-0",
                "slime",
                component.base_start,
                job_data_ref(batch_for(0)),
                {**parameters(PG_FAMILY), "options": {"kl-coef": str(coef)}},
                scenario="s",
            )
            component.check_job(job)
            assert [arg for arg in build_calls["arguments"] if arg.startswith("--ref-load=")] == [stand_in]
        finally:
            component.close()
        # A deployment that names its reference model keeps it.
        component = slime_component.SlimeTrainingComponent(settings(f"--ref-load=/models/{name}"))
        try:
            component.check_job(job)
            assert stand_in not in build_calls["arguments"]
            assert [arg for arg in build_calls["arguments"] if arg.startswith("--ref-load=")] == [
                f"--ref-load=/models/{name}"
            ]
        finally:
            component.close()
        # With a deployment model, the check has no stand-in: the model is the reference model.
        build_calls["args"].hf_checkpoint = str(tmp_path / "model")
        component = checked_component(tmp_path, settings())
        try:
            component.check_job(job)
            assert not any(argument.startswith("--ref-load=") for argument in build_calls["arguments"][:-3])
        finally:
            component.close()


@pytest.mark.property
@hypothesis_settings(max_examples=5, deadline=None)
@given(flag=st.sampled_from(["lambda-alpha", "lambda_alpha"]), value=st.floats(0.1, 5))
@example(flag="lambda-alpha", value=0.5)
def test_family_option_conflicts_are_local_to_the_job_and_normalize_spelling(flag, value):
    with worker_launch() as (tmp_path, build_calls, _):
        for name, default in vars(sao_backend_args(loss_type="policy_loss")).items():
            setattr(build_calls["args"], name, default)
        component = checked_component(tmp_path, settings("--sao-lambda-alpha=0.1"))
        options = {"algorithm_options": {flag: value}}
        try:
            sao = TrainingJob(
                "job-0",
                "slime",
                component.base_start,
                job_data_ref(batch_for(0)),
                {**parameters(SLIME_ALGORITHMS["sao"]), **options},
                scenario="s",
            )
            with pytest.raises(ValueError, match=r"both set sao-lambda-alpha; keep it in algorithm_options"):
                component.check_job(sao)
            # Without options, the job runs with the same deployment.
            component.check_job(replace(sao, parameters=parameters(SLIME_ALGORITHMS["sao"])))
            # The supervised family's flag is --sft-lambda-alpha, which training.options does not set.
            component.check_job(replace(sao, parameters={**parameters("sft"), **options}))
            with pytest.raises(ValueError, match="both set sao-lambda-alpha"):
                component.check_job(sao)
        finally:
            component.close()


@pytest.mark.property
@hypothesis_settings(max_examples=6, deadline=None)
@given(models=st.lists(st.sampled_from(["student", "other", "invalid"]), min_size=1, max_size=6))
@example(models=["student", "other"])
@example(models=["other", "student", "invalid", "student"])
def test_every_student_model_is_checked_even_after_a_different_job_failed(models):
    with worker_launch() as (tmp_path, build_calls, monkeypatch):
        opd = resolve_loss_family(SLIME_ALGORITHMS["opd"])
        args = build_calls["args"]
        vars(args).update(
            loss_type=opd.loss_type, use_critic=False, rollout_temperature=1.0, calculate_per_token_loss=False
        )

        def parse(arguments):
            # Slime's parse keeps the last --hf-checkpoint, and none for a deployment that names no model.
            models = [argument.split("=", 1)[1] for argument in arguments if argument.startswith("--hf-checkpoint=")]
            args.hf_checkpoint = models[-1] if models else None
            return args

        checked: list[str] = []

        def check_tokenizer(student_path: str, teacher_path: str) -> None:
            checked.append(student_path)
            if student_path != str(tmp_path / "student"):
                raise ValueError("a distillation teacher engine must use the student's token-to-ID vocabulary")

        monkeypatch.setattr(startup, "parse_slime_args", parse)
        monkeypatch.setattr(distill_algorithm, "validate_teacher_tokenizer", check_tokenizer)
        teacher = {
            "teacher-url": "http://teacher:30001",
            "teacher-model-path": "/models/teacher",
            "teacher-timeout": 60.0,
        }
        component = slime_component.SlimeTrainingComponent(settings(teacher_options=teacher))
        try:
            job = TrainingJob(
                "job-0",
                "slime",
                component.base_start,
                job_data_ref(batch_for(0)),
                {"objective": SLIME_ALGORITHMS["opd"]},
                scenario="s",
            )
            # The check has no model: it leaves the tokenizer to each job's driver.
            component.check_job(job)
            assert checked == []
            # Each job's driver parses with its scenario's model, and refuses a teacher of another vocabulary.
            parameters = SlimeJobParameters.from_parameters(job.parameters)
            root = slime_component.scenario_save_root(component.root, job.scenario)
            for model in models:
                deployment = component.save_root_settings(root, tmp_path / model)
                if model == "student":
                    argument_module.job_slime_arguments(deployment, opd, parameters)
                else:
                    with pytest.raises(ValueError, match="token-to-ID vocabulary"):
                        argument_module.job_slime_arguments(deployment, opd, parameters)
            assert checked == [str(tmp_path / model) for model in models]
        finally:
            component.close()


@pytest.mark.property
def test_workers_only_inherit_the_allowed_environment_and_projection_is_idempotent() -> None:
    defaults = {"CUDA_DEVICE_MAX_CONNECTIONS": "1", "NCCL_NVLS_ENABLE": "0"}
    overridden = {"CUDA_DEVICE_MAX_CONNECTIONS": "8", "NCCL_NVLS_ENABLE": "1"}
    credentials = {"MODAL_TOKEN_ID": "id", "MODAL_TOKEN_SECRET": "secret", "E2B_API_KEY": "agentenv-key"}
    endpoints = {
        "E2B_API_URL": "https://api.agentenv.example",
        "E2B_SANDBOX_URL": "https://sandbox.agentenv.example",
        "E2B_DOMAIN": "agentenv.example",
        "REEF_TASK_IMAGES": "/run/task-images/images.json",
    }
    assert startup.job_runtime_env({}) == {"env_vars": defaults}
    # Empty credentials disappear, while an explicitly empty endpoint must override a worker's old one.
    for name, value in {**endpoints, **credentials, "PYTHONPATH": "/repo:/opt/sglang/python"}.items():
        for replacement, gpu in product(("", value), ({}, overridden)):
            source = {name: replacement, "OTHER": "x", **gpu}
            expected = {**defaults, **gpu}
            if replacement or name in endpoints:
                expected[name] = replacement
            runtime = startup.job_runtime_env(source)
            assert runtime == {"env_vars": expected}
            assert startup.job_runtime_env(runtime["env_vars"]) == runtime
    # Self-hosted API credentials must travel together with their routing settings.
    assert startup.job_runtime_env({**credentials, **endpoints, "PYTHONPATH": "  "}) == {
        "env_vars": {**defaults, **credentials, **endpoints}
    }


@pytest.mark.property
def test_retention_options_are_parsed_with_units() -> None:
    passthrough = ["--loss-type", "sft_loss"]
    for radix, binary in ((1000, ""), (1024, "i")):
        for power, prefix in enumerate("KMGT", 1):
            unit = prefix + binary + "B"
            retention, remaining = retention_options(
                [
                    f"--reef-checkpoint-min-free-space=10{unit}",
                    *passthrough,
                    "--reef-checkpoint-max-storage",
                    f"23 {unit.lower()}",
                ]
            )
            assert retention == RetentionSettings(
                min_free_space_bytes=10 * radix**power, max_storage_bytes=23 * radix**power
            )
            assert remaining == passthrough
    for size in ("100", "0GB", "1.5GiB", "-1B", "2PiB"):
        with pytest.raises(SystemExit):
            retention_options([f"--reef-checkpoint-max-storage={size}"])


@pytest.mark.property
def test_slime_rejects_its_legacy_raw_wandb_flags() -> None:
    for enabled, key in product((False, True), (None, "", "secret")):
        args = SimpleNamespace(use_wandb=enabled, wandb_key=key)
        if not (key or enabled):
            startup.validate_tracking_args(args)
            continue
        with pytest.raises(RuntimeError, match="WANDB_API_KEY" if key else r"observability\.wandb") as error:
            startup.validate_tracking_args(args)
        assert "secret" not in str(error.value)


@pytest.mark.integration
def test_the_component_stamps_a_dotted_family_reference_for_the_workers() -> None:
    dotted = SimpleNamespace(loss_family="toy")
    startup.stamp_loss_family_reference(dotted, "toy_pkg.family:ToyAlgorithm")
    assert dotted.loss_family_ref == "toy_pkg.family:ToyAlgorithm"

    builtin = SimpleNamespace(loss_family="sft")
    startup.stamp_loss_family_reference(builtin, "sft")
    assert builtin.loss_family_ref == "reef.train.slime_backend.objectives.sft:SftAlgorithm"
    assert resolve_loss_family(builtin.loss_family_ref) is resolve_loss_family(builtin.loss_family)

    # Another name gets no reference: the driver stamps the reference of the job's algorithm class.
    unreferenced = SimpleNamespace(loss_family="toy")
    startup.stamp_loss_family_reference(unreferenced, "toy")
    assert vars(unreferenced) == {"loss_family": "toy"}


@pytest.mark.property
@pytest.mark.parametrize("mode", ["bridge", "raw"])
def test_bridge_resolution_and_scheduler_progress_follow_the_selected_actor(tmp_path, mode):
    for config, tracker, iteration, reference in product((False, True), repeat=4):
        base = tmp_path / f"case-{int(config)}{int(tracker)}{int(iteration)}{int(reference)}"
        actor = base / ("iter_0000007" if iteration else "actor")
        actor.mkdir(parents=True)
        if config:
            (actor / "config.json").write_text('{"model_type":"qwen3"}')
        if tracker:
            (actor / "latest_checkpointed_iteration.txt").write_text("7")
        ref = str(base / "reference") if reference else None
        args = start_args(
            base, megatron_to_hf_mode=mode, load=str(actor), hf_checkpoint=str(actor), ref_load=ref, start_rollout_id=4
        )
        fallback = mode == "bridge" and not (tracker or config)
        for _ in range(2):
            startup.use_megatron_bridge_first_start_load(args)
            assert args.ref_load == ref
            assert args.load == (ref if fallback and reference else str(actor))
            assert args.start_rollout_id == (0 if fallback else 4)
        startup.set_startup_schedule(args, None)
        if config and not (tracker or iteration):
            startup.set_startup_schedule(args, 49)
            assert args.reef_startup_scheduler_samples == 49
        else:
            with pytest.raises(ValueError, match="startup schedule"):
                startup.set_startup_schedule(args, 0)
            assert args.reef_startup_scheduler_samples is None


@pytest.mark.property
@hypothesis_settings(max_examples=5, deadline=None)
@given(mode=st.sampled_from(["bridge", "raw"]), name=st.text("abcdefgh", min_size=1, max_size=8))
@example(mode="bridge", name="actor")
@example(mode="raw", name="actor")
def test_a_substituted_actor_is_refused_before_start_and_retry_uses_only_the_requested_tree(mode, name):
    with worker_launch() as (tmp_path, build_calls, _):
        job, directory = first_job(tmp_path)
        actor = tmp_path / name
        actor.mkdir()
        (actor / "config.json").write_text('{"model_type": "unsupported"}')
        args = build_calls["args"]
        args.megatron_to_hf_mode = mode
        args.hf_checkpoint = str(actor)
        args.load = args.ref_load = str(tmp_path / "reference")
        with pytest.raises(ValueError, match="explicit actor"):
            start_slime_runner(
                settings(f"--load={actor}", f"--hf-checkpoint={actor}", f"--ref-load={args.ref_load}"), job, directory
            )
        assert "start" not in build_calls["events"]
        args.load = str(actor)
        runner = start_slime_runner(
            settings(f"--load={actor}", f"--hf-checkpoint={actor}", f"--ref-load={args.ref_load}"), job, directory
        )
        runner.close()
        assert runner.args.load == str(actor)
        assert build_calls["events"] == ["start", "close"]


@pytest.mark.integration
def test_bridge_mode_startup_of_a_deployment_that_names_no_model_keeps_its_load(tmp_path: Path) -> None:
    """Each job's driver adds the --hf-checkpoint of its scenario's model; the startup parse has none."""
    args = SimpleNamespace(
        megatron_to_hf_mode="bridge", load=str(tmp_path), ref_load=None, hf_checkpoint=None, start_rollout_id=None
    )
    startup.use_megatron_bridge_first_start_load(args)
    assert (args.load, args.start_rollout_id) == (str(tmp_path), None)

    first = start_args(tmp_path / "empty", load="/models/test", override_opt_param_scheduler=False)
    startup.load_start_checkpoint(first, None, None)
    assert first.override_opt_param_scheduler is False
    assert not getattr(first, "reef_auto_override_opt_param_scheduler", False)
