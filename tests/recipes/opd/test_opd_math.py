"""Evaluation and batching safeguards for the OPD math campaign."""

import json
import os
import runpy
import subprocess
import sys
from argparse import Namespace
from pathlib import Path
from unittest.mock import patch

import pytest
from tests.support.config_helpers import offline_pipeline

from recipes.opd.examples.math.prepare import OPENTHOUGHTS3_DUPLICATE_IDS, select_prompts
from recipes.opd.examples.math.run import Campaign, boxed_answer
from reef.core.reports.teacher_context import TeacherContextReport
from reef.deploy.scenario_cli import read_recipe_file
from reef.samples.distill import StudentSequenceSamples
from reef.storage.scenario.samples import consumed_sample_id, stage_item_id
from reef.train.jobs.distill import DistillJobData

EXAMPLE_CONFIG = Path(__file__).resolve().parents[3] / "recipes" / "opd" / "examples" / "math" / "serve.yaml"
ROUTING_TUTORIAL = Path(__file__).resolve().parents[3] / "tutorials" / "semantic-router" / "opd"


@pytest.mark.parametrize(
    ("response", "expected"),
    [
        (r"The answer is \boxed{007}.", 7),
        (r"\boxed{12} is intermediate; finally \boxed{42}.", 42),
        (r"\boxed{\text{42}}", 42),
        (r"\boxed{42}, revised to \boxed{x}.", None),
        (r"\boxed{1234}", None),
        ("My intermediate calculation is 42.", None),
    ],
)
def test_only_final_boxed_integer_is_scored(response, expected) -> None:
    assert boxed_answer(response) == expected


def test_driver_rejects_batch_mismatch_before_creating_output(tmp_path) -> None:
    config = tmp_path / "serve.yaml"
    config.write_text("training:\n  config:\n    global_batch_size: 32\n")
    output = tmp_path / "results"
    args = Namespace(config=config, steps=1, prompts_per_step=512, samples_per_prompt=4, output=output)
    with pytest.raises(ValueError, match="must equal the global batch size"):
        Campaign(args)
    assert not output.exists()


def test_evaluation_never_submits_training_reports(tmp_path) -> None:
    class Client:
        def __init__(self):
            self.calls = []

        def post(self, path, scenario, payload):
            self.calls.append((path, scenario, payload))
            return {
                "choices": [{"message": {"content": r"\boxed{42}"}, "finish_reason": "stop"}],
                "usage": {"completion_tokens": 8},
            }, {"x-reef-agent-record-id": "receipt"}

        def get(self, path):
            assert path.endswith("/records/receipt")
            return {"agent_record_id": "receipt", "artifact_id": "sft-baseline"}

        def report(self, *args, **kwargs):
            raise AssertionError("Held-out evaluation must not train")

    from recipes.opd.examples.math.run import Question

    campaign = object.__new__(Campaign)
    campaign.output = tmp_path
    campaign.client = Client()
    campaign.args = Namespace(scenario="opd", model="qwen35", seed=0, eval_repeats=2, concurrency=1, eval_tokens=64000)
    campaign.evaluate([Question("q0", "A problem", "42")], 0)
    records = [json.loads(row) for row in (tmp_path / "eval-0000.jsonl").read_text().splitlines()]
    assert len(records) == 2
    assert {row["seed"] for row in records} == {0, 1}
    assert all(row["evaluation"] and row["correct"] for row in records)
    assert {row["artifact_id"] for row in records} == {"sft-baseline"}
    assert [call[2]["max_tokens"] for call in campaign.client.calls] == [64000, 64000]


class CampaignService:
    """A small service double with report deduplication and observable commits."""

    def __init__(self, failure=None):
        self.failure = failure
        self.created_scenarios = []
        self.records = {}
        self.reports = {}
        self.pending = []
        self.commits = []
        self.updates = 0
        self.inference_calls = 0

    def fail_once(self, point):
        if self.failure == point:
            self.failure = None
            raise ConnectionError(f"Injected disconnect at {point}")

    def post(self, path, scenario, payload):
        from reef_client import ReefClientError

        if path == "/reef/scenarios":
            # Reef creates the scenario at its initial snapshot.
            self.created_scenarios.append(payload["name"])
            return {"scenario": payload["name"]}, {}
        if scenario not in self.created_scenarios:
            raise ReefClientError(404, "No scenario")
        evaluation = payload["max_tokens"] == 4
        if evaluation:
            assert "return_token_ids" not in payload
        else:
            assert payload["return_token_ids"] is True
        if evaluation and self.updates == 1:
            self.fail_once("eval-1")
        self.inference_calls += 1
        receipt = f"receipt-{self.inference_calls}"
        self.records[receipt] = {"agent_record_id": receipt, "artifact_id": f"r{self.updates}"}
        return {
            "choices": [{"message": {"content": r"\boxed{42}"}, "finish_reason": "stop"}],
            "usage": {"completion_tokens": 3},
        }, {"x-reef-agent-record-id": receipt}

    def get(self, path):
        from urllib.parse import parse_qs, urlsplit

        from reef_client import ReefClientError

        if path.endswith("/artifacts"):
            if not self.created_scenarios:
                raise ReefClientError(404, "No scenario")
            rows = [
                {
                    "artifact_id": f"r{i}",
                    "operation": "training" if i else "creation",
                    "active": i == self.updates,
                }
                for i in range(self.updates + 1)
            ]
            return {"artifacts": list(reversed(rows))}
        if "/records/" in path:
            return self.records[path.rsplit("/", 1)[-1]]
        if "/commits?" in path:
            self.fail_once("verify-1")
            after = int(parse_qs(urlsplit(path).query)["after_commit_number"][0])
            # Force the submission and its checkpoint onto separate pages.
            page = self.commits[after : after + 1]
            return {"commits": page, "next_after_commit_number": after + 1 if after + 1 < len(self.commits) else None}
        assert path == "/reef/status"
        return {}

    def report(self, scenario, payload, *, references):
        identifier = payload["agent_record_id"]
        saved = {**payload, "references": references}
        if identifier in self.reports:
            assert self.reports[identifier] == saved
        else:
            self.reports[identifier] = saved
            sample = consumed_sample_id(stage_item_id(scenario, f"{identifier}:0"))
            self.pending.extend([identifier, *references, sample])
            if len(self.pending) == 6:
                step = self.updates + 1
                for event, version, consumed in (
                    ("submitted", self.updates, self.pending),
                    ("checkpoint", step, []),
                    ("finished", step, []),
                ):
                    self.commits.append(
                        {
                            "commit_number": len(self.commits) + 1,
                            "operation": "training",
                            "operation_verified": True,
                            "activated": event == "checkpoint",
                            "components": {"weights": f"r{version}"},
                            "consumed_ids": consumed,
                            "metrics": {"training_job": {"event": event, "job_id": f"job-{step}"}},
                        }
                    )
                self.updates = step
                self.pending = []
        # The service accepted the report even when the HTTP response is lost.
        self.fail_once(f"report-{len(self.reports)}")
        return {"agent_record_id": identifier}


@pytest.fixture
def campaign_args(tmp_path):
    config = tmp_path / "serve.yaml"
    config.write_text(
        "training:\n  config:\n    global_batch_size: 2\ninference:\n  options:\n    context-length: 16\n"
    )
    train_data = tmp_path / "train.jsonl"
    train_data.write_text("\n".join(json.dumps({"id": f"t{i}", "prompt": "Training problem"}) for i in range(2)))
    eval_data = tmp_path / "eval.jsonl"
    eval_data.write_text(json.dumps({"id": "e0", "prompt": "Held-out problem", "answer": "42"}) + "\n")
    return Namespace(
        config=config,
        url="http://test",
        scenario="test",
        model="qwen35",
        output=tmp_path / "results",
        train_data=train_data,
        eval_data=eval_data,
        steps=2,
        prompts_per_step=1,
        samples_per_prompt=2,
        train_tokens=3,
        eval_tokens=4,
        eval_repeats=2,
        eval_every=1,
        seed=0,
        concurrency=1,
        timeout=1,
        resume=False,
        baseline_eval=None,
    )


def test_the_shipped_stack_takes_run_sh_batches_of_64_prompts_by_four_samples(campaign_args) -> None:
    # run.sh drives 64 prompts by four samples per update; the global batch size must hold all of them.
    campaign_args.config = EXAMPLE_CONFIG
    campaign_args.prompts_per_step, campaign_args.samples_per_prompt = 64, 4
    Campaign(campaign_args)
    assert (campaign_args.output / "config.json").is_file()


@pytest.mark.parametrize("failure", ["report-1", "report-2", "verify-1", "eval-1"])
def test_campaign_resumes_without_retraining_or_resampling_finished_batches(monkeypatch, campaign_args, failure):
    from recipes.opd.examples.math import run

    service = CampaignService(failure)
    monkeypatch.setattr(run, "ReefClient", lambda *args, **kwargs: service)
    with pytest.raises(ConnectionError, match="Injected disconnect"):
        Campaign(campaign_args).run()
    campaign_args.resume = True
    Campaign(campaign_args).run()
    assert service.updates == 2
    for step in (1, 2):
        saved = json.loads((campaign_args.output / f"commit-{step:04d}.json").read_text())
        offset = 3 * (step - 1)
        assert saved == {"consumed": service.commits[offset], "activated": service.commits[offset + 1]}
    assert len(service.reports) == 4
    assert service.inference_calls == 10
    metrics = [json.loads(line) for line in (campaign_args.output / "metrics.jsonl").read_text().splitlines()]
    assert [row["step"] for row in metrics] == [0, 1, 2]
    assert [row["artifact_id"] for row in metrics] == ["r0", "r1", "r2"]
    assert all(row["accuracy"] == 1 for row in metrics)
    snapshots = {path: path.read_bytes() for path in campaign_args.output.glob("releases-*.json")}
    # Repeating a completed resume is read-only with respect to the service.
    Campaign(campaign_args).run()
    assert service.inference_calls == 10
    assert service.updates == 2
    assert len((campaign_args.output / "metrics.jsonl").read_text().splitlines()) == 3
    assert all(path.read_bytes() == contents for path, contents in snapshots.items())


def test_resume_rejects_modified_data_before_any_service_call(monkeypatch, campaign_args):
    from recipes.opd.examples.math import run

    service = CampaignService()
    monkeypatch.setattr(run, "ReefClient", lambda *args, **kwargs: service)
    Campaign(campaign_args)
    campaign_args.resume = True
    campaign_args.eval_data.write_text('{"id":"different","prompt":"Changed","answer":"42"}\n')
    with pytest.raises(ValueError, match="same protocol"):
        Campaign(campaign_args)
    assert service.inference_calls == 0


def test_partial_collection_recovers_only_missing_samples_and_torn_last_line(monkeypatch, campaign_args):
    from recipes.opd.examples.math import run

    service = CampaignService()
    monkeypatch.setattr(run, "ReefClient", lambda *args, **kwargs: service)
    # The inference routes answer only a scenario that exists; ``run`` creates it before the first sample.
    service.post("/reef/scenarios", campaign_args.scenario, {"name": campaign_args.scenario})
    campaign = Campaign(campaign_args)
    questions = run.load_questions(campaign_args.eval_data)
    first = campaign.sample((questions[0], 0, True))
    path = campaign.output / "eval-0000.jsonl"
    path.write_bytes((json.dumps(first) + '\n{"question_id":').encode())
    campaign.evaluate(questions, 0, artifact_id="r0")
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert len(rows) == 2
    assert rows[0] == first
    assert service.inference_calls == 2


def test_resume_rejects_incomplete_historical_evaluation(monkeypatch, campaign_args):
    from recipes.opd.examples.math import run

    service = CampaignService("report-2")
    monkeypatch.setattr(run, "ReefClient", lambda *args, **kwargs: service)
    with pytest.raises(ConnectionError):
        Campaign(campaign_args).run()
    path = campaign_args.output / "eval-0000.jsonl"
    path.write_text(path.read_text().splitlines()[0] + "\n")
    campaign_args.resume = True
    with pytest.raises(RuntimeError, match="historical snapshot"):
        Campaign(campaign_args).run()
    assert service.updates == 1
    assert service.inference_calls == 4


@pytest.mark.parametrize(
    "mismatch",
    [
        "record",
        "foreign_sample",
        "missing_sample",
        "reuse_record",
        "reuse_sample",
        "job",
        "missing_job",
        "previous_weights",
        "weights",
        "no_activation",
    ],
)
def test_resume_rejects_a_different_batch_or_checkpoint(monkeypatch, campaign_args, mismatch):
    from recipes.opd.examples.math import run

    service = CampaignService("report-2")
    monkeypatch.setattr(run, "ReefClient", lambda *args, **kwargs: service)
    with pytest.raises(ConnectionError):
        Campaign(campaign_args).run()
    submission, checkpoint, finished = service.commits
    ids = submission["consumed_ids"]
    if mismatch == "record":
        ids[1] = "unrelated-receipt"
    elif mismatch == "foreign_sample":
        ids[2] = consumed_sample_id(stage_item_id("other", f"{ids[0]}:0"))
    elif mismatch == "missing_sample":
        ids.pop()
    elif mismatch == "reuse_record":
        finished["consumed_ids"] = [ids[1]]
    elif mismatch == "reuse_sample":
        finished["consumed_ids"] = [ids[2]]
    elif mismatch == "job":
        checkpoint["metrics"]["training_job"]["job_id"] = "different-job"
    elif mismatch == "missing_job":
        checkpoint["metrics"] = {}
    elif mismatch == "previous_weights":
        submission["components"]["weights"] = "wrong-weights"
    elif mismatch == "weights":
        checkpoint["components"]["weights"] = "wrong-weights"
    else:
        checkpoint["activated"] = False
    campaign_args.resume = True
    with pytest.raises(RuntimeError, match="exact batch"):
        Campaign(campaign_args).run()
    assert service.updates == 1


def test_an_older_commit_can_publish_the_batch_it_consumed(campaign_args):
    from recipes.opd.examples.math.run import report_id

    campaign = Campaign(campaign_args)
    service = CampaignService()
    campaign.client = service
    commit = {
        "commit_number": 1,
        "operation": "training",
        "activated": True,
        "components": {"weights": "r1"},
        "consumed_ids": ["receipt", report_id(campaign_args.scenario, "receipt")],
    }
    service.commits.append(commit)
    history = [{"artifact_id": "r0"}, {"artifact_id": "r1"}]
    with pytest.raises(RuntimeError, match="exact batch"):
        campaign.verify_update(1, [{"receipt": "receipt"}] * 2, history)
    campaign.verify_update(1, [{"receipt": "receipt"}], history)
    saved = json.loads((campaign_args.output / "commit-0001.json").read_text())
    assert saved == {"consumed": commit, "activated": commit}


def test_campaign_prevents_two_drivers_for_one_output(monkeypatch, campaign_args):
    import fcntl

    from recipes.opd.examples.math import run

    service = CampaignService()
    monkeypatch.setattr(run, "ReefClient", lambda *args, **kwargs: service)
    campaign = Campaign(campaign_args)
    with (campaign.output / ".driver.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with pytest.raises(RuntimeError, match="Another driver"):
            campaign.run()
    assert service.inference_calls == 0


def test_prompt_pool_is_seeded_and_disjoint_from_evaluation_and_openthoughts3():
    duplicate = sorted(OPENTHOUGHTS3_DUPLICATE_IDS, key=int)[0]
    prompts = [{"id": str(index), "prompt": f"Question {index}?"} for index in range(40)]
    prompts += [
        {"id": duplicate, "prompt": "Also in OpenThoughts3"},
        {"id": "aime", "prompt": "Find the AIME answer."},
        {"id": "repeat", "prompt": "question 3?"},
    ]
    selected = select_prompts(prompts, ["find the AIME answer"], 30)
    ids = [row["id"] for row in selected]
    assert len(ids) == 30 and len(set(ids)) == 30
    assert not {duplicate, "aime", "repeat"} & set(ids)
    assert ids == [row["id"] for row in select_prompts(prompts, ["find the AIME answer"], 30)]
    assert ids != [str(index) for index in range(30)]
    with pytest.raises(ValueError, match="disjoint prompts"):
        select_prompts(prompts, [], 42)


def test_baseline_eval_reuses_an_earlier_evaluation_and_samples_only_for_training_and_later_steps(
    monkeypatch, campaign_args, tmp_path
):
    from recipes.opd.examples.math import run

    service = CampaignService()
    monkeypatch.setattr(run, "ReefClient", lambda *args, **kwargs: service)
    earlier = tmp_path / "earlier-eval-0000.jsonl"
    rows = [
        {
            "question_id": "e0",
            "seed": seed,
            "receipt": f"old-receipt-{seed}",
            "artifact_id": "old-r0",
            "correct": seed == 0,
            "finish_reason": "stop",
            "usage": {"completion_tokens": 5},
            # A real response can hold a Unicode line separator; only newlines end a record.
            "response": "step one\u2028step two \\boxed{42}",
        }
        for seed in range(2)
    ]
    earlier.write_text("".join(json.dumps(row) + "\n" for row in rows))
    campaign_args.baseline_eval = earlier
    campaign_args.steps = 1
    Campaign(campaign_args).run()
    # Two training samples and the step-1 evaluation; nothing for step 0.
    assert service.created_scenarios == ["test"]
    assert service.inference_calls == 4
    assert service.updates == 1
    metrics = [json.loads(line) for line in (campaign_args.output / "metrics.jsonl").read_text().splitlines()]
    assert [(row["step"], row["artifact_id"], row["accuracy"]) for row in metrics] == [
        (0, "old-r0", 0.5),
        (1, "r1", 1.0),
    ]
    assert metrics[0]["elapsed_scope"] == "reused" and metrics[0]["reused_from"] == str(earlier)
    with (campaign_args.output / "eval-0000.jsonl").open() as handle:
        copied = [json.loads(line) for line in handle]
    assert copied == rows
    # Repeating the finished campaign is read-only with respect to the service.
    campaign_args.resume = True
    Campaign(campaign_args).run()
    assert service.created_scenarios == ["test"]
    assert service.inference_calls == 4
    # A baseline for other seeds is refused before any request reaches a fresh scenario.
    fresh = CampaignService()
    monkeypatch.setattr(run, "ReefClient", lambda *args, **kwargs: fresh)
    earlier.write_text(json.dumps({**rows[0], "seed": 7}) + "\n" + json.dumps(rows[1]) + "\n")
    campaign_args.resume = False
    campaign_args.output = tmp_path / "results-2"
    with pytest.raises(ValueError, match="questions and seeds"):
        Campaign(campaign_args).run()
    assert fresh.inference_calls == 0


@pytest.mark.unit
def test_the_recipe_file_names_the_opd_algorithm_and_its_stages(monkeypatch) -> None:
    for name, value in {"OPD_MODEL_PATH": "/models/student", "OPD_TEACHER_PATH": "/models/teacher"}.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setenv("OPD_RUN_DIR", "/tmp/reef-opd-recipe-test")
    # The stack binds every address, so it needs a token to start.
    monkeypatch.setenv("REEF_TOKEN", "test-token")
    pipeline = offline_pipeline(EXAMPLE_CONFIG)

    assert pipeline.recipe.report_type is TeacherContextReport
    classic = pipeline.pipeline.classic_recipe
    assert isinstance(classic.samples, StudentSequenceSamples)
    assert isinstance(classic.jobs, DistillJobData)
    # On-policy: a sample of an artifact that no longer serves does not train.
    assert pipeline.recipe.max_artifact_lag == 0
    # Every sample kind gets the job parameters: Slime's built-in opd algorithm with its options.
    parameters = pipeline.pipeline.context.job_parameters
    assert set(parameters) == {"trajectory", "task"}
    assert parameters["trajectory"]["objective"] == "opd"
    assert parameters["trajectory"]["algorithm_options"] == {
        "teacher": "separate",
        "teacher-update-rate": "0",
        "divergence": "reverse",
        "top-k": "1",
        "importance-sampling-cap": "0",
    }


@pytest.mark.unit
def test_routing_tutorial_matches_the_scenario_sample_ids_in_the_submission(monkeypatch) -> None:
    monkeypatch.setenv("OPD_ROUTING_SCENARIO", "routing-test")
    monkeypatch.syspath_prepend(str(ROUTING_TUTORIAL))
    with patch.dict(sys.modules):
        sys.modules.pop("bridge", None)
        driver = runpy.run_path(str(ROUTING_TUTORIAL / "run_steps.py"))
    service = CampaignService()
    consumed = set()
    for receipt in ("receipt-1", "receipt-2"):
        consumed.update(driver["report_student"](service, receipt))

    assert consumed == set(service.commits[0]["consumed_ids"])


@pytest.mark.unit
def test_the_routing_tutorial_serves_the_example_deployment_and_mounts_a_four_sample_recipe(
    tmp_path, monkeypatch
) -> None:
    models = {}
    for name in ("student", "teacher"):
        models[name] = tmp_path / name
        models[name].mkdir()
        (models[name] / "config.json").write_text("{}")
    run = tmp_path / "run"
    paths = {
        "OPD_MODEL_PATH": str(models["student"]),
        "OPD_TEACHER_PATH": str(models["teacher"]),
        "OPD_RUN_DIR": str(run),
    }
    environment = {**os.environ, **paths, "REEF_TOKEN": "test-token", "REEF_PYTHON": sys.executable}
    subprocess.run(
        ["bash", str(ROUTING_TUTORIAL / "serve-native.sh"), "--config-only"],
        env=environment,
        check=True,
        capture_output=True,
        timeout=60,
    )
    for name, value in {**paths, "REEF_TOKEN": "test-token"}.items():
        monkeypatch.setenv(name, value)
    # The deployment is the example's: Reef assembles its processes, so it holds no recipe and no hyperparameter.
    pipeline = offline_pipeline(run / "serve.yaml", run / "recipe.yaml")

    # The driver mounts the recipe file on the native scenario, which serves and trains the student.
    assert read_recipe_file(run / "recipe.yaml").model == str(models["student"])
    classic = pipeline.pipeline.classic_recipe
    assert isinstance(classic.samples, StudentSequenceSamples)
    assert classic.samples.settings.max_teacher_tokens == 2048
    # One job is one optimizer step of the four student samples of an update.
    assert pipeline.pipeline.facts.job_samples == 4
    parameters = pipeline.pipeline.context.job_parameters["trajectory"]
    assert parameters["objective"] == "opd"
    options = parameters["options"]
    assert (options["rollout-batch-size"], options["global-batch-size"]) == (4, 4)
    assert (options["rollout-max-response-len"], options["rollout-max-context-len"]) == (256, 2048)
