"""Evaluation and batching safeguards for the OPD math campaign."""

import json
import os
import runpy
import subprocess
import sys
import threading
import time
from argparse import Namespace
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from reef_client import ReefClient

from recipes.opd.examples.math.prepare import OPENTHOUGHTS3_DUPLICATE_IDS, select_prompts
from recipes.opd.examples.math.run import Campaign, boxed_answer, served_history
from reef.config.parsing import service_config_from_mapping
from tests.support.config_helpers import load_deployment
from tests.support.openai_stub import StubOpenAI
from tests.support.records import inference, report
from tests.support.round_scripts import REPLY, TOKEN, ServedReef, accept_reports
from tests.support.running_rounds import RunningRounds
from tests.support.serving import wait_for_serving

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


@pytest.mark.parametrize("start", ["new", "resume", "exposed_token", "linked_token", "shared_directory"])
def test_run_script_checks_the_service_token_before_starting_the_recipe(tmp_path, start) -> None:
    programs = tmp_path / "programs"
    programs.mkdir()
    calls = tmp_path / "calls"
    # A list of runs that is longer than a pipe holds.
    runs = tmp_path / "runs"
    runs.write_text(json.dumps([{"state": "running" if start == "resume" else "stopped"}, {"reason": "x" * 300_000}]))
    # Stand-ins for the programs that the script starts. Each one writes its arguments, and the service stays up.
    stand_ins = {
        "docker": "",
        "curl": 'echo "curl $*" >> "$CALLS"\n',
        "python": 'echo "python $*" >> "$CALLS"\ncase "$*" in\n'
        '"-m reef serve"*) exec sleep 60 ;;\n"-m reef recipe status"*) cat "$RUNS" ;;\n'
        'run.py" "*) printf "%s" "$REEF_TOKEN" > "$CALLS.token" ;;\nesac\n',
    }
    for name, body in stand_ins.items():
        (programs / name).write_text(f"#!/bin/sh\n{body}")
        (programs / name).chmod(0o755)
    data = tmp_path / "data"
    data.mkdir()
    for name in ("deepmath.jsonl", "aime24.jsonl"):
        (data / name).touch()
    environ = {name: value for name, value in os.environ.items() if not name.startswith(("OPD_", "REEF_"))}
    environ |= {
        "PATH": f"{programs}:{os.environ['PATH']}",
        "CALLS": str(calls),
        "RUNS": str(runs),
        "OPD_MODEL_PATH": str(data),
        "OPD_TEACHER_PATH": str(data),
        "OPD_DATA": str(data),
        "OPD_RUN_DIR": str(tmp_path / "run"),
        "REEF_PORT": "18900",
    }
    run_dir = tmp_path / "run"
    token = run_dir / "token"
    if start != "new":
        run_dir.mkdir(mode=0o755)
        if start == "linked_token":
            target = tmp_path / "other-token"
            target.write_text("other-token\n")
            target.chmod(0o600)
            token.symlink_to(target)
        elif start == "shared_directory":
            run_dir.chmod(0o777)
        else:
            token.write_text("existing-token\n")
            token.chmod(0o644 if start == "exposed_token" else 0o600)
    script = EXAMPLE_CONFIG.with_name("run.sh")
    ran = subprocess.run(["bash", str(script)], env=environ, capture_output=True, text=True, timeout=50, umask=0)
    if start in {"exposed_token", "linked_token", "shared_directory"}:
        assert ran.returncode != 0
        assert {
            "exposed_token": "may have been exposed",
            "linked_token": "no symlinks",
            "shared_directory": "writable only by that user",
        }[start] in ran.stderr
        assert "reef serve" not in calls.read_text()
        return
    assert ran.returncode == 0, ran.stderr
    assert token.stat().st_mode & 0o777 == 0o600
    if start == "new":
        assert run_dir.stat().st_mode & 0o777 == 0o700
    else:
        assert token.read_text() == "existing-token\n"
    assert calls.with_suffix(".token").read_text() == token.read_text().strip()
    assert token.read_text().strip()
    lines = calls.read_text().splitlines()
    [serve] = [line for line in lines if "reef serve" in line]
    assert serve.endswith("--reef.port 18900"), "serve.yaml names another port"
    assert len([line for line in lines if "reef recipe run" in line]) == (0 if start == "resume" else 1)
    addresses = [word for line in lines for word in line.split() if word.startswith("http://")]
    assert addresses
    assert all(address.startswith("http://127.0.0.1:18900") for address in addresses)


def test_driver_rejects_batch_mismatch_before_creating_output(tmp_path) -> None:
    config, recipe_config = tmp_path / "serve.yaml", tmp_path / "config.json"
    config.write_text("inference:\n  options:\n    context-length: 16\n")
    recipe_config.write_text(json.dumps({"job_samples": 32}))
    output = tmp_path / "results"
    args = Namespace(
        config=config,
        recipe_config=recipe_config,
        steps=1,
        prompts_per_step=512,
        samples_per_prompt=4,
        output=output,
    )
    with pytest.raises(ValueError, match="must equal job_samples"):
        Campaign(args)
    assert not output.exists()


#: The clock of the driver with short waits between two reads of the service.
SHORT_WAITS = SimpleNamespace(monotonic=time.monotonic, sleep=lambda _: time.sleep(0.02))


class CampaignService:
    """A small service double whose recipe trains two reports in one job, and serves its artifact a little later."""

    def __init__(self, failure=None):
        self.failure = failure
        self.created_scenarios = []
        self.records = {}
        self.reports = {}
        self.pending = []
        self.commits = []
        #: The updates that serve, and the reads of the artifacts until a trained one serves.
        self.updates = 0
        self.unserved_reads = 0
        self.job_state = "finished"
        self.inference_calls = 0
        #: The reads of the status until the engines of a new scenario answer; they refuse calls before.
        self.starting_reads = 2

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
        if self.starting_reads:
            raise ReefClientError(503, "The inference engine is starting.")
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
            serving = self.updates
            if self.unserved_reads:
                self.unserved_reads -= 1
                serving -= 1
            rows = [
                {"artifact_id": f"r{i}", "operation": "training" if i else "creation", "active": i == serving}
                for i in range(self.updates + 1)
            ]
            return {"artifacts": list(reversed(rows))}
        if path.endswith("/inference/status"):
            if self.starting_reads:
                self.starting_reads -= 1
                return {"artifact_id": f"r{self.updates}", "state": "starting"}
            return {"artifact_id": f"r{self.updates}", "state": "ready"}
        if path.endswith("/recipe-runs"):
            return {"runs": [{"run_id": "run", "state": "running"}]}
        if path.endswith("/recipe-runs/run"):
            asked = {"state": self.job_state, "error": "out of memory"}
            played = [{"training": asked}] if self.reports or self.job_state == "queued" else []
            return {"rounds": [{"training": None}, *played]}
        if "/records/" in path:
            return self.records[path.rsplit("/", 1)[-1]]
        if "/commits?" in path:
            self.fail_once("verify-1")
            after = int(parse_qs(urlsplit(path).query)["after_commit_number"][0])
            # Force the submission and its checkpoint onto separate pages.
            page = self.commits[after : after + 1]
            return {"commits": page, "next_after_commit_number": after + 1 if after + 1 < len(self.commits) else None}
        raise AssertionError(f"unexpected read of {path}")

    def report(self, scenario, payload, *, references):
        identifier = payload["agent_record_id"]
        saved = {**payload, "references": references}
        if identifier in self.reports:
            assert self.reports[identifier] == saved
        else:
            self.reports[identifier] = saved
            self.pending.append(identifier)
            if len(self.pending) == 2:
                step = self.updates + 1
                request = {"samples": [f"recipe-round/set-{step}/{name}.0" for name in self.pending]}
                for event, version in (("submitted", step - 1), ("checkpoint", step), ("finished", step - 1)):
                    job = {"event": event, "job_id": f"job-{step}"}
                    metrics = {"training_job": job}
                    if event == "submitted":
                        metrics["training_request"] = request
                    self.commits.append({"components": {"weights": f"r{version}"}, "metrics": metrics})
                # The next round of the recipe serves the artifact.
                self.commits.append({"components": {"weights": f"r{step}"}, "metrics": None})
                self.updates, self.unserved_reads = step, 1
                self.pending = []
        # The service accepted the report even when the HTTP response is lost.
        self.fail_once(f"report-{len(self.reports)}")
        return {"agent_record_id": identifier}


@pytest.fixture
def campaign_args(tmp_path):
    config, recipe_config = tmp_path / "serve.yaml", tmp_path / "config.json"
    config.write_text("inference:\n  options:\n    context-length: 16\n")
    recipe_config.write_text(json.dumps({"job_samples": 2}))
    train_data = tmp_path / "train.jsonl"
    train_data.write_text("\n".join(json.dumps({"id": f"t{i}", "prompt": "Training problem"}) for i in range(2)))
    eval_data = tmp_path / "eval.jsonl"
    eval_data.write_text(json.dumps({"id": "e0", "prompt": "Held-out problem", "answer": "42"}) + "\n")
    return Namespace(
        config=config,
        recipe_config=recipe_config,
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
    # run.sh drives 64 prompts by four samples per update; a job of the recipe must hold all of them.
    campaign_args.config, campaign_args.recipe_config = EXAMPLE_CONFIG, EXAMPLE_CONFIG.with_name("config.json")
    campaign_args.prompts_per_step, campaign_args.samples_per_prompt = 64, 4
    Campaign(campaign_args)
    assert (campaign_args.output / "config.json").is_file()


@pytest.mark.parametrize("failure", ["report-1", "report-2", "verify-1", "eval-1"])
def test_campaign_resumes_without_retraining_or_resampling_finished_batches(monkeypatch, campaign_args, failure):
    from recipes.opd.examples.math import run

    monkeypatch.setattr(run, "time", SHORT_WAITS)
    service = CampaignService(failure)
    monkeypatch.setattr(run, "ReefClient", lambda *args, **kwargs: service)
    with pytest.raises(ConnectionError, match="Injected disconnect"):
        Campaign(campaign_args).run()
    campaign_args.resume = True
    Campaign(campaign_args).run()
    assert service.updates == 2
    for step in (1, 2):
        saved = json.loads((campaign_args.output / f"commit-{step:04d}.json").read_text())
        offset = 4 * (step - 1)
        assert saved == {"submitted": service.commits[offset], "checkpoint": service.commits[offset + 1]}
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
    service.starting_reads = 0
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

    monkeypatch.setattr(run, "time", SHORT_WAITS)
    service = CampaignService("report-2")
    monkeypatch.setattr(run, "ReefClient", lambda *args, **kwargs: service)
    with pytest.raises(ConnectionError):
        Campaign(campaign_args).run()
    # The first update serves before the driver resumes.
    service.unserved_reads = 0
    path = campaign_args.output / "eval-0000.jsonl"
    path.write_text(path.read_text().splitlines()[0] + "\n")
    campaign_args.resume = True
    with pytest.raises(RuntimeError, match="historical snapshot"):
        Campaign(campaign_args).run()
    assert service.updates == 1
    assert service.inference_calls == 4


@pytest.mark.parametrize(
    "mismatch", ["samples", "other_samples", "job", "missing_job", "two_jobs", "previous_weights", "weights"]
)
def test_resume_rejects_a_different_batch_or_checkpoint(monkeypatch, campaign_args, mismatch):
    from recipes.opd.examples.math import run

    monkeypatch.setattr(run, "time", SHORT_WAITS)
    service = CampaignService("report-2")
    monkeypatch.setattr(run, "ReefClient", lambda *args, **kwargs: service)
    with pytest.raises(ConnectionError):
        Campaign(campaign_args).run()
    submission, checkpoint, finished, _ = service.commits
    if mismatch == "samples":
        submission["metrics"]["training_request"]["samples"].pop()
    elif mismatch == "other_samples":
        # Another campaign's batch: as many samples, from the same artifact.
        submission["metrics"]["training_request"]["samples"] = ["recipe-round/set-1/a.0", "recipe-round/set-1/b.0"]
    elif mismatch == "job":
        checkpoint["metrics"]["training_job"]["job_id"] = "different-job"
    elif mismatch == "missing_job":
        checkpoint["metrics"] = None
    elif mismatch == "two_jobs":
        finished.update(checkpoint)
    elif mismatch == "previous_weights":
        submission["components"]["weights"] = "wrong-weights"
    else:
        checkpoint["components"]["weights"] = "wrong-weights"
    campaign_args.resume = True
    with pytest.raises(
        RuntimeError,
        match=r"training job that made r1|job that made r1 did not train exactly the 2 given reports from r0",
    ):
        Campaign(campaign_args).run()
    assert service.updates == 1


def test_a_failed_job_ends_the_campaign(monkeypatch, campaign_args):
    from recipes.opd.examples.math import run

    monkeypatch.setattr(run, "time", SHORT_WAITS)
    service = CampaignService()
    service.job_state = "failed"
    monkeypatch.setattr(run, "ReefClient", lambda *args, **kwargs: service)
    with pytest.raises(RuntimeError, match="Training failed: out of memory"):
        Campaign(campaign_args).run()


@pytest.mark.parametrize("training", ["serves", "waits to serve", "submitted", "asked for"])
def test_a_new_campaign_refuses_a_scenario_that_trained(monkeypatch, campaign_args, training):
    from recipes.opd.examples.math import run

    service = CampaignService()
    service.created_scenarios.append(campaign_args.scenario)
    # Another client's training, at each point from the round's request to the artifact that serves.
    if training in ("serves", "waits to serve"):
        service.updates, service.unserved_reads = 1, 2 if training == "waits to serve" else 0
    elif training == "submitted":
        service.commits.append({"metrics": {"training_job": {"event": "submitted", "job_id": "job-1"}}})
    else:
        service.job_state = "queued"
    monkeypatch.setattr(run, "ReefClient", lambda *args, **kwargs: service)
    with pytest.raises(RuntimeError, match="Use a fresh scenario"):
        Campaign(campaign_args).run()
    assert service.inference_calls == 0 and not service.reports


def test_an_ended_recipe_run_ends_the_wait_with_its_reason():
    from recipes.opd.examples.math.run import check_recipe_run

    ended = {"run_id": "run", "state": "failed", "reason": "the round script exited with 1"}
    client = SimpleNamespace(get=lambda _: {"runs": [ended]})
    with pytest.raises(RuntimeError, match="run run failed: the round script exited with 1"):
        check_recipe_run(client, "s")


def test_an_artifact_serves_once_the_engines_answer_with_it():
    from reef_client import ReefClientError

    from recipes.opd.examples.math.run import serves

    status = {"artifact_id": "r0", "state": "ready"}
    client = SimpleNamespace(get=lambda _: status)
    # The history may name r1 already, while the engines still answer with r0.
    assert serves(client, "s") and serves(client, "s", "r0") and not serves(client, "s", "r1")

    def refuse(code):
        def get(_):
            raise ReefClientError(code, "refused")

        return SimpleNamespace(get=get)

    assert not serves(refuse(503), "s", "r1")
    with pytest.raises(ReefClientError):
        serves(refuse(401), "s", "r1")


def test_only_artifacts_that_served_are_history():
    created = {"artifact_id": "r0", "operation": "creation", "active": True}
    first = {"artifact_id": "r1", "operation": "training", "active": False}
    second = {"artifact_id": "r2", "operation": "training", "active": False}
    assert served_history([]) == []
    assert served_history([first, created]) == [created]
    served = {**created, "active": False}
    assert served_history([{**first, "active": True}, served]) == [served, {**first, "active": True}]
    for rows in ([second, first, created], [first, served], [{**first, "operation": "import"}, created]):
        with pytest.raises(RuntimeError, match="one update that waits to serve"):
            served_history(rows)


@pytest.fixture
def opd_service(tmp_path):
    """A Reef app with a stub trainer that runs the rounds of the OPD recipe, two samples a job, on the scenario ``s``,
    and an engine that answers the calls."""
    engine = StubOpenAI()
    thread = threading.Thread(target=engine.serve_forever, daemon=True)
    thread.start()
    reef = ServedReef(tmp_path / "reef", model_url=f"http://127.0.0.1:{engine.server_port}")
    try:
        reef.dispatcher.lifecycle.create_scenario("s")
        wait_for_serving(reef.dispatcher, "s")
        with RunningRounds(tmp_path, reef, "opd", {"job_samples": 2}):
            yield reef
    finally:
        reef.close()
        engine.shutdown()
        engine.server_close()
        thread.join()


@pytest.mark.integration
def test_the_campaign_trains_each_batch_with_the_rounds_of_the_recipe(
    monkeypatch, campaign_args, opd_service: ServedReef
) -> None:
    from recipes.opd.examples.math import run

    monkeypatch.setattr(run, "time", SHORT_WAITS)
    monkeypatch.setenv("REEF_TOKEN", TOKEN)
    campaign_args.url = f"http://127.0.0.1:{opd_service.served.port}"
    campaign_args.scenario, campaign_args.model, campaign_args.timeout = "s", "active", 60
    Campaign(campaign_args).run()

    # Two updates, each one job on the two samples that the artifact before it made.
    assert [len(job.samples) for job in opd_service.batches] == [2, 2]
    metrics = [json.loads(line) for line in (campaign_args.output / "metrics.jsonl").read_text().splitlines()]
    versions = [row["artifact_id"] for row in metrics]
    assert [row["step"] for row in metrics] == [0, 1, 2] and len(set(versions)) == 3
    for step in (1, 2):
        rows = (campaign_args.output / f"train-{step:04d}.jsonl").read_text().splitlines()
        assert {json.loads(row)["artifact_id"] for row in rows} == {versions[step - 1]}
        saved = json.loads((campaign_args.output / f"commit-{step:04d}.json").read_text())
        assert saved["checkpoint"]["components"]["weights"] == versions[step]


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

    monkeypatch.setattr(run, "time", SHORT_WAITS)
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


@pytest.fixture
def routing_driver(monkeypatch):
    """The names of the routing tutorial's driver, ``run_steps.py``, for the scenario ``s``."""
    monkeypatch.setenv("OPD_ROUTING_SCENARIO", "s")
    monkeypatch.syspath_prepend(str(ROUTING_TUTORIAL))
    with patch.dict(sys.modules):
        sys.modules.pop("bridge", None)
        yield runpy.run_path(str(ROUTING_TUTORIAL / "run_steps.py"))


@pytest.mark.integration
def test_the_routing_tutorial_waits_until_the_artifact_of_its_reports_serves(
    routing_driver, opd_service: ServedReef
) -> None:
    client = ReefClient(f"http://127.0.0.1:{opd_service.served.port}", token=TOKEN)
    before = routing_driver["weights"](client)
    first = before[-1]["artifact_id"]
    accept_reports(opd_service.dispatcher, 2, artifact_id=first, metadata={"teacher_context": ""})
    history, job = routing_driver["await_update"](client, before, ["r0", "r1"], 60)

    assert len(history) == 2 and history[-1]["active"]
    assert job["submitted"]["components"]["weights"] == first
    assert job["checkpoint"]["components"]["weights"] == history[-1]["artifact_id"]
    # The recipe leaves out a report with a text for the teacher, so the next job trains one sample of two reports.
    for name, context in (("left-out", "Answer: 4"), ("taken", "")):
        called = replace(inference(name, scenario="s", response=REPLY), artifact_id=history[-1]["artifact_id"])
        opd_service.dispatcher.records.accept_record(called)
        sent = report(f"report-{name}", name, scenario="s", metadata={"teacher_context": context})
        opd_service.dispatcher.records.accept_record(sent)
    with pytest.raises(RuntimeError, match="did not train exactly the 2 given reports"):
        routing_driver["await_update"](client, history, ["report-left-out", "report-taken"], 60)


@pytest.mark.integration
def test_routing_restarts_after_stop_and_timeout_without_calling_an_unready_student(
    routing_driver, tmp_path, monkeypatch
) -> None:
    import argparse
    import threading
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    state = {
        "created": False,
        "status_reads": 0,
        "run_reads": 0,
        "ready": False,
        "run_state": "running",
        "inferred_when_ready": [],
    }

    class Native(BaseHTTPRequestHandler):
        def reply(self, status: int, body: dict) -> None:
            data = json.dumps(body).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self) -> None:
            if not state["created"]:
                self.reply(404, {"error": {"message": "no such scenario"}})
            elif self.path.endswith("/inference/status"):
                state["status_reads"] += 1
                if state["status_reads"] == 1:
                    self.reply(503, {"error": {"message": "starting"}})
                    return
                if state["status_reads"] >= 3:
                    state["ready"] = True
                self.reply(200, {"state": "ready" if state["ready"] else "starting", "artifact_id": "a0"})
            elif self.path.endswith("/recipe-runs"):
                state["run_reads"] += 1
                if state["run_reads"] == 1:
                    self.reply(503, {"error": {"message": "control busy"}})
                    return
                self.reply(200, {"runs": [{"run_id": "r", "state": state["run_state"], "reason": "stopped"}]})
            elif "/recipe-runs/" in self.path:
                self.reply(200, {"rounds": []})
            else:
                rows = [{"artifact_id": "a0", "component": "weights", "operation": "creation", "active": True}]
                self.reply(200, {"artifacts": rows})

        def log_message(self, *args) -> None:
            return

    server = ThreadingHTTPServer(("127.0.0.1", 0), Native)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        globals_dict = routing_driver["run"].__globals__
        monkeypatch.setenv("REEF_TOKEN", "n")
        monkeypatch.setenv("ROUTER_TOKEN", "r")
        monkeypatch.setitem(globals_dict, "NATIVE_URL", f"http://127.0.0.1:{server.server_port}")
        monkeypatch.setitem(globals_dict, "read_config", lambda text: {})
        monkeypatch.setitem(globals_dict, "run_recipe", lambda *args, **kwargs: state.__setitem__("created", True))
        monkeypatch.setitem(
            globals_dict,
            "time",
            SimpleNamespace(monotonic=time.monotonic, sleep=lambda _: None),
        )

        def fake_sample(outer, native, records, prompt, seed, tokens, role, artifact_id, **options):
            state["inferred_when_ready"].append((role, state["ready"]))
            return {"native_receipt": f"{role}-{prompt}-{seed}", "artifact_id": artifact_id}

        monkeypatch.setitem(globals_dict, "sample", fake_sample)
        monkeypatch.setitem(globals_dict, "report_student", lambda native, receipt: None)
        monkeypatch.setitem(
            globals_dict,
            "await_update",
            lambda native, before, reports, timeout: ([*before, {"artifact_id": "a1"}], {}),
        )
        real_serves = globals_dict["serves"]
        dropped_once = [False]

        def flaky_serves(native, scenario, artifact_id=None):
            if not dropped_once[0]:
                dropped_once[0] = True
                raise ConnectionResetError("connection reset during startup")
            return real_serves(native, scenario, artifact_id)

        monkeypatch.setitem(globals_dict, "serves", flaky_serves)
        args = argparse.Namespace(update_timeout=5.0, recipe_config="c", model="m", steps=1, train_tokens=16)
        questions = [routing_driver["Question"]("1", "one"), routing_driver["Question"]("2", "two")]
        output = tmp_path / "ok"
        output.mkdir()
        routing_driver["run"](args, questions, output, None)
        assert dropped_once == [True]
        assert state["run_reads"] >= 2
        assert state["status_reads"] == 3
        assert state["inferred_when_ready"]
        assert all(ready for _, ready in state["inferred_when_ready"])

        first_inferences = list(state["inferred_when_ready"])
        # A stopped recipe run fails fast while engines are still starting.
        state.update(
            created=False, status_reads=0, run_reads=1, ready=False, run_state="stopped", inferred_when_ready=[]
        )
        monkeypatch.setitem(
            globals_dict,
            "serves",
            lambda native, scenario, artifact_id=None: False,
        )
        with pytest.raises(RuntimeError, match="No recipe run trains s"):
            routing_driver["run"](args, questions, tmp_path / "stopped", None)
        assert state["inferred_when_ready"] == []

        # If the recipe keeps running but engines never serve, run() times out before calling infer().
        state.update(created=False, status_reads=0, ready=False, run_state="running", inferred_when_ready=[])
        clock = [0.0]
        monkeypatch.setitem(
            globals_dict,
            "time",
            SimpleNamespace(monotonic=lambda: clock[0], sleep=lambda dt: clock.__setitem__(0, clock[0] + dt)),
        )
        with pytest.raises(TimeoutError, match="Timed out waiting for s to serve a0"):
            routing_driver["run"](args, questions, tmp_path / "timeout", None)
        assert state["inferred_when_ready"] == []
        monkeypatch.setitem(globals_dict, "serves", real_serves)
        state.update(
            created=False, status_reads=0, run_reads=0, ready=False, run_state="running", inferred_when_ready=[]
        )
        restarted = tmp_path / "restarted"
        restarted.mkdir()
        routing_driver["run"](args, questions, restarted, None)
        assert state["status_reads"] == 3
        assert state["inferred_when_ready"] == first_inferences
    finally:
        server.shutdown()
        server.server_close()


@pytest.mark.integration
def test_the_tutorial_regenerates_deployment_settings_without_changing_optimizer_steps(tmp_path, monkeypatch) -> None:
    models = {}
    for name in ("student", "teacher"):
        models[name] = tmp_path / name
        models[name].mkdir()
        (models[name] / "config.json").write_text("{}")
    run = tmp_path / "run"
    environment = {
        "OPD_MODEL_PATH": str(models["student"]),
        "OPD_TEACHER_PATH": str(models["teacher"]),
        "OPD_RUN_DIR": str(run),
        "OPD_RECIPE_API_URL": "http://172.17.0.1:8900",
        "REEF_TOKEN": "test-token",
    }
    subprocess.run(
        ["bash", str(ROUTING_TUTORIAL / "serve-native.sh"), "--config-only"],
        env={**os.environ, **environment, "REEF_PYTHON": sys.executable},
        check=True,
        capture_output=True,
        timeout=60,
    )
    for name, value in environment.items():
        monkeypatch.setenv(name, value)
    # The deployment is the example's: it serves and trains the student, scores with the teacher, and runs recipes.
    settings = service_config_from_mapping(load_deployment(run / "serve.yaml"))
    assert settings.teacher_model_path == str(models["teacher"])
    assert settings.recipe_api_url == "http://172.17.0.1:8900"

    config = json.loads((run / "config.json").read_text())
    # One job is one optimizer step of the four student samples of an update.
    assert (config["job_samples"], config["max_teacher_tokens"]) == (4, 2048)
    options = config["job_parameters"]["options"]
    assert (options["rollout-batch-size"], options["global-batch-size"]) == (4, 4)
    assert (options["rollout-max-response-len"], options["rollout-max-context-len"]) == (256, 2048)

    previous = (run / "config.json").read_bytes()
    replacement = tmp_path / "replacement"
    replacement.mkdir()
    (replacement / "config.json").write_text("{}")
    next_run = tmp_path / "next-run"
    environment["OPD_RUN_DIR"] = str(next_run)
    environment.update(OPD_TEACHER_PATH=str(replacement), OPD_RECIPE_API_URL="http://172.17.0.1:8999")
    for key, value in environment.items():
        monkeypatch.setenv(key, value)
    subprocess.run(
        ["bash", str(ROUTING_TUTORIAL / "serve-native.sh"), "--config-only"],
        env={**os.environ, **environment, "REEF_PYTHON": sys.executable},
        check=True,
        capture_output=True,
        timeout=60,
    )

    updated = service_config_from_mapping(load_deployment(next_run / "serve.yaml"))
    assert updated.teacher_model_path == str(replacement)
    assert updated.recipe_api_url == "http://172.17.0.1:8999"
    assert (run / "config.json").read_bytes() == previous
    assert (next_run / "config.json").read_bytes() == previous
    assert settings.teacher_model_path == str(models["teacher"])
