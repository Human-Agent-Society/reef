"""The round script of the OpenClaw-RL recipe directory, run as Reef runs it, against a Reef app with a stub trainer.

The script links each turn to its next state, asks the PRM, and registers each judged turn with its reward and
teacher candidates. The first test feeds one stream of calls to the script and to the recipe class
(``recipes.openclawrl.recipe:OpenClawRLRecipe``) with the example's config, each with its own
stub PRM server that votes the same, and checks that the PRM gets the same requests, byte for byte, and that the job
trains the same turns with the same rewards and teacher candidates. Both render each reply with one fake tokenizer
(``tests.recipes.openclawrl.support.FAKE_TRANSFORMERS``): a real tokenizer is not available offline.
"""

from __future__ import annotations

import json
import os
import sys
import time
from dataclasses import fields, replace
from pathlib import Path

import pytest
import yaml
from tests.recipes.openclawrl.support import StubPRM, fake_transformers
from tests.support.config_helpers import offline_pipeline
from tests.support.round_scripts import ServedReef, current_resume, run_round

from recipes.openclawrl.samples import OpenClawRLJudgingSettings
from reef.core.recipe_rounds.manifest import read_recipe_manifest
from reef.core.trajectory.atif import trajectory_reward
from reef.core.trajectory.rendering import normalize_messages_for_template
from reef.protocol.records import AgentRecord, RequestType

REPO_ROOT = Path(__file__).resolve().parents[3]
OPENCLAWRL = REPO_ROOT / "recipes" / "openclawrl"
RECIPE = OPENCLAWRL / "recipe"
EXAMPLE = OPENCLAWRL / "examples" / "openclawrl"
TOOLS = [{"type": "function", "function": {"name": "write", "parameters": {"type": "object", "properties": {}}}}]
TOKENIZER = "/models/prm-tokenizer"
TTL_S = 900.0

#: The votes of each turn: the evaluative judge's, and the hint judge's (a hint, or None for \boxed{-1}).
EVALUATIONS = {
    "c1": [-1, -1, 1],
    "h1": [1, 1, 1],
    "h2": [0, 0, 0],
    "a1": [1, -1, 0],
    "r1": [1, 1, -1],
    "u1": [1, 1, 1],
    "u1b": [-1, -1, -1],
    "e1": [1, 1, 1],
    "t1": [1, 1, 1],
}
HINTS = {
    "c1": ["Keep the haiku to one short line.", "Be brief.", None],
    "h2": [
        "Write in a plain, natural voice.",
        "Write in a plain, natural voice.",
        "Use the student's own words and a plain tone.",
    ],
    "r1": ["Ask which request.", "Confirm the request first.", "Repeat the request back before acting on it."],
    "u1b": ["Pick a warm color such as red.", None, None],
}


def call(
    record_id: str,
    messages: list[dict],
    *,
    reply: dict | None = None,
    session: str | None = None,
    parent: str | None = None,
    created_at: float | None = None,
) -> AgentRecord:
    """A main turn that v1 answered with ``reply``, by default the text ``reply-<record_id>``: the stub PRM finds the
    turn by it."""
    metadata: dict = {}
    if session is not None:
        metadata["tags"] = {"session": session}
    if parent is not None:
        metadata["parent"] = parent
    answer = reply or {"role": "assistant", "content": f"reply-{record_id}"}
    payload = {
        "model": "model",
        "messages": messages,
        "tools": TOOLS,
        "artifact_id": "v1",
        **({"metadata": metadata} if metadata else {}),
        "response": {"choices": [{"message": answer, "finish_reason": "stop"}]},
    }
    return AgentRecord.create(
        scenario="test",
        request_type=RequestType.INFERENCE,
        payload=payload,
        agent_record_id=record_id,
        artifact_id="v1",
        created_at=created_at,
    )


def replied(record_id: str, messages: list[dict], next_message: str) -> list[dict]:
    """The request after the turn ``record_id`` of ``messages``: its reply, then the user's next message."""
    return [
        *messages,
        {"role": "assistant", "content": f"reply-{record_id}"},
        {"role": "user", "content": next_message},
    ]


def stream(now: float) -> list[AgentRecord]:
    """One stream of every case of linking, in order. The calls before ``t1`` came ``now``; ``t1`` came two TTLs
    before them, and ``t2`` after."""
    hermes = [{"role": "system", "content": "hermes"}, {"role": "user", "content": "solve homework/0.txt"}]
    tool_reply = {
        "role": "assistant",
        "content": "reply-h1",
        "reasoning_content": "I read the file first.",
        "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "write", "arguments": '{"a": 1}'}}],
    }
    haiku = [{"role": "user", "content": "Write a haiku about rain."}]
    sum_ = [{"role": "user", "content": "What is 2 + 2?"}]
    same = [{"role": "user", "content": "Same request."}]
    color = [{"role": "user", "content": "Name a color."}]
    count = [{"role": "user", "content": "Count to three."}]
    old = [{"role": "user", "content": "An old question?"}]
    return [
        # The turn that the next call names (x-reef-parent), across a client that restarts its transcript.
        call("c1", haiku, created_at=now),
        call("c2", [{"role": "user", "content": "Too long, redo it in one line."}], parent="c1", created_at=now),
        # A tagged session: h1 is followed by its tool result, h2 by a restarted transcript.
        call("h1", hermes, reply=tool_reply, session="hw", created_at=now),
        call(
            "h2",
            [*hermes, tool_reply, {"role": "tool", "tool_call_id": "call_1", "content": "file contents"}],
            session="hw",
            created_at=now,
        ),
        call(
            "h3",
            [hermes[0], {"role": "user", "content": "too AI-written, redo it naturally"}],
            session="hw",
            created_at=now,
        ),
        # The turn whose messages the next call continues.
        call("a1", sum_, created_at=now),
        call("a2", replied("a1", sum_, "Great, that works!"), created_at=now),
        # A tagged retry: r1 keeps its place, and r3 is its next state.
        call("r1", same, session="rs", created_at=now),
        call("r2", same, session="rs", created_at=now),
        call("r3", replied("r1", same, "next"), session="rs", created_at=now),
        # An untagged retry takes the turn's place.
        call("u1", color, created_at=now),
        call("u1b", color, created_at=now),
        call("u2", replied("u1b", color, "No, a warm one."), created_at=now),
        # A request that only adds the turn's own reply is no next state.
        call("e1", count, created_at=now),
        call("e2", [*count, {"role": "assistant", "content": "the answer is"}], created_at=now),
        # A next state after the TTL.
        call("t1", old, created_at=now - 2 * TTL_S),
        call("t2", replied("t1", old, "late reply"), created_at=now),
    ]


@pytest.fixture
def transformers(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """The fake tokenizer for the recipe classes in this process, and for the round script's process."""
    directory = tmp_path / "packages"
    monkeypatch.setitem(sys.modules, "transformers", fake_transformers(directory))
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join(filter(None, (str(directory), os.environ.get("PYTHONPATH")))))


def by_turn(samples) -> dict[str, tuple]:
    """The reward, the teacher candidates and the steps of each sample, by its reply. The recipe classes store a
    candidate's messages as the client sent them, and the script as Reef normalized them; the trainer normalizes both
    before it renders them, so they compare in that form."""
    made = {}
    for sample in samples:
        steps = sample.trajectory["steps"]
        candidates = [
            (
                candidate
                if candidate["messages"] is None
                else {**candidate, "messages": normalize_messages_for_template(candidate["messages"])}
            )
            for candidate in sample.metadata["teacher_candidates"]
        ]
        made[steps[-1]["message"]] = (trajectory_reward(sample), candidates, steps)
    return made


def script_config(prm: StubPRM, **config) -> dict:
    return {"prm_url": prm.url, "prm_tokenizer_path": TOKENIZER, **config}


@pytest.mark.integration
@pytest.mark.usefixtures("transformers")
def test_a_round_trains_the_turns_that_the_recipe_class_trains(
    reef: ServedReef, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("REEF_TOKEN", "test-token")
    records = stream(time.time())
    reference_prm, script_prm = StubPRM(EVALUATIONS, HINTS), StubPRM(EVALUATIONS, HINTS)
    try:
        parameters = json.loads((EXAMPLE / "config.json").read_text())["job_parameters"]
        recipe = {
            "recipe": {
                "implementation": "recipes.openclawrl.recipe:OpenClawRLRecipe",
                "config": {"job-parameters": {"options": parameters["options"]}},
                "samples": {
                    "prm-url": reference_prm.url,
                    "prm-tokenizer-path": TOKENIZER,
                    "prm-max-hint-candidates": 2,
                },
                "jobs": {"job-samples": 5},
                "algorithm": parameters["algorithm_options"],
            }
        }
        path = tmp_path / "recipe.yaml"
        path.write_text(yaml.safe_dump(recipe))
        reference = offline_pipeline(EXAMPLE / "serve.yaml", path)
        for record in records:
            reference.push(record)
            if record.agent_record_id == "t1":
                # The old turn's run ends as its TTL passed, before the next call comes.
                reference.samples()
        job = reference.next_job()
        reference.close()
        assert job is not None

        for record in records:
            reef.dispatcher.records.accept_record(replace(record, scenario="s"))
        run_round(tmp_path, reef, "openclawrl", script_config(script_prm, job_samples=5, prm_max_hint_candidates=2))
        made = by_turn(reef.wait_for_job().samples)
    finally:
        reference_prm.close()
        script_prm.close()

    expected = by_turn(job.data.samples)
    assert made == expected
    assert {
        reply: (reward, [candidate["hint"] for candidate in candidates])
        for reply, (reward, candidates, _) in made.items()
    } == {
        "reply-c1": (-1.0, ["Keep the haiku to one short line."]),
        "reply-h1": (1.0, [""]),
        "reply-h2": (0.0, ["Write in a plain, natural voice.", "Use the student's own words and a plain tone."]),
        "reply-r1": (1.0, ["Ask which request.", "Confirm the request first."]),
        "reply-u1b": (-1.0, ["Pick a warm color such as red."]),
    }
    # The hint follows the last user message of the turn's request; the anchor reads the student's own sequence.
    assert made["reply-c1"][1][0]["messages"][-1]["content"] == (
        "Write a haiku about rain.\n\n[user's hint / instruction]\nKeep the haiku to one short line."
    )
    assert made["reply-h1"][1] == [
        {"hint": "", "messages": None, "tools": TOOLS, "max_prompt_tokens": 0, "max_tokens": 0}
    ]
    # The PRM got the same requests: the same rendered replies and next states, the same sampling; a1 was judged and
    # declined (a tie and no hint), and no other turn was judged.
    assert sorted(script_prm.bodies) == sorted(reference_prm.bodies)
    assert {turn for turn, _ in script_prm.calls} == {"c1", "h1", "h2", "a1", "r1", "u1b"}
    assert b"I read the file first." in next(body for body in script_prm.bodies if b"reply-h1" in body)


@pytest.mark.integration
@pytest.mark.usefixtures("transformers")
def test_a_round_with_fewer_judged_turns_than_a_job_waits_for_the_missing_calls(
    reef: ServedReef, tmp_path: Path
) -> None:
    prm = StubPRM(EVALUATIONS, HINTS)
    try:
        for record in stream(time.time())[:2]:
            reef.dispatcher.records.accept_record(replace(record, scenario="s"))
        with reef.dispatcher.lifecycle.access.locked("s") as current:
            last = current.records.last_sequence("s")
        run_id = run_round(tmp_path, reef, "openclawrl", script_config(prm, job_samples=3), serving_artifact="v1")
    finally:
        prm.close()

    # c1 is judged and registered: a job is missing two turns, and each call gives at most one turn its next state.
    resume = current_resume(reef, run_id)
    assert resume is not None
    assert (resume.new_records, resume.after_sequence, resume.request_type) == (2, last, "inference")
    assert not reef.batches
    assert {turn for turn, _ in prm.calls} == {"c1"}


@pytest.mark.integration
@pytest.mark.usefixtures("transformers")
def test_a_turn_waits_past_a_call_that_is_no_next_state_and_a_call_answers_only_the_turn_it_names(
    reef: ServedReef, tmp_path: Path
) -> None:
    count = [{"role": "user", "content": "Count to three."}]
    color = [{"role": "user", "content": "Name a color."}]
    records = [
        # e2 names e1 and only adds a reply to its request; e3 names e1 with the user's next message.
        call("e1", count),
        call("e2", [*count, {"role": "assistant", "content": "the answer is"}], parent="e1"),
        call("e3", replied("e1", count, "Thanks!"), parent="e1"),
        # u2 continues the messages of u1, but names e3: it is the next state of e3 alone.
        call("u1", color),
        call("u2", replied("u1", color, "No, a warm one."), parent="e3"),
        # In a session, s2 only adds the reply of s1, and s3 comes from a client that restarted its transcript.
        call("s1", count, session="s"),
        call("s2", [*count, {"role": "assistant", "content": "reply-s1"}], session="s"),
        call("s3", [{"role": "user", "content": "Count further."}], session="s"),
    ]
    prm = StubPRM({turn: [1, 1, 1] for turn in ("e1", "e3", "u1", "s1", "s2")}, {})
    try:
        for record in records:
            reef.dispatcher.records.accept_record(replace(record, scenario="s"))
        run_round(tmp_path, reef, "openclawrl", script_config(prm, job_samples=3))
        made = by_turn(reef.wait_for_job().samples)
    finally:
        prm.close()

    assert set(made) == {"reply-e1", "reply-e3", "reply-s1"}
    assert {turn for turn, _ in prm.calls} == {"e1", "e3", "s1"}


@pytest.mark.unit
def test_the_recipe_directory_reads_as_reef_reads_it_and_its_defaults_are_the_example_s() -> None:
    manifest = read_recipe_manifest(RECIPE)
    assert (manifest.name, manifest.target, str(manifest.src.entry), manifest.tests) == (
        "openclawrl",
        "weights",
        "src/run.py",
        None,
    )
    assert manifest.permissions.actions == frozenset({"register_set", "train"})
    assert manifest.permissions.objectives == ("openclawrl",)
    dockerfile = (RECIPE / "environment" / "Dockerfile").read_text()
    assert 'reef-client>=0.14"' in dockerfile and "transformers" in dockerfile
    config = manifest.config
    # The judge's defaults are those of OpenClawRLJudgingSettings, and the example's where it sets them.
    defaults = {field.name: field.default for field in fields(OpenClawRLJudgingSettings)}
    example = json.loads((EXAMPLE / "config.json").read_text())
    for key in ("session_ttl_s", "max_open_sessions", "prm_m", "prm_temperature", "prm_max_tokens"):
        assert config[key] == defaults[key]
    for key in ("prm_timeout_s", "prm_max_hint_candidates"):
        assert config[key] == example[key]
    assert config["prm_concurrency"] == defaults["prm_concurrency"]
    assert config["prm_url"] == "" and config["prm_tokenizer_path"] == "/opt/prm-tokenizer"
    assert config["job_samples"] == example["job_samples"]
    assert config["job_parameters"]["algorithm_options"] == example["job_parameters"]["algorithm_options"]
    # One job is one optimizer step.
    assert example["job_parameters"]["options"]["global-batch-size"] == str(example["job_samples"])
    assert config["max_artifact_lag"] == 0
