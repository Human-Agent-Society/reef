"""A thinking model's reasoning is read as its answer by GEPA, ACE and Meta-Harness.

Each test runs the recipe's real rounds with the drivers of the recipe's own tests. The scripted model answers as a
server without a reasoning parser does: "<think>...</think>" and then the answer, both in ``content``.
"""
import json
import threading
from contextlib import contextmanager

import pytest
from tests.recipes.ace.test_ace_rounds import AceRounds, ScriptedModel, curation, session
from tests.recipes.gepa.test_gepa_rounds import SEED_TEXT, GepaRounds, SearchModel
from tests.recipes.meta_harness.test_meta_harness_rounds import SEED, Endpoint, MetaHarnessRounds, proposal_reply, tree

from reef.control.recipe.rounds.worker import served_model_url


@contextmanager
def running(server):
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield server
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


def thinking(reasoning: str, answer: str) -> str:
    return f"<think>\n{reasoning}\n</think>\n\n{answer}"


@pytest.mark.integration
def test_ace_counts_the_final_tag(tmp_path) -> None:
    def tagged(tag: str) -> str:
        return json.dumps({"key_insight": "...", "bullet_tags": [{"id": "ace-00001", "tag": tag}]})

    with running(ScriptedModel()) as model:
        ace = AceRounds(tmp_path / "ace", model, job_samples=1)
        try:
            ace.passed()
            ace.accept(*session("a", "Fix the test.", 0.0))
            ace.passed(tagged("neutral"), curation("Read the failing test first."))
            ace.accept(*session("b", "Fix it.", 1.0))
            # This round calls the model through Reef, whose proxy passes the content on as it is.
            gateway = served_model_url(f"http://127.0.0.1:{ace.served.port}", "s")
            reply = thinking(f"Maybe {tagged('harmful')}. No, the bullet helped the agent.", tagged("helpful"))
            ace.round(reply, curation(), environ={"REEF_MODEL_GATEWAY_URL": gateway})
            assert ace.output.returncode == 0 and model.replies == []
            assert "helpful=1 harmful=0" in ace.rules(), ace.rules()
        finally:
            ace.close()


@pytest.mark.integration
def test_gepa_writes_the_final_text(tmp_path) -> None:
    answer = "Solve the problem step by step."
    reasoning = f"The rules were\n```\n{SEED_TEXT}\n```\nProblem 7 failed, its answer is 33. I will be clearer."
    with running(SearchModel()) as model:
        gepa = GepaRounds(tmp_path / "gepa", model, skip_perfect_score=False)
        try:
            gepa.passed()  # writes the base rules
            gepa.passed()  # runs them on a minibatch
            gepa.passed(thinking(reasoning, f"```\n{answer}\n```"))
            gepa.idle()
            [child] = {rules for rules, _ in gepa.lab.runs} - {SEED_TEXT}
            assert child == answer, child
        finally:
            gepa.close()


@pytest.mark.integration
def test_meta_harness_reads_the_final_proposal(tmp_path) -> None:
    reply = thinking('The config is {"tools": []}, so I only change the rules.', proposal_reply(SEED, tree(4)))
    with running(Endpoint()) as endpoint:
        search = MetaHarnessRounds(tmp_path / "meta", endpoint, iterations=1)
        try:
            search.finished(reply)
            assert search.state()["attempts"] == [] and search.serving() == tree(4)
        finally:
            search.close()
