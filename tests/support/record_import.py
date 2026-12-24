"""A dispatcher, and the records that a test imports into it."""

from __future__ import annotations


from tests.support.coordination import memory_coordination

from reef.artifact.memory import InMemoryRepositoryBackend
from reef.control.assembly import assemble_dispatcher
from reef.storage.sql.scenario.sqlite import SQLiteScenarioStorage


def inference_payload(text):
    return {
        "model": "example-model",
        "messages": [{"role": "user", "content": text}],
        "response": {"choices": [{"message": {"role": "assistant", "content": f"answer:{text}"}}]},
        "metadata": {"source": "fixture"},
    }


def imported(record_id, payload=None, request_type="inference"):
    return {
        "agent_record_id": record_id,
        "request_type": request_type,
        "payload": inference_payload(record_id) if payload is None else payload,
    }


def dispatcher_for(tmp_path, live=None, recipes=None):
    """A dispatcher of ``live``. ``recipes`` are the older recipes of its scenarios, None in a test of behavior that
    stays."""
    return assemble_dispatcher(
        InMemoryRepositoryBackend.factory(directory=tmp_path / "repository"),
        live=live,
        scenario_storage=SQLiteScenarioStorage(tmp_path / "records"),
        coordination=memory_coordination(),
        recipes=recipes,
    ).start()
