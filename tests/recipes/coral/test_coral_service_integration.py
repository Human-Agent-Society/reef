"""End-to-end: adapter -> real Reef server -> receipt -> journal -> report.

The Reef server is real (``reef.control.api.app.create_app`` with a stub
inference backend, exactly as reef's own service tests build it); the
middleware forwards to it over real HTTP. What LiteLLM would contribute in
production — an opaque proxy hop — is the pass-through the shim reproduces.

Requires the reef package importable (run from a reef checkout); skipped
otherwise so the adapter's own suite stays standalone.
"""

from __future__ import annotations

import asyncio
import json

import pytest

reef_service = pytest.importorskip("reef.control.api.app", reason="requires a reef checkout")

from aiohttp.test_utils import TestClient, TestServer

from recipes.beta.coral.examples.adapter.journal import CallJournal
from recipes.beta.coral.examples.adapter.middleware import ReefGatewayMiddleware
from recipes.beta.coral.examples.adapter.reporter import AttemptReport
from reef.artifact.memory import InMemoryRepositoryBackend
from reef.control.assembly import assemble_dispatcher
from reef.control.scenario.live_objects import LiveObjects
from reef.inference.contracts import InferenceHandler
from reef.inference.http import InferenceProxyRuntime
from reef.storage.sql.scenario.sqlite import SQLiteScenarioStorage
from tests.support.coordination import memory_coordination
from tests.support.inference import wait_for_inference


class _EchoBackend(InferenceHandler):
    async def inference(self, artifact, path, payload):
        del artifact, path, payload
        return {"choices": [{"message": {"content": "a proposed config"}}]}


class _HttpForwarder:
    """ASGI app that forwards to the reef test client — the LiteLLM stand-in."""

    def __init__(self, client: TestClient) -> None:
        self.client = client

    async def __call__(self, scope, receive, send):
        headers = {bytes(k).decode("latin-1"): bytes(v).decode("latin-1") for k, v in scope["headers"]}
        body = bytearray()
        while True:
            message = await receive()
            body.extend(message.get("body", b""))
            if not message.get("more_body"):
                break
        upstream = await self.client.post(scope["path"], data=bytes(body), headers=headers)
        payload = await upstream.read()
        await send(
            {
                "type": "http.response.start",
                "status": upstream.status,
                "headers": [(k.encode(), v.encode()) for k, v in upstream.headers.items()],
            }
        )
        await send({"type": "http.response.body", "body": payload})


def _coral_scope():
    return {
        "type": "http",
        "method": "POST",
        "path": "/v1/chat/completions",
        "headers": [
            (b"content-type", b"application/json"),
            (b"authorization", b"Bearer sk-coral-agent-1-deadbeef"),
            (b"x-coral-agent-id", b"agent-1"),
            (b"x-coral-session-id", b"commit-a"),
        ],
    }


async def _post_through(mw, scope, body: bytes):
    sent = []

    async def receive():
        return {"type": "http.request", "body": body, "more_body": False}

    async def send(message):
        sent.append(message)

    await mw(scope, receive, send)
    status = next(m["status"] for m in sent if m["type"] == "http.response.start")
    payload = b"".join(m.get("body", b"") for m in sent if m["type"] == "http.response.body")
    return status, payload


@pytest.mark.integration
def test_journal_reopen_and_conflicting_reports_preserve_the_first_receipt(tmp_path):
    # The runtime's engine has an HTTP address, so the scenario has a served model; the stub answers for it.
    dispatcher = assemble_dispatcher(
        InMemoryRepositoryBackend.factory(directory=tmp_path / "repository"),
        live=LiveObjects(runtime=InferenceProxyRuntime(base_url="http://engine.test", model_path="reef")),
        scenario_storage=SQLiteScenarioStorage(),
        coordination=memory_coordination(),
    ).start()
    # An inference call never creates a scenario.
    dispatcher.lifecycle.registry.get_or_create("coral-demo")

    async def run():
        reef_client = TestClient(TestServer(reef_service.create_app(dispatcher, inference_handler=_EchoBackend())))
        await reef_client.start_server()
        try:
            await wait_for_inference(reef_client, "coral-demo")
            journal = CallJournal(tmp_path / "calls.jsonl")
            mw = ReefGatewayMiddleware(
                _HttpForwarder(reef_client),
                scenario="coral-demo",
                journal=journal,
                extra_tags={"coral-run": "run-1"},
            )

            # inference through the adapter: reef must accept (scenario header
            # stamped by us, not by CORAL) and hand back a receipt
            status, payload = await _post_through(
                mw, _coral_scope(), json.dumps({"messages": [{"role": "user", "content": "hi"}]}).encode()
            )
            assert status == 200
            assert json.loads(payload)["choices"][0]["message"]["content"] == "a proposed config"

            (record,) = journal.records()
            assert record.agent_record_id, "reef receipt must be captured"
            assert record.agent_id == "agent-1"

            # grader finalizes later: report with exact references
            report = AttemptReport(
                scenario="coral-demo",
                agent_id="agent-1",
                commit_hash="commit-a",
                score=0.9,
                status="improved",
                run_id="run-1",
                references=(record.agent_record_id,),
            )

            first = await reef_client.post(
                "/reef/report", json=report.payload(), headers={"x-reef-scenario": "coral-demo"}
            )
            assert first.status == 200
            echoed = (await first.json())["agent_record_id"]

            # duplicate grader run: identical resend dedups, no double count
            retry = await reef_client.post(
                "/reef/report", json=report.payload(), headers={"x-reef-scenario": "coral-demo"}
            )
            assert retry.status == 200
            assert (await retry.json())["agent_record_id"] == echoed

            # conflicting resend (same id, different score) must be rejected
            conflicting = dict(report.payload())
            conflicting["score"] = 0.1
            conflict = await reef_client.post(
                "/reef/report", json=conflicting, headers={"x-reef-scenario": "coral-demo"}
            )
            assert conflict.status == 409
            await conflict.read()
            reopened = CallJournal(tmp_path / "calls.jsonl")
            assert list(reopened.records()) == [record]
            replay = await reef_client.post(
                "/reef/report", json=report.payload(), headers={"x-reef-scenario": "coral-demo"}
            )
            assert replay.status == 200
            assert (await replay.json())["agent_record_id"] == echoed

            from dataclasses import replace

            next_report = replace(report, commit_hash="commit-b", score=0.1)
            accepted = await reef_client.post(
                "/reef/report", json=next_report.payload(), headers={"x-reef-scenario": "coral-demo"}
            )
            assert accepted.status == 200
            assert (await accepted.json())["agent_record_id"] != echoed
        finally:
            await reef_client.close()

    try:
        asyncio.run(run())
    finally:
        dispatcher.close()
