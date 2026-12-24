"""The imported records and the calls of a scenario train together through its recipe's report samples. This test ends with the recipe classes."""

from __future__ import annotations

import asyncio

import pytest
from aiohttp.test_utils import TestClient, TestServer
from tests.support.inference import wait_for_inference
from tests.support.learning_recipe import LearningRecipe, dispatcher_for
from tests.support.polling import async_wait_until
from tests.support.record_import import imported, inference_payload
from tests.support.runtime_stubs import RecordedJob, RecordingComponent, StubInferenceRuntime

from reef.control.api.app import create_app
from reef.control.scenario.live_objects import LiveObjects
from reef.inference.contracts import InferenceHandler
from reef.train.service.worker import TrainingJobWorker

HEADERS = {"x-reef-scenario": "s", "Authorization": "Bearer import-test-token"}


def served_live() -> LiveObjects:
    """Live objects whose runtime names an HTTP engine and a model, so a recipe's scenarios have a served model; the
    app's ``inference_handler`` answers for that engine."""
    return LiveObjects(runtime=StubInferenceRuntime(base_url="http://engine.test", model_path="example-model"))


def trained_live(batches: list[RecordedJob] | None = None) -> LiveObjects:
    """A deployment that trains weights, whose jobs go into ``batches``."""
    component = RecordingComponent([] if batches is None else batches)
    return LiveObjects(runtime=StubInferenceRuntime(), training=component)


class EchoHandler(InferenceHandler):
    def __init__(self):
        self.calls = 0

    async def inference(self, artifact, path, payload):
        self.calls += 1
        return inference_payload(payload["messages"][0]["content"])["response"]


@pytest.mark.parametrize("bulk", (False, True))
def test_import_then_chat_continue_with_the_same_reported_processor(tmp_path, bulk, monkeypatch):
    # The trainer's worker and the training worker look again soon, so the four jobs end within the waits.
    monkeypatch.setattr("reef.control.workers.training.POLL_SECONDS", 0.01)
    recipe = LearningRecipe()
    dispatcher = dispatcher_for(tmp_path, recipe, served_live())
    for worker in dispatcher.workers.snapshot():
        if isinstance(worker, TrainingJobWorker):
            worker.poll_seconds = 0.01
    handler = EchoHandler()

    async def run():
        async with TestClient(
            TestServer(create_app(dispatcher, tokens="import-test-token", inference_handler=handler))
        ) as client:
            # Interleave records and their feedback just as an online producer
            # does, so the existing processor can consume each ready batch.
            records = []
            for index in range(6):
                name = f"offline-{index}"
                records.extend(
                    [
                        imported(name),
                        imported(f"score-{name}", {"score": 1, "references": [name]}, "report"),
                    ]
                )
            if bulk:
                response = await client.post("/reef/records/batch", headers=HEADERS, json={"records": records})
                assert response.status == 200, await response.text()
                receipts = (await response.json())["records"]
                assert [item["agent_record_id"] for item in receipts] == [item["agent_record_id"] for item in records]
            else:
                for record in records:
                    response = await client.post("/reef/records", headers=HEADERS, json=record)
                    assert response.status == 200, await response.text()
            scenario = dispatcher.lifecycle.registry.get_or_create("s")
            processor = scenario.trainer.pipeline
            await wait_for_training(scenario, recipe, 6)
            if bulk:
                retry = await client.post("/reef/records/batch", headers=HEADERS, json={"records": records})
                assert retry.status == 200
                assert len(recipe.batches) == 3
            assert handler.calls == 0
            assert len(recipe.batches) == 3

            # Retrying an imported record after training/compaction must not
            # reactivate it. Changed content still conflicts.
            retry = await client.post("/reef/records", headers=HEADERS, json=imported("offline-0"))
            assert retry.status == 200
            conflict = await client.post(
                "/reef/records", headers=HEADERS, json=imported("offline-0", inference_payload("changed"))
            )
            assert conflict.status == 409
            await wait_for_inference(client, "s", headers=HEADERS)
            for index in range(2):
                text = f"online-{index}"
                response = await client.post(
                    "/v1/chat/completions",
                    headers=HEADERS,
                    json={"model": "example-model", "messages": [{"role": "user", "content": text}]},
                )
                assert response.status == 200, await response.text()
                receipt = response.headers["x-reef-agent-record-id"]
                feedback = await client.post(
                    "/reef/report", headers=HEADERS, json={"score": 1, "references": [receipt]}
                )
                assert feedback.status == 200, await feedback.text()
            await wait_for_training(scenario, recipe, 8)
            assert handler.calls == 2
            assert scenario.trainer.pipeline is processor
            # Each batch is one job: its submission and its end.
            assert len(scenario.store.history()) == 2 * len(recipe.batches) == 8
            samples = [sample for batch in recipe.batches for sample in batch.samples]
            assert [sample.metadata["messages"][0]["content"] for sample in samples] == [
                *(f"offline-{index}" for index in range(6)),
                "online-0",
                "online-1",
            ]
            assert all(sample.metadata["response"]["choices"] for sample in samples)
            for index in range(6):
                stored = scenario.records.read_for_audit("s", f"offline-{index}")
                assert stored.item.payload == inference_payload(f"offline-{index}")

    try:
        asyncio.run(run())
    finally:
        dispatcher.close()


async def wait_for_training(scenario, recipe, count):
    """Wait until the recipe's jobs trained ``count`` samples and the last job's end committed."""

    def trained() -> int:
        return sum(len(batch.samples) for batch in recipe.batches)

    def ended() -> int:
        return sum(
            (record.metrics or {}).get("training_job", {}).get("event") in ("finished", "failed")
            for record in scenario.store.history()
        )

    await async_wait_until(
        lambda: trained() >= count and ended() >= len(recipe.batches),
        interval_seconds=0.01,
        message="imported records did not finish training",
    )
    assert trained() == count
