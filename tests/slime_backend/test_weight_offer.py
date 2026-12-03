"""A Slime job's driver offers the weights of its last checkpoint, and pushes them when an inference component asks."""

from __future__ import annotations

import signal
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest

pytest.importorskip("ray", reason="requires the optional Ray runtime")

from reef.train.slime_backend import weight_offer
from reef.train.slime_backend.weight_offer import JobWeightOffer, offer_held_weights, serve_weight_offer


class LocalHandle:
    """A Ray handle of ``offer`` that calls it in this process: ``handle.method.remote(...)`` returns the result."""

    def __init__(self, offer: JobWeightOffer) -> None:
        self.offer = offer

    def __getattr__(self, name: str) -> SimpleNamespace:
        return SimpleNamespace(remote=getattr(self.offer, name))


def asked_push(offer: JobWeightOffer, runtime_load_id: str) -> tuple[threading.Thread, list[BaseException]]:
    """Ask ``offer`` for a push from another thread, as an inference component does; its failure lands in the list."""
    errors: list[BaseException] = []

    def push() -> None:
        try:
            offer.push(["engine"], [2], runtime_load_id)
        except RuntimeError as exc:
            errors.append(exc)

    thread = threading.Thread(target=push)
    thread.start()
    return thread, errors


def runner(tmp_path: Path, push_weights, *, held: bool = True) -> SimpleNamespace:
    return SimpleNamespace(
        held_export=tmp_path / "hf" / "rollout_0" if held else None,
        lora=False,
        args=SimpleNamespace(offload_train=False),
        group=SimpleNamespace(push_weights=push_weights),
    )


@pytest.fixture(autouse=True)
def local_ray(monkeypatch):
    monkeypatch.setattr(weight_offer.ray, "get", lambda value: value)


@pytest.mark.unit
def test_the_offer_passes_each_push_to_the_driver_and_its_result_back():
    offer = JobWeightOffer()
    assert offer.export_directory() == "" and offer.next_push(0.01) is None
    offer.hold("/save/hf/rollout_0")
    assert offer.export_directory() == "/save/hf/rollout_0"
    thread, errors = asked_push(offer, "inc:3")
    request_id, engines, counts, runtime_load_id = offer.next_push(5)
    assert (engines, counts, runtime_load_id) == (["engine"], [2], "inc:3")
    offer.finish(request_id, None)
    thread.join(5)
    assert not thread.is_alive() and errors == []
    thread, errors = asked_push(offer, "inc:4")
    offer.finish(offer.next_push(5)[0], "RuntimeError: NCCL timeout")
    thread.join(5)
    assert [str(error) for error in errors] == [
        "the training job did not push its weights: RuntimeError: NCCL timeout"
    ]


@pytest.mark.unit
def test_the_driver_pushes_the_first_asked_push_and_returns_a_failure_to_the_caller(tmp_path):
    pushes = []
    offer = JobWeightOffer()
    thread, errors = asked_push(offer, "inc:3")
    serve_weight_offer(runner(tmp_path, lambda *args: pushes.append(args)), LocalHandle(offer), 5)
    thread.join(5)
    assert pushes == [(["engine"], [2], "inc:3")] and errors == []

    def fail(*args):
        raise RuntimeError("NCCL timeout")

    offer = JobWeightOffer()
    thread, errors = asked_push(offer, "inc:4")
    serve_weight_offer(runner(tmp_path, fail), LocalHandle(offer), 5)
    thread.join(5)
    assert [str(error) for error in errors] == [
        "the training job did not push its weights: RuntimeError: NCCL timeout"
    ]


@pytest.mark.unit
def test_a_driver_offers_only_saved_full_weights_and_returns_after_its_wait_when_no_one_asks(tmp_path):
    offer = JobWeightOffer()
    assert not offer_held_weights(runner(tmp_path, None, held=False), LocalHandle(offer))
    assert offer.export_directory() == ""
    assert offer_held_weights(runner(tmp_path, None), LocalHandle(offer))
    assert offer.export_directory() == str((tmp_path / "hf" / "rollout_0").resolve())
    serve_weight_offer(runner(tmp_path, None), LocalHandle(offer), 0.05)


@pytest.mark.unit
def test_a_stop_during_a_push_waits_for_the_push_to_end(tmp_path):
    events = []

    def push(*args):
        signal.raise_signal(signal.SIGTERM)
        events.append("pushed")

    def stop(signum, frame):
        events.append("stopped")
        raise SystemExit(signum)

    offer = JobWeightOffer()
    thread, errors = asked_push(offer, "inc:3")
    previous = signal.signal(signal.SIGTERM, stop)
    try:
        with pytest.raises(SystemExit):
            serve_weight_offer(runner(tmp_path, push), LocalHandle(offer), 5)
    finally:
        signal.signal(signal.SIGTERM, previous)
    thread.join(5)
    # The engines got the whole push, and the caller its result, before the driver stopped.
    assert events == ["pushed", "stopped"] and errors == []
