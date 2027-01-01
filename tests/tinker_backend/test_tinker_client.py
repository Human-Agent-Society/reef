"""SDK call-order tests without credentials, model downloads, or GPU dependencies."""

import asyncio
import sys
import threading
from dataclasses import replace
from enum import Enum
from types import SimpleNamespace

import pytest
from hypothesis import given
from hypothesis import strategies as st
from reef_client.provider_protocol import fold_stream, stream_events
from tests.support.tokenizers import TemplateTokenizer

from reef.core.errors import UpstreamStatusError
from reef.core.reasoning import ClosingTagWarning
from reef.core.trajectory.rendering import normalize_messages_for_template
from reef.inference.tinker import chat_stream
from reef.integration.tinker.sampling import (
    DEFAULT_MAX_TOKENS,
    SampleResult,
    TinkerSampler,
    TinkerSDKSampler,
    sample_chat,
)
from reef.train.tinker_backend.checkpoints import TinkerCheckpoint
from reef.train.tinker_backend.client import TinkerSDKClient
from reef.train.tinker_backend.objectives.base import MatrixInput, TinkerCustomLoss, TokenRow
from reef.train.tinker_backend.objectives.losses import CrossEntropyLoss, ImportanceSamplingLoss
from reef.train.tinker_backend.settings import TinkerSettings


class Future:
    def __init__(self, value):
        self.value = value

    def result(self, timeout=None):
        return self.value


class Trainer:
    def __init__(self, events, *, fail=False):
        self.events = events
        self.fail = fail

    def forward(self, data, loss_fn):
        self.events.append(("forward", data, loss_fn))
        # The log probability of each target token: -0.1 times its position.
        return Future(
            SimpleNamespace(
                loss_fn_outputs=[
                    {"logprobs": SimpleNamespace(data=[-0.1 * (index + 1) for index in range(len(datum.model_input))])}
                    for datum in data
                ]
            )
        )

    def forward_backward(self, data, loss_fn, loss_fn_config=None):
        self.events.append(("forward_backward", data, loss_fn))
        return Future(SimpleNamespace(metrics={"loss:sum": -2.0}))

    def forward_backward_custom(self, data, loss_fn):
        value, metrics = loss_fn(data, [[-0.1] * len(datum.model_input) for datum in data])
        self.events.append(("forward_backward_custom", data, value))
        return Future(SimpleNamespace(metrics=metrics))

    def optim_step(self, adam_params):
        self.events.append(("optim_step", adam_params))
        if self.fail:
            raise TimeoutError("remote optimizer may have completed")
        return Future(None)

    def save_state(self, name, ttl_seconds):
        self.events.append(("save_state", name, ttl_seconds))
        return Future(SimpleNamespace(path="tinker://next/state"))

    def save_weights_for_sampler(self, name, ttl_seconds):
        self.events.append(("save_weights_for_sampler", name, ttl_seconds))
        return Future(SimpleNamespace(path="tinker://next/sampler"))


class TrackedFuture(Future):
    """The future of one tracked request.

    ``order`` is the list of events that the trainer shares with all its futures. ``label`` names the request, as
    ``TrackedTrainer.track`` makes it. ``value`` is the result. ``failing`` is true for the one request whose result
    is an error.

    Each read of ``result`` appends ``wait:<label>`` to ``order``, and then returns ``value``, or raises
    ``TimeoutError`` when ``failing`` is true. A future that is never read adds nothing.
    """

    def __init__(self, order: list[str], label: str, value: object, *, failing: bool = False) -> None:
        super().__init__(value)
        self.order, self.label, self.failing = order, label, failing

    def result(self, timeout: float | None = None) -> object:
        self.order.append(f"wait:{self.label}")
        if self.failing:
            raise TimeoutError(f"{self.label} did not end in {timeout} s")
        return self.value


class TrackedTrainer(Trainer):
    """A trainer that records the order of its requests and of the waits for their results.

    ``events`` is the list of ``Trainer``: each request appends its event there as before. ``order`` starts empty.
    Each request appends ``submit:<label>``, and each read of its result appends ``wait:<label>``, so ``order`` holds
    the events in the order in which they happened, with no entry removed. A label is the name of the request, one
    space, and the number of that request among the requests of that name, from 1. So no two requests have the same
    label. ``failing`` is ``None``, or the label of the one request whose result raises ``TimeoutError``.
    ``forward_backward_custom`` counts as a request named ``forward_backward``.
    """

    def __init__(self, events: list[tuple[object, ...]], order: list[str], *, failing: str | None = None) -> None:
        super().__init__(events)
        self.order, self.failing = order, failing

    def track(self, name: str, future: Future) -> TrackedFuture:
        """Append ``submit:<label>`` for the next request of ``name`` and return its future with ``future``'s value."""
        label = f"{name} {sum(entry.startswith(f'submit:{name} ') for entry in self.order) + 1}"
        self.order.append(f"submit:{label}")
        return TrackedFuture(self.order, label, future.value, failing=label == self.failing)

    def forward(self, data, loss_fn):
        return self.track("forward", super().forward(data, loss_fn))

    def forward_backward(self, data, loss_fn, loss_fn_config=None):
        return self.track("forward_backward", super().forward_backward(data, loss_fn, loss_fn_config))

    def forward_backward_custom(self, data, loss_fn):
        return self.track("forward_backward", super().forward_backward_custom(data, loss_fn))

    def optim_step(self, adam_params):
        return self.track("optim_step", super().optim_step(adam_params))

    def save_state(self, name, ttl_seconds):
        return self.track("save_state", super().save_state(name, ttl_seconds))

    def save_weights_for_sampler(self, name, ttl_seconds):
        return self.track("save_weights_for_sampler", super().save_weights_for_sampler(name, ttl_seconds))


class Sampler:
    def __init__(self, events):
        self.events = events
        self.logprobs = [-0.25, -0.5]
        self.topk_logprobs: list | None = None
        self.refusal: Exception | None = None

    def result(self, timeout=None):
        return self

    def get_base_model(self):
        return "Qwen/Qwen3-8B"

    def compute_logprobs(self, prompt):
        return Future([None, -0.1, -0.5, -0.7])

    def sample(self, *, prompt, num_samples, sampling_params, topk_sample_logprobs):
        self.events.append(("sample", prompt, num_samples, sampling_params, topk_sample_logprobs))
        if self.refusal is not None:
            raise self.refusal
        sequence = SimpleNamespace(
            tokens=[20, 21], logprobs=self.logprobs, topk_logprobs=self.topk_logprobs, stop_reason="length"
        )
        return Future(SimpleNamespace(sequences=[sequence]))


class Service:
    close_refusal: Exception | None = None

    def __init__(self, events, *, fail=False, trainer=None):
        self.events = events
        self.fail = fail
        self.trainer = trainer
        self.sampler = Sampler(events)
        self.weights_info_paths: list[str] = []

    def create_rest_client(self):
        return self

    def get_server_capabilities(self):
        self.events.append(("capabilities",))
        models = [SimpleNamespace(model_name="Qwen/Qwen3-8B", max_context_length=40960)]
        return SimpleNamespace(supported_models=models)

    def get_weights_info_by_tinker_path(self, path):
        self.weights_info_paths.append(path)
        # Spindle refuses a sampler path at weights_info with a 400.
        if "/sampler_weights/" in path:
            raise BadRequestError(f"invalid checkpoint path: {path}")
        if path.endswith("/missing"):
            raise NotFoundError("checkpoint metadata not found")
        rank = 8 if path.endswith("/rank-8") else 32
        return Future(SimpleNamespace(base_model="Qwen/Qwen3-8B", is_lora=True, lora_rank=rank))

    def create_training_client_from_state_with_optimizer(self, path):
        self.events.append(("restore_with_optimizer", path))
        return self.trainer or Trainer(self.events, fail=self.fail)

    def create_lora_training_client(self, *, base_model, rank, seed):
        self.events.append(("initialize", base_model, rank, seed))
        return Trainer(self.events)

    def create_sampling_client(self, *, model_path=None, base_model=None):
        self.events.append(("sampler", model_path) if base_model is None else ("base_sampler", base_model))
        return self.sampler

    def close(self, status):
        self.events.append(("close", status))
        if self.close_refusal is not None:
            raise self.close_refusal
        return Future(None)


class ModelInput:
    @staticmethod
    def from_ints(tokens):
        return tuple(tokens)


class TinkerError(Exception):
    pass


class APIError(TinkerError):
    pass


class APIConnectionError(APIError):
    pass


class APITimeoutError(APIConnectionError):
    pass


class APIStatusError(APIError):
    def __init__(self, message: str, *, status_code: int, response: object | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.response = response


class BadRequestError(APIStatusError):
    def __init__(self, message: str) -> None:
        super().__init__(message, status_code=400)


class NotFoundError(APIStatusError):
    def __init__(self, message: str) -> None:
        super().__init__(message, status_code=404)


class RequestFailedError(TinkerError):
    def __init__(self, message: str, *, request_id: str = "req-1", category: object = "server") -> None:
        super().__init__(message)
        self.request_id = request_id
        self.category = category


class ErrorCategory(Enum):
    USER = "user"
    SERVER = "server"


class SDK:
    TinkerError = TinkerError
    APIError = APIError
    APIConnectionError = APIConnectionError
    APITimeoutError = APITimeoutError
    APIStatusError = APIStatusError
    BadRequestError = BadRequestError
    NotFoundError = NotFoundError
    RequestFailedError = RequestFailedError
    ModelInput = ModelInput
    Datum = SimpleNamespace
    TensorData = SimpleNamespace
    AdamParams = SimpleNamespace
    SamplingParams = SimpleNamespace

    def __init__(self):
        self.events = []
        self.fail = False
        self.trainer = None

    def ServiceClient(self, **kwargs):  # noqa: N802
        self.events.append(("session",))
        return Service(self.events, fail=self.fail, trainer=self.trainer)


@pytest.fixture
def client(tmp_path, monkeypatch):
    sdk = SDK()
    monkeypatch.setattr("reef.train.tinker_backend.client.tinker_sdk", lambda: sdk)
    monkeypatch.setattr("reef.integration.tinker.sampling.tinker_sdk", lambda: sdk)
    monkeypatch.setattr("reef.integration.tinker.service.tinker_sdk", lambda: sdk)
    settings = TinkerSettings(state_dir=str(tmp_path), train_timeout_s=10)
    value = TinkerSDKClient("Qwen/Qwen3-8B", settings, "test-only", lora_rank=32, seed=0)
    value.base_client = Sampler(sdk.events)
    # Each test reads the events of its own calls.
    sdk.events.clear()
    return value


@pytest.fixture
def sampler(client):
    value = TinkerSDKSampler(client._model, api_key="test-only", timeout_s=10)
    value._service, value.base_client = client._service, client.base_client
    client._sdk.events.clear()
    return value


def test_training_restores_optimizer_then_saves_both_durable_snapshots(client):
    base = TinkerCheckpoint(client._model, 32, "tinker://base/state", "tinker://base/sampler")
    row = TokenRow((10, 11, 20, 21), (1, 1), (-0.25, -0.5), 2)
    checkpoint, _ = client.train(base, [[row], [row]], ImportanceSamplingLoss(), [1e-4, 5e-5], kl_coef=0.0)
    events = client._sdk.events
    assert [event[0] for event in events] == [
        "session",
        "restore_with_optimizer",
        "forward_backward",
        "optim_step",
        "forward_backward",
        "optim_step",
        "save_state",
        "save_weights_for_sampler",
        "close",
    ]
    assert events[1][1] == base.state_path
    datum = events[2][1][0]
    assert datum.model_input == (10, 11, 20)
    assert datum.loss_fn_inputs["target_tokens"] == [11, 20, 21]
    assert datum.loss_fn_inputs["advantages"] == [0, 2, 2]
    assert events[6][1] == events[7][1]
    assert events[6][2] is None and events[7][2] is None
    assert checkpoint.state_path == "tinker://next/state"
    # Every optimizer step takes its own rate: a schedule advances inside one job.
    assert [event[1].learning_rate for event in events if event[0] == "optim_step"] == [1e-4, 5e-5]
    assert events[-1] == ("close", "success")


def test_each_slice_scores_its_missing_log_probabilities_at_its_own_start(client):
    """A slice reads the log probabilities of the weights at its start, so a recovery that resumes at the second
    slice gives it the same inputs as a job that ran without a stop."""
    base = TinkerCheckpoint(client._model, 32, "tinker://base/state", "tinker://base/sampler")
    first = TokenRow((10, 11, 20), (1,), (), 1.0)
    second = TokenRow((10, 12, 21), (1,), (), 1.0)
    slices = list(
        client.train_slices(base, [[[first]], [[second]]], ImportanceSamplingLoss(), [[1e-4], [5e-5]], kl_coef=0.0)
    )
    assert len(slices) == 2
    kinds = [event[0] for event in client._sdk.events]
    # The second slice is scored after the first slice's optimizer step and save, on the same live client.
    assert kinds.count("restore_with_optimizer") == 1
    second_score = [index for index, kind in enumerate(kinds) if kind == "forward"][1]
    assert kinds.index("optim_step") < kinds.index("save_state") < second_score
    (scored,) = client._sdk.events[second_score][1]
    assert scored.loss_fn_inputs["target_tokens"] == [12, 21]


def test_rows_without_log_probabilities_take_those_of_the_starts_weights(client):
    base = TinkerCheckpoint(client._model, 32, "tinker://base/state", "tinker://base/sampler")
    rendered = TokenRow((10, 11, 20, 21), (1, 1), (), 2)
    recorded = TokenRow((10, 20), (1,), (-0.25,), 1)
    client.train(base, [[rendered, recorded], [rendered]], ImportanceSamplingLoss(), [1e-4, 1e-4], kl_coef=0.0)
    events = client._sdk.events
    # The start's weights score every row without log probabilities before the first optimizer step.
    assert [event[0] for event in events][1:5] == ["restore_with_optimizer", "forward", "forward", "forward_backward"]
    (scored,) = events[2][1]
    assert scored.loss_fn_inputs == {"target_tokens": [11, 20, 21], "weights": [1.0, 1.0, 1.0]}
    assert events[2][2] == "cross_entropy"
    first_step = next(event for event in events if event[0] == "forward_backward")[1]
    assert first_step[0].loss_fn_inputs["logprobs"] == pytest.approx([0.0, -0.2, -0.3])
    assert first_step[1].loss_fn_inputs["logprobs"] == pytest.approx([-0.25]), "a recorded row keeps its own"


@pytest.mark.unit
def test_a_loss_that_reads_no_log_probabilities_scores_no_row(client):
    base = TinkerCheckpoint(client._model, 32, "tinker://base/state", "tinker://base/sampler")
    rendered = TokenRow((10, 11, 20, 21), (1, 1), (), 0)
    client.train(base, [[rendered]], CrossEntropyLoss(), [1e-4], kl_coef=0.0)
    kinds = [event[0] for event in client._sdk.events]
    assert "forward_backward" in kinds and "forward" not in kinds


@pytest.mark.unit
def test_a_datum_holds_a_matrix_input_as_a_tensor_of_its_shape_and_a_list_as_it_is(client):
    row = TokenRow((10, 20, 21), (1, 1), (-0.25, -0.5), 1)
    heads = MatrixInput(((7, 3, 1), (9, 5, 2)), "int64")
    datum = client.datum(row, {"weights": [0.0, 1.0], "sampler_topk_token_ids": heads})
    assert datum.model_input == (10, 20)
    assert datum.loss_fn_inputs == {
        "weights": [0.0, 1.0],
        "sampler_topk_token_ids": SimpleNamespace(data=[7, 3, 1, 9, 5, 2], dtype="int64", shape=[2, 3]),
    }


@pytest.mark.unit
def test_uncertain_optimizer_closes_attempt_and_retry_restores_incumbent(client):
    base = TinkerCheckpoint(client._model, 32, "tinker://base/state", "tinker://base/sampler")
    row = TokenRow((10, 20), (1,), (-0.25,), 1)
    client._sdk.fail = True
    with pytest.raises(TimeoutError):
        client.train(base, [[row]], ImportanceSamplingLoss(), [1e-4], kl_coef=0.0)
    assert client._sdk.events[-1] == ("close", "errored")
    assert not any(event[0] == "save_state" for event in client._sdk.events)
    client._sdk.fail = False
    client.train(base, [[row]], ImportanceSamplingLoss(), [1e-4], kl_coef=0.0)
    assert client._sdk.events[-1] == ("close", "success")
    assert [event[1] for event in client._sdk.events if event[0] == "restore_with_optimizer"] == [base.state_path] * 2


def test_custom_loss_routes_to_forward_backward_custom(client):
    class Custom(TinkerCustomLoss):
        def inputs(self, rows, base_logprobs, *, kl_coef):
            return [row.inputs([row.advantage] * len(row.mask)) for row in rows]

        def loss(self, data, logprobs):
            return sum(sum(values) for values in logprobs), {"custom:samples": float(len(data))}

    base = TinkerCheckpoint(client._model, 32, "tinker://base/state", "tinker://base/sampler")
    row = TokenRow((10, 11, 20, 21), (1, 1), (-0.25, -0.5), 2)
    order: list[str] = []
    client._sdk.trainer = TrackedTrainer(client._sdk.events, order)
    _, metrics = client.train(base, [[row], [row]], Custom(), [1e-4, 1e-4], kl_coef=0.0)
    names = [event[0] for event in client._sdk.events]
    assert "forward_backward_custom" in names and "forward_backward" not in names
    assert next(event for event in client._sdk.events if event[0] == "forward_backward_custom")[2] == pytest.approx(
        -0.3
    )
    assert metrics["custom:samples"] == 1.0
    # A step of a custom loss ends before the next one starts: each request follows the result of the one before.
    requests = [f"{name} {step}" for step in (1, 2) for name in ("forward_backward", "optim_step")]
    assert order[:8] == [f"{action}:{request}" for request in requests for action in ("submit", "wait")]


def test_initial_checkpoint_failure_closes_session_as_errored(client, monkeypatch):
    def fail_save(self, name, ttl_seconds):
        raise TimeoutError("checkpoint export timed out")

    monkeypatch.setattr(Trainer, "save_state", fail_save)
    with pytest.raises(TimeoutError, match="checkpoint export timed out"):
        client.initialize()
    assert client._sdk.events[-1] == ("close", "errored")


def test_initial_snapshot_and_sampling_use_explicit_immutable_paths(client, sampler):
    checkpoint = client.initialize()
    assert client._sdk.events[1] == ("initialize", client._model, 32, 0)
    assert client._sdk.events[-1] == ("close", "success")
    result = sampler.sample(checkpoint.sampler_path, [10, 11], {"max_tokens": 2}, topk_logprobs=0)
    assert result.tokens == (20, 21)
    assert result.logprobs == (-0.25, -0.5)
    assert client._sdk.events[-2] == ("sampler", checkpoint.sampler_path)
    sampler.sample(None, [10, 11], {"max_tokens": 2}, topk_logprobs=0)
    assert client._sdk.events[-1][0] == "sample"  # the base sampler needs no new client
    client._service.sampler.topk_logprobs = [[(20, -0.25), (3, -2.0)], [(21, -0.5), (4, -1.5)]]
    assert sampler.sample(checkpoint.sampler_path, [10, 11], {"max_tokens": 2}, topk_logprobs=2).topk == (
        ((20, -0.25), (3, -2.0)),
        ((21, -0.5), (4, -1.5)),
    )
    assert client._sdk.events[-1][-1] == 2
    client._service.sampler.topk_logprobs = [[(20, -0.25)], None]
    with pytest.raises(ValueError, match="no top-k log probabilities for every sampled token"):
        sampler.sample(checkpoint.sampler_path, [10, 11], {"max_tokens": 2}, topk_logprobs=2)
    client._service.sampler.logprobs = None
    with pytest.raises(ValueError, match="exact log probabilities"):
        sampler.sample(checkpoint.sampler_path, [10, 11], {"max_tokens": 2}, topk_logprobs=0)
    client.close()
    assert client._sdk.events[-1] == ("close", "success")


def test_a_null_seed_lets_the_service_choose(client):
    # Spindle's multi-LoRA trainer refuses a per-model seed.
    client._seed = None
    client.initialize()
    assert ("initialize", client._model, 32, None) in client._sdk.events


def test_a_service_without_the_session_finish_call_still_trains(client):
    # Spindle answers 404 to POST /api/v1/sessions/{id}/finish and ends the session when its heartbeats stop.
    Service.close_refusal = NotFoundError("Error code: 404 - Not Found")
    try:
        base = TinkerCheckpoint(client._model, 32, "tinker://b/state", "tinker://b/sampler")
        row = TokenRow((10, 11, 20, 21), (1, 1), (-0.25, -0.5), 2)
        checkpoint, _ = client.train(base, [[row]], ImportanceSamplingLoss(), [1e-4], kl_coef=0.0)
        client.close()
    finally:
        Service.close_refusal = None
    assert checkpoint.state_path == "tinker://next/state"
    assert [event for event in client._sdk.events if event[0] == "close"] == [("close", "success")] * 2


def test_base_sampling_clients_are_made_at_their_first_use(client, sampler):
    # On Spindle a sampling client starts a sampler pool, which a component that only trains never needs.
    client.base_client = None
    sampler.base_client = None
    row = TokenRow((10, 11, 20, 21), (1, 1), (-0.25, -0.5), 2)
    client.train(
        TinkerCheckpoint(client._model, 32, "tinker://b/state", "tinker://b/sampler"),
        [[row]],
        ImportanceSamplingLoss(),
        [1e-4],
        kl_coef=0.0,
    )
    assert not any(event[0] == "base_sampler" for event in client._sdk.events)

    sampler.sample(None, [10, 11], {"max_tokens": 2}, topk_logprobs=0)
    sampler.sample(None, [10, 11], {"max_tokens": 2}, topk_logprobs=0)
    assert [event for event in client._sdk.events if event[0] == "base_sampler"] == [("base_sampler", "Qwen/Qwen3-8B")]


def test_a_refused_sample_is_the_callers_400_and_an_overflow_names_the_context_length(sampler):
    # Tinker's message for a Qwen3.5-4B rollout whose history outgrew the 64K window.
    sampler.base_client.refusal = BadRequestError(
        "Error code: 400 - Prompt length plus max_tokens exceeds the model's context window: "
        "65614 prompt tokens + 4096 max_tokens > 65536"
    )
    with pytest.raises(UpstreamStatusError, match=r"maximum context length.*65614 prompt tokens") as overflow:
        sampler.sample(None, [10, 11], {"max_tokens": 2}, topk_logprobs=0)
    assert overflow.value.status == 400 and str(overflow.value).startswith("context_length_exceeded")
    sampler.base_client.refusal = BadRequestError("Error code: 400 - invalid sampling params")
    with pytest.raises(UpstreamStatusError, match=r"^Error code: 400 - invalid sampling params$"):
        sampler.sample(None, [10, 11], {"max_tokens": 2}, topk_logprobs=0)


POISONED = (
    "Error code: 400 - {'detail': 'This SamplingClient is poisoned. We cannot run further operations against it. "
    "Please create a new SamplingClient if you wish to continue. Failure reason: sampling client was idle too long.'}"
)


@pytest.mark.unit
def test_a_poisoned_sampling_client_is_replaced_and_the_sample_retried_once(client, sampler):
    # Tinker poisons a client that sits idle too long, and refuses every later request on it.
    sampler.base_client.refusal = BadRequestError(POISONED)
    result = sampler.sample(None, [10, 11], {"max_tokens": 2}, topk_logprobs=0)
    assert result.tokens == (20, 21)
    assert sampler.base_client is client._service.sampler
    assert [event for event in client._sdk.events if event[0] == "base_sampler"] == [("base_sampler", "Qwen/Qwen3-8B")]

    poisoned = Sampler(client._sdk.events)
    poisoned.refusal = BadRequestError(POISONED)
    sampler.clients["tinker://run/sampler"] = poisoned
    assert sampler.sample("tinker://run/sampler", [10, 11], {"max_tokens": 2}, topk_logprobs=0).tokens == (20, 21)
    assert sampler.clients["tinker://run/sampler"] is client._service.sampler


@pytest.mark.unit
def test_a_client_poisoned_again_is_the_callers_400_after_one_retry(client, sampler):
    sampler.base_client.refusal = BadRequestError(POISONED)
    client._service.sampler.refusal = BadRequestError(POISONED)
    with pytest.raises(UpstreamStatusError, match="SamplingClient is poisoned") as refused:
        sampler.sample(None, [10, 11], {"max_tokens": 2}, topk_logprobs=0)
    assert refused.value.status == 400
    assert len([event for event in client._sdk.events if event[0] == "sample"]) == 2


def test_frozen_base_logprobs_align_to_response_and_reject_missing_values(client):
    rows = [TokenRow((10, 11, 20, 21), (1, 1), (-0.25, -0.5), 2)]
    assert client._base_logprobs(rows) == [[-0.5, -0.7]]
    with pytest.raises(ValueError, match="align"):
        client._base_logprobs([TokenRow((10, 20), (1,), (-0.1,), 1)])


def test_remote_model_mismatch_fails_before_training_or_sampling(client, sampler, monkeypatch):
    base = TinkerCheckpoint(client._model, 32, "tinker://base/state", "tinker://base/sampler")
    row = TokenRow((10, 20), (1,), (-0.25,), 1)
    monkeypatch.setattr(
        Service,
        "get_weights_info_by_tinker_path",
        lambda _, path: Future(SimpleNamespace(base_model="other/model", is_lora=True, lora_rank=32)),
    )
    with pytest.raises(ValueError, match="tinker://base/state is no rank 32 LoRA of Qwen/Qwen3-8B"):
        client.train(base, [[row]], ImportanceSamplingLoss(), [1e-4], kl_coef=0.0)
    assert not any(event[0] == "forward_backward" for event in client._sdk.events)
    monkeypatch.setattr(Sampler, "get_base_model", lambda _: "other/model")
    with pytest.raises(ValueError, match="remote Tinker sampler checkpoint"):
        sampler.sample(base.sampler_path, [10], {"max_tokens": 1}, topk_logprobs=0)
    assert not any(event[0] == "sample" for event in client._sdk.events)


def test_real_chat_template_returns_token_ids_without_model_download(sampler):
    client = sampler
    transformers = pytest.importorskip("transformers")
    from tokenizers import Tokenizer, models, pre_tokenizers

    tokenizer = Tokenizer(models.WordLevel({"[UNK]": 0, "hello": 1, "world": 2, "assistant": 3}, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    client.tokenizer = transformers.PreTrainedTokenizerFast(
        tokenizer_object=tokenizer,
        unk_token="[UNK]",
        chat_template=(
            "{% for message in messages %}{{ message['content'] }} {% endfor %}"
            "{% if add_generation_prompt %}assistant{% endif %}"
        ),
    )
    assert client.render([{"role": "user", "content": "hello"}], template_kwargs={"enable_thinking": False}) == [1, 3]
    assert client.render(
        [{"role": "user", "content": "hello"}, {"role": "assistant", "content": "world"}], template_kwargs={}
    ) == [1, 2]


def test_installed_sdk_call_signatures_and_datum_without_network():
    import inspect

    tinker = pytest.importorskip("tinker")
    from tinker.lib.public_interfaces.rest_client import RestClient

    calls = [
        (tinker.ServiceClient.close, ("success",), {}),
        (tinker.ServiceClient.close, ("errored",), {}),
        (tinker.ServiceClient.create_rest_client, (), {}),
        (tinker.ServiceClient.create_lora_training_client, (), {"base_model": "Qwen/Qwen3-8B", "rank": 32, "seed": 0}),
        (tinker.ServiceClient.create_training_client_from_state_with_optimizer, ("tinker://base/state",), {}),
        (tinker.ServiceClient.create_sampling_client, (), {"model_path": "tinker://base/sampler"}),
        (RestClient.get_weights_info_by_tinker_path, ("tinker://base/state",), {}),
        (tinker.ServiceClient.get_server_capabilities, (), {}),
        (tinker.TrainingClient.forward, ([],), {"loss_fn": "cross_entropy"}),
        (tinker.TrainingClient.forward_backward, ([],), {"loss_fn": "importance_sampling"}),
        (tinker.TrainingClient.forward_backward_custom, ([],), {"loss_fn": lambda data, logprobs: (None, {})}),
        (tinker.TrainingClient.optim_step, (tinker.AdamParams(learning_rate=1e-4),), {}),
        (tinker.TrainingClient.save_state, ("checkpoint",), {"ttl_seconds": None}),
        (tinker.TrainingClient.save_weights_for_sampler, ("checkpoint",), {"ttl_seconds": None}),
        (tinker.SamplingClient.get_base_model, (), {}),
        (tinker.SamplingClient.get_tokenizer, (), {}),
        (tinker.SamplingClient.compute_logprobs, (tinker.ModelInput.from_ints([10, 11]),), {}),
        (
            tinker.SamplingClient.sample,
            (),
            {
                "prompt": tinker.ModelInput.from_ints([10]),
                "num_samples": 1,
                "sampling_params": tinker.SamplingParams(max_tokens=1),
                "topk_sample_logprobs": 2,
            },
        ),
    ]
    for function, args, kwargs in calls:
        inspect.signature(function).bind(object(), *args, **kwargs)
    row = TokenRow((10, 11, 20, 21), (1, 0), (-0.2, -0.4), 2)
    datum = tinker.Datum(
        model_input=tinker.ModelInput.from_ints(list(row.tokens[:-1])),
        loss_fn_inputs=ImportanceSamplingLoss().inputs([row], [], kl_coef=0)[0],
    )
    assert datum.model_input.length == 3
    assert datum.loss_fn_inputs["target_tokens"].data == [11, 20, 21]
    assert datum.loss_fn_inputs["advantages"].data == [0, 2, 0]
    scored = tinker.Datum(
        model_input=tinker.ModelInput.from_ints([10, 11]),
        loss_fn_inputs={"target_tokens": [11, 20], "weights": [1.0, 1.0]},
    )
    assert [(value.dtype, value.shape) for value in scored.loss_fn_inputs.values()] == [
        ("int64", [2]),
        ("float32", [2]),
    ]


def test_the_installed_sdk_supports_the_cookbook_sampler_export():
    tinker = pytest.importorskip("tinker")
    pytest.importorskip("tinker_cookbook")
    from tinker_cookbook.weights._download import _download_through_export

    assert callable(_download_through_export)
    assert callable(tinker.ServiceClient.create_training_client_from_state)
    assert callable(tinker.TrainingClient.save_weights_external)
    assert callable(tinker.RestClient.get_external_weights_urls)


def test_an_imported_manifest_is_checked_by_its_state_path_alone(client):
    checkpoint = TinkerCheckpoint("Qwen/Qwen3-8B", 32, "tinker://run/weights/step-4", "tinker://run/sampler_weights/4")
    client.check_remote(checkpoint)
    # The sampler path is not looked up: Spindle refuses it at weights_info.
    assert client._service.weights_info_paths == ["tinker://run/weights/step-4"]
    for state_path, message in (
        ("tinker://run/weights/missing", "does not resolve"),
        ("tinker://run/sampler_weights/4", "refuses the Tinker path"),
        ("tinker://run/weights/rank-8", "no rank 32 LoRA"),
    ):
        with pytest.raises(ValueError, match=message):
            client.check_remote(replace(checkpoint, state_path=state_path))


def test_the_metrics_of_several_optimizer_steps_combine_by_their_suffixes():
    from reef.train.tinker_backend.client import combined_step_metrics

    combined = combined_step_metrics(
        [
            {"loss:sum": -2.0, "loss:mean": -0.2, "tokens:sum": 10.0, "packing_token_capacity:max": 4.0, "seed": 1.0},
            {"loss:sum": 0.0, "loss:mean": 0.0, "tokens:sum": 30.0, "packing_token_capacity:max": 8.0, "seed": 2.0},
        ]
    )

    assert combined == {
        "loss:sum": -2.0,
        "loss:mean": pytest.approx(-0.05),
        "tokens:sum": 40.0,
        "packing_token_capacity:max": 8.0,
        "seed": 2.0,
    }
    assert combined_step_metrics([{"loss:mean": 1.0}, {"loss:mean": 3.0}]) == {"loss:mean": 2.0}


class TextSampler(TinkerSampler):
    """Renders a fixed prompt and samples fixed tokens; each token id decodes to its text in ``VOCABULARY``."""

    VOCABULARY = {
        1: "<|im_start|>assistant\n",
        2: "<think>\n",
        3: "<think>\n\n</think>\n\n",
        10: "plan",
        11: "</think>",
        12: '\n\n{"commands": []}',
    }

    def __init__(self, prompt, reply, window):
        self.prompt, self.reply, self.window = prompt, reply, window
        self.params = None

    def render(self, messages, *, template_kwargs):
        return list(self.prompt)

    def decode(self, tokens, *, skip_special_tokens=True):
        return "".join(self.VOCABULARY[token] for token in tokens)

    def sample(self, sampler_path, prompt, params, *, topk_logprobs):
        self.params = dict(params)
        return SampleResult(tuple(self.reply), tuple(-0.1 for _ in self.reply), "stop")

    def close(self):
        return

    def context_window(self):
        return self.window


def chat(sampler, **options):
    payload = {"model": "m", "messages": [{"role": "user", "content": "go"}], **options}
    return sample_chat(
        sampler, None, payload, model="m", runtime_load_id="start", closing_tag_warning=ClosingTagWarning()
    )


@pytest.mark.unit
def test_a_request_without_max_tokens_may_use_the_rest_of_the_context_window():
    # An agent such as terminus-2 sends no max_tokens, and a fixed limit would cut its longer replies off.
    sampler = TextSampler([1, 3], [12], window=4096)
    chat(sampler)
    assert sampler.params["max_tokens"] == 4096 - 2
    chat(sampler, max_tokens=50)
    assert sampler.params["max_tokens"] == 50, "a request's own limit wins"
    unknown = TextSampler([1, 3], [12], window=None)
    chat(unknown)
    assert unknown.params["max_tokens"] == DEFAULT_MAX_TOKENS, "the default limit, when the window is unknown"


@pytest.mark.unit
def test_a_prompt_that_fills_the_context_window_is_a_context_length_error():
    with pytest.raises(UpstreamStatusError, match=r"^context_length_exceeded") as refused:
        chat(TextSampler([1, 3, 3, 3], [12], window=4))
    assert refused.value.status == 400


@pytest.mark.unit
def test_the_sdk_sampler_reads_the_models_context_window_once(sampler):
    assert sampler.context_window() == 40960
    assert sampler.context_window() == 40960
    assert [event for event in sampler._service.events if event[0] == "capabilities"] == [("capabilities",)]


@pytest.mark.unit
def test_the_sdk_client_reads_the_models_context_window_from_its_service_once(client):
    # Each job asks for the window, and the service answers only the first time.
    assert client.context_window() == 40960
    assert client.context_window() == 40960
    assert [event for event in client._service.events if event[0] == "capabilities"] == [("capabilities",)]
    client._model = "Qwen/Qwen3-30B"
    assert client.context_window() is None, "a model that the service states no window for has none"


@pytest.mark.unit
def test_thinking_rides_reasoning_content_and_the_answer_is_the_content():
    thinking = chat(TextSampler([1, 2], [10, 11, 12], window=4096))
    message = thinking["choices"][0]["message"]
    assert message == {"role": "assistant", "content": '{"commands": []}', "reasoning_content": "plan"}
    assert thinking["training"]["tokens"] == [1, 2, 10, 11, 12], "the capture keeps every sampled token"
    assert thinking["training"]["response_message"] == message
    direct = chat(TextSampler([1, 3], [12], window=4096))["choices"][0]["message"]
    assert direct == {"role": "assistant", "content": '\n\n{"commands": []}'}, "thinking off: no reasoning field"


@pytest.mark.unit
def test_a_client_can_send_back_an_answer_with_its_reasoning_content():
    # terminus-2 with interleaved thinking, and an OpenAI client that appends the returned message, both do this.
    sampler = TextSampler([1, 2], [10, 11, 12], window=4096)
    answer = chat(sampler)["choices"][0]["message"]
    history = [{"role": "user", "content": "go"}, answer, {"role": "user", "content": "next"}]
    again = chat(sampler, messages=history)
    assert again["training"]["request_messages"][1] == answer
    with pytest.raises(UpstreamStatusError, match="system/user/assistant messages"):
        chat(sampler, messages=[{"role": "user", "content": "go", "reasoning_content": "plan"}])


@pytest.mark.unit
def test_the_sampled_prompt_folds_the_leading_system_messages_as_training_does():
    rendered = []

    class RenderedMessages(TextSampler):
        def render(self, messages, *, template_kwargs):
            rendered.append(messages)
            return super().render(messages, template_kwargs=template_kwargs)

    sent = [
        {"role": "system", "content": "Be brief."},
        {"role": "system", "content": "Answer in French."},
        {"role": "user", "content": "go"},
    ]
    answer = chat(RenderedMessages([1, 2], [12], window=4096), messages=sent)
    assert rendered == [normalize_messages_for_template(sent)]
    assert rendered[0][0]["content"] == "Be brief.\n\nAnswer in French."
    # The capture keeps the messages as the client sent them.
    assert answer["training"]["request_messages"] == sent


class TemplateSampler(TinkerSampler):
    """Renders the prompt text of a real chat template for the request's last message and samples ``reply``.

    ``prompts`` maps the content of the request's last message to the text that the template renders for it; tokens
    are ``TemplateTokenizer``'s."""

    def __init__(self, prompts, reply):
        self.prompts, self.tokenizer = prompts, TemplateTokenizer({})
        self.reply = tuple(self.tokenizer.encode(reply))

    def render(self, messages, *, template_kwargs):
        return self.tokenizer.encode(self.prompts[messages[-1]["content"]])

    def decode(self, tokens, *, skip_special_tokens=True):
        return self.tokenizer.decode(tokens)

    def sample(self, sampler_path, prompt, params, *, topk_logprobs):
        return SampleResult(self.reply, tuple(-0.1 for _ in self.reply), "stop")

    def close(self):
        return

    def context_window(self):
        return 4096


# What Qwen3's chat template renders: for "go" the generation prompt, which opens no <think>; for an assistant
# prefill, with continue_final_message, the prefill after an empty think block or with its reasoning in one.
QWEN3_RENDERS = {
    "go": "<|im_start|>user\ngo<|im_end|>\n<|im_start|>assistant\n",
    "<think>\nLet me check the": (
        "<|im_start|>user\ngo<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n<think>\nLet me check the"
    ),
}
# GLM-4.7's template keeps a closed prefill as it is; Qwen3's moves its reasoning out, which transformers refuses.
GLM_4_7_RENDERS = {"<think>a</think>The": "[gMASK]<sop><|user|>go<|assistant|><think>a</think>The"}
# Qwen3.5's template opens <think> for the reply, and renders a plain prefill after an empty think block.
QWEN3_5_RENDERS = {
    "go": "<|im_start|>user\ngo<|im_end|>\n<|im_start|>assistant\n<think>\n",
    "Sure": "<|im_start|>user\ngo<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\nSure",
}


def buffered_and_streamed(sampler, messages, warning):
    """The message of one Tinker chat answer, and the message that a client folds from its stream."""
    payload = {"model": "m", "messages": messages}
    response = sample_chat(sampler, None, payload, model="m", runtime_load_id="start", closing_tag_warning=warning)

    async def frames():
        return [frame async for frame in chat_stream(response, {**payload, "stream": True}).chunks]

    streamed = fold_stream(stream_events(asyncio.run(frames())))
    return response, response["choices"][0]["message"], streamed["choices"][0]["message"]


@pytest.mark.unit
@pytest.mark.parametrize(
    ("renders", "prefill", "reply", "message"),
    [
        (
            QWEN3_RENDERS,
            "<think>\nLet me check the",
            " x</think>answer",
            {"content": "answer", "reasoning_content": "x"},
        ),
        (QWEN3_RENDERS, "<think>\nLet me check the", " x", {"content": "", "reasoning_content": "x"}),
        (GLM_4_7_RENDERS, "<think>a</think>The", " cat.</think>", {"content": " cat.</think>"}),
        (QWEN3_5_RENDERS, "Sure", ", here.", {"content": ", here."}),
    ],
)
def test_an_assistant_prefill_decides_whether_the_continuation_starts_in_reasoning(renders, prefill, reply, message):
    messages = [{"role": "user", "content": "go"}, {"role": "assistant", "content": prefill}]
    sampler = TemplateSampler(renders, reply)
    response, buffered, streamed = buffered_and_streamed(sampler, messages, ClosingTagWarning())
    assert buffered == {"role": "assistant", **message}
    assert streamed == buffered
    training = response["training"]
    assert training["tokens"][training["prompt_length"] :] == list(sampler.reply), "the split leaves the tokens"
    assert training["loss_mask"] == [1] * len(sampler.reply)


@pytest.mark.unit
def test_tinker_keeps_a_closing_tag_that_opened_no_reasoning_in_the_answer_with_a_warning(caplog):
    warning = ClosingTagWarning()
    sampler = TemplateSampler(QWEN3_RENDERS, "plan</think>answer")
    with caplog.at_level("WARNING", logger="reef.core.reasoning"):
        response, buffered, streamed = buffered_and_streamed(sampler, [{"role": "user", "content": "go"}], warning)
        buffered_and_streamed(sampler, [{"role": "user", "content": "go"}], warning)
    assert buffered == streamed == {"role": "assistant", "content": "plan</think>answer"}
    assert len(caplog.records) == 1 and response["id"] in caplog.text


@pytest.mark.unit
def test_the_next_step_is_submitted_while_a_step_runs_and_none_runs_at_a_save(client):
    order: list[str] = []
    client._sdk.trainer = TrackedTrainer(client._sdk.events, order)
    base = TinkerCheckpoint(client._model, 32, "tinker://base/state", "tinker://base/sampler")
    row = TokenRow((10, 20), (1,), (-0.25,), 1)
    steps, rates = [[row]] * 3, [1e-4, 2e-4, 3e-4]
    checkpoints = client.train_slices(
        base, [steps, steps[:1]], ImportanceSamplingLoss(), [rates, rates[:1]], kl_coef=0.0
    )
    _, metrics = next(checkpoints)
    assert order == [
        *("submit:forward_backward 1", "submit:optim_step 1"),
        *("submit:forward_backward 2", "submit:optim_step 2", "wait:forward_backward 1", "wait:optim_step 1"),
        *("submit:forward_backward 3", "submit:optim_step 3", "wait:forward_backward 2", "wait:optim_step 2"),
        *("wait:forward_backward 3", "wait:optim_step 3"),
        *("submit:save_state 1", "submit:save_weights_for_sampler 1"),
        *("wait:save_state 1", "wait:save_weights_for_sampler 1"),
    ]
    assert metrics == {"loss:sum": -6.0}
    assert [event[1].learning_rate for event in client._sdk.events if event[0] == "optim_step"] == rates
    checkpoints.close()


@pytest.mark.unit
@pytest.mark.parametrize("failing", ["forward_backward 2", "optim_step 2"])
def test_a_failed_step_saves_no_checkpoint_and_stops_the_steps_after_the_next_one(client, failing):
    order: list[str] = []
    client._sdk.trainer = TrackedTrainer(client._sdk.events, order, failing=failing)
    base = TinkerCheckpoint(client._model, 32, "tinker://base/state", "tinker://base/sampler")
    row = TokenRow((10, 20), (1,), (-0.25,), 1)
    with pytest.raises(TimeoutError, match=f"{failing} did not end in 10 s"):
        client.train(base, [[row]] * 5, ImportanceSamplingLoss(), [1e-4] * 5, kl_coef=0.0)
    # The step after the failed one was already submitted. Its weights are lost with the attempt's own trainer.
    assert [entry for entry in order if entry.startswith("submit:")][-1] == "submit:optim_step 3"
    assert not any("save" in entry for entry in order)
    assert client._sdk.events[-1] == ("close", "errored")


@pytest.mark.unit
def test_sdk_client_submits_futures_before_waiting_and_reuses_lora_session(client):
    order: list[str] = []
    client._sdk.trainer = TrackedTrainer(client._sdk.events, order)

    class PipelinedSampler(Sampler):
        def compute_logprobs(self, prompt):
            order.append("submit:base_logprobs")
            return TrackedFuture(order, "base_logprobs", [None, *([-0.2] * (len(prompt) - 1))])

    client.base_client = PipelinedSampler(client._sdk.events)

    class KlLoss(ImportanceSamplingLoss):
        needs_base_logprobs = True

        def check_kl_coef(self, kl_coef: float) -> None:
            return

    base = TinkerCheckpoint(client._model, 32, "tinker://base/state", "tinker://base/sampler")
    row_a = TokenRow((10, 11, 20), (1,), (), 1.0)
    row_b = TokenRow((10, 12, 21), (1,), (), 1.0)
    slices = list(
        client.train_slices(
            base,
            [[[row_a, row_b]], [[row_b]]],
            KlLoss(),
            [[1e-4], [5e-5]],
            kl_coef=0.1,
        )
    )
    assert len(slices) == 2
    assert [event[0] for event in client._sdk.events if event[0] in {"session", "restore_with_optimizer"}] == [
        "session",
        "restore_with_optimizer",
    ]
    assert order.index("submit:forward 1") < order.index("wait:forward 1")
    # Both base_logprobs in slice 1 submit before the first result wait.
    first_wait_base = order.index("wait:base_logprobs")
    assert order[:first_wait_base].count("submit:base_logprobs") == 2
    assert order.index("submit:optim_step 1") < order.index("wait:forward_backward 1")
    assert order.index("submit:save_weights_for_sampler 1") < order.index("wait:save_state 1")

    # Full-parameter clients keep one train() session per slice.
    full_calls: list[list[TokenRow]] = []
    client._lora_rank = None
    client.train = lambda start, steps, loss, rates, *, kl_coef: (  # type: ignore[method-assign]
        full_calls.append(list(steps[0])) or (base, {})
    )
    list(client.train_slices(base, [[[row_a]], [[row_b]]], ImportanceSamplingLoss(), [[1e-4], [5e-5]], kl_coef=0.0))
    assert len(full_calls) == 2


class FailingCloseFuture(Future):
    def __init__(self, error: Exception) -> None:
        super().__init__(None)
        self.error = error

    def result(self, timeout=None):
        raise self.error


class IdleSampler(Sampler):
    """A sampling client double that can raise on ``compute_logprobs`` submission or future resolution."""

    def __init__(self, events, *, fail_in_future: bool = False) -> None:
        super().__init__(events)
        self.fail_in_future = fail_in_future

    def compute_logprobs(self, prompt):
        self.events.append(("compute_logprobs", prompt))
        if self.refusal is not None:
            if self.fail_in_future:
                return FailingCloseFuture(self.refusal)
            raise self.refusal
        return Future([None, -0.1, -0.5, -0.7])


@pytest.mark.unit
@pytest.mark.parametrize("fail_in_future", [False, True])
def test_kl_jobs_replace_a_poisoned_base_client_and_retry_once(client, fail_in_future):
    class KlLoss(ImportanceSamplingLoss):
        needs_base_logprobs = True

        def check_kl_coef(self, kl_coef: float) -> None:
            return

    start = TinkerCheckpoint(client._model, 32, "tinker://base/state", "tinker://base/sampler")
    row = TokenRow((10, 11, 20, 21), (1, 1), (-0.25, -0.5), 2)
    poisoned = IdleSampler(client._sdk.events, fail_in_future=fail_in_future)
    client.base_client = poisoned
    client.train(start, [[row]], KlLoss(), [1e-4], kl_coef=0.1)
    poisoned.refusal = BadRequestError(POISONED)
    client.train(start, [[row]], KlLoss(), [1e-4], kl_coef=0.1)
    assert client.base_client is client._service.sampler
    assert [event for event in client._sdk.events if event[0] == "base_sampler"] == [("base_sampler", client._model)]
    # A second consecutive KL job reuses the replacement client without creating another one.
    client.train(start, [[row]], KlLoss(), [1e-4], kl_coef=0.1)
    assert len([event for event in client._sdk.events if event[0] == "base_sampler"]) == 1


@pytest.mark.unit
def test_base_client_poisoned_twice_raises_after_one_retry(client):
    row = TokenRow((10, 11, 20, 21), (1, 1), (-0.25, -0.5), 2)
    poisoned = IdleSampler(client._sdk.events)
    poisoned.refusal = BadRequestError(POISONED)
    replacement = IdleSampler(client._sdk.events)
    replacement.refusal = BadRequestError(POISONED)
    client.base_client = poisoned
    client._service.sampler = replacement
    with pytest.raises(BadRequestError, match="SamplingClient is poisoned"):
        client._base_logprobs([row])
    assert len([event for event in client._sdk.events if event[0] == "base_sampler"]) == 1
    assert len([event for event in client._sdk.events if event[0] == "compute_logprobs"]) == 2


@pytest.mark.unit
def test_train_slices_closes_as_success_when_caller_closes_after_last_yield(client):
    base = TinkerCheckpoint(client._model, 32, "tinker://base/state", "tinker://base/sampler")
    row = TokenRow((10, 11, 20, 21), (1, 1), (-0.25, -0.5), 2)
    gen = client.train_slices(base, [[[row]], [[row]]], ImportanceSamplingLoss(), [[1e-4], [5e-5]], kl_coef=0.0)
    next(gen)
    next(gen)
    gen.close()
    assert [event for event in client._sdk.events if event[0] == "close"] == [("close", "success")]


@pytest.mark.unit
def test_train_slices_closes_as_errored_on_early_close_or_later_failure(client):
    base = TinkerCheckpoint(client._model, 32, "tinker://base/state", "tinker://base/sampler")
    row = TokenRow((10, 11, 20, 21), (1, 1), (-0.25, -0.5), 2)
    gen = client.train_slices(base, [[[row]], [[row]]], ImportanceSamplingLoss(), [[1e-4], [5e-5]], kl_coef=0.0)
    next(gen)
    gen.close()
    assert [event for event in client._sdk.events if event[0] == "close"] == [("close", "errored")]

    client._sdk.events.clear()
    calls = 0

    class SecondSliceFailingTrainer(Trainer):
        def optim_step(self, adam_params):
            nonlocal calls
            calls += 1
            if calls == 2:
                raise TimeoutError("slice 2 failed")
            return super().optim_step(adam_params)

    client._sdk.trainer = SecondSliceFailingTrainer(client._sdk.events)
    gen = client.train_slices(base, [[[row]], [[row]]], ImportanceSamplingLoss(), [[1e-4], [5e-5]], kl_coef=0.0)
    next(gen)
    with pytest.raises(TimeoutError, match="slice 2 failed"):
        next(gen)
    assert [event for event in client._sdk.events if event[0] == "close"] == [("close", "errored")]


@pytest.mark.unit
def test_close_service_logs_non_404_errors_without_masking_results_or_failures(client, caplog, monkeypatch):
    base = TinkerCheckpoint(client._model, 32, "tinker://base/state", "tinker://base/sampler")
    row = TokenRow((10, 11, 20, 21), (1, 1), (-0.25, -0.5), 2)
    with caplog.at_level("WARNING", logger="reef.integration.tinker.service"):
        monkeypatch.setattr(Service, "close_refusal", NotFoundError("Error code: 404 - Not Found"))
        client.train(base, [[row]], ImportanceSamplingLoss(), [1e-4], kl_coef=0.0)
        assert caplog.records == []

        monkeypatch.setattr(Service, "close_refusal", RuntimeError("503 close failed"))
        checkpoint, _ = client.train(base, [[row]], ImportanceSamplingLoss(), [1e-4], kl_coef=0.0)
        assert checkpoint.state_path == "tinker://next/state"
        assert "503 close failed" in caplog.text

        caplog.clear()
        initialized = client.initialize()
        assert initialized.state_path == "tinker://next/state"
        assert "503 close failed" in caplog.text

        caplog.clear()
        client._sdk.fail = True
        with pytest.raises(TimeoutError, match="remote optimizer may have completed"):
            client.train(base, [[row]], ImportanceSamplingLoss(), [1e-4], kl_coef=0.0)
        assert "503 close failed" in caplog.text


@pytest.mark.unit
@pytest.mark.parametrize(
    ("error", "expected_status", "expected_retry_after"),
    [
        (APIStatusError("unauthorized", status_code=401), 401, None),
        (APIStatusError("payment required", status_code=402), 402, None),
        (APIStatusError("forbidden", status_code=403), 403, None),
        (NotFoundError("not found"), 404, None),
        (APIStatusError("unprocessable", status_code=422), 422, None),
        (
            APIStatusError("rate limited", status_code=429, response=SimpleNamespace(headers={"Retry-After": "12"})),
            429,
            12.0,
        ),
        (
            APIStatusError("server down", status_code=503, response=SimpleNamespace(headers={"retry-after": "5"})),
            502,
            5.0,
        ),
        (APITimeoutError("request timed out"), 504, None),
        (APIConnectionError("connection reset"), 502, None),
        (RequestFailedError("bad input", category="user"), 400, None),
        (RequestFailedError("bad enum input", category=ErrorCategory.USER), 400, None),
        (RequestFailedError("server boom", category="server"), 502, None),
        (RequestFailedError("unknown boom", category="unknown"), 502, None),
        (TinkerError("generic sdk error"), 502, None),
    ],
)
def test_sampler_translates_tinker_sdk_errors_to_upstream_status_error(
    client, sampler, error, expected_status, expected_retry_after
):
    sampler.base_client.refusal = error
    with pytest.raises(UpstreamStatusError) as exc_info:
        sampler.sample(None, [10, 11], {"max_tokens": 2}, topk_logprobs=0)
    assert exc_info.value.status == expected_status
    assert exc_info.value.retry_after_seconds == expected_retry_after
    assert str(error) in str(exc_info.value)


@pytest.mark.unit
def test_sampler_creation_tokenizer_and_context_windows_translate_sdk_errors(client, sampler, monkeypatch):
    def fail_create_sampling_client(self, *, model_path=None, base_model=None):
        raise APIStatusError("billing issue", status_code=402)

    monkeypatch.setattr(Service, "create_sampling_client", fail_create_sampling_client)
    sampler.base_client = None
    with pytest.raises(UpstreamStatusError, match="billing issue") as base_exc:
        sampler.base_sampler()
    assert base_exc.value.status == 402

    with pytest.raises(UpstreamStatusError, match="billing issue") as path_exc:
        sampler.sampling_client("tinker://run/sampler")
    assert path_exc.value.status == 402

    class TokenizerFailure:
        def get_tokenizer(self):
            raise APIStatusError("forbidden tokenizer", status_code=403)

    sampler.base_client = TokenizerFailure()
    sampler.tokenizer = None
    with pytest.raises(UpstreamStatusError, match="forbidden tokenizer") as tok_exc:
        sampler.base_tokenizer()
    assert tok_exc.value.status == 403

    def fail_capabilities(self):
        raise APIConnectionError("unreachable service")

    monkeypatch.setattr(Service, "get_server_capabilities", fail_capabilities)
    sampler.context_windows = {}
    with pytest.raises(UpstreamStatusError, match="unreachable service") as cap_exc:
        sampler.context_window()
    assert cap_exc.value.status == 502


@pytest.mark.unit
def test_sampler_translates_retryable_exception_from_sample_future(client, sampler, monkeypatch):
    try:
        from tinker.lib.retryable_exception import RetryableException as SDKRetryableError
    except ImportError:

        class FakeRetryableError(Exception):
            pass

        SDKRetryableError = FakeRetryableError
        monkeypatch.setitem(sys.modules, "tinker", SimpleNamespace())
        monkeypatch.setitem(sys.modules, "tinker.lib", SimpleNamespace())
        monkeypatch.setitem(
            sys.modules,
            "tinker.lib.retryable_exception",
            SimpleNamespace(RetryableException=SDKRetryableError),
        )

    error = SDKRetryableError("Promise expired/broken")

    def fail_future(*, prompt, num_samples, sampling_params, topk_sample_logprobs):
        return FailingCloseFuture(error)

    monkeypatch.setattr(sampler.base_client, "sample", fail_future)
    with pytest.raises(UpstreamStatusError, match="Promise expired/broken") as exc_info:
        sampler.sample(None, [10, 11], {"max_tokens": 2}, topk_logprobs=0)
    assert exc_info.value.status == 502
    assert exc_info.value.retry_after_seconds is None
    assert exc_info.value.__cause__ is error


@pytest.mark.unit
def test_sampler_does_not_cache_a_failed_base_client_future(client, sampler, monkeypatch):
    error = APIStatusError("billing issue", status_code=402)
    attempts = 0

    def create_flaky_sampling_client(self, *, model_path=None, base_model=None):
        nonlocal attempts
        attempts += 1
        self.events.append(("base_sampler", base_model))
        if attempts == 1:
            return FailingCloseFuture(error)
        return self.sampler

    monkeypatch.setattr(Service, "create_sampling_client", create_flaky_sampling_client)
    sampler.base_client = None
    with pytest.raises(UpstreamStatusError, match="billing issue") as exc_info:
        sampler.sample(None, [10, 11], {"max_tokens": 2}, topk_logprobs=0)
    assert exc_info.value.status == 402
    assert exc_info.value.__cause__ is error
    assert sampler.base_client is None

    result = sampler.sample(None, [10, 11], {"max_tokens": 2}, topk_logprobs=0)
    assert result.tokens == (20, 21)
    assert sampler.base_client is client._service.sampler
    assert sampler.sample(None, [10, 11], {"max_tokens": 2}, topk_logprobs=0).tokens == (20, 21)
    assert [event for event in client._sdk.events if event[0] == "base_sampler"] == [
        ("base_sampler", client._model)
    ] * 2


@pytest.mark.unit
@pytest.mark.parametrize("operation", ["chat_template", "base_logprobs"])
def test_kl_client_does_not_cache_a_failed_base_client_future(client, monkeypatch, operation):
    class TokenizerSampler(Sampler):
        def get_tokenizer(self):
            return TemplateTokenizer({})

    error = APIStatusError("service unavailable", status_code=503)
    replacement = TokenizerSampler(client._sdk.events)
    client._service.sampler = replacement
    attempts = 0

    def create_flaky_sampling_client(self, *, model_path=None, base_model=None):
        nonlocal attempts
        attempts += 1
        self.events.append(("base_sampler", base_model))
        if attempts == 1:
            return FailingCloseFuture(error)
        return self.sampler

    monkeypatch.setattr(Service, "create_sampling_client", create_flaky_sampling_client)
    client.base_client = None
    row = TokenRow((10, 11, 20, 21), (1, 1), (-0.25, -0.5), 2)

    def invoke():
        if operation == "chat_template":
            return client.chat_template({})
        return client._base_logprobs([row])

    with pytest.raises(APIStatusError, match="service unavailable") as exc_info:
        invoke()
    assert exc_info.value is error
    assert client.base_client is None

    second = invoke()
    assert client.base_client is replacement
    if operation == "base_logprobs":
        assert second == [[-0.5, -0.7]]
    else:
        assert second.tokenizer is not None
    invoke()
    assert [event for event in client._sdk.events if event[0] == "base_sampler"] == [
        ("base_sampler", client._model)
    ] * 2


@pytest.mark.unit
@pytest.mark.parametrize("fail_first", [False, True])
def test_sampler_serializes_concurrent_base_client_initialization(client, sampler, monkeypatch, fail_first):
    entered = threading.Event()
    both_entered = threading.Event()
    release = threading.Event()
    error = APIStatusError("billing issue", status_code=402)
    count_lock = threading.Lock()
    attempts = 0
    waiters = 0
    results: dict[str, object] = {}
    errors: dict[str, BaseException] = {}

    class BlockingFuture(Future):
        def __init__(self, value, *, fail: bool) -> None:
            super().__init__(value)
            self.fail = fail

        def result(self, timeout=None):
            nonlocal waiters
            with count_lock:
                waiters += 1
                entered.set()
                if waiters == 2:
                    both_entered.set()
            assert release.wait(timeout=5)
            if self.fail:
                raise error
            return self.value

    def create_sampling_client(self, *, model_path=None, base_model=None):
        nonlocal attempts
        with count_lock:
            attempts += 1
            call = attempts
        self.events.append(("base_sampler", base_model))
        if call == 1:
            return BlockingFuture(self.sampler, fail=fail_first)
        return self.sampler

    def run(name: str) -> None:
        try:
            results[name] = sampler.base_sampler()
        except BaseException as exc:
            errors[name] = exc

    monkeypatch.setattr(Service, "create_sampling_client", create_sampling_client)
    sampler.base_client = None
    first = threading.Thread(target=run, args=("first",))
    second = threading.Thread(target=run, args=("second",))
    first.start()
    try:
        assert entered.wait(timeout=5)
        second.start()
        assert both_entered.wait(timeout=5)
        assert attempts == 1
        assert sampler.pending_base_client is not None
    finally:
        release.set()
        first.join(timeout=5)
        if second.is_alive():
            second.join(timeout=5)
    assert not first.is_alive() and not second.is_alive()
    if fail_first:
        assert attempts == 1
        for name in ("first", "second"):
            assert isinstance(errors[name], UpstreamStatusError)
            assert errors[name].status == 402
            assert errors[name].__cause__ is error
        assert sampler.pending_base_client is None
        assert sampler.base_client is None
        assert sampler.base_sampler() is client._service.sampler
        assert attempts == 2
    else:
        assert attempts == 1
        assert errors == {}
        assert results["first"] is client._service.sampler
        assert results["second"] is client._service.sampler
    assert sampler.pending_base_client is None
    assert sampler.base_client is client._service.sampler


@pytest.mark.unit
@pytest.mark.parametrize("sampler_path", [None, "tinker://run/sampler"])
def test_sampler_poison_eviction_keeps_concurrent_replacement(client, sampler, monkeypatch, sampler_path):
    both_entered = threading.Barrier(2, timeout=5)
    replacement_ready = threading.Event()
    role_lock = threading.Lock()
    entered_count = 0
    calls = 0
    results: dict[str, SampleResult] = {}
    errors: dict[str, BaseException] = {}

    class RacingPoisonedSampler(Sampler):
        def sample(self, *, prompt, num_samples, sampling_params, topk_sample_logprobs):
            nonlocal entered_count
            with role_lock:
                entered_count += 1
                is_first = entered_count == 1
            both_entered.wait()
            if not is_first:
                assert replacement_ready.wait(timeout=5)
            raise BadRequestError(POISONED)

    class ReadySampler(Sampler):
        def sample(self, *, prompt, num_samples, sampling_params, topk_sample_logprobs):
            replacement_ready.set()
            return super().sample(
                prompt=prompt,
                num_samples=num_samples,
                sampling_params=sampling_params,
                topk_sample_logprobs=topk_sample_logprobs,
            )

    poisoned = RacingPoisonedSampler(client._sdk.events)
    replacement = ReadySampler(client._sdk.events)
    client._service.sampler = replacement

    def create_sampling_client(self, *, model_path=None, base_model=None):
        nonlocal calls
        with role_lock:
            calls += 1
        self.events.append(("sampler", model_path) if base_model is None else ("base_sampler", base_model))
        return self.sampler

    def run(name: str) -> None:
        try:
            results[name] = sampler.sample(sampler_path, [10, 11], {"max_tokens": 2}, topk_logprobs=0)
        except BaseException as exc:
            errors[name] = exc

    monkeypatch.setattr(Service, "create_sampling_client", create_sampling_client)
    if sampler_path is None:
        sampler.base_client = poisoned
    else:
        sampler.clients[sampler_path] = poisoned
    first = threading.Thread(target=run, args=("first",))
    second = threading.Thread(target=run, args=("second",))
    first.start()
    second.start()
    first.join(timeout=5)
    second.join(timeout=5)
    assert not first.is_alive() and not second.is_alive()
    assert errors == {}
    assert results["first"].tokens == (20, 21)
    assert results["second"].tokens == (20, 21)
    assert calls == 1
    if sampler_path is None:
        assert sampler.base_client is replacement
    else:
        assert sampler.clients[sampler_path] is replacement


@pytest.mark.unit
@pytest.mark.parametrize("fail_first", [False, True])
def test_kl_client_serializes_concurrent_base_client_initialization(client, monkeypatch, fail_first):
    class TokenizerSampler(Sampler):
        def get_tokenizer(self):
            return TemplateTokenizer({})

    entered = threading.Event()
    second_started = threading.Event()
    release = threading.Event()
    error = APIStatusError("service unavailable", status_code=503)
    replacement = TokenizerSampler(client._sdk.events)
    client._service.sampler = replacement
    count_lock = threading.Lock()
    attempts = 0
    row = TokenRow((10, 11, 20, 21), (1, 1), (-0.25, -0.5), 2)
    results: dict[str, object] = {}
    errors: dict[str, BaseException] = {}

    class BlockingFuture(Future):
        def __init__(self, value, *, fail: bool) -> None:
            super().__init__(value)
            self.fail = fail

        def result(self, timeout=None):
            entered.set()
            assert release.wait(timeout=5)
            if self.fail:
                raise error
            return self.value

    def create_sampling_client(self, *, model_path=None, base_model=None):
        nonlocal attempts
        with count_lock:
            attempts += 1
            call = attempts
        self.events.append(("base_sampler", base_model))
        if call == 1:
            return BlockingFuture(self.sampler, fail=fail_first)
        return self.sampler

    def run_chat_template() -> None:
        try:
            results["chat_template"] = client.chat_template({})
        except BaseException as exc:
            errors["chat_template"] = exc

    def run_base_logprobs() -> None:
        second_started.set()
        try:
            results["base_logprobs"] = client._base_logprobs([row])
        except BaseException as exc:
            errors["base_logprobs"] = exc

    monkeypatch.setattr(Service, "create_sampling_client", create_sampling_client)
    client.base_client = None
    first = threading.Thread(target=run_chat_template)
    second = threading.Thread(target=run_base_logprobs)
    first.start()
    try:
        assert entered.wait(timeout=5)
        second.start()
        assert second_started.wait(timeout=5)
        threading.Event().wait(0.05)
        assert attempts == 1
        assert client.base_client_lock.locked()
    finally:
        release.set()
        first.join(timeout=5)
        if second.is_alive():
            second.join(timeout=5)
    assert not first.is_alive() and not second.is_alive()
    if fail_first:
        assert attempts == 2
        assert errors["chat_template"] is error
        assert "base_logprobs" not in errors
    else:
        assert attempts == 1
        assert errors == {}
        assert results["chat_template"].tokenizer is not None
    assert results["base_logprobs"] == [[-0.5, -0.7]]
    assert client.base_client is replacement


@pytest.mark.unit
def test_kl_client_poison_eviction_keeps_concurrent_replacement(client, monkeypatch):
    both_entered = threading.Barrier(2, timeout=5)
    replacement_ready = threading.Event()
    role_lock = threading.Lock()
    entered_count = 0
    calls = 0
    row = TokenRow((10, 11, 20, 21), (1, 1), (-0.25, -0.5), 2)
    results: dict[str, list[list[float]]] = {}
    errors: dict[str, BaseException] = {}

    class RacingPoisonedSampler(Sampler):
        def compute_logprobs(self, prompt):
            nonlocal entered_count
            with role_lock:
                entered_count += 1
                is_first = entered_count == 1
            both_entered.wait()
            if not is_first:
                assert replacement_ready.wait(timeout=5)
            raise BadRequestError(POISONED)

    class ReadySampler(Sampler):
        def compute_logprobs(self, prompt):
            replacement_ready.set()
            return super().compute_logprobs(prompt)

    poisoned = RacingPoisonedSampler(client._sdk.events)
    replacement = ReadySampler(client._sdk.events)
    client._service.sampler = replacement

    def create_sampling_client(self, *, model_path=None, base_model=None):
        nonlocal calls
        with role_lock:
            calls += 1
        self.events.append(("base_sampler", base_model))
        return self.sampler

    def run(name: str) -> None:
        try:
            results[name] = client._base_logprobs([row])
        except BaseException as exc:
            errors[name] = exc

    monkeypatch.setattr(Service, "create_sampling_client", create_sampling_client)
    client.base_client = poisoned
    first = threading.Thread(target=run, args=("first",))
    second = threading.Thread(target=run, args=("second",))
    first.start()
    second.start()
    first.join(timeout=5)
    second.join(timeout=5)
    assert not first.is_alive() and not second.is_alive()
    assert errors == {}
    assert results == {"first": [[-0.5, -0.7]], "second": [[-0.5, -0.7]]}
    assert calls == 1
    assert client.base_client is replacement


@pytest.mark.unit
def test_kl_client_chat_template_survives_concurrent_poison_clear(client):
    in_tokenizer = threading.Event()
    cleared = threading.Event()
    row = TokenRow((10, 11, 20, 21), (1, 1), (-0.25, -0.5), 2)
    results: dict[str, object] = {}
    errors: dict[str, BaseException] = {}

    class SlowTokenizerPoisonedSampler(Sampler):
        def get_tokenizer(self):
            in_tokenizer.set()
            assert cleared.wait(timeout=5)
            return TemplateTokenizer({})

        def compute_logprobs(self, prompt):
            raise BadRequestError(POISONED)

    poisoned = SlowTokenizerPoisonedSampler(client._sdk.events)
    replacement = Sampler(client._sdk.events)
    client._service.sampler = replacement
    client.base_client = poisoned

    def run_chat_template() -> None:
        try:
            results["chat_template"] = client.chat_template({})
        except BaseException as exc:
            errors["chat_template"] = exc

    def run_base_logprobs() -> None:
        try:
            assert in_tokenizer.wait(timeout=5)
            results["base_logprobs"] = client._base_logprobs([row])
        except BaseException as exc:
            errors["base_logprobs"] = exc
        finally:
            cleared.set()

    first = threading.Thread(target=run_chat_template)
    second = threading.Thread(target=run_base_logprobs)
    first.start()
    second.start()
    first.join(timeout=5)
    second.join(timeout=5)
    assert not first.is_alive() and not second.is_alive()
    assert errors == {}
    assert results["chat_template"].tokenizer is not None
    assert results["base_logprobs"] == [[-0.5, -0.7]]
    assert client.base_client is replacement
    assert [event for event in client._sdk.events if event[0] == "base_sampler"] == [("base_sampler", client._model)]


@pytest.mark.unit
def test_sampler_base_client_creation_passes_timeout_and_retries_after_timeout(client, sampler, monkeypatch):
    timeouts: list[float | None] = []
    attempts = 0
    calls = 0

    class PendingFuture:
        def __init__(self, value) -> None:
            self.value = value

        def result(self, timeout=None):
            nonlocal calls
            calls += 1
            timeouts.append(timeout)
            if calls == 1:
                raise TimeoutError("base client creation timed out")
            return self.value

    def create_sampling_client(self, *, model_path=None, base_model=None):
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            return PendingFuture(self.sampler)
        return FailingCloseFuture(APIStatusError("billing issue", status_code=402))

    monkeypatch.setattr(Service, "create_sampling_client", create_sampling_client)
    sampler.base_client = None
    with pytest.raises(TimeoutError, match="base client creation timed out"):
        sampler.base_sampler()
    assert sampler.base_client is None
    pending = sampler.pending_base_client
    assert pending is not None
    assert attempts == 1

    # A stale client eviction must not drop the in-flight creation future.
    sampler.forget_client(None, client=object())
    assert sampler.pending_base_client is pending

    assert sampler.base_sampler() is client._service.sampler
    assert sampler.pending_base_client is None
    assert sampler.base_client is client._service.sampler
    assert attempts == 1
    assert timeouts == [sampler._timeout_s, sampler._timeout_s]

    # A real creation failure clears the pending future so the next attempt creates a new session.
    sampler.forget_client(None)
    with pytest.raises(UpstreamStatusError, match="billing issue") as exc_info:
        sampler.base_sampler()
    assert exc_info.value.status == 402
    assert sampler.pending_base_client is None
    assert attempts == 2

    def recover_sampling_client(self, *, model_path=None, base_model=None):
        nonlocal attempts
        attempts += 1
        return self.sampler

    monkeypatch.setattr(Service, "create_sampling_client", recover_sampling_client)
    assert sampler.base_sampler() is client._service.sampler
    assert sampler.pending_base_client is None
    assert attempts == 3


@pytest.mark.unit
@pytest.mark.parametrize("failure", ["api_error", "mismatch"])
def test_sampler_checkpoint_client_resolves_future_with_timeout_and_reuses_pending(
    client, sampler, monkeypatch, failure
):
    path = "tinker://run/sampler"
    timeouts: list[float | None] = []
    order: list[str] = []
    attempts = 0
    wait_calls = 0

    class WrongModelSampler(Sampler):
        def get_base_model(self):
            order.append("get_base_model")
            return "other/model"

    class OrderedSampler(Sampler):
        def get_base_model(self):
            order.append("get_base_model")
            return "Qwen/Qwen3-8B"

    class FutureOnly:
        def __init__(self, value, *, fail_timeout: bool = False, error: Exception | None = None) -> None:
            self.value = value
            self.fail_timeout = fail_timeout
            self.error = error

        def result(self, timeout=None):
            nonlocal wait_calls
            wait_calls += 1
            order.append("result")
            timeouts.append(timeout)
            if self.fail_timeout and wait_calls == 1:
                raise TimeoutError("checkpoint creation timed out")
            if self.error is not None:
                raise self.error
            return self.value

    def create_sampling_client(self, *, model_path=None, base_model=None):
        nonlocal attempts
        attempts += 1
        assert model_path == path
        if attempts == 1:
            return FutureOnly(OrderedSampler(self.events), fail_timeout=True)
        if attempts == 2:
            if failure == "api_error":
                return FutureOnly(None, error=APIStatusError("service unavailable", status_code=503))
            return FutureOnly(WrongModelSampler(self.events))
        return FutureOnly(OrderedSampler(self.events))

    monkeypatch.setattr(Service, "create_sampling_client", create_sampling_client)
    with pytest.raises(TimeoutError, match="checkpoint creation timed out"):
        sampler.sampling_client(path)
    assert path not in sampler.clients
    pending = sampler.pending_clients[path]
    assert attempts == 1

    # A stale client eviction must not drop the in-flight checkpoint creation future.
    sampler.forget_client(path, client=object())
    assert sampler.pending_clients[path] is pending

    resolved = sampler.sampling_client(path)
    assert isinstance(resolved, OrderedSampler)
    assert path not in sampler.pending_clients
    assert sampler.clients[path] is resolved
    assert attempts == 1
    assert timeouts == [sampler._timeout_s, sampler._timeout_s]
    assert order == ["result", "result", "get_base_model"]

    # Explicit forget clears the cached client so we can verify real failures clear pending_clients.
    sampler.forget_client(path)
    if failure == "api_error":
        with pytest.raises(UpstreamStatusError, match="service unavailable") as exc_info:
            sampler.sampling_client(path)
        assert exc_info.value.status == 502
    else:
        with pytest.raises(ValueError, match="does not match"):
            sampler.sampling_client(path)
    assert path not in sampler.pending_clients
    assert path not in sampler.clients
    assert attempts == 2

    recovered = sampler.sampling_client(path)
    assert isinstance(recovered, OrderedSampler)
    assert path not in sampler.pending_clients
    assert sampler.clients[path] is recovered
    assert attempts == 3


@pytest.mark.unit
def test_warm_sampler_retries_base_client_creation_timeout_without_duplicate_sessions(
    tmp_path, client, sampler, monkeypatch
):
    from reef.train.tinker_backend.client import SingleModelClients
    from reef.train.tinker_backend.component import TinkerTrainingComponent

    class TokenizerSampler(Sampler):
        def get_tokenizer(self):
            return TemplateTokenizer({True: "Hi"})

    attempts = 0
    wait_calls = 0
    timeouts: list[float | None] = []
    replacement = TokenizerSampler(client._sdk.events)

    class PendingFuture:
        def result(self, timeout=None):
            nonlocal wait_calls
            wait_calls += 1
            timeouts.append(timeout)
            if wait_calls == 1:
                raise TimeoutError("base client still starting")
            return replacement

    def create_sampling_client(self, *, model_path=None, base_model=None):
        nonlocal attempts
        attempts += 1
        return PendingFuture()

    monkeypatch.setattr(Service, "create_sampling_client", create_sampling_client)
    sampler.base_client = None
    sampler.tokenizer = None
    component = TinkerTrainingComponent(
        client._model,
        TinkerSettings(state_dir=str(tmp_path / "state")),
        SingleModelClients(client._model, client, sampler),
    )
    try:
        component.warm_sampler(client._model, None)
    finally:
        component.close()

    assert attempts == 1
    assert timeouts == [sampler._timeout_s, sampler._timeout_s]
    assert sampler.pending_base_client is None
    assert sampler.base_client is replacement
    assert [event for event in client._sdk.events if event[0] == "sample"] != []


@pytest.mark.unit
def test_sampler_unwraps_tinker_error_cause_from_sample_value_error(client, sampler, monkeypatch):
    cause = APIStatusError("unauthorized", status_code=401)
    wrapped = ValueError("poll failed")
    wrapped.__cause__ = cause

    def fail_wrapped(*, prompt, num_samples, sampling_params, topk_sample_logprobs):
        return FailingCloseFuture(wrapped)

    monkeypatch.setattr(sampler.base_client, "sample", fail_wrapped)
    with pytest.raises(UpstreamStatusError, match="unauthorized") as exc_info:
        sampler.sample(None, [10, 11], {"max_tokens": 2}, topk_logprobs=0)
    assert exc_info.value.status == 401
    assert exc_info.value.__cause__ is wrapped

    plain = ValueError("other")

    def fail_plain(*, prompt, num_samples, sampling_params, topk_sample_logprobs):
        return FailingCloseFuture(plain)

    monkeypatch.setattr(sampler.base_client, "sample", fail_plain)
    with pytest.raises(ValueError, match=r"^other$") as plain_exc:
        sampler.sample(None, [10, 11], {"max_tokens": 2}, topk_logprobs=0)
    assert plain_exc.value is plain

    other_wrapped = ValueError("other cause")
    other_wrapped.__cause__ = RuntimeError("not tinker")

    def fail_other_wrapped(*, prompt, num_samples, sampling_params, topk_sample_logprobs):
        return FailingCloseFuture(other_wrapped)

    monkeypatch.setattr(sampler.base_client, "sample", fail_other_wrapped)
    with pytest.raises(ValueError, match=r"^other cause$") as other_exc:
        sampler.sample(None, [10, 11], {"max_tokens": 2}, topk_logprobs=0)
    assert other_exc.value is other_wrapped


@pytest.mark.unit
@pytest.mark.parametrize("operation", ["chat_template", "base_logprobs"])
def test_kl_client_base_client_creation_passes_timeout_and_retries_after_timeout(client, monkeypatch, operation):
    class TokenizerSampler(Sampler):
        def get_tokenizer(self):
            return TemplateTokenizer({})

    timeouts: list[float | None] = []
    attempts = 0
    replacement = TokenizerSampler(client._sdk.events)
    client._service.sampler = replacement
    row = TokenRow((10, 11, 20, 21), (1, 1), (-0.25, -0.5), 2)

    class TimeoutFuture(Future):
        def __init__(self, value, *, fail: bool) -> None:
            super().__init__(value)
            self.fail = fail

        def result(self, timeout=None):
            timeouts.append(timeout)
            if self.fail:
                raise TimeoutError("base client creation timed out")
            return self.value

    def create_sampling_client(self, *, model_path=None, base_model=None):
        nonlocal attempts
        attempts += 1
        return TimeoutFuture(self.sampler, fail=attempts == 1)

    def invoke():
        if operation == "chat_template":
            return client.chat_template({})
        return client._base_logprobs([row])

    monkeypatch.setattr(Service, "create_sampling_client", create_sampling_client)
    client.base_client = None
    with pytest.raises(TimeoutError, match="base client creation timed out"):
        invoke()
    assert client.base_client is None

    result = invoke()
    assert client.base_client is replacement
    if operation == "base_logprobs":
        assert result == [[-0.5, -0.7]]
    else:
        assert result.tokenizer is not None
    assert timeouts == [client._config.train_timeout_s, client._config.train_timeout_s]


@pytest.mark.unit
@given(st.from_regex("[a-z]{1,12}", fullmatch=True))
def test_null_model_inherits_the_configured_sampler_name(name):
    sampler = TextSampler([1, 3], [12], window=4096)
    payload = {"messages": [{"role": "user", "content": "go"}]}
    for extra, expected in (({}, name), ({"model": None}, name), ({"model": "explicit"}, "explicit")):
        result = sample_chat(
            sampler,
            None,
            {**payload, **extra},
            model=name,
            runtime_load_id="start",
            closing_tag_warning=ClosingTagWarning(),
        )
        assert result["model"] == expected
