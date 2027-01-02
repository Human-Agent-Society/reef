"""SDK call-order tests without credentials, model downloads, or GPU dependencies."""

import asyncio
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import replace
from enum import Enum
from types import SimpleNamespace

import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st
from reef_client.provider_protocol import fold_stream, stream_events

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
from tests.support.tokenizers import TemplateTokenizer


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


def sdk_client(monkeypatch, state_dir="."):
    sdk = SDK()
    monkeypatch.setattr("reef.train.tinker_backend.client.tinker_sdk", lambda: sdk)
    monkeypatch.setattr("reef.integration.tinker.sampling.tinker_sdk", lambda: sdk)
    monkeypatch.setattr("reef.integration.tinker.service.tinker_sdk", lambda: sdk)
    settings = TinkerSettings(state_dir=state_dir, train_timeout_s=10)
    value = TinkerSDKClient("Qwen/Qwen3-8B", settings, "test-only", lora_rank=32, seed=0)
    value.base_client = Sampler(sdk.events)
    # Each test reads the events of its own calls.
    sdk.events.clear()
    return value


@pytest.fixture
def client(tmp_path, monkeypatch):
    return sdk_client(monkeypatch, str(tmp_path))


@pytest.fixture
def sampler(client):
    return sdk_sampler(client)


def sdk_sampler(client):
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


@pytest.mark.property
def test_the_sdk_preserves_row_major_order_and_both_dimensions_of_every_head(client):
    for height in range(1, 5):
        tokens = tuple(range(10, 11 + height))
        row = TokenRow(tokens, (1,) * height, (-0.5,) * height, 1)
        weights = [float(i) for i in range(height)]
        for width in range(1, 6):
            rows = tuple(tuple(100 * i + j for j in range(width)) for i in range(height))
            datum = client.datum(row, {"weights": weights, "sampler_topk_token_ids": MatrixInput(rows, "int64")})
            assert datum.model_input == tokens[:-1]
            assert datum.loss_fn_inputs == {
                "weights": weights,
                "sampler_topk_token_ids": SimpleNamespace(
                    data=[value for values in rows for value in values], dtype="int64", shape=[height, width]
                ),
            }, (height, width)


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


@pytest.mark.integration
@pytest.mark.parametrize("path", [None, "tinker://run/sampler"])
@pytest.mark.parametrize("fails_again", [False, True])
def test_a_poisoned_sampler_is_replaced_only_once_per_request(client, sampler, path, fails_again):
    old = sampler.base_client if path is None else Sampler(client._sdk.events)
    if path is not None:
        sampler.clients[path] = old
    old.refusal = BadRequestError(POISONED)
    replacement = client._service.sampler
    if fails_again:
        replacement.refusal = BadRequestError(POISONED)

    def sample():
        return sampler.sample(path, [10, 11], {"max_tokens": 2}, topk_logprobs=0)

    if fails_again:
        with pytest.raises(UpstreamStatusError, match="SamplingClient is poisoned") as refused:
            sample()
        assert refused.value.status == 400
    else:
        assert sample().tokens == (20, 21)
        assert (sampler.base_client if path is None else sampler.clients[path]) is replacement
    assert sum(event[0] == "sample" for event in client._sdk.events) == 2
    if path is None:
        assert [event for event in client._sdk.events if event[0] == "base_sampler"] == [
            ("base_sampler", "Qwen/Qwen3-8B")
        ]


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


@pytest.mark.property
def test_the_context_window_bounds_every_implicit_chat_budget_before_sampling():
    for length in range(2, 10):
        prompt = [1] * (length - 1) + [3]
        for window in (None, length - 1, length, length + 1, length + 50, 4096):
            sampler = TextSampler(prompt, [12], window=window)
            if window is not None and length >= window:
                with pytest.raises(UpstreamStatusError, match=r"^context_length_exceeded") as refused:
                    chat(sampler)
                assert refused.value.status == 400 and sampler.params is None
                continue
            response = chat(sampler)
            remaining = DEFAULT_MAX_TOKENS if window is None else window - length
            assert sampler.params["max_tokens"] == remaining
            assert response["training"]["tokens"] == [*prompt, 12]
            for limit in (1, min(50, remaining)):
                chat(sampler, max_tokens=limit)
                assert sampler.params["max_tokens"] == limit


@pytest.mark.integration
def test_the_trainer_and_sampler_each_cache_one_catalog_across_model_switches(client, sampler):
    for count, consumer in enumerate((client, sampler), start=1):
        for model, window in (("8B", 40960), ("30B", None), ("8B", 40960)):
            consumer._model = f"Qwen/Qwen3-{model}"
            for _ in range(2):
                assert consumer.context_window() == window
            assert [e for e in client._service.events if e[0] == "capabilities"] == [("capabilities",)] * count


@pytest.mark.integration
def test_returned_assistant_messages_can_be_replayed_with_and_without_reasoning():
    for opening, reply, fields in (
        (2, [10, 11, 12], {"content": '{"commands": []}', "reasoning_content": "plan"}),
        (3, [12], {"content": '\n\n{"commands": []}'}),
    ):
        sampler = TextSampler([1, opening], reply, window=4096)
        history = [{"role": "user", "content": "go"}]
        for turn in range(3):
            answer = chat(sampler, messages=history)
            message = answer["choices"][0]["message"]
            assert message == {"role": "assistant", **fields}
            assert answer["training"]["tokens"] == [1, opening, *reply]
            assert answer["training"]["response_message"] == message
            assert answer["training"]["request_messages"] == history
            history = [*history, message, {"role": "user", "content": f"next {turn}"}]
        with pytest.raises(UpstreamStatusError, match="system/user/assistant messages"):
            chat(sampler, messages=[{"role": "user", "content": "go", "reasoning_content": "plan"}])


@pytest.mark.property
@given(st.from_regex("[a-z]{1,12}", fullmatch=True), st.lists(st.text(max_size=32), max_size=5))
@example("model", ["Be brief.", "Answer in French."])
def test_model_selection_preserves_the_wire_history_while_folding_only_the_rendered_prompt(name, instructions):
    rendered = []

    class RenderedMessages(TextSampler):
        def render(self, messages, *, template_kwargs):
            rendered.append(messages)
            return super().render(messages, template_kwargs=template_kwargs)

    sampler = RenderedMessages([1, 3], [12], window=4096)
    user = {"role": "user", "content": "go"}
    sent = [*({"role": "system", "content": text} for text in instructions), user]
    expected = [{"role": "system", "content": "\n\n".join(instructions)}, user] if instructions else [user]
    for extra, model in (({}, name), ({"model": None}, name), ({"model": "explicit"}, "explicit")):
        response = sample_chat(
            sampler,
            None,
            {"messages": [dict(m) for m in sent], **extra},
            model=name,
            runtime_load_id="start",
            closing_tag_warning=ClosingTagWarning(),
        )
        assert response["model"] == model
        assert rendered.pop() == expected == normalize_messages_for_template(sent)
        capture = response["training"]
        assert capture["request_messages"] == sent
        assert capture["response_message"] == response["choices"][0]["message"]
        assert capture["tokens"] == [1, 3, 12]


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


@pytest.mark.property
@settings(max_examples=30)
@given(
    st.sampled_from(["open", "closed", "plain"]),
    st.text("abc xyzé猫", min_size=1, max_size=20).filter(str.strip),
    st.booleans(),
)
@example("open", "x", True)
@example("open", "x", False)
@example("closed", "cat.", True)
@example("plain", ", here.", False)
def test_prefill_continuations_agree_on_the_wire_and_keep_unsplit_training_tokens(kind, text, close):
    if kind == "open":
        renders, prefill = QWEN3_RENDERS, "<think>\nLet me check the"
        reply = " " + text + ("</think>answer" if close else "")
        content = {"reasoning_content": text.strip(), "content": "answer" if close else ""}
    else:
        renders, prefill = (GLM_4_7_RENDERS, "<think>a</think>The") if kind == "closed" else (QWEN3_5_RENDERS, "Sure")
        reply = (" " if kind == "closed" else "") + text + ("</think>" if close else "")
        content = {"content": reply}
    messages = [{"role": "user", "content": "go"}, {"role": "assistant", "content": prefill}]
    sampler = TemplateSampler(renders, reply)
    warning = ClosingTagWarning()
    response, buffered, streamed = buffered_and_streamed(sampler, messages, warning)
    assert buffered == streamed == {"role": "assistant", **content}
    assert warning.logged == (close and kind != "open")
    capture = response["training"]
    prompt = sampler.tokenizer.encode(renders[prefill])
    assert capture["prompt_length"] == len(prompt)
    assert capture["tokens"] == [*prompt, *sampler.reply]
    assert capture["loss_mask"] == [1] * len(sampler.reply)
    assert capture["response_message"] == buffered


@pytest.mark.property
@given(
    st.text("ab\n", max_size=8),
    st.one_of(st.text("ab\n", max_size=3), st.lists(st.one_of(st.text("ab\n", max_size=3), st.just(7)), max_size=3)),
)
@example("a\nb", ["\nb"])
@example("aab", ["aab", "a"])
def test_a_reply_ends_before_the_first_stop_string_and_training_keeps_its_tokens(reply, stop):
    sampler = TemplateSampler({"go": "assistant:"}, reply)
    response = chat(sampler, stop=stop)
    stops = [value for value in ([stop] if isinstance(stop, str) else stop) if isinstance(value, str) and value]
    # Read the reply as the engine writes it: one character at a time, until it ends with a stop string.
    expected = reply
    for end in range(1, len(reply) + 1):
        lengths = [len(value) for value in stops if reply[:end].endswith(value)]
        if lengths:
            expected = reply[: end - max(lengths)]
            break
    assert response["choices"][0]["message"]["content"] == expected
    assert response["training"]["tokens"] == [*sampler.tokenizer.encode("assistant:"), *sampler.reply]


@pytest.mark.integration
def test_stray_closers_warn_once_per_handler_without_changing_later_replies(caplog):
    messages = [{"role": "user", "content": "go"}]

    def answer(reply, warning):
        response, buffered, streamed = buffered_and_streamed(TemplateSampler(QWEN3_RENDERS, reply), messages, warning)
        assert buffered == streamed == {"role": "assistant", "content": reply}
        return response["id"]

    with caplog.at_level("WARNING", logger="reef.core.reasoning"):
        handler = ClosingTagWarning()
        first = answer("plan</think>answer", handler)
        ignored = answer("next</think>reply", handler)
        other = answer("new</think>handler", ClosingTagWarning())
    assert len(caplog.records) == 2
    assert first in caplog.records[0].message and other in caplog.records[1].message
    assert ignored not in caplog.text


ROW = TokenRow((10, 11, 20, 21), (1, 1), (-0.25, -0.5), 2)


def incumbent(client):
    return TinkerCheckpoint(client._model, client._lora_rank, "tinker://base/state", "tinker://base/sampler")


@pytest.mark.property
@settings(max_examples=25)
@given(st.lists(st.integers(1, 6), min_size=1, max_size=5), st.integers(1, 5), st.booleans())
@example([3, 1], 1, False)
@example([1, 1], 2, False)
@example([1, 2], 1, True)
@example([1], 1, True)
def test_slices_pipeline_one_step_ahead_but_drain_before_every_save_and_close(lengths, take, sft):
    with pytest.MonkeyPatch.context() as patch:
        client = sdk_client(patch)
        order = []
        events = client._sdk.events
        client._sdk.trainer = TrackedTrainer(events, order)
        row = replace(ROW, logprobs=(), advantage=0) if sft else ROW
        loss = CrossEntropyLoss() if sft else ImportanceSamplingLoss()
        rates = [[1e-4 * (1 + i) for i in range(n)] for n in lengths]
        gen = client.train_slices(incumbent(client), [[[row]] * n for n in lengths], loss, rates, kl_coef=0)
        completed = 0
        for index, n in enumerate(lengths[:take], 1):
            _, metrics = next(gen)
            assert metrics == {"loss:sum": -2 * n}
            # A step can run behind the next submission, but never behind two.
            pair = ("forward_backward", "optim_step")
            calls = order[4 * (completed + index - 1) : -4]
            for action in ("submit", "wait"):
                assert [v for v in calls if v.startswith(action)] == [
                    f"{action}:{op} {step}" for step in range(completed + 1, completed + n + 1) for op in pair
                ]
            for step in range(completed + 1, completed + n + 1):
                offset = calls.index(f"wait:forward_backward {step}")
                assert calls[offset + 1] == f"wait:optim_step {step}"
                submitted = sum(v.startswith("submit:") for v in calls[:offset])
                assert submitted == 2 * min(step - completed + 1, n)
            completed += n
            assert order[-5:] == [
                f"wait:optim_step {completed}",
                *[
                    f"{action}:{name} {index}"
                    for action in ("submit", "wait")
                    for name in ("save_state", "save_weights_for_sampler")
                ],
            ]
            assert len(order) == 4 * (completed + index)
            assert [e[1].learning_rate for e in events if e[0] == "optim_step"] == [
                r for batch in rates[:index] for r in batch
            ]
        gen.close()
        assert [e for e in events if e[0] == "close"] == [("close", "success" if take >= len(lengths) else "errored")]
        assert len([e for e in events if e[0] == "forward_backward"]) == completed
        assert not any(e[0] == "forward" for e in events)


@pytest.mark.property
@settings(max_examples=24)
@given(st.integers(1, 6), st.integers(0, 5), st.sampled_from(["forward_backward", "optim_step"]), st.booleans())
@example(5, 1, "forward_backward", False)
@example(5, 1, "optim_step", False)
@example(1, 0, "optim_step", True)
def test_step_failure_discards_only_the_unpublished_slice_and_retry_restores_its_start(
    length, position, operation, resume
):
    with pytest.MonkeyPatch.context() as patch:
        client = sdk_client(patch)
        events, order = client._sdk.events, []
        number = min(position + 1, length)
        failing = f"{operation} {number + int(resume)}"
        client._sdk.trainer = TrackedTrainer(events, order, failing=failing)
        base = incumbent(client)
        steps, rates = [[ROW]] * length, [1e-4] * length
        loss = ImportanceSamplingLoss()
        if resume:
            gen = client.train_slices(base, [[[ROW]], steps], loss, [[1e-4], rates], kl_coef=0)
            start, _ = next(gen)
            with pytest.raises(TimeoutError, match=f"{failing} did not end in 10 s"):
                next(gen)
        else:
            start = base
            with pytest.raises(TimeoutError, match=f"{failing} did not end in 10 s"):
                client.train(base, steps, loss, rates, kl_coef=0)
        assert order[-1] == f"wait:{failing}"
        submitted = [entry for entry in order if entry.startswith("submit:")]
        assert submitted[-1] == f"submit:optim_step {min(number + 1, length) + int(resume)}"
        assert sum("save" in entry for entry in order) == 4 * int(resume)
        assert events[-1] == ("close", "errored")
        client._sdk.trainer = None
        _, metrics = client.train(start, steps, loss, rates, kl_coef=0)
        assert metrics == {"loss:sum": -2 * length}
        assert [e[1] for e in events if e[0] == "restore_with_optimizer"] == [base.state_path, start.state_path]
        assert events[-1] == ("close", "success")


class KlLoss(ImportanceSamplingLoss):
    needs_base_logprobs = True

    def check_kl_coef(self, kl_coef: float) -> None:
        return


@pytest.mark.integration
@pytest.mark.parametrize("full", [False, True])
def test_kl_pipeline_reuses_lora_but_unloads_and_restores_each_full_slice(client, monkeypatch, full):
    order = []
    events = client._sdk.events
    trainer = TrackedTrainer(events, order)
    client._sdk.trainer = trainer
    if full:
        client._lora_rank = None
        monkeypatch.setattr(
            Service,
            "get_weights_info_by_tinker_path",
            lambda self, path: Future(SimpleNamespace(base_model=client._model, is_lora=False)),
        )
        trainer.holder, trainer.model_id = object(), "remote"
        monkeypatch.setattr(
            "reef.train.tinker_backend.client.unload_model",
            lambda sdk, holder, model_id, **kw: events.append(("unload", model_id)),
        )

    class PipelinedSampler(Sampler):
        def compute_logprobs(self, prompt):
            order.append("submit:base_logprobs")
            return TrackedFuture(order, "base_logprobs", [None, *([-0.2] * (len(prompt) - 1))])

    client.base_client = PipelinedSampler(events)
    base = incumbent(client)
    a, b = (TokenRow((10, token, token + 9), (1,), (), 1.0) for token in (11, 12))
    first, last = client.train_slices(base, [[[a, b]], [[b]]], KlLoss(), [[1e-4], [5e-5]], kl_coef=0.1)
    expected = [("session",), ("restore_with_optimizer", base.state_path)]
    if full:
        expected.extend(
            [
                ("unload", "remote"),
                ("close", "success"),
                ("session",),
                ("restore_with_optimizer", first[0].state_path),
                ("unload", "remote"),
            ]
        )
    assert [e for e in events if e[0] in {"session", "restore_with_optimizer", "unload", "close"}] == [
        *expected,
        ("close", "success"),
    ]
    assert first[1] == last[1] == {"loss:sum": -2}
    for index, count in [(1, 2), (2, 1)]:
        start = order.index(f"submit:forward {index}")
        end = order.index(f"submit:forward_backward {index}")
        assert order[start:end] == [
            f"submit:forward {index}",
            f"wait:forward {index}",
            *(["submit:base_logprobs"] * count),
            *(["wait:base_logprobs"] * count),
        ]
        assert order.index(f"submit:optim_step {index}") < order.index(f"wait:forward_backward {index}")
        assert order.index(f"submit:save_weights_for_sampler {index}") < order.index(f"wait:save_state {index}")


class FailedFuture(Future):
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
                return FailedFuture(self.refusal)
            raise self.refusal
        return Future([None, -0.1, -0.5, -0.7])


@pytest.mark.integration
@pytest.mark.parametrize("fail_in_future", [False, True])
def test_kl_jobs_reuse_one_replacement_and_abandon_a_twice_poisoned_attempt(client, fail_in_future):
    events = client._sdk.events
    client.base_client = IdleSampler(events, fail_in_future=fail_in_future)
    replacement = IdleSampler(events, fail_in_future=fail_in_future)
    client._service.sampler = replacement

    def train():
        return client.train(incumbent(client), [[ROW]], KlLoss(), [1e-4], kl_coef=0.1)

    expected = train()
    client.base_client.refusal = BadRequestError(POISONED)
    assert train() == expected
    assert client.base_client is replacement
    assert train() == expected
    assert [e for e in events if e[0] == "base_sampler"] == [("base_sampler", client._model)]

    events.clear()
    replacement.refusal = BadRequestError(POISONED)
    client._service.sampler = IdleSampler(events, fail_in_future=not fail_in_future)
    client._service.sampler.refusal = BadRequestError(POISONED)
    with pytest.raises(BadRequestError, match="SamplingClient is poisoned"):
        train()
    assert events == [
        ("session",),
        ("restore_with_optimizer", incumbent(client).state_path),
        ("compute_logprobs", ROW.tokens),
        ("base_sampler", client._model),
        ("compute_logprobs", ROW.tokens),
        ("close", "errored"),
    ]


@pytest.mark.integration
def test_close_errors_preserve_optimizer_failure_and_retry_from_the_incumbent(client, caplog, monkeypatch):
    base = incumbent(client)
    events = client._sdk.events

    def train():
        return client.train(base, [[ROW]], ImportanceSamplingLoss(), [1e-4], kl_coef=0)

    with caplog.at_level("WARNING", logger="reef.integration.tinker.service"):
        monkeypatch.setattr(Service, "close_refusal", NotFoundError("Error code: 404 - Not Found"))
        expected = train()
        assert caplog.records == []
        events.clear()
        monkeypatch.setattr(Service, "close_refusal", RuntimeError("503 close failed"))
        initialized = client.initialize()
        assert initialized.state_path == "tinker://next/state"
        events.clear()
        client._sdk.fail = True
        with pytest.raises(TimeoutError, match="remote optimizer may have completed"):
            train()
        assert events[-1] == ("close", "errored")
        assert not any(e[0].startswith("save") for e in events)
        client._sdk.fail = False
        assert train() == expected
        assert events[-1] == ("close", "success")
        assert [e[1] for e in events if e[0] == "restore_with_optimizer"] == [base.state_path] * 2
        assert [record.message for record in caplog.records] == [
            f"could not close Tinker session with status {status}: 503 close failed"
            for status in ("success", "errored", "success")
        ]


@pytest.mark.integration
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
    for path in (None, "tinker://run/sampler"):
        current = sampler.base_client if path is None else Sampler(client._sdk.events)
        if path is not None:
            sampler.clients[path] = current
        current.refusal = error
        with pytest.raises(UpstreamStatusError) as exc_info:
            sampler.sample(path, [10, 11], {"max_tokens": 2}, topk_logprobs=0)
        assert exc_info.value.status == expected_status
        assert exc_info.value.retry_after_seconds == expected_retry_after
        assert str(error) in str(exc_info.value)
        current.refusal = None
        recovered = sampler.sample(path, [10, 11], {"max_tokens": 2}, topk_logprobs=0)
        assert recovered.tokens == (20, 21)
        assert (sampler.base_client if path is None else sampler.clients[path]) is current


PATH = "tinker://run/sampler"


class TokenizerSampler(Sampler):
    def get_tokenizer(self):
        return TemplateTokenizer({True: "Hi"})


@pytest.mark.integration
def test_chat_recovers_from_cold_start_errors_without_caching_partial_results(client, sampler, monkeypatch):
    def chat_request():
        return sample_chat(
            sampler,
            PATH,
            {"messages": [{"role": "user", "content": "Hi"}]},
            model=client._model,
            runtime_load_id="start",
            closing_tag_warning=ClosingTagWarning(),
        )

    def refused(status, message):
        with pytest.raises(UpstreamStatusError, match=message) as error:
            chat_request()
        assert error.value.status == status
        assert PATH not in sampler.clients and not sampler.pending_clients
        assert sampler.pending_base_client is None

    def billing(*args, **kwargs):
        raise APIStatusError("billing issue", status_code=402)

    def tokenizer():
        raise APIStatusError("forbidden tokenizer", status_code=403)

    def unavailable():
        raise APIConnectionError("unreachable service")

    service = client._service
    sampler.base_client = None
    service.sampler = TokenizerSampler(client._sdk.events)
    with monkeypatch.context() as patch:
        patch.setattr(service, "create_sampling_client", billing)
        refused(402, "billing issue")
        assert sampler.base_client is None
    with monkeypatch.context() as patch:
        patch.setattr(service.sampler, "get_tokenizer", tokenizer)
        refused(403, "forbidden tokenizer")
        assert sampler.tokenizer is None
    with monkeypatch.context() as patch:
        patch.setattr(service, "get_server_capabilities", unavailable)
        refused(502, "unreachable service")
        assert not sampler.context_windows
    with monkeypatch.context() as patch:
        patch.setattr(service, "create_sampling_client", billing)
        refused(402, "billing issue")
    assert chat_request()["training"]["tokens"] == [ord("H"), ord("i"), 20, 21]
    assert chat_request()["usage"]["completion_tokens"] == 2
    assert [e[0] for e in client._sdk.events] == ["base_sampler", "capabilities", "sampler", "sample", "sample"]


@pytest.mark.integration
@pytest.mark.parametrize("path", [None, PATH])
def test_failed_sample_futures_preserve_causes_and_leave_the_cached_session_usable(client, sampler, monkeypatch, path):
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

    expired = SDKRetryableError("Promise expired/broken")
    wrapped = ValueError("poll failed")
    wrapped.__cause__ = APIStatusError("unauthorized", status_code=401)
    plain = ValueError("other")
    other = ValueError("other cause")
    other.__cause__ = RuntimeError("not tinker")
    current = sampler.sampling_client(path)
    original = current.sample
    failures = iter([expired, wrapped, plain, other])

    def sample(**kwargs):
        failure = next(failures, None)
        return FailedFuture(failure) if failure else original(**kwargs)

    monkeypatch.setattr(current, "sample", sample)

    def invoke():
        return sampler.sample(path, [10, 11], {"max_tokens": 2}, topk_logprobs=0)

    for cause, status, message in ((expired, 502, "Promise expired/broken"), (wrapped, 401, "unauthorized")):
        with pytest.raises(UpstreamStatusError, match=message) as exc_info:
            invoke()
        assert exc_info.value.status == status
        assert exc_info.value.retry_after_seconds is None
        assert exc_info.value.__cause__ is cause
    for error in (plain, other):
        with pytest.raises(ValueError, match=f"^{error}$") as direct:
            invoke()
        assert direct.value is error
    assert invoke().tokens == (20, 21)
    assert sampler.sampling_client(path) is current
    assert len([e for e in client._sdk.events if e[0] == "sampler"]) == int(path is not None)


@pytest.mark.integration
@pytest.mark.parametrize("path", [None, PATH])
@pytest.mark.parametrize("fail_first", [False, True])
def test_concurrent_sample_requests_share_one_pending_session_and_one_recovery(client, sampler, path, fail_first):
    waiters = threading.Barrier(4, timeout=5)
    failure = APIStatusError("billing issue", status_code=402)
    replacement = client._service.sampler

    class SharedFuture(Future):
        def result(self, timeout=None):
            assert (sampler.pending_clients[path] if path else sampler.pending_base_client) is self
            waiters.wait()
            if fail_first:
                raise failure
            return self.value

    def invoke():
        return sampler.sample(path, [10, 11], {"max_tokens": 2}, topk_logprobs=0).tokens

    sampler.base_client = None
    client._service.sampler = SharedFuture(replacement)
    with ThreadPoolExecutor(max_workers=3) as pool:
        jobs = [pool.submit(invoke) for _ in range(3)]
        waiters.wait()
        for job in jobs:
            if fail_first:
                with pytest.raises(UpstreamStatusError) as failed:
                    job.result(timeout=5)
                assert failed.value.status == 402 and failed.value.__cause__ is failure
            else:
                assert job.result(timeout=5) == (20, 21)
    assert sampler.pending_base_client is None and not sampler.pending_clients
    if fail_first:
        assert not sampler.clients and sampler.base_client is None
    client._service.sampler = replacement
    assert invoke() == invoke() == (20, 21)
    assert (sampler.clients[path] if path else sampler.base_client) is replacement
    creations = [event for event in client._sdk.events if event[0] in {"sampler", "base_sampler"}]
    assert creations == [("sampler", path) if path else ("base_sampler", client._model)] * (1 + int(fail_first))


@pytest.mark.integration
@pytest.mark.parametrize("operation", ["base", "checkpoint", "kl"])
def test_late_failure_of_a_poisoned_sampler_keeps_the_concurrent_replacement(client, sampler, operation):
    # One retry completes. Hold the other failure until even that replacement has been retired.
    both_entered = threading.Barrier(2, timeout=5)
    release_late = threading.Event()

    class PoisonedSampler(Sampler):
        def fail(self, *args, **kwargs):
            if both_entered.wait() == 1:
                assert release_late.wait(timeout=10)
            raise BadRequestError(POISONED)

        sample = compute_logprobs = fail

    class Replacement(Sampler):
        def compute_logprobs(self, prompt):
            if self.refusal:
                raise self.refusal
            return super().compute_logprobs(prompt)

    path = "tinker://run/sampler" if operation == "checkpoint" else None
    poisoned = PoisonedSampler(client._sdk.events)
    replacement = Replacement(client._sdk.events)
    client._service.sampler = replacement
    owner = client if operation == "kl" else sampler
    if path:
        sampler.clients[path] = poisoned
    else:
        owner.base_client = poisoned

    def invoke():
        if operation == "kl":
            row = TokenRow((10, 11, 20, 21), (1, 1), (-0.25, -0.5), 2)
            return client._base_logprobs([row])
        return sampler.sample(path, [10, 11], {"max_tokens": 2}, topk_logprobs=0).tokens

    expected = [[-0.5, -0.7]] if operation == "kl" else (20, 21)
    with ThreadPoolExecutor(max_workers=2) as pool:
        pending = [pool.submit(invoke) for _ in range(2)]
        latest = Sampler(client._sdk.events)
        try:
            assert next(as_completed(pending, timeout=5)).result() == expected
            assert (sampler.clients[path] if path else owner.base_client) is replacement
            replacement.refusal = BadRequestError(POISONED)
            client._service.sampler = latest
            assert invoke() == expected
            assert (sampler.clients[path] if path else owner.base_client) is latest
        finally:
            release_late.set()
        assert [future.result(timeout=10) for future in pending] == [expected, expected]
    assert (sampler.clients[path] if path else owner.base_client) is latest
    assert invoke() == expected
    creations = [event for event in client._sdk.events if event[0] in {"base_sampler", "sampler"}]
    assert creations == [("sampler", path) if path else ("base_sampler", client._model)] * 2


@pytest.mark.integration
@pytest.mark.parametrize("first", ["template", "kl"])
@pytest.mark.parametrize("fail_first", [False, True])
def test_competing_template_and_kl_requests_publish_only_a_resolved_base_client(
    client, monkeypatch, first, fail_first
):
    entered, contended, release = threading.Event(), threading.Event(), threading.Event()
    lock = client.base_client_lock
    error = APIStatusError("service unavailable", status_code=503)
    replacement = TokenizerSampler(client._sdk.events)

    class ObservedLock:
        def __enter__(self):
            if not lock.acquire(blocking=False):
                contended.set()
                assert lock.acquire(timeout=5)

        def __exit__(self, *args):
            lock.release()

    class BlockingFuture(Future):
        def result(self, timeout=None):
            entered.set()
            assert release.wait(timeout=5)
            if fail_first:
                raise error
            return self.value

    def invoke(kind):
        if kind == "template":
            return client.chat_template({}).render([{"role": "user", "content": "Hi"}], None, prompt=True)
        return client._base_logprobs([ROW])

    monkeypatch.setattr(client, "base_client_lock", ObservedLock())
    client.base_client = None
    client._service.sampler = BlockingFuture(replacement)
    second = "kl" if first == "template" else "template"
    expected = {"template": list(b"Hi"), "kl": [[-0.5, -0.7]]}
    creation = ("base_sampler", client._model)
    with ThreadPoolExecutor(max_workers=2) as pool:
        leader = pool.submit(invoke, first)
        try:
            assert entered.wait(timeout=5)
            client._service.sampler = replacement
            follower = pool.submit(invoke, second)
            assert contended.wait(timeout=5)
            assert client._sdk.events.count(creation) == 1 and client.base_client is None
        finally:
            release.set()
        if fail_first:
            assert leader.exception(timeout=5) is error
        else:
            assert leader.result(timeout=5) == expected[first]
        assert follower.result(timeout=5) == expected[second]
    assert invoke(first) == expected[first]
    assert client.base_client is replacement
    assert client._sdk.events.count(creation) == (2 if fail_first else 1)


@pytest.mark.integration
def test_template_in_flight_keeps_its_tokenizer_while_future_calls_use_the_replacement(client):
    entered, cleared = threading.Event(), threading.Event()

    class Poisoned(Sampler):
        def get_tokenizer(self):
            entered.set()
            assert cleared.wait(timeout=5)
            return TemplateTokenizer({True: "Old"})

        def compute_logprobs(self, prompt):
            raise BadRequestError(POISONED)

    client.base_client = Poisoned(client._sdk.events)
    client._service.sampler = TokenizerSampler(client._sdk.events)

    def render():
        return client.chat_template({}).render([{"role": "user", "content": "Hi"}], None, prompt=True)

    with ThreadPoolExecutor(max_workers=2) as pool:
        old = pool.submit(render)
        try:
            assert entered.wait(timeout=5)
            assert pool.submit(client._base_logprobs, [ROW]).result(timeout=5) == [[-0.5, -0.7]]
            assert render() == list(b"Hi")
        finally:
            cleared.set()
        assert old.result(timeout=5) == list(b"Old")
    assert client.base_client is client._service.sampler
    assert render() == list(b"Hi")
    assert [e for e in client._sdk.events if e[0] == "base_sampler"] == [("base_sampler", client._model)]


@pytest.mark.property
# The first SDK error imports Tinker lazily. The explicit future timeouts are checked below.
@settings(max_examples=12, deadline=None)
@given(st.integers(1, 4), st.sampled_from(["base", "checkpoint", "mismatch"]))
@example(1, "base")
@example(1, "checkpoint")
@example(1, "mismatch")
def test_only_wait_timeouts_keep_a_pending_sampler_and_eviction_is_path_local(timeouts, kind):
    with pytest.MonkeyPatch.context() as patch:
        client = sdk_client(patch)
        sampler = sdk_sampler(client)
        path = None if kind == "base" else PATH
        other = PATH if path is None else None
        sampler.base_client = None
        neighbor = sampler.sampling_client(other)
        attempts, order = [], []

        class CheckedSampler(Sampler):
            def get_base_model(self):
                order.append("model")
                return "other/model" if len(attempts) == 2 else client._model

        failure = APIStatusError(
            "billing issue" if path is None else "service unavailable", status_code=402 if path is None else 503
        )

        class Pending(Future):
            def result(self, timeout=None):
                assert timeout == sampler._timeout_s
                order.append("wait")
                if len(order) <= timeouts:
                    raise TimeoutError("creation timed out")
                if len(attempts) == 2 and kind != "mismatch":
                    raise failure
                return self.value

        def create(**kwargs):
            assert kwargs == ({"model_path": path} if path else {"base_model": client._model})
            future = Pending(CheckedSampler(client._sdk.events))
            attempts.append(future)
            return future

        patch.setattr(client._service, "create_sampling_client", create)

        def cache():
            if path is None:
                return sampler.base_client, sampler.pending_base_client
            return sampler.clients.get(path), sampler.pending_clients.get(path)

        def invoke():
            return sampler.sample(path, [10, 11], {"max_tokens": 2}, topk_logprobs=0).tokens

        for _ in range(timeouts):
            with pytest.raises(TimeoutError, match="creation timed out"):
                invoke()
            assert cache() == (None, attempts[0])
            sampler.forget_client(path, client=object())
            assert cache() == (None, attempts[0])
        assert invoke() == (20, 21)
        assert len(attempts) == 1 and cache() == (attempts[0].value, None)
        assert order == ["wait"] * (timeouts + 1) + (["model"] if path else [])
        sampler.forget_client(path)
        assert cache() == (None, None)
        if kind == "mismatch":
            with pytest.raises(ValueError, match="does not match"):
                invoke()
        else:
            with pytest.raises(UpstreamStatusError, match=str(failure)) as error:
                invoke()
            assert error.value.status == (502 if path else 402)
            assert error.value.__cause__ is failure
        assert len(attempts) == 2 and cache() == (None, None)
        assert invoke() == invoke() == (20, 21)
        assert len(attempts) == 3 and cache() == (attempts[2].value, None)
        assert sampler.sampling_client(other) is neighbor


@pytest.mark.integration
def test_warm_then_sample_reuses_both_base_and_checkpoint_after_timeouts(tmp_path, client, sampler, monkeypatch):
    from reef.train.tinker_backend.client import SingleModelClients
    from reef.train.tinker_backend.component import TinkerTrainingComponent

    waits, creations = [], []

    class Slow(Future):
        def result(self, timeout=None):
            waits.append((self.value, timeout))
            if waits.count((self.value, timeout)) == 1:
                raise TimeoutError("still starting")
            return self.value

    base, checkpoint = TokenizerSampler(client._sdk.events), Sampler(client._sdk.events)

    def create(*, model_path=None, base_model=None):
        creations.append((model_path, base_model))
        return Slow(checkpoint if model_path else base)

    monkeypatch.setattr(client._service, "create_sampling_client", create)
    sampler.base_client = None
    component = TinkerTrainingComponent(
        client._model,
        TinkerSettings(state_dir=str(tmp_path / "state")),
        SingleModelClients(client._model, client, sampler),
    )
    try:
        component.warm_sampler(client._model, None)
        component.warm_sampler(client._model, PATH)
        assert sampler.sample(PATH, [10, 11], {"max_tokens": 2}, topk_logprobs=0).tokens == (20, 21)
        assert [e[3].max_tokens for e in client._sdk.events if e[0] == "sample"] == [1, 1, 2]
        assert creations == [(None, client._model), (PATH, None)]
        assert waits == [(base, sampler._timeout_s)] * 2 + [(checkpoint, sampler._timeout_s)] * 2
        assert sampler.pending_base_client is None and not sampler.pending_clients
        assert sampler.base_client is base and sampler.clients[PATH] is checkpoint
    finally:
        component.close()


@pytest.mark.integration
@pytest.mark.parametrize("operation", ["template", "kl"])
def test_training_restarts_failed_base_creation_and_shares_recovery_across_operations(client, monkeypatch, operation):
    error = APIStatusError("service unavailable", status_code=503)
    replacement = TokenizerSampler(client._sdk.events)
    outcomes = iter([TimeoutError("creation timed out"), error, replacement])
    attempts = []

    class Creation(Future):
        def result(self, timeout=None):
            assert timeout == client._config.train_timeout_s
            if isinstance(self.value, Exception):
                raise self.value
            return self.value

    def create(*, base_model):
        attempts.append(base_model)
        return Creation(next(outcomes))

    monkeypatch.setattr(client._service, "create_sampling_client", create)
    client.base_client = None

    def invoke():
        if operation == "template":
            return client.chat_template({}).tokenizer
        return client._base_logprobs([ROW])

    with pytest.raises(TimeoutError, match="creation timed out"):
        invoke()
    assert client.base_client is None
    with pytest.raises(APIStatusError, match="service unavailable") as failed:
        invoke()
    assert failed.value is error and client.base_client is None
    value = invoke()
    if operation == "template":
        assert isinstance(value, TemplateTokenizer)
    else:
        assert value == [[-0.5, -0.7]]
    assert client.base_client is replacement
    assert client._base_logprobs([ROW]) == [[-0.5, -0.7]]
    assert isinstance(client.chat_template({}).tokenizer, TemplateTokenizer)
    assert attempts == [client._model] * 3
