"""The optional Tinker SDK boundary; all remote mutations live here."""

from __future__ import annotations

import importlib
import logging
import math
import threading
import time
import uuid
from abc import ABC, abstractmethod
from collections import deque
from collections.abc import Generator, Mapping, Sequence
from dataclasses import replace
from typing import Any

from reef.core.trajectory.rendering import ChatTemplate, TokenizerChatTemplate
from reef.integration.tinker.sampling import POISONED_CLIENT, TinkerSampler, TinkerSDKSampler
from reef.integration.tinker.service import close_service, served_context_windows, tinker_sdk
from reef.train.tinker_backend.checkpoints import FreshStart, TinkerCheckpoint
from reef.train.tinker_backend.objectives.base import MatrixInput, TinkerAlgorithm, TinkerCustomLoss, TokenRow
from reef.train.tinker_backend.settings import TinkerServiceSettings, TinkerSettings

logger = logging.getLogger(__name__)


def combined_step_metrics(steps: Sequence[Mapping[str, float]]) -> dict[str, float]:
    """The metrics of several optimizer steps, combined by Tinker's metric suffixes.

    A ``:sum`` metric is the sum over the steps that report it, ``:max`` the maximum and ``:min`` the minimum.
    A ``:mean`` metric is the mean over those steps, weighted by each step's ``tokens:sum`` when every one of
    them reports a positive count, else unweighted. Any other metric is the last reporting step's value.
    """
    combined: dict[str, float] = {}
    for name in dict.fromkeys(name for step in steps for name in step):
        reporting = [step for step in steps if name in step]
        values = [float(step[name]) for step in reporting]
        if name.endswith(":sum"):
            combined[name] = sum(values)
        elif name.endswith(":max"):
            combined[name] = max(values)
        elif name.endswith(":min"):
            combined[name] = min(values)
        elif name.endswith(":mean"):
            weights = [float(step.get("tokens:sum", 0.0)) for step in reporting]
            if all(weight > 0 for weight in weights):
                combined[name] = sum(v * w for v, w in zip(values, weights, strict=True)) / sum(weights)
            else:
                combined[name] = sum(values) / len(values)
        else:
            combined[name] = values[-1]
    return combined


class TinkerClient(ABC):
    """Remote training operations, also implementable by offline tests.

    Sampling lives in ``reef.integration.tinker.sampling``.
    """

    @abstractmethod
    def initialize(self) -> TinkerCheckpoint:
        """Save the untrained LoRA adapter: the base checkpoint, which changes nothing.

        ``ValueError`` for a client of all the parameters, whose base is the base model itself (``FreshStart``).
        """

    @abstractmethod
    def train(
        self,
        start: TinkerCheckpoint | FreshStart,
        steps: Sequence[Sequence[TokenRow]],
        loss: TinkerAlgorithm,
        learning_rates: Sequence[float],
        *,
        kl_coef: float,
    ) -> tuple[TinkerCheckpoint, Mapping[str, Any]]:
        """Train one optimizer step per entry of ``steps`` from ``start``, step ``i`` at ``learning_rates[i]``.

        A ``TinkerCheckpoint`` start restores its weights and optimizer state; a ``FreshStart`` creates a new
        model of all the parameters of its base model. ``loss`` weighs its KL term by ``kl_coef``. Return the
        checkpoint after the last step and Tinker's metrics of the steps. ``ValueError``: ``steps`` and
        ``learning_rates`` differ in length, ``loss`` refuses ``kl_coef``, or ``start`` is of another model or
        parameterization than the client's.
        """

    def train_slices(
        self,
        start: TinkerCheckpoint | FreshStart,
        slices: Sequence[Sequence[Sequence[TokenRow]]],
        loss: TinkerAlgorithm,
        slice_learning_rates: Sequence[Sequence[float]],
        *,
        kl_coef: float,
    ) -> Generator[tuple[TinkerCheckpoint, Mapping[str, Any]], None, None]:
        """Train consecutive ``save_interval`` slices from ``start``, yielding each slice's checkpoint and metrics.

        The default calls ``train`` once per slice from the previous slice's checkpoint so offline fakes and
        full-parameter clients release resources between slices. ``TinkerSDKClient`` overrides this for LoRA to
        keep one live training session across all slices of one attempt.
        """
        if len(slices) != len(slice_learning_rates):
            raise ValueError("Tinker training needs one learning-rate sequence per slice")
        current = start
        for slice_steps, slice_rates in zip(slices, slice_learning_rates, strict=True):
            checkpoint, metrics = self.train(current, slice_steps, loss, slice_rates, kl_coef=kl_coef)
            current = checkpoint
            yield checkpoint, metrics

    @abstractmethod
    def chat_template(self, template_kwargs: Mapping[str, Any]) -> ChatTemplate:
        """The chat template of the configured base model with ``template_kwargs``, which renders a trajectory
        that carries no tokens (``reef.core.trajectory.rendering``)."""

    def context_window(self) -> int | None:
        """The configured base model's context window in tokens, or None when the client does not know it. Tinker
        refuses an optimizer step with a row whose targets, every token but the first, are longer."""
        return None

    @abstractmethod
    def check_remote(self, checkpoint: TinkerCheckpoint) -> None:
        """Raise ``ValueError`` unless ``checkpoint.state_path`` resolves on the service as a checkpoint of the
        configured model with the configured parameterization: a LoRA of the configured rank, or all parameters.

        An artifact import calls it before it publishes a Tinker manifest that came from outside Reef. Only the
        state path is looked up: the Tinker API describes a saved state (``weights_info``) but no sampler path,
        and Spindle refuses sampler paths there.
        """

    @abstractmethod
    def close(self) -> None: ...


def post_request(
    sdk: Any,
    holder: Any,
    path: str,
    body: Mapping[str, Any],
    response_type: Any,
    *,
    timeout_seconds: float | None = None,
) -> Any:
    """Post ``body`` to the service at ``path`` through the SDK's session ``holder``; return the request's result.
    ``TimeoutError`` after ``timeout_seconds`` (None waits).

    The Tinker SDK has no call for Spindle's full-parameter requests, so they go through the SDK's own connection
    pool and request future, as ``spindle.client.create_full_training_client`` sends them. ``response_type`` is
    the SDK type of the future's result.
    """
    futures = importlib.import_module("tinker.lib.api_future_impl")
    pools = importlib.import_module("tinker.lib.client_connection_pool_type")

    async def send() -> Any:
        started = time.time()
        with holder.aclient(pools.ClientConnectionPoolType.TRAIN) as client:
            future = await client.post(path, body=dict(body), cast_to=sdk.types.UntypedAPIFuture)
        return await futures._APIFuture(
            response_type, holder, future, request_start_time=started, request_type=path.rsplit("/", 1)[-1]
        ).result_async()

    return holder.run_coroutine_threadsafe(send()).result(timeout=timeout_seconds)


def create_full_training_client(sdk: Any, service: Any, base_model: str, *, timeout_seconds: float | None) -> Any:
    """A new training client of all the parameters of ``base_model`` on the Spindle service of ``service``.

    Spindle extends Tinker's ``create_model`` with ``parameterization: {"type": "full"}``, which the Tinker SDK
    cannot send. The model can wait for its engine, so its creation has no time limit, as in the SDK's own calls.
    A model whose description cannot be read within ``timeout_seconds`` is unloaded before the error is raised.
    """
    holder = service.holder
    model_seq_id = holder.get_training_client_id()
    request = sdk.types.CreateModelRequest(
        session_id=holder.get_session_id(), model_seq_id=model_seq_id, base_model=base_model
    )
    body = {**request.model_dump(exclude_none=True, mode="json"), "parameterization": {"type": "full"}}
    response = post_request(sdk, holder, "/api/v1/create_model", body, sdk.types.CreateModelResponse)
    # The SDK's own calls that create a training client read the model's description in the same way.
    training_clients = importlib.import_module("tinker.lib.public_interfaces.training_client")
    try:
        info = holder.run_coroutine_threadsafe(training_clients.fetch_training_info(holder, response.model_id)).result(
            timeout=timeout_seconds
        )
    except BaseException:
        # The caller gets no client, so it cannot unload the model, which holds its engine.
        unload_model(sdk, holder, response.model_id, timeout_seconds=timeout_seconds)
        raise
    return sdk.TrainingClient(holder, model_seq_id=model_seq_id, model_id=response.model_id, info=info)


def unload_model(sdk: Any, holder: Any, model_id: str, *, timeout_seconds: float | None) -> None:
    """Unload the model ``model_id`` from the service, which frees the engine that a full-parameter model holds alone.

    Spindle keeps a model until it is unloaded or, on a deployment, until its session is idle for a while; a
    scoped run never reclaims it, so its next model would wait for the engine. An unload that fails, or that takes
    longer than ``timeout_seconds``, is a warning and no error, so that it changes no job's result.
    """
    request = sdk.types.UnloadModelRequest(model_id=model_id)
    expired = importlib.import_module("tinker.lib.retryable_exception").RetryableException
    try:
        post_request(
            sdk,
            holder,
            "/api/v1/unload_model",
            request.model_dump(mode="json"),
            sdk.types.UnloadModelResponse,
            timeout_seconds=timeout_seconds,
        )
    except (sdk.TinkerError, TimeoutError, ValueError, expired) as exc:
        # The SDK raises ``ValueError`` for each status of the request's result that it does not retry, and
        # ``RetryableException`` for status 410, an expired result. So each status of the service is a warning here.
        logger.warning("could not unload full-parameter model %s: %s", model_id, exc)


class TinkerSDKClient(TinkerClient):
    """The remote training operations through Tinker's SDK, on a LoRA of rank ``lora_rank`` or on all parameters.

    ``lora_rank`` is a positive int for a LoRA, which starts with ``seed``, or ``None`` for all the parameters,
    which only Spindle trains (``create_full_training_client``).
    """

    _sdk: Any
    _model: str
    _config: TinkerServiceSettings
    _api_key: str
    _service: Any
    #: The frozen base model's sampling client, made at the first KL term.
    base_client: Any | None
    #: Guards lazy initialization and poisoned-client eviction of ``base_client``.
    base_client_lock: threading.Lock
    #: The context window of each model that the service serves, read at the first need.
    context_windows: dict[str, int]

    def __init__(
        self,
        base_model: str,
        config: TinkerServiceSettings,
        api_key: str,
        *,
        lora_rank: int | None,
        seed: int | None = None,
    ) -> None:
        self._sdk = tinker_sdk()
        self._model = base_model
        self._config = config
        self._lora_rank = lora_rank
        self._seed = seed
        self._api_key = api_key
        self._service = self._new_service()
        # On a service such as Spindle, a sampling client starts a sampler pool, so the frozen base's client is
        # made at the first KL term. Sampling for requests is the inference runtime's.
        self.base_client = None
        self.base_client_lock = threading.Lock()
        self.context_windows = {}

    def _new_service(self) -> Any:
        # The SDK takes no client-wide timeout: each call is bounded with .result(timeout=train_timeout_s).
        return self._sdk.ServiceClient(
            api_key=self._api_key, project_id=self._config.project_id, base_url=self._config.base_url
        )

    def _save(self, trainer: Any) -> TinkerCheckpoint:
        """Save ``trainer``'s state and its sampler weights durably in parallel."""
        name = f"reef-{uuid.uuid4().hex}"
        # Explicit names create durable snapshots. Ephemeral sampler exports
        # cannot back Reef's versioned artifacts. None disables TTL expiry.
        timeout = self._config.train_timeout_s
        state_future = trainer.save_state(name, ttl_seconds=None)
        sampler_future = trainer.save_weights_for_sampler(name, ttl_seconds=None)
        state = state_future.result(timeout=timeout)
        sampler = sampler_future.result(timeout=timeout)
        return TinkerCheckpoint(self._model, self._lora_rank, state.path, sampler.path, service=self._config.base_url)

    def _new_model(self, service: Any) -> Any:
        """A new training client of the base model: an untrained LoRA, or all the parameters with their own weights."""
        if self._lora_rank is None:
            return create_full_training_client(
                self._sdk, service, self._model, timeout_seconds=self._config.train_timeout_s
            )
        return service.create_lora_training_client(base_model=self._model, rank=self._lora_rank, seed=self._seed)

    def _check_info(self, info: Any, path: str) -> None:
        """Raise ``ValueError`` unless the service's ``weights_info`` of ``path`` is of the configured model and parameterization."""
        lora = self._lora_rank is not None
        if info.base_model != self._model or info.is_lora is not lora or (lora and info.lora_rank != self._lora_rank):
            expected = f"rank {self._lora_rank} LoRA" if lora else "full-parameter checkpoint"
            raise ValueError(f"the Tinker path {path} is no {expected} of {self._model}")

    def initialize(self) -> TinkerCheckpoint:
        if self._lora_rank is None:
            raise ValueError("a full-parameter client starts from the base model itself; it saves no base checkpoint")
        service = self._new_service()
        status = "errored"
        try:
            trainer = self._new_model(service)
            checkpoint = self._save(trainer)
            status = "success"
            return checkpoint
        finally:
            close_service(self._sdk, service, status, timeout_s=self._config.train_timeout_s)

    def _open_trainer(self, service: Any, start: TinkerCheckpoint | FreshStart) -> Any:
        # Every attempt owns a new model, restored WITH optimizer state.
        # An uncertain remote result can never mutate the incumbent model.
        if isinstance(start, FreshStart):
            if start.base_model != self._model:
                raise ValueError(f"a fresh start of {start.base_model} is no start of {self._model}")
            return self._new_model(service)
        info = (
            service.create_rest_client()
            .get_weights_info_by_tinker_path(start.state_path)
            .result(timeout=self._config.train_timeout_s)
        )
        self._check_info(info, start.state_path)
        return service.create_training_client_from_state_with_optimizer(start.state_path)

    def datum(self, row: TokenRow, inputs: Mapping[str, list[Any] | MatrixInput]) -> object:
        """The SDK ``Datum`` of ``row``: the model reads its tokens but the last, and the loss reads ``inputs``."""
        return self._sdk.Datum(
            model_input=self._sdk.ModelInput.from_ints(list(row.tokens[:-1])),
            loss_fn_inputs={
                key: (
                    self._sdk.TensorData(
                        data=[number for row_values in item.rows for number in row_values],
                        dtype=item.dtype,
                        shape=[len(item.rows), len(item.rows[0])],
                    )
                    if isinstance(item, MatrixInput)
                    else item
                )
                for key, item in inputs.items()
            },
        )

    def run_steps(
        self,
        trainer: Any,
        steps: Sequence[Sequence[TokenRow]],
        loss: TinkerAlgorithm,
        learning_rates: Sequence[float],
        *,
        kl_coef: float,
    ) -> list[Mapping[str, float]]:
        """Train one optimizer step per entry of ``steps``, in order, and return each step's metrics in that order.

        A rollout log probability that ``loss`` reads and a row lacks comes from the weights before the first step.
        The next step is built and submitted while a step runs, so that the service does not wait for Reef between
        two steps. Tinker and Spindle run the requests of one trainer in the order of their submission, so each step
        trains the weights of the step before it. A step of a ``TinkerCustomLoss`` ends before the next one starts.
        No request is in flight at the return. The error of a failed step is raised after at most one later step is
        submitted.
        """
        if loss.uses_rollout_log_probs:
            steps = self.with_start_logprobs(trainer, steps)
        step_metrics: list[Mapping[str, float]] = []
        # The forward_backward and optim_step futures of each step whose results are not read yet, oldest first.
        in_flight: deque[tuple[Any, Any]] = deque()
        timeout = self._config.train_timeout_s
        for step, (rows, learning_rate) in enumerate(zip(steps, learning_rates, strict=True), start=1):
            base = self._base_logprobs(rows) if loss.needs_base_logprobs and kl_coef else []
            inputs = loss.inputs(rows, base, kl_coef=kl_coef)
            if len(inputs) != len(rows):
                raise ValueError("Tinker loss adapter must return one input per training row")
            data = [self.datum(row, value) for row, value in zip(rows, inputs, strict=True)]
            adam_params = self._sdk.AdamParams(learning_rate=learning_rate)
            if isinstance(loss, TinkerCustomLoss):
                # Tinker returns logprobs; the family computes the loss here and Tinker runs backward.
                result = trainer.forward_backward_custom(data, loss.loss).result(timeout=timeout)
                step_metrics.append(result.metrics)
                trainer.optim_step(adam_params).result(timeout=timeout)
            else:
                # Pipeline forward_backward and optim_step so both can execute in one server clock cycle.
                fb_future = trainer.forward_backward(
                    data, loss_fn=loss.loss_fn, loss_fn_config=dict(loss.loss_fn_config) or None
                )
                in_flight.append((fb_future, trainer.optim_step(adam_params)))
                # One step stays in flight while the next one is built. The last step leaves none.
                while len(in_flight) > (1 if step < len(steps) else 0):
                    fb_future, opt_future = in_flight.popleft()
                    result = fb_future.result(timeout=timeout)
                    opt_future.result(timeout=timeout)
                    step_metrics.append(result.metrics)
        return step_metrics

    def _release_trainer(self, service: Any, trainer: Any | None, status: str) -> None:
        try:
            if trainer is not None and self._lora_rank is None:
                # The SDK gives a restored model as a future. Its attributes raise the error of a failed load.
                unload_model(self._sdk, trainer.holder, trainer.model_id, timeout_seconds=self._config.train_timeout_s)
        finally:
            close_service(self._sdk, service, status, timeout_s=self._config.train_timeout_s)

    def train(
        self,
        start: TinkerCheckpoint | FreshStart,
        steps: Sequence[Sequence[TokenRow]],
        loss: TinkerAlgorithm,
        learning_rates: Sequence[float],
        *,
        kl_coef: float,
    ) -> tuple[TinkerCheckpoint, Mapping[str, Any]]:
        if len(learning_rates) != len(steps):
            raise ValueError("Tinker training needs one learning rate per optimizer step")
        loss.check_kl_coef(kl_coef)
        service = self._new_service()
        status = "errored"
        trainer = None
        try:
            trainer = self._open_trainer(service, start)
            step_metrics = self.run_steps(trainer, steps, loss, learning_rates, kl_coef=kl_coef)
            result_checkpoint = self._save(trainer)
            status = "success"
            return result_checkpoint, combined_step_metrics(step_metrics)
        finally:
            self._release_trainer(service, trainer, status)

    def train_slices(
        self,
        start: TinkerCheckpoint | FreshStart,
        slices: Sequence[Sequence[Sequence[TokenRow]]],
        loss: TinkerAlgorithm,
        slice_learning_rates: Sequence[Sequence[float]],
        *,
        kl_coef: float,
    ) -> Generator[tuple[TinkerCheckpoint, Mapping[str, Any]], None, None]:
        if len(slices) != len(slice_learning_rates):
            raise ValueError("Tinker training needs one learning-rate sequence per slice")
        for slice_steps, slice_rates in zip(slices, slice_learning_rates, strict=True):
            if len(slice_rates) != len(slice_steps):
                raise ValueError("Tinker training needs one learning rate per optimizer step")
        loss.check_kl_coef(kl_coef)
        # Keep full-parameter Spindle unloading between slices; only LoRA reuses one live training client.
        if self._lora_rank is None or len(slices) <= 1:
            yield from super().train_slices(start, slices, loss, slice_learning_rates, kl_coef=kl_coef)
            return
        service = self._new_service()
        status = "errored"
        trainer = None
        last_index = len(slices) - 1
        try:
            trainer = self._open_trainer(service, start)
            for index, (slice_steps, slice_rates) in enumerate(zip(slices, slice_learning_rates, strict=True)):
                # A slice's missing log probabilities come from the weights at the slice's start, as a separate
                # ``train`` of the slice reads them, and as a recovery that resumes at that slice reads them. Scoring
                # every slice at the job's start would give a slice other inputs after a restart.
                step_metrics = self.run_steps(trainer, slice_steps, loss, slice_rates, kl_coef=kl_coef)
                checkpoint = self._save(trainer)
                if index == last_index:
                    status = "success"
                yield checkpoint, combined_step_metrics(step_metrics)
        finally:
            self._release_trainer(service, trainer, status)

    def with_start_logprobs(self, trainer: Any, steps: Sequence[Sequence[TokenRow]]) -> list[tuple[TokenRow, ...]]:
        """``steps`` with the log probabilities of each row that has none, from ``trainer``'s weights before the first
        step: the old-policy log probabilities of the job's start, as serving returns none."""
        pending: list[tuple[list[TokenRow], Any]] = []
        for rows in steps:
            missing = [row for row in rows if not row.logprobs]
            if missing:
                data = [
                    self.datum(row, {"target_tokens": list(row.tokens[1:]), "weights": [1.0] * (len(row.tokens) - 1)})
                    for row in missing
                ]
                pending.append((missing, trainer.forward(data, loss_fn="cross_entropy")))
        computed: dict[int, tuple[float, ...]] = {}
        timeout = self._config.train_timeout_s
        for missing, future in pending:
            output = future.result(timeout=timeout)
            for row, values in zip(missing, output.loss_fn_outputs, strict=True):
                logprobs = [float(value) for value in values["logprobs"].data][-len(row.mask) :]
                if len(logprobs) != len(row.mask) or not all(math.isfinite(value) for value in logprobs):
                    raise ValueError("Tinker log probabilities must be finite for every response token")
                computed[id(row)] = tuple(logprobs)
        return [
            tuple(replace(row, logprobs=computed[id(row)]) if id(row) in computed else row for row in rows)
            for rows in steps
        ]

    def context_window(self) -> int | None:
        if not self.context_windows:
            self.context_windows = served_context_windows(self._service)
        return self.context_windows.get(self._model)

    def get_base_client(self):
        """The frozen base model's sampling client, created once under ``base_client_lock``."""
        client = self.base_client
        if client is None:
            with self.base_client_lock:
                client = self.base_client
                if client is None:
                    client = self._service.create_sampling_client(base_model=self._model).result(
                        timeout=self._config.train_timeout_s
                    )
                    self.base_client = client
        return client

    def forget_base_client(self, client: object) -> None:
        """Clear ``base_client`` when it is still ``client`` so a concurrent replacement is kept."""
        with self.base_client_lock:
            if self.base_client is client:
                self.base_client = None

    def chat_template(self, template_kwargs: Mapping[str, Any]) -> ChatTemplate:
        return TokenizerChatTemplate(self.get_base_client().get_tokenizer(), template_kwargs)

    def _base_logprobs(self, rows: Sequence[TokenRow]) -> list[list[float]]:
        timeout = self._config.train_timeout_s
        for attempt in range(2):
            base_client = self.get_base_client()
            try:
                futures = [
                    base_client.compute_logprobs(self._sdk.ModelInput.from_ints(list(row.tokens))) for row in rows
                ]
                values_by_row = [future.result(timeout=timeout) for future in futures]
                break
            except self._sdk.BadRequestError as exc:
                if POISONED_CLIENT in str(exc) and attempt == 0:
                    # Tinker refuses every later call on a client that it poisoned, such as one left idle too long.
                    self.forget_base_client(base_client)
                    continue
                raise
        result = []
        for row, values in zip(rows, values_by_row, strict=True):
            if len(values) != len(row.tokens):
                raise ValueError("Tinker base log probabilities do not align with the captured tokens")
            response = values[-len(row.mask) :]
            if any(value is None or not math.isfinite(value) for value in response):
                raise ValueError("Tinker base log probabilities must be finite for every response token")
            result.append([float(value) for value in response])
        return result

    def check_remote(self, checkpoint: TinkerCheckpoint) -> None:
        path = checkpoint.state_path
        rest = self._service.create_rest_client()
        try:
            info = rest.get_weights_info_by_tinker_path(path).result(timeout=self._config.train_timeout_s)
        except self._sdk.NotFoundError as exc:
            raise ValueError(f"the Tinker path {path} does not resolve on the configured service") from exc
        except self._sdk.BadRequestError as exc:
            raise ValueError(f"the configured service refuses the Tinker path {path}: {exc}") from exc
        self._check_info(info, path)

    def close(self) -> None:
        close_service(self._sdk, self._service, "success", timeout_s=self._config.train_timeout_s)


class TinkerModelClients(ABC):
    """The training client and the sampler of each base model that one Tinker component trains.

    ``client(model)`` is the ``TinkerClient`` of the base model ``model``, and ``sampler(model)`` its sampler, or
    None when the component has no sampler; each is the same object at each call for one model until ``close``. Both
    raise ``ValueError`` for a model that the clients do not train. ``samples`` is whether ``sampler`` gives
    samplers. ``close`` closes each client and sampler that the calls made.

    Purpose: a Tinker job component (``reef.train.tinker_backend.component``) trains and samples each job's model
    through it.
    """

    @abstractmethod
    def client(self, model: str) -> TinkerClient:
        """The training client of ``model``; ``ValueError`` for a model that these clients do not train."""

    @abstractmethod
    def sampler(self, model: str) -> TinkerSampler | None:
        """The sampler of ``model``, or None without samplers; ``ValueError`` for a model that these clients do not
        train."""

    @property
    @abstractmethod
    def samples(self) -> bool:
        """Whether ``sampler`` gives samplers."""

    @abstractmethod
    def close(self) -> None: ...


class SingleModelClients(TinkerModelClients):
    """The clients of one base model: ``training`` and ``sampling`` serve ``model`` alone.

    Values: ``model`` is non-empty. ``training`` is its ``TinkerClient``. ``sampling`` is its sampler, or None.
    ``client`` and ``sampler`` raise ``ValueError`` for another model.

    Purpose: Spindle's component, whose deployment trains the one model of its engine, and tests hold one.
    """

    def __init__(self, model: str, training: TinkerClient, sampling: TinkerSampler | None = None) -> None:
        if not isinstance(model, str) or not model:
            raise ValueError("the clients of one model name the model")
        self.model = model
        self.training = training
        self.sampling = sampling

    def check(self, model: str) -> None:
        """Raise ``ValueError`` unless ``model`` is the clients' model."""
        if model != self.model:
            raise ValueError(f"this component trains the model {self.model!r} only, not {model!r}")

    def client(self, model: str) -> TinkerClient:
        self.check(model)
        return self.training

    def sampler(self, model: str) -> TinkerSampler | None:
        self.check(model)
        return self.sampling

    @property
    def samples(self) -> bool:
        return self.sampling is not None

    def close(self) -> None:
        try:
            self.training.close()
        finally:
            if self.sampling is not None:
                self.sampling.close()


class TinkerSDKModelClients(TinkerModelClients):
    """A ``TinkerSDKClient`` and a ``TinkerSDKSampler`` of each base model, made at its first use, with the
    deployment's settings and key.

    Values: ``settings`` are the Tinker settings, ``api_key`` their key. Each training client trains a LoRA of
    ``settings.lora_rank`` with ``settings.seed``. ``clients`` maps each model that a call named to its pair, under
    ``lock``.
    """

    def __init__(self, settings: TinkerSettings, api_key: str) -> None:
        self.settings = settings
        self.api_key = api_key
        self.clients: dict[str, tuple[TinkerClient, TinkerSampler]] = {}
        self.lock = threading.Lock()

    def pair(self, model: str) -> tuple[TinkerClient, TinkerSampler]:
        """The training client and the sampler of ``model``, made at the first call for it."""
        with self.lock:
            if model not in self.clients:
                settings = self.settings
                training = TinkerSDKClient(
                    model, settings, self.api_key, lora_rank=settings.lora_rank, seed=settings.seed
                )
                try:
                    # The sampler of the component's own rollouts, for task jobs.
                    sampling = TinkerSDKSampler(
                        model,
                        api_key=self.api_key,
                        project_id=settings.project_id,
                        base_url=settings.base_url,
                        timeout_s=settings.inference_timeout_s,
                    )
                except BaseException:
                    training.close()
                    raise
                self.clients[model] = (training, sampling)
            return self.clients[model]

    def client(self, model: str) -> TinkerClient:
        return self.pair(model)[0]

    def sampler(self, model: str) -> TinkerSampler | None:
        return self.pair(model)[1]

    @property
    def samples(self) -> bool:
        return True

    def close(self) -> None:
        with self.lock:
            pairs, self.clients = list(self.clients.values()), {}
        for training, sampling in pairs:
            try:
                training.close()
            finally:
                sampling.close()
