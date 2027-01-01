"""Native inference engine, adapter residency, and engine-client contracts.

An inference integration implements ``InferenceBackend`` for loading weight files into its engines,
``InferenceEngine`` for each engine, and ``AdapterEngine`` for adapter residency operations.
``EngineClients`` and ``FixedEngineClients`` supply request handlers for ``ServedArtifact`` entries.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence

from reef.core.serving import ServedArtifact
from reef.core.weight_layout import WeightFiles
from reef.inference.contracts import InferenceHandler
from reef.protocol.base import ReefError


class EngineClients(ABC):
    """The handlers that reach the engines that ``served_models`` names.

    Purpose: an inference replica asks for the handler of each ``ServedArtifact`` it serves; the deployment's
    engine configuration, or the engines that an inference process runs, decide which one it is.
    """

    @abstractmethod
    def handler(self, served: ServedArtifact) -> InferenceHandler:
        """The handler that calls the engine at ``served.url``; ``LookupError`` when no engine answers there."""

    @property
    def converts_calls(self) -> bool:
        """Whether Reef converts calls in some dialect for these engines (``InferenceRuntime.client_apis``), so that the
        inference service loads the converter when it starts. The default is False: the first converted call loads it.
        """
        return False


class FixedEngineClients(EngineClients):
    """One handler for every ``ServedArtifact``: an embedding application's own handler.

    Values: ``fixed`` is that handler. Purpose: ``build_app`` gives it to the inference routes when the caller
    passes an ``inference_handler``.
    """

    def __init__(self, fixed: InferenceHandler) -> None:
        self.fixed = fixed

    def handler(self, served: ServedArtifact) -> InferenceHandler:
        return self.fixed


class StagedWeightLoad(ABC):
    """One full-weight load whose files may already be at the engines' host, before the engines pause.

    Values: a staged load is open until ``load`` or ``discard`` ends it. ``load`` runs at most once, on an open staged
    load. Purpose: ``InferenceBackend.stage_weight_files`` makes one, and ``FullWeightServingRuntime`` ends it.
    """

    @abstractmethod
    def load(self) -> None:
        """Load the files into every paused engine, as ``InferenceBackend.load_weight_files`` does."""

    @abstractmethod
    def discard(self) -> None:
        """Drop the files that were sent and change no engine; after ``load`` or another ``discard``, do nothing."""


class InferenceBackend(ABC):
    """Receiver operations with acknowledged completion and no commit policy.

    The serving runtimes of ``reef.inference.serving`` call these operations on
    one engine group. The engines start paused, serving the base model, and
    serve requests after ``resume``. Each operation returns once every engine
    has done it, and raises when one has not.
    """

    def load_weight_files(self, files: WeightFiles, *, adapter_name: str | None, runtime_load_id: str | None) -> None:
        """Load ``files`` into every engine and return once they serve them.

        An ``"adapter"`` layout is loaded under ``adapter_name``, which is then
        given; a ``"full"`` layout replaces the served weights, and
        ``adapter_name`` is None. When ``runtime_load_id`` is given, every
        engine reports it afterwards. A receiver that loads no files keeps the
        default, which refuses.
        A repeated runtime load ID does not skip loading: recovery can restore the files after a partial mutation
        that left the old ID on the engine. Successful return acknowledges the load, not an inspection of weights.
        """
        raise ReefError(f"{type(self).__name__} does not load weight files")

    def stage_weight_files(self, files: WeightFiles, *, runtime_load_id: str) -> StagedWeightLoad:
        """Do the part of a full-weight load of ``files`` that needs no pause, and return the rest of the load.

        The engines can generate during this call, and it changes none of them. The default does nothing before the
        pause: the returned load calls ``load_weight_files``. A receiver that copies the files to another host sends
        them here.
        """
        return UnstagedWeightLoad(self, files, runtime_load_id)

    def can_load_adapters_while_serving(self) -> bool:
        """Whether ``load_weight_files`` can load an adapter under a new name, and ``unload_adapter`` can remove one,
        while the engines generate. False also when the engines need ``recover`` first.

        Such a load changes no other adapter and not the base model, and no request can name the adapter before every
        engine holds it. An unload waits only for the requests that use its adapter. The default is False: the caller
        then pauses the engines before a load.
        """
        return False

    def binding_uncertain(self) -> bool:
        """Whether the receiver quarantined its bindings and refuses further loads until the engines are replaced.

        The default is False for backends that do not quarantine on an adapter-load refusal.
        """
        return False

    @abstractmethod
    def initialize_version(self, runtime_load_id: str) -> None:
        """Make every engine report ``runtime_load_id`` for the weights it serves now; generation stays paused."""

    @abstractmethod
    def inference_url(self) -> str:
        """The non-empty base URL that inference requests for these engines go to."""

    @abstractmethod
    def runtime_load_ids(self) -> Sequence[str]:
        """The runtime load ID that each live engine reports, one per engine."""

    @abstractmethod
    def pause(self) -> None:
        """Stop every engine from scheduling generation, so that a weight load can follow.

        Repeated pauses are idempotent; one successful resume releases them.
        """

    @abstractmethod
    def resume(self) -> None:
        """Let every engine schedule generation again."""

    @abstractmethod
    def recover(self) -> int:
        """Replace the engines that died, keep the live ones, and return the number of engine slots refilled.

        A paused group stays paused. A replacement engine serves the base
        model and holds no adapter.
        """

    @abstractmethod
    def abort(self) -> None:
        """Retire the owned engines, which ``recover`` then replaces, such as to restart them all; borrowed engines stay."""

    @abstractmethod
    def unload_adapter(self, name: str) -> None:
        """Remove the adapter ``name`` from every engine; raise when an engine may still hold it."""


class UnstagedWeightLoad(StagedWeightLoad):
    """A full-weight load with no work before the pause.

    Values: ``load`` calls ``backend.load_weight_files`` with ``files``, of the ``"full"`` layout, and
    ``runtime_load_id``. Purpose: ``InferenceBackend.stage_weight_files`` returns it for engines that read the files
    where they are.
    """

    def __init__(self, backend: InferenceBackend, files: WeightFiles, runtime_load_id: str) -> None:
        self.backend = backend
        self.files = files
        self.runtime_load_id = runtime_load_id

    def load(self) -> None:
        self.backend.load_weight_files(self.files, adapter_name=None, runtime_load_id=self.runtime_load_id)

    def discard(self) -> None:
        return


class AdapterEngine(ABC):
    """Engine-side adapter operations the residency manager drives.

    ``load_adapter`` must return only once the engine can serve requests that
    name ``name``; raising means the adapter never became resident.
    ``files`` is the adapter's PEFT directory.
    ``unload_adapter`` raising means the slot may still be occupied.
    """

    @abstractmethod
    def load_adapter(self, name: str, files: WeightFiles) -> None: ...

    @abstractmethod
    def unload_adapter(self, name: str) -> None: ...


class InferenceEngine(ABC):
    """One inference engine as its control actor, backend and weight updaters see it.

    Each native integration implements this on the object its Ray engine actor
    is built from (``ReefSGLangEngine``, ``ReefVLLMEngine``). The methods are
    the vocabulary those callers already use by name; engine launch and the
    engine's own transports stay on the implementation. Results that only
    report the engine's answer are returned as ``object``.
    """

    @abstractmethod
    def get_url(self) -> str: ...

    @abstractmethod
    def check_health(self) -> None:
        """Raise when the engine's server process is not running."""

    @abstractmethod
    def shutdown(self) -> None: ...

    @abstractmethod
    def get_runtime_load_id(self) -> str: ...

    @abstractmethod
    def set_runtime_load_id(self, runtime_load_id: str) -> object: ...

    @abstractmethod
    def pause_generation(self, mode: str) -> object:
        """Stop scheduling; ``in_place`` keeps in-flight requests' KV, ``retract`` frees it and resets the cache."""

    @abstractmethod
    def continue_generation(self) -> object: ...

    @abstractmethod
    def flush_cache(self) -> None:
        """Reset the shared prefix cache; raise when requests still hold KV."""

    @abstractmethod
    def update_weights_from_disk(self, model_path: str, *, runtime_load_id: str | None = None) -> object:
        """Load the weights under ``model_path`` and, when given, serve them as ``runtime_load_id``."""

    @abstractmethod
    def load_lora_adapter_from_disk(self, lora_name: str, lora_path: str) -> object:
        """Load a PEFT adapter directory the engine's host can read, under ``lora_name``."""

    @abstractmethod
    def unload_lora_adapter(self, lora_name: str) -> object: ...
