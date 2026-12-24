"""Serializable SGLang deployment configuration with no training-runtime types."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Any, ClassVar

from reef.execution.executor.base import Executor
from reef.inference.engines.control import EngineDescription, EngineSettings
from reef.inference.engines.sglang.lora_schema import adapter_scoped_prefix_cache_supported
from reef.inference.engines.sglang.option_types import coerce_option_values, validate_router_options, validate_server_options
from reef.inference.engines.sglang.plugin import REEF_SGLANG_PLUGIN_ENV

#: The name of Reef's SGLang plugin entry point, which ``SGLANG_PLUGINS`` always lists.
SGLANG_PLUGIN_NAME = "reef"


@dataclass(frozen=True)
class SGLangSettings(EngineSettings):
    """One model served by identical single-node SGLang engines on the reserved inference GPUs.

    Values: the three GPU counts are positive, ``num_gpus`` is a multiple of
    ``gpus_per_engine``, and ``gpus_per_engine`` is at most ``gpus_per_node``.
    ``options`` holds SGLang ``ServerArgs`` fields by their underscore names;
    construction sets ``incremental_streaming_output`` to true and gives
    ``disable_radix_cache`` a value. ``router_port`` is the port the router
    binds, or ``None`` for a probed one. ``pause_mode`` is ``in_place`` or
    ``retract``. Both timeouts are positive seconds.
    Purpose: the serving assembly writes the value (``serving_engine_config``);
    the engine group, the engines and the worker read it.
    """

    engine: ClassVar[EngineDescription] = EngineDescription(
        name="SGLang",
        serving_worker="reef.inference.engines.sglang.worker:SGLangWorker",
        unload_result_optional=True,
    )

    model_path: str
    num_gpus: int
    gpus_per_engine: int
    gpus_per_node: int
    options: dict[str, Any] = field(default_factory=dict)
    router_port: int | None = None
    router_options: dict[str, Any] = field(default_factory=dict)
    env_vars: dict[str, str] = field(default_factory=dict)
    pause_mode: str = "in_place"
    request_timeout: float = 600
    startup_timeout: float = 14400
    executor: str | type[Executor] = "reef.inference.engines.control:EngineExecutor"
    executor_options: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.pause_mode not in {"in_place", "retract"}:
            raise ValueError(f"unknown SGLang pause mode: {self.pause_mode}")
        options = {key.replace("-", "_"): value for key, value in self.options.items()}
        # The guards below read two booleans by identity. A quoted value
        # ("true"/"false") reaches them as a string and would be rejected
        # before the validation pass can convert it, so convert these two
        # first and keep the converted values in ``self.options``.
        boolean_keys = {
            key: bool
            for key in ("incremental_streaming_output", "disable_radix_cache")
            if key in options
        }
        options = {
            **options,
            **coerce_option_values(
                {key: options[key] for key in boolean_keys},
                boolean_keys,
                source="SGLang engine options",
            ),
        }
        if options.get("incremental_streaming_output", True) is not True:
            raise ValueError("Reef SGLang inference requires incremental_streaming_output=true")
        options["incremental_streaming_output"] = True
        if "disable_radix_cache" not in options:
            options["disable_radix_cache"] = not self._prefix_sharing_is_safe(options)
        self._require_safe_prefix_sharing(options)
        object.__setattr__(self, "options", options)
        if isinstance(self.router_port, str):
            try:
                object.__setattr__(self, "router_port", int(self.router_port, 10))
            except ValueError:
                raise ValueError(
                    f"SGLang router_port must be an integer, and {self.router_port!r} is not one"
                ) from None
        if min(self.num_gpus, self.gpus_per_engine, self.gpus_per_node) <= 0:
            raise ValueError("SGLang GPU capacities must be positive")
        if self.num_gpus % self.gpus_per_engine:
            raise ValueError("SGLang inference requires a whole number of engines")
        if self.gpus_per_engine > self.gpus_per_node:
            raise ValueError("an SGLang engine must fit on one node")
        if self.request_timeout <= 0 or self.startup_timeout <= 0:
            raise ValueError("SGLang timeouts must be positive")
        # Validate both mappings while configuration loads, before allocation or
        # router startup: an unquoted-key typo is reported here instead of after
        # the router has started (review). A machine without the SGLang runtime
        # installed skips this; startup validates again.
        # ``tp-size``/``pp-size`` may be null as a placeholder; the engine
        # computes them from the GPU count. They are not validated as ints.
        validate_server_options(
            {key: value for key, value in self.options.items() if not (key in {"tp_size", "pp_size"} and value is None)}
        )
        validate_router_options(self.router_options)

    def _prefix_sharing_is_safe(self, options: dict[str, Any]) -> bool:
        """Whether no radix-cache entry can outlive the weights that built it.

        An entry carries no runtime-load-ID identity. Only a ``retract`` pause
        releases every in-flight request's KV, which lets the pause clear the
        cache before a publication; an ``in_place`` pause keeps both. Under
        LoRA, SGLang must also key entries by adapter, because one engine holds
        several scenarios' adapters and the same prefix has different KV under each.
        """
        if self.pause_mode != "retract":
            return False
        return not options.get("enable_lora") or adapter_scoped_prefix_cache_supported()

    def _require_safe_prefix_sharing(self, options: dict[str, Any]) -> None:
        disabled = options["disable_radix_cache"]
        if disabled is True:
            return
        if disabled is not False:
            raise ValueError(f"disable_radix_cache must be a boolean, not {disabled!r}")
        if self.pause_mode != "retract":
            raise ValueError("Reef SGLang inference requires disable_radix_cache=true unless publication retracts")
        if not self._prefix_sharing_is_safe(options):
            raise ValueError(
                "Reef LoRA serving requires disable_radix_cache=true: "
                "the loaded SGLang does not key prefix-cache entries by adapter"
            )

    @property
    def engine_count(self) -> int:
        return self.num_gpus // self.gpus_per_engine

    def engine_environment(self) -> dict[str, str]:
        """Return Reef's SGLang defaults, then ``env_vars``, then the plugin variables that Reef always sets."""
        configured = self.env_vars.get("SGLANG_PLUGINS", os.environ.get("SGLANG_PLUGINS", ""))
        plugins = [name.strip() for name in configured.split(",") if name.strip()]
        return {
            "RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES": "1",
            "RAY_EXPERIMENTAL_NOSET_ROCR_VISIBLE_DEVICES": "1",
            "RAY_EXPERIMENTAL_NOSET_HIP_VISIBLE_DEVICES": "1",
            "RAY_USE_UVLOOP": "0",
            "SGLANG_JIT_DEEPGEMM_PRECOMPILE": "false",
            "SGLANG_JIT_DEEPGEMM_FAST_WARMUP": "true",
            "SGLANG_DISABLE_TP_MEMORY_INBALANCE_CHECK": "true",
            "SGLANG_MEMORY_SAVER_CUDA_GRAPH": "true",
            "SGLANG_BATCH_INVARIANT_OPS_ENABLE_MM_FALLBACK_VARIANT": "true",
            "SGLANG_ENABLE_HEALTH_ENDPOINT_GENERATION": "false",
            "SGLANG_ENABLE_STRICT_MEM_CHECK_DURING_IDLE": "false",
            **self.env_vars,
            REEF_SGLANG_PLUGIN_ENV: "1",
            "SGLANG_PLUGINS": ",".join(dict.fromkeys((*plugins, SGLANG_PLUGIN_NAME))),
        }
