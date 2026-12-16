"""The safetensors reader shared by Reef's SGLang and vLLM plugins.

Both engines pass the files as the first argument and iterate over (name, tensor) pairs.
The plugins wrap only the default loader's ordinary and threaded readers in engines that Reef starts.
The engines import the plugins in every process, so this module imports the cache only when a function needs it.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping
from functools import wraps
from pathlib import Path
from typing import Any

#: Only engine child processes get this marker. Other users of the installed plugins keep their native loaders.
CPU_MODEL_CACHE_HOOK_ENV = "REEF_CPU_MODEL_CACHE_HOOK"

WeightReader = Callable[..., Iterator[tuple[str, Any]]]


def cpu_cached_weight_iterator(read: WeightReader, *, backend: str) -> WeightReader:
    """Keep the cache lease through the last tensor, including reads on the engine's loader threads.

    Pass the original list to the engine if any file is outside the snapshot or missing from the cache.
    """
    from reef.artifact.cpu_model_cache import WEIGHT_SUFFIX, cpu_cached_model_weights

    @wraps(read)
    def weights(hf_weights_files: list[str], *args: Any, **kwargs: Any) -> Iterator[tuple[str, Any]]:
        paths = [Path(file) for file in hf_weights_files]
        if not paths or any(path.parent != paths[0].parent or path.suffix != WEIGHT_SUFFIX for path in paths):
            yield from read(hf_weights_files, *args, **kwargs)
            return
        source = paths[0].parent
        with cpu_cached_model_weights(source, backend=backend) as directory:
            files = hf_weights_files
            if directory != source and all((directory / path.name).is_file() for path in paths):
                # Keep the loader's selection and order of the files, also on a reload.
                files = [str(directory / path.name) for path in paths]
            yield from read(files, *args, **kwargs)

    return weights


def cache_switch_environment(*environments: Mapping[str, str]) -> dict[str, str]:
    """Forward an explicit cache switch to a worker. Any opt-out wins across the hosts that configure it."""
    from reef.artifact.cpu_model_cache import CPU_MODEL_CACHE_ENV, cache_switched_on

    if not any(CPU_MODEL_CACHE_ENV in environment for environment in environments):
        return {}
    enabled = all(cache_switched_on(environment) for environment in environments)
    return {CPU_MODEL_CACHE_ENV: "1" if enabled else "0"}
