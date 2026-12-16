"""Reef's vLLM general plugin. An explicit ``VLLM_PLUGINS`` list must include ``reef`` to run it."""

from __future__ import annotations

import os

from reef.inference.engines.cpu_model_cache import CPU_MODEL_CACHE_HOOK_ENV, cpu_cached_weight_iterator


def install_vllm_plugin() -> None:
    """Wrap the safetensors readers only in servers that Reef starts."""
    if os.environ.get(CPU_MODEL_CACHE_HOOK_ENV) != "1":
        return
    from reef.artifact.cpu_model_cache import cpu_model_cache_enabled, log_bypass

    if not cpu_model_cache_enabled():
        return
    try:
        from vllm.model_executor.model_loader import default_loader as loader

        if "_reef_cpu_model_cache" in vars(loader):
            return
        loader.safetensors_weights_iterator = cpu_cached_weight_iterator(
            loader.safetensors_weights_iterator, backend="vllm"
        )
        loader._reef_cpu_model_cache = True
        loader.multi_thread_safetensors_weights_iterator = cpu_cached_weight_iterator(
            loader.multi_thread_safetensors_weights_iterator, backend="vllm"
        )
    except (ImportError, AttributeError) as error:
        # Older engines may lack the loader module or its threaded reader.
        log_bypass("vllm", error)
