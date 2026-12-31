"""Megatron-Bridge model bridges for the layouts slime actually builds.

Reef exports adapters through Megatron-Bridge's ``AutoBridge``; Bridge picks
the bridge by the HF architecture name and assumes the Megatron model has the
parameter layout of Bridge's own provider for that architecture. Models that
slime builds through ``slime_plugins`` (Qwen3.5's hybrid GatedDeltaNet layout)
use a different layout, so Reef registers its own bridges for them. Registration
is idempotent and must run before ``AutoBridge.from_hf_pretrained``.
"""
