"""vLLM inference capture behind Reef's inference contracts.

This package holds the vLLM implementations of the contracts SGLang already
implements under :mod:`reef.inference.engines.sglang`: request capture, and engine
launch and control over vLLM's own HTTP routes. It imports vLLM only to build a
tool-call parser, and never a training backend. It streams incremental token
deltas from ``/inference/v1/generate`` and records the completed sample once
the stream finishes.
"""
