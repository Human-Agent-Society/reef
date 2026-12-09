"""Reefine (beta), the built-in harness method ``reefine``: harness refinement from a user's training requests.

A recipe names it as ``evolution.method: reefine`` with its two settings in ``evolution.method.config``:
``trial_timeout_s``, the limit of each trial, and ``multimodal``, the gateway for images, embeddings, speech and
decisions. The Reefine recipe (``recipes/beta/reefine``) names it and holds Reefine's control: one job per
request, the floor evaluation on the health task, and the activation of a tree that changes an extension.

``algorithm``
    ``ReefineMethod``: a job with a request answers it, a job without one learns one skill from its traces.
``answer``
    The text answer: the served model writes the design and the files, and reviews them. Its prompts are the
    templates in ``prompts/``, and each adapter's facts are in ``harness_facts/``.
``agent``
    The agent answer: a pi session changes the job's ``harness/``, checks and tries the change, and stops.
    ``agent_gateway`` and ``trial`` serve it, and ``multimodal`` relays the provider calls of the harness and its
    trials.
"""

from reef.train.harness_backend.methods.reefine.algorithm import ReefineMethod

__all__ = ["ReefineMethod"]
