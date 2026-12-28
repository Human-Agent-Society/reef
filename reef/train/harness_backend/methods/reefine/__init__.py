"""Reefine (beta), the built-in harness method ``reefine``: harness refinement from a user's training requests.

A training request names it as ``parameters.objective: reefine`` with its one setting in
``parameters.algorithm_options``: ``trial_timeout_s``, the limit of each trial. The deployment sets the agent and the
gateway for images, embeddings, speech and decisions (``harness.agent``, ``harness.multimodal``). The Reefine recipe
(``recipes/beta/reefine``) files these requests and holds what follows a job: the health task, and the wait of a tree
that changes an extension for a person.

``algorithm``
    ``ReefineMethod``: a job with a request answers it, a job without one learns one skill from its traces.
``answer``
    The text answer: the served model writes the design and the files, and reviews them. Its prompts are the
    templates in ``prompts/``, and each adapter's facts are in ``harness_facts/``.
``agent``
    The agent answer: a pi session changes the job's ``harness/``, checks and tries the change, and stops.
    ``agent_gateway`` and ``trial`` serve it; the gateway relays the provider calls of the harness and its trials.
"""
