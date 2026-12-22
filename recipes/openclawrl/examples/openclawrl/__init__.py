"""OpenClaw-RL example: the harness side of the cookbook recipe.

The method itself (next-state binary reward, arXiv:2603.10165) lives
entirely in the reef package — the ``openclawrl`` recipe's samples class
correlates sessions from recorded traffic, and the samples service judges
each turn with the PRM as it makes the turn's sample
(``recipes/openclawrl/samples.py``).

This directory keeps the harness side: the reef-eval task stream (``run.sh``,
``harness/``, ``harbor-tasks/``) driving a real Hermes agent through 72
GSM8K homework sessions, with the student simulated by ``user_sim/``.
"""
