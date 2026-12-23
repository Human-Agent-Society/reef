"""OpenClaw-RL example: the harness side of the cookbook recipe.

The method itself (next-state binary reward, arXiv:2603.10165) is the recipe directory
``recipes/openclawrl/recipe``: each round links the recorded turns to their next states, and judges them with the PRM.

This directory keeps the harness side: the reef-eval task stream (``run.sh``,
``harness/``, ``harbor-tasks/``) driving a real Hermes agent through 72
GSM8K homework sessions, with the student simulated by ``user_sim/``.
"""
