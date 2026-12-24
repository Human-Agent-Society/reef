#!/usr/bin/env python3
"""The ``tests`` script that the page "Write a recipe" (``docs/developer-guide/write-a-recipe.rst``) adds to a copy of
the minimal recipe: a candidate serves when its mean score on the scenario's ``eval`` tasks is at least
``min_eval_score`` of the config. ``test_min_eval_score.py`` tests it."""

from reef_client.recipe import Reef

reef = Reef.from_env()
candidates = reef.round_record()["candidates"]
if not candidates:
    reef.decide(activate=None, reason="src proposed no candidate")
else:
    key = f"round-{reef.round.round}"
    reef.evaluate(key=key, artifact_id=candidates[-1], harness="terminus-2", rollouts_per_task=2)
    # The mean is None when no run has a score, such as when the evaluation failed.
    score = reef.wait_evaluation(key).mean_score
    least = reef.config["min_eval_score"]
    reef.decide(
        activate=candidates[-1] if score is not None and score >= least else None,
        reason=f"the mean score is {score}, and a version needs {least}",
        reward=score or 0.0,
    )
