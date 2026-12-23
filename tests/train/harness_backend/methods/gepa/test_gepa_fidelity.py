"""Differential check of the built-in method gepa against upstream GEPA, iteration by iteration.

Upstream's ``gepa.optimize`` and the Reef method run the same synthetic task
with deterministic scoring and a deterministic reflection model, from the
same seed. The Reef side runs whole steps on the real backend
(``tests.support.gepa_search``), and GEPA's validation pass, ``compare`` on
the ``mean``, decides. Every draw upstream makes must land in the same
place here: which parent it picks, which training problems it shows the
reflection model, whether the child is accepted, and what the archive ends
up holding. Runs only where the upstream package is installed; it is a
development check, not a runtime dependency.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from tests.support.gepa_search import SEED_TEXT, TRAIN, VAL, feedback, output_for, reflect, run_method, score_of

gepa = pytest.importorskip("gepa")

from gepa.core.adapter import EvaluationBatch
from gepa.core.state import GEPAState


class UpstreamAdapter:
    propose_new_texts = None

    def evaluate(self, batch, candidate, capture_traces=False):
        outputs = [output_for(candidate["rules"], example["input"]) for example in batch]
        scores = [score_of(output) for output in outputs]
        trajectories = None
        if capture_traces:
            trajectories = [
                {"input": example["input"], "output": output, "score": score}
                for example, output, score in zip(batch, outputs, scores, strict=True)
            ]
        return EvaluationBatch(outputs=outputs, scores=scores, trajectories=trajectories)

    def make_reflective_dataset(self, candidate, eval_batch, components_to_update):
        return {
            component: [
                {
                    "Inputs": t["input"],
                    "Generated Outputs": t["output"],
                    "Feedback": feedback(t["input"], t["output"], t["score"]),
                }
                for t in eval_batch.trajectories
            ]
            for component in components_to_update
        }


def run_upstream(run_dir: Path, budget: int):
    result = gepa.optimize(
        seed_candidate={"rules": SEED_TEXT},
        trainset=list(TRAIN),
        valset=list(VAL),
        adapter=UpstreamAdapter(),
        reflection_lm=reflect,
        max_metric_calls=budget,
        seed=0,
        run_dir=str(run_dir),
        skip_perfect_score=True,
    )
    log = json.loads((run_dir / "run_log.json").read_text())
    return result, log, GEPAState.load(str(run_dir)).i + 1


def test_the_method_walks_upstreams_exact_trajectory(tmp_path: Path) -> None:
    result, log, iterations = run_upstream(tmp_path / "upstream", budget=400)
    archive, plans = run_method(tmp_path, iterations)

    # The same candidates, in the same order, from the same parents, with
    # the same validation means.
    assert [c.texts["rules.md"] for c in archive.candidates] == [c["rules"] for c in result.candidates]
    assert [c.parent for c in archive.candidates] == [None, *(p[0] for p in result.parents[1:])]
    assert [round(archive.mean_val(i), 6) for i in range(len(archive.candidates))] == [
        round(s, 6) for s in result.val_aggregate_scores
    ]
    # Every iteration showed the reflection model the same problems
    # from the same parent.
    for entry in log:
        plan = plans[entry["i"]]
        assert plan["minibatch"] == list(entry["subsample_ids"]), entry["i"]
        assert plan["parent"] == entry["selected_program_candidate"], entry["i"]
    assert len(log) >= 3, "the synthetic task must accept several candidates for this check to mean anything"
