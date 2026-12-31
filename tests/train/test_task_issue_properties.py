"""The objective in a recipe must produce a job for the intended trainer."""

from dataclasses import replace
from pathlib import Path

import pytest
import yaml
from hypothesis import given, settings
from hypothesis import strategies as st
from tests.support.trajectories import policy_trajectory

from reef.protocol.training.job_data import JobData
from reef.train.step_scheduling import StepScheduling
from reef.train.tinker_backend.preparation import prepare_tinker_job

RECIPES = Path(__file__).resolve().parents[2] / "recipes/beta"


# Fixes: 9700b9bb9, c29c15083, 6f8e7e7ee
@pytest.mark.unit
@pytest.mark.parametrize("recipe", ["autoenvscaling", "spade"])
@settings(max_examples=12, deadline=None)
@given(groups=st.lists(st.tuples(st.integers(1, 5), st.integers(1, 5)), min_size=1, max_size=5))
def test_generated_tasks_train_their_group_advantages_on_tinker(recipe, groups):
    manifest = yaml.safe_load((RECIPES / recipe / "recipe/recipe.yml").read_text())
    objective = manifest["config"]["objective"]
    assert objective in manifest["permissions"]["objectives"]
    samples, expected = [], []
    for index, (passes, fails) in enumerate(groups):
        mean = passes / (passes + fails)
        for reward in [1.0] * passes + [0.0] * fails:
            sample = policy_trajectory(f"call-{len(samples)}", (1, 2, 3), (1, 0), (-0.1, -0.2), reward)
            samples.append(replace(sample, group_id=f"task-{index}"))
            expected.append(reward - mean)
    job = prepare_tinker_job(
        JobData("tasks", tuple(samples)),
        objective,
        {},
        StepScheduling(),
        batch_size=len(samples),
        kl_coef=0.0,
        score_centering=None,
    )
    assert job.loss is not None
    [step] = job.steps
    rows = list(job.loss.inputs(step, (), kl_coef=0.0))
    assert [row["advantages"][0] for row in rows] == pytest.approx(expected)
    assert [row["advantages"][1] for row in rows] == [0.0] * len(samples)


# Fixes: 439512d5c
@pytest.mark.unit
@settings(max_examples=8, deadline=None)
@given(st.lists(st.integers(1, 10000), min_size=2, max_size=4, unique=True))
def test_tinker_evaluations_sample_each_candidate_without_replacing_the_active_model(versions):
    import asyncio
    from tempfile import TemporaryDirectory

    from tests.support.tinker_client import MODEL, UNTRAINED, RemoteClient, SameSampler

    from reef.artifact.artifact import Artifact
    from reef.evaluation.service.artifact_endpoint import ArtifactEndpoint
    from reef.inference.tinker import TinkerInferenceRuntime, tinker_route_name

    client = RemoteClient()
    runtime = TinkerInferenceRuntime(SameSampler(client), base_model=MODEL)
    try:
        with TemporaryDirectory() as directory:
            expected = []
            for version in versions:
                path = Path(directory) / str(version)
                path.mkdir()
                sampler = f"tinker://update-{version}/sampler"
                replace(UNTRAINED, sampler_path=sampler).write(path)
                candidate = Artifact.local(path)
                route = runtime.serve_artifact(candidate, scenario="s", serving_config={})
                assert route is not None and route.model_name == tinker_route_name(MODEL, sampler)
                endpoint = ArtifactEndpoint(runtime, candidate, route)
                body = {"model": MODEL, "messages": [{"role": "user", "content": "test"}], "max_tokens": 4}
                status, result = asyncio.run(endpoint.answer("/v1/chat/completions", body))
                assert status == 200, result
                expected.append(sampler)
            assert [path for path, _, _ in client.sampled] == expected
            assert runtime.served_model_name("s") == tinker_route_name(MODEL, None)
    finally:
        runtime.shutdown()
