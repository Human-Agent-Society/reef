"""Without a seed, a job from a base root trains the untrained adapter of its own configuration."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

from reef.train.tinker_backend.checkpoints import TinkerCheckpoint
from reef.train.tinker_backend.component import TinkerTrainingComponent
from reef.train.tinker_backend.settings import TinkerSettings
from tests.support.tinker_client import ModelClients, RemoteClient


class NewAdapterClient(RemoteClient):
    """Saves an adapter of its model, rank and service under a new path at each ``initialize``."""

    def __init__(self, model, config, saved):
        super().__init__()
        self.model, self.config, self.saved = model, config, saved

    def initialize(self):
        path = f"tinker://{len(self.saved)}"
        adapter = TinkerCheckpoint(
            self.model, self.config.lora_rank, f"{path}/state", f"{path}/sampler", service=self.config.base_url
        )
        self.saved.append(adapter)
        return adapter


class NewAdapterClients(ModelClients):
    def __init__(self, config, saved):
        super().__init__()
        self.config, self.saved = config, saved

    def client(self, model):
        return self.made.setdefault(model, NewAdapterClient(model, self.config, self.saved))


#: The deployment's model, its rank and service, and the model that the scenario trains.
deployment = st.tuples(
    st.sampled_from(["org/a", "org/b"]),
    st.sampled_from([8, 32]),
    st.sampled_from([None, "http://one", "http://two"]),
    st.sampled_from(["org/a", "org/b"]),
)


@pytest.mark.property
@settings(deadline=None, max_examples=50)
@given(st.lists(deployment, min_size=1, max_size=8))
@example([("org/a", 32, None, "org/a"), ("org/b", 32, None, "org/b")])
@example([("org/a", 32, None, "org/a"), ("org/a", 8, None, "org/a")])
@example([("org/a", 32, None, "org/b"), ("org/b", 32, None, "org/b"), ("org/a", 32, None, "org/b")])
def test_each_restarted_deployment_trains_the_one_untrained_adapter_of_its_own_inputs(deployments):
    saved: list[TinkerCheckpoint] = []
    pinned: dict[tuple[str, int, str | None], TinkerCheckpoint] = {}
    with TemporaryDirectory() as directory:
        for model, rank, service, trained in deployments:
            config = replace(TinkerSettings(state_dir=directory), seed=None, lora_rank=rank, base_url=service)
            component = TinkerTrainingComponent(model, config, NewAdapterClients(config, saved))
            try:
                start = component.training_start(component.start_at(Path(component.model_base_start(trained))))
            finally:
                component.close()
            assert (start.base_model, start.lora_rank, start.service) == (trained, rank, service)
            assert pinned.setdefault((trained, rank, service), start) == start
    assert len(saved) == len(pinned)
