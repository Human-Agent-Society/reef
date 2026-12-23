"""The selection of an inference service stays independent of trainer construction."""

import re
from types import SimpleNamespace

import pytest

from reef.core import plugins
from reef.core.errors import DeployConfigError
from reef.inference import deployment
from reef.inference.deployment import InferenceService


class Receiver(InferenceService):
    def __init__(self, config):
        self.config = config

    @classmethod
    def from_config(cls, config):
        return cls(config)

    def start(self, resources):
        raise RuntimeError("factory construction must not allocate")

    def prepare_weight_transfer(self, connection):
        pass

    def backend(self, connection):
        return self

    def check_health(self):
        pass

    def poll(self):
        pass

    def close(self):
        pass


class UnregisteredReceiver:
    def __init__(self, config):
        self.receiver = Receiver(config)

    def __getattr__(self, name):
        return getattr(self.receiver, name)


def create_receiver(config):
    return Receiver(config)


def test_a_referenced_receiver_class_receives_native_options_without_allocating():
    options = {"model": "small", "tensor_parallel_size": 2}
    receiver = deployment.inference_service_for(f"{__name__}:Receiver", options)
    assert isinstance(receiver, Receiver)
    assert receiver.config is options


@pytest.mark.parametrize("attribute", ["UnregisteredReceiver", "create_receiver"])
def test_a_receiver_reference_names_a_class_that_inherits_the_service(attribute):
    with pytest.raises(DeployConfigError, match="must name a class that inherits InferenceService"):
        deployment.inference_service_for(f"{__name__}:{attribute}", {})


def test_an_installed_entry_point_adds_no_engine_name(monkeypatch):
    installed = (SimpleNamespace(value=f"{__name__}:Receiver"),)
    monkeypatch.setattr(plugins, "entry_points", lambda **kwargs: installed)
    message = "unknown inference backend 'custom'; use one of: sglang, vllm, 'package.module:ClassName'"
    with pytest.raises(DeployConfigError, match=f"^{re.escape(message)}$"):
        deployment.inference_service_for("custom", {})


@pytest.mark.parametrize("reference", ["builtins:dict", "builtins:None", "missing_inference_backend:create"])
def test_invalid_receiver_definition_fails_before_allocation(reference):
    with pytest.raises(DeployConfigError):
        deployment.inference_service_for(reference, {})
