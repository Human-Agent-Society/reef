"""Fixtures for Slime backend tests."""

from __future__ import annotations

import importlib.util
import signal
import types
from argparse import Namespace
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest

from tests.support.slime_image_patches import apply_image_patches, copy_installed_slime, image_patches


@pytest.fixture
def without_torch_compile():
    """Run the functions under ``torch.compile`` as plain Python: compiling them takes longer than every test of their
    values, and the compiler is not under test."""
    torch = pytest.importorskip("torch")
    with torch.compiler.set_stance("force_eager"):
        yield


@pytest.fixture(scope="module")
def patched_slime(tmp_path_factory) -> Path:
    """A read-only copy of the installed Slime source with every patch of the training image, in Dockerfile order."""
    spec = importlib.util.find_spec("slime")
    if spec is None:
        pytest.skip("Slime is not installed")
    root = tmp_path_factory.mktemp("patched-slime")
    copy_installed_slime(Path(spec.origin).parents[1], root)
    apply_image_patches(root, image_patches())
    return root


@pytest.fixture
def make_dataset_source(monkeypatch):
    """Create a Slime data source for file prompts that need no tokenizer."""
    pytest.importorskip("slime.data.data_source", reason="requires Slime's optional dataset dependencies")
    from reef.train.slime_backend import dataset_source

    monkeypatch.setattr(dataset_source, "load_tokenizer", lambda *args, **kwargs: None)
    monkeypatch.setattr(dataset_source, "load_processor", lambda *args, **kwargs: None)

    def make_source(root: Path, *, rollout_batch_size: int):
        return dataset_source.ReefDatasetSource(
            Namespace(
                save_hf=str(root / "hf" / "{rollout_id}"),
                prompt_data=None,
                hf_checkpoint="/models/m",
                rollout_max_prompt_len=None,
                input_key="input",
                multimodal_keys=None,
                label_key="label",
                metadata_key="metadata",
                tool_key=None,
                apply_chat_template=False,
                apply_chat_template_kwargs=None,
                rollout_seed=0,
                rollout_shuffle=False,
                rollout_batch_size=rollout_batch_size,
                n_samples_per_prompt=2,
                buffer_filter_path=None,
                dump_details=None,
            )
        )

    return make_source


@pytest.fixture
def stacks():
    """Build stacks, whose components close after the test (``stack_factory``)."""
    from tests.support.slime_component_jobs import stack_factory

    with stack_factory() as build:
        yield build


@pytest.fixture
def build_calls(tmp_path, monkeypatch):
    """What ``start_slime_runner`` gives the fakes of ``stub_workers``."""
    from tests.support.slime_component_jobs import stub_workers

    return stub_workers(tmp_path, monkeypatch)


@pytest.fixture
def parsed(tmp_path, monkeypatch):
    """The calls of ``stub_slime_parser``."""
    from tests.support.slime_driver import stub_slime_parser

    return stub_slime_parser(tmp_path, monkeypatch)


@pytest.fixture
def exit_calls(monkeypatch) -> Iterator[list[tuple[Any, ...]]]:
    """What ``driver.main`` leaves to call at the exit of its process: each function with its arguments.

    Some tests run ``driver.main`` in their own process, whose exit status it must not change.
    """
    pytest.importorskip("ray", reason="requires the optional Ray runtime")
    from reef.train.slime_backend import driver

    calls: list[tuple[Any, ...]] = []

    def _unregister(function: Callable[..., object]) -> None:
        calls[:] = [call for call in calls if call[0] != function]

    registry = types.SimpleNamespace(register=lambda *call: calls.append(call), unregister=_unregister)
    monkeypatch.setattr(driver, "atexit", registry)
    previous = signal.getsignal(signal.SIGTERM)
    try:
        yield calls
    finally:
        signal.signal(signal.SIGTERM, previous)


@pytest.fixture
def stepped(tmp_path, parsed):
    """The component of ``new_service``. A test runs each job (``ran``)."""
    from tests.support.slime_driver import new_service

    component = new_service()
    yield component
    # A test whose driver did not release its workers leaves the failure, which this close would raise.
    component.driver_owner.release_failure = None
    component.close()


@pytest.fixture
def reusing(stepped):
    """The ``stepped`` component with its job thread, which runs each submitted job."""
    stepped.start_jobs()
    return stepped


@pytest.fixture
def role_config(tmp_path, parsed) -> Path:
    """The file of ``--megatron-config-path``, which Slime's own parser reads. It overrides nothing yet."""
    from tests.support.slime_component import install_slime_parser_stubs
    from tests.support.slime_driver_checks import write_actor_overrides

    install_slime_parser_stubs()
    pytest.importorskip("slime.utils.arguments", reason="requires the Slime runtime")
    path = tmp_path / "megatron.yaml"
    write_actor_overrides(path, {})
    return path


@pytest.fixture
def sessions():
    """Makes sessions over ``Chat``, and closes them."""
    from reef.harness.harbor.rollouts import TaskLab
    from reef.train.slime_backend.rollouts import HarborRolloutSession, TaskJobSource
    from tests.support.slime_rollout_sessions import GENERATED, Chat

    made: list[HarborRolloutSession] = []

    def make(source: TaskJobSource, lab: TaskLab, *, answer=(200, GENERATED), top_k: int = 0) -> HarborRolloutSession:
        chat = Chat(answer, topk_logprobs=top_k)
        session = HarborRolloutSession(source, chat=chat, model="/models/m", top_k=top_k, lab=lab)
        made.append(session)
        return session

    yield make
    for session in made:
        session.close()
