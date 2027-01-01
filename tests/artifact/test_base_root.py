"""The base root: an artifact that holds ``base.json`` alone and stands for the deployment's base model."""

from __future__ import annotations

import json
import re
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

from reef.artifact.artifact import Artifact
from reef.artifact.base_root import BASE_FILE, BASE_FORMAT, BaseRoot, base_root_of, read_base_root
from reef.artifact.files import DirectoryFiles
from reef.artifact.git_lfs import GitLFSRepositoryBackend
from reef.artifact.memory import InMemoryRepositoryBackend

LORA_INPUTS = {"model": "/models/qwen", "lora_rank": "8", "lora_alpha": "16", "lora_target_modules": "q_proj,v_proj"}


def base_root(directory: Path, inputs: dict[str, str]) -> Path:
    """A new directory that holds the base file of ``inputs`` alone."""
    directory.mkdir(parents=True)
    (directory / BASE_FILE).write_text(BaseRoot(inputs).to_text(), encoding="utf-8")
    return directory


@pytest.mark.integration
@pytest.mark.parametrize(
    ("inputs", "message"),
    [
        ({"lora_rank": "8"}, "names its base model"),
        ({"model": ""}, "non-empty string"),
        ({"model": "m", "lora_rank": 8}, "non-empty string"),
        (["model"], "a mapping"),
    ],
)
def test_a_base_root_names_its_model_and_holds_only_text_inputs(tmp_path, inputs, message):
    with pytest.raises(ValueError, match=message):
        BaseRoot(inputs)
    (tmp_path / BASE_FILE).write_text(json.dumps({"format": BASE_FORMAT, "inputs": inputs}))
    with pytest.raises(ValueError):
        read_base_root(tmp_path)
    with pytest.raises(ValueError):
        base_root_of(DirectoryFiles(tmp_path))


@pytest.mark.integration
def test_a_missing_or_invalid_base_file_is_not_a_base_root(tmp_path: Path) -> None:
    directory = tmp_path / "weights"
    directory.mkdir()
    files = DirectoryFiles(directory)
    config = directory / "config.json"
    config.write_text("{}")
    assert read_base_root(directory) is base_root_of(files) is None
    config.unlink()
    manifest = directory / BASE_FILE
    for data, message in (
        (b"not json", "is no JSON object"),
        (b"\xff", "is no JSON object"),
        (json.dumps({"inputs": LORA_INPUTS}).encode(), "the object {format, inputs}"),
        (json.dumps({"format": "reef-base-root-2", "inputs": LORA_INPUTS}).encode(), "this Reef reads"),
        (json.dumps({"format": BASE_FORMAT, "inputs": {"lora_rank": "8"}}).encode(), "names its base model"),
    ):
        manifest.write_bytes(data)
        with pytest.raises(ValueError, match=message):
            read_base_root(directory)
        with pytest.raises(ValueError, match=message):
            base_root_of(files)
        # A retry reads the corrected file through the same directory view.
        repaired = BaseRoot(LORA_INPUTS)
        manifest.write_text(repaired.to_text())
        assert read_base_root(directory) == base_root_of(files) == repaired
    manifest.unlink()
    assert read_base_root(directory) is base_root_of(files) is None


@pytest.mark.property
@settings(max_examples=20, deadline=None)
@given(st.lists(st.text("abcd123", min_size=1, max_size=6), max_size=4), st.binary(max_size=128))
@example(["adapter"], b"a")
def test_base_root_stays_readable_after_removing_an_unrelated_file(parents, data):
    with TemporaryDirectory() as root:
        directory = base_root(Path(root) / "root", LORA_INPUTS)
        (directory / "reef-artifact.json").write_text("{}")
        assert base_root_of(DirectoryFiles(directory)) == BaseRoot(LORA_INPUTS)
        extra = directory.joinpath(*parents, "adapter_model.safetensors")
        extra.parent.mkdir(parents=True, exist_ok=True)
        extra.write_bytes(data)
        with pytest.raises(
            ValueError, match=rf"holds base\.json alone.*{re.escape(extra.relative_to(directory).as_posix())}"
        ):
            base_root_of(DirectoryFiles(directory))
        extra.unlink()
        assert base_root_of(DirectoryFiles(directory)) == read_base_root(directory) == BaseRoot(LORA_INPUTS)


@pytest.mark.integration
@pytest.mark.parametrize("backend_kind", ["memory", "git_lfs"])
def test_a_repository_registers_a_base_root_and_reads_it_back(tmp_path, fake_git_lfs, backend_kind):
    if backend_kind == "memory":
        factory = InMemoryRepositoryBackend.factory(directory=tmp_path / "repository")
    else:
        factory = GitLFSRepositoryBackend.factory(
            tmp_path / "artifacts.git", work_dir=tmp_path / "work", cache_dir=tmp_path / "cache"
        )
    backend = factory("math")
    root = backend.register(Artifact.local(base_root(tmp_path / "root", LORA_INPUTS)), metadata={})
    assert root.parent_revision is None and backend.current() == root
    directory = backend.materialize(root).local_path
    assert directory is not None
    base = read_base_root(directory)
    assert base is not None and base.model == "/models/qwen"
    assert base.to_dict() == {"format": BASE_FORMAT, "inputs": LORA_INPUTS}
    # The files that the repository adds beside the base file leave it a base root.
    assert base_root_of(DirectoryFiles(directory)) == base == BaseRoot(LORA_INPUTS)
    assert (directory / BASE_FILE).read_text(encoding="utf-8") == base.to_text()

    # A new deployment may reorder the inputs, but adding, removing or changing any one invalidates the root.
    base.check_inputs(dict(reversed(LORA_INPUTS.items())))
    for key, value in LORA_INPUTS.items():
        changed = {**LORA_INPUTS, key: "different"}
        removed = {name: text for name, text in LORA_INPUTS.items() if name != key}
        for inputs in (changed, removed):
            with pytest.raises(ValueError, match=f"{key}: {value!r}, not {inputs.get(key)!r}"):
                base.check_inputs(inputs)
    with pytest.raises(ValueError, match="service: None, not 'http://spindle'"):
        base.check_inputs({**LORA_INPUTS, "service": "http://spindle"})


def test_weight_formats_keep_their_imports_and_json() -> None:
    from reef.artifact.sources import HuggingFaceRevision
    from reef.core.weight_layout import ArtifactFormat
    from reef.train import component

    assert component.ArtifactFormat is ArtifactFormat
    assert BaseRoot({"model": "m"}).to_text() == '{"format": "reef-base-root-1", "inputs": {"model": "m"}}\n'
    assert HuggingFaceRevision("org/m", "a" * 40).to_dict() == {"uri": "hf://org/m", "version": "a" * 40}
