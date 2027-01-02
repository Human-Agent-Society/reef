"""The checkpoint reader of the SGLang plugin, against the tensors that SGLang's own reader maps."""

from __future__ import annotations

import gc
import json
from pathlib import Path

import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

pytest.importorskip("torch")

import numpy
import torch
from safetensors import safe_open
from safetensors.torch import save_file

from reef.inference.engines.sglang import weight_reader

DTYPES = (torch.bfloat16, torch.float32, torch.int8, torch.bool, torch.int64)
BUFFER = 1024

# The names, dtypes and element counts of the tensors of one checkpoint file.
checkpoint_files = st.lists(
    st.dictionaries(
        st.text("abc.0", min_size=1, max_size=5),
        st.tuples(st.sampled_from(DTYPES), st.integers(0, BUFFER)),
        min_size=1,
        max_size=10,
    ),
    min_size=1,
    max_size=3,
)


@pytest.fixture(autouse=True)
def small_buffers_in_ordinary_memory(monkeypatch: pytest.MonkeyPatch) -> None:
    """Run the reader without a GPU, with buffers that a few small tensors fill. New buffers hold no zeros."""
    monkeypatch.setattr(weight_reader, "BUFFER_BYTES", BUFFER)
    monkeypatch.setattr(weight_reader, "READ_BYTES", 100)
    monkeypatch.setattr(weight_reader, "pinned_memory", lambda size: numpy.full(size, 0xA5, dtype=numpy.uint8))
    monkeypatch.setattr(weight_reader, "finish_copies", lambda: None)


def write_checkpoint(directory: Path, files: list[dict[str, tuple[torch.dtype, int]]]) -> list[str]:
    generator = torch.Generator().manual_seed(len(files))
    paths = []
    for index, tensors in enumerate(files):
        path = directory / f"{index}.safetensors"
        save_file(
            {
                name: torch.randint(0, 2, (count,), generator=generator).to(dtype)
                if dtype == torch.bool
                else torch.randint(-100, 100, (count,), generator=generator).to(dtype)
                for name, (dtype, count) in tensors.items()
            },
            path,
        )
        paths.append(str(path))
    return paths


def mapped_weights(paths: list[str]) -> list[tuple[str, torch.Tensor]]:
    """What SGLang's own reader yields."""
    weights = []
    for path in paths:
        with safe_open(path, framework="pt", device="cpu") as file:
            weights += [(name, file.get_tensor(name)) for name in sorted(file.keys())]
    return weights


def same_weights(read: list[tuple[str, torch.Tensor]], expected: list[tuple[str, torch.Tensor]]) -> bool:
    return [name for name, _ in read] == [name for name, _ in expected] and all(
        a.dtype == b.dtype and a.shape == b.shape and torch.equal(a, b)
        for (_, a), (_, b) in zip(read, expected, strict=True)
    )


@settings(max_examples=150, deadline=None)
@given(files=checkpoint_files, kept=st.sets(st.integers(0, 29)))
@example(files=[{str(n): (torch.float32, 200) for n in range(9)}], kept=set(range(9)))
def test_a_loader_gets_the_bytes_of_the_files_whatever_tensors_it_keeps(
    tmp_path_factory: pytest.TempPathFactory, files: list[dict[str, tuple[torch.dtype, int]]], kept: set[int]
) -> None:
    paths = write_checkpoint(tmp_path_factory.mktemp("checkpoint"), files)
    expected = mapped_weights(paths)
    buffers = weight_reader.WeightBuffers()
    # Two loads with the same buffers, as two versions of an engine.
    for _ in range(2):
        copied, held = [], {}
        for index, (name, tensor) in enumerate(weight_reader.read_weights(paths, buffers)):
            copied.append((name, tensor.clone()))
            if index in kept:
                held[index] = (name, tensor)
        assert same_weights(copied, expected)
        # Later reads did not write over the tensors that the loader kept.
        assert same_weights(list(held.values()), [expected[index] for index in held])
        del tensor, held
    gc.collect()
    assert len(buffers.free) == weight_reader.BUFFERS


def test_a_loader_that_copies_each_tensor_gets_all_of_them_from_the_buffers(tmp_path: Path) -> None:
    paths = write_checkpoint(tmp_path, [{f"{n:02}": (torch.float32, 200) for n in range(40)}] * 2)
    buffers = weight_reader.WeightBuffers()
    buffers.allocate()
    start = min(buffer.ctypes.data for buffer in buffers.free)
    target = torch.empty(200)
    for _, tensor in weight_reader.read_weights(paths, buffers):
        assert start <= tensor.data_ptr() < start + weight_reader.BUFFERS * BUFFER
        target.copy_(tensor)


def test_a_loader_that_keeps_every_tensor_holds_no_more_than_the_buffers(tmp_path: Path) -> None:
    paths = write_checkpoint(tmp_path, [{f"{n:02}": (torch.float32, 200) for n in range(40)}])
    buffers = weight_reader.WeightBuffers()
    weights = dict(weight_reader.read_weights(paths, buffers))
    assert same_weights(list(weights.items()), mapped_weights(paths))
    assert not buffers.free
    del weights
    assert len(buffers.free) == weight_reader.BUFFERS


@pytest.mark.parametrize("refusal", [RuntimeError, TypeError])
def test_an_engine_loads_without_page_locked_memory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, refusal: type[Exception]
) -> None:
    def refuse(size: int) -> None:
        raise refusal(size)

    monkeypatch.setattr(weight_reader, "pinned_memory", refuse)
    paths = write_checkpoint(tmp_path, [{"a": (torch.float32, 200), "b": (torch.bfloat16, 3)}])
    assert same_weights(list(weight_reader.read_weights(paths, weight_reader.WeightBuffers())), mapped_weights(paths))


def test_a_file_that_ends_early_fails_the_load_and_frees_the_buffers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (path,) = write_checkpoint(tmp_path, [{"a": (torch.float32, 200)}])
    mapped, offsets = weight_reader.FileTensors.open(path)
    late = weight_reader.FileTensors(mapped, {name: offset + 4 for name, offset in offsets.items()})
    monkeypatch.setattr(weight_reader.FileTensors, "open", lambda _: late)
    buffers = weight_reader.WeightBuffers()
    with pytest.raises(OSError, match="ends before its last tensor"):
        list(weight_reader.read_weights([path], buffers))
    gc.collect()
    assert len(buffers.free) == weight_reader.BUFFERS


def test_the_offsets_are_those_of_the_format(tmp_path: Path) -> None:
    header = json.dumps({"__metadata__": {"format": "pt"}, "w": {"dtype": "I8", "shape": [2], "data_offsets": [0, 2]}})
    path = tmp_path / "w.safetensors"
    path.write_bytes(len(header).to_bytes(8, "little") + header.encode() + b"\x07\x08")
    assert weight_reader.FileTensors.open(str(path)).offsets == {"w": 8 + len(header)}
    assert [
        (name, tensor.tolist())
        for name, tensor in weight_reader.read_weights([str(path)], weight_reader.WeightBuffers())
    ] == [("w", [7, 8])]
