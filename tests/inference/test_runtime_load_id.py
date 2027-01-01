from __future__ import annotations

import pytest
from hypothesis import given
from hypothesis import strategies as st

from reef.inference.types import (
    RuntimeLoadId,
    full_weight_name,
    new_runtime_load_id_incarnation,
    parse_full_weight_name,
)


@pytest.mark.property
@given(sequence_number=st.integers(0, 2**96), suffix=st.text(alphabet="abcΔ123_é", min_size=1, max_size=20))
def test_runtime_load_ids_survive_routing_and_stay_distinct_across_restarts(sequence_number, suffix) -> None:
    first, second = new_runtime_load_id_incarnation(), new_runtime_load_id_incarnation()
    assert first != second and len(first) == len(second) == 32
    names = set()
    for incarnation in ("engine-a", "engine.b", first, second):
        for sequence in dict.fromkeys((0, 17, 2**64, sequence_number)):
            load = RuntimeLoadId(incarnation, sequence)
            assert str(load) == f"{incarnation}:{sequence}"
            assert RuntimeLoadId.parse(str(load)) == load
            for model in ("org/model", "/models/v1.0", "模型", f"generated/{suffix}"):
                name = full_weight_name(model, str(load))
                assert name not in names
                names.add(name)
                assert parse_full_weight_name(name) == (model, str(load))


@pytest.mark.property
@pytest.mark.parametrize(
    "value", ["", "engine-a", "engine-a:", ":1", "engine-a:-1", "engine-a:1.0", "engine-a:\uff11", "a:b:1"]
)
def test_runtime_load_id_parser_rejects_malformed_tokens(value: str) -> None:
    with pytest.raises(ValueError):
        RuntimeLoadId.parse(value)
    with pytest.raises(ValueError):
        full_weight_name("org/model", value)
    prefix = full_weight_name("org/model", "valid:1").removesuffix("valid:1")
    with pytest.raises(ValueError):
        parse_full_weight_name(prefix + value)


@pytest.mark.property
@pytest.mark.parametrize(
    ("incarnation", "sequence"),
    [
        ("", 0),
        ("invalid:incarnation", 0),
        ("engine", -1),
        ("engine", True),
    ],
)
def test_runtime_load_id_rejects_ambiguous_or_invalid_parts(incarnation, sequence) -> None:
    with pytest.raises(ValueError):
        RuntimeLoadId(incarnation, sequence)
    with pytest.raises(ValueError):
        RuntimeLoadId.parse(f"{incarnation}:{sequence}")
