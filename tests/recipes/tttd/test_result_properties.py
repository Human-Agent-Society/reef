"""The TTTD sandbox result round trip and file size boundary."""

import json
from io import BytesIO

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from recipes.tttd.examples.tttd.harness import _result_codec as codec


# Fixes: 5b00ea751
@pytest.mark.property
@given(st.sampled_from(sorted(codec.ARRAY_DTYPES)), st.integers(0, 8), st.integers(1, 6), st.text(max_size=20))
def test_bounded_json_preserves_typed_results(dtype, height, width, label):
    array = np.arange(height * width).astype(dtype).reshape(height, width)
    value = {"tuple": [(label, array)]}
    stream = BytesIO()
    codec.write_result(stream, True, value)
    data = stream.getvalue()
    assert json.loads(data)["ok"] is True
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(codec, "MAX_RESULT_BYTES", len(data))
        ok, result = codec.read_result(stream)
        assert ok and isinstance(result["tuple"], list)
        item = result["tuple"][0]
        assert isinstance(item, tuple) and item[0] == label
        np.testing.assert_array_equal(item[1], array, strict=True)
        patch.setattr(codec, "MAX_RESULT_BYTES", len(data) - 1)
        oversized = BytesIO(data + b" " * len(data))
        with pytest.raises(ValueError, match="program result is too large"):
            codec.read_result(oversized)
        assert oversized.tell() == len(data)  # bounded read, even with trailing data
        with pytest.raises(ValueError, match="too large"):
            codec.read_result(stream)
        with pytest.raises(ValueError, match="too large"):
            codec.write_result(BytesIO(), True, value)
