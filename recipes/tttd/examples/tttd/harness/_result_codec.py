"""Data-only wire format for results from generated programs."""

import base64
import json
import math
from typing import BinaryIO

MAX_RESULT_BYTES = 16 * 2**20
MAX_ARRAY_BYTES = 8 * 2**20
MAX_DIMENSIONS = 8
MAX_DEPTH = 32
ARRAY_DTYPES = {"|b1", "|i1", "|u1"} | {
    order + kind for order in "<>" for kind in ("i2", "i4", "i8", "u2", "u4", "u8", "f2", "f4", "f8", "c8", "c16")
}


def array_size(dtype: object, shape: object) -> int:
    if not isinstance(dtype, str) or dtype not in ARRAY_DTYPES:
        raise ValueError("unsupported result array dtype")
    if (
        not isinstance(shape, (list, tuple))
        or len(shape) > MAX_DIMENSIONS
        or any(type(dim) is not int or not 0 <= dim <= MAX_ARRAY_BYTES for dim in shape)
    ):
        raise ValueError("invalid result array shape")
    itemsize = int(dtype[2:])
    # Also bound strides for empty arrays, whose element count is zero.
    if math.prod(max(dim, 1) for dim in shape) * itemsize > MAX_ARRAY_BYTES:
        raise ValueError("result array is too large")
    return math.prod(shape) * itemsize


def encode(value: object, depth: int = 0) -> object:
    if depth > MAX_DEPTH:
        raise ValueError("program result is nested too deeply")
    if value is None or type(value) in (bool, int, float, str):
        return value
    if type(value) in (list, tuple):
        items = [encode(item, depth + 1) for item in value]
        return items if type(value) is list else {"tuple": items}
    if type(value) is dict and all(type(key) is str for key in value):
        return {"dict": {key: encode(item, depth + 1) for key, item in value.items()}}

    import numpy as np

    if type(value) is np.ndarray:
        dtype = value.dtype.str
        array_size(dtype, value.shape)
        return {"array": [dtype, value.shape, base64.b64encode(value.tobytes()).decode("ascii")]}
    if isinstance(value, np.generic) and value.dtype.str in ARRAY_DTYPES:
        scalar = value.item()
        if type(scalar) in (bool, int, float):
            return scalar
    raise ValueError("unsupported program result type")


def decode(value: object, depth: int = 0) -> object:
    if depth > MAX_DEPTH:
        raise ValueError("program result is nested too deeply")
    if value is None or type(value) in (bool, int, str) or (type(value) is float and math.isfinite(value)):
        return value
    if isinstance(value, list):
        return [decode(item, depth + 1) for item in value]
    if isinstance(value, dict):
        if set(value) == {"tuple"} and isinstance(value["tuple"], list):
            return tuple(decode(item, depth + 1) for item in value["tuple"])
        if set(value) == {"dict"} and isinstance(value["dict"], dict):
            return {key: decode(item, depth + 1) for key, item in value["dict"].items()}
        if set(value) == {"array"}:
            return decode_array(value["array"])
    raise ValueError("invalid program result value")


def decode_array(value: object) -> object:
    if not isinstance(value, list) or len(value) != 3:
        raise ValueError("invalid result array")
    dtype, shape, encoded = value
    size = array_size(dtype, shape)
    if not isinstance(encoded, str) or len(encoded) != ((size + 2) // 3) * 4:
        raise ValueError("invalid result array byte length")
    raw = base64.b64decode(encoded, validate=True)
    if len(raw) != size:
        raise ValueError("invalid result array byte length")

    import numpy as np

    return np.frombuffer(raw, dtype=dtype).copy().reshape(shape)


def unique_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate program result key")
        result[key] = value
    return result


def read_result(result_file: BinaryIO) -> tuple[bool, object]:
    result_file.seek(0)
    data = result_file.read(MAX_RESULT_BYTES + 1)
    if not data:
        raise ValueError("program returned no result")
    if len(data) > MAX_RESULT_BYTES:
        raise ValueError("program result is too large")
    envelope = json.loads(data.decode("utf-8"), object_pairs_hook=unique_object)
    if not isinstance(envelope, dict) or set(envelope) != {"ok", "value"} or type(envelope["ok"]) is not bool:
        raise ValueError("program result envelope is invalid")
    if envelope["ok"]:
        return True, decode(envelope["value"])
    if not isinstance(envelope["value"], str):
        raise ValueError("program result error must be text")
    return False, envelope["value"]


def write_result(result_file: BinaryIO, ok: bool, value: object) -> None:
    data = json.dumps({"ok": ok, "value": encode(value)}, allow_nan=False).encode("utf-8")
    if len(data) > MAX_RESULT_BYTES:
        raise ValueError("program result is too large")
    result_file.write(data)
