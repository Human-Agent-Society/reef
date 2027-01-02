"""A client's request ID cannot make SGLang abort another client's request."""

from __future__ import annotations

from uuid import uuid4

import pytest
from hypothesis import example, given
from hypothesis import strategies as st

from reef.inference.engines.sglang.chat import SGLangGenerateClient

pytestmark = pytest.mark.property

CLIENT_IDS = st.none() | st.text("0123456789abcdef-", max_size=3) | st.text(max_size=5)


def sent_id(client_id: str | None) -> str:
    """The engine's ID of a request. SGLang 0.5.21 makes one for a request without."""
    request = {} if client_id is None else {"rid": client_id}
    payload = SGLangGenerateClient().payload(request, [1], {}, stream=False)
    return payload["rid"] if payload.get("rid") is not None else uuid4().hex


@given(CLIENT_IDS, st.lists(CLIENT_IDS, min_size=1, max_size=20))
@example("a", ["a", "ab", None])
@example("", ["a", "", None])
def test_an_abort_reaches_only_its_own_request(leaving, staying):
    """SGLang's scheduler aborts each request whose ID starts with the ID of the client that disconnected."""
    aborted, running = sent_id(leaving), [sent_id(client_id) for client_id in staying]
    assert aborted.startswith(leaving or "")
    assert not [other for other in running if other.startswith(aborted)]


@pytest.mark.parametrize("client_id", [5, ["a"], {"a": 1}, "\ud800"])
def test_a_request_id_is_text(client_id):
    with pytest.raises(ValueError, match="rid must be a string"):
        sent_id(client_id)
