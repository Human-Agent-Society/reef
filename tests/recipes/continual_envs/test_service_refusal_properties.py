"""The start response is classified by HTTP status even when its body quotes another status."""

import io
from unittest.mock import Mock, patch
from urllib.error import HTTPError

import pytest
from hypothesis import given
from hypothesis import strategies as st

from recipes.beta.continual_envs.recipe.src import service


# Fixes: 6f30a5f26
@pytest.mark.unit
@given(st.integers(500, 599), st.sampled_from([409, 429]), st.text(max_size=30))
def test_start_refusals_and_retryable_failures_use_the_http_status(outage: int, refusal: int, reason: str) -> None:
    client = service.GenerationService("https://example.invalid", "test")
    for status, quoted in ((outage, refusal), (refusal, outage)):
        body = f"upstream response ({quoted}): {reason}".encode()
        client.opener = Mock()
        client.opener.open.side_effect = [
            HTTPError(client.base_url, status, "failed", {}, io.BytesIO(body)) for _ in range(service.ATTEMPTS)
        ]
        with patch.object(service.time, "sleep"):
            if status == outage:
                with pytest.raises(service.ServiceDownError):
                    client.call("POST", "/runs", body={})
                assert client.opener.open.call_count == service.ATTEMPTS
            else:
                with pytest.raises(service.RefusedError) as error:
                    client.call("POST", "/runs", body={})
                assert error.value.status == refusal
                assert client.opener.open.call_count == 1
