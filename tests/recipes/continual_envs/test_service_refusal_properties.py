"""The start response is classified by HTTP status even when its body quotes another status."""

from contextlib import closing

import pytest
from aiohttp import web
from hypothesis import example, given, settings
from hypothesis import strategies as st

from recipes.beta.continual_envs.recipe.src import service
from tests.support.served_app import Served


# Fixes: 6f30a5f26
@pytest.mark.property
@settings(max_examples=15, deadline=None)
@given(st.integers(500, 599), st.sampled_from([401, 409, 429]), st.text(max_size=30))
@example(503, 401, "no token")
def test_start_refusals_and_retryable_failures_use_the_http_status(outage: int, refusal: int, reason: str) -> None:
    requests = []

    async def respond(request):
        requests.append(await request.json())
        return web.Response(status=status, body=f"upstream response ({quoted}): {reason}".encode())

    app = web.Application()
    app.router.add_post("/api/v1/generation/runs", respond)
    with closing(Served(app)) as server, pytest.MonkeyPatch.context() as patch:
        patch.setenv("no_proxy", "*")
        patch.setattr(service, "RETRY_SECONDS", 0)
        client = service.GenerationService(f"http://127.0.0.1:{server.port}", "test")
        payload = {
            "request_id": "request-1",
            "spec": "spec",
            "generator": "generator",
            "source": {},
            "params": {},
            "targets": {},
        }
        status, quoted = outage, refusal
        with pytest.raises(service.ServiceDownError, match=f"answered {outage}"):
            client.start(**payload)
        assert len(requests) == service.ATTEMPTS
        assert all(row == requests[0] for row in requests) and requests[0]["request_id"] == "request-1"
        status, quoted = refusal, outage
        with pytest.raises(service.RefusedError) as error:
            client.start(**payload)
        assert error.value.status == refusal
        assert len(requests) == service.ATTEMPTS + 1
