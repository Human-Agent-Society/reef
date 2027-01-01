"""HTTP header and service URL contracts using synthetic, local values."""

import string
from contextlib import closing
from itertools import product
from types import SimpleNamespace

import httpx
import pytest
from hypothesis import example, given
from hypothesis import strategies as st

from reef.core.http.auth import presented_credential
from reef.core.http.origins import service_url
from reef.core.http.resources import ROOT
from reef.data.http_client import DataClient

pytestmark = pytest.mark.property


# Fixes: c13708693
@given(st.text(string.ascii_letters + string.digits, min_size=1, max_size=24))
@example("ExampleValue")
def test_only_the_bearer_scheme_folds_case(value):
    for letters in product(*zip("bearer", "BEARER", strict=True)):
        request = SimpleNamespace(headers={"x-api-key": "alternate", "Authorization": f"{''.join(letters)} {value}"})
        assert presented_credential(request) == value
    for header in ("Basic " + value, "Bearer", "Bearer "):
        request.headers["Authorization"] = header
        assert presented_credential(request) is None
    del request.headers["Authorization"]
    assert presented_credential(request) == "alternate"


# Fixes: 6e7d5bd36
@given(
    st.sampled_from(("localhost", "[::1]", "127.0.0.1", "data.example", "192.0.2.5")),
    st.none() | st.integers(1, 65535),
    st.lists(st.text(string.ascii_lowercase, min_size=1, max_size=6), max_size=3),
)
@example("data.example", 8080, ["items"])
@example("localhost", 8080, [])
@example("data.internal", None, ["reef-data"])
@example("10.0.0.5", 8000, [])
def test_a_data_url_allows_plain_http_only_on_loopback(host, port, segments):
    location = "/".join([host if port is None else f"{host}:{port}", *segments])

    def echo(request):
        return httpx.Response(200, json={"url": str(request.url)})

    for scheme in ("http", "https"):
        base = f"{scheme}://{location}"
        if scheme == "http" and host not in {"localhost", "[::1]", "127.0.0.1"}:
            with pytest.raises(ValueError, match="requires HTTPS outside loopback"):
                DataClient(base, token="example")
            continue
        assert service_url(base + "/", "data") == base
        with closing(DataClient(base + "/", token="example", transport=httpx.MockTransport(echo))) as client:
            assert client.request_json("GET", "/items") == {"url": str(httpx.URL(base + ROOT + "/items"))}

    for invalid in (f"ftp://{location}", f"https://user:secret@{location}", f"https://{location}/?debug=1"):
        with pytest.raises(ValueError, match="unambiguous"):
            DataClient(invalid, token="example")
