"""HTTP header and service URL contracts using synthetic, local values."""

import string
from itertools import product
from types import SimpleNamespace

import pytest
from hypothesis import example, given
from hypothesis import strategies as st

from reef.core.http.auth import presented_credential
from reef.core.http.origins import service_url
from reef.data.http_client import DataClient

pytestmark = pytest.mark.unit


# Fixes: c13708693
@given(st.text(string.ascii_letters + string.digits, min_size=1, max_size=24))
@example("ExampleValue")
def test_only_the_bearer_scheme_folds_case(value):
    for letters in product(*zip("bearer", "BEARER", strict=True)):
        request = SimpleNamespace(headers={"Authorization": f"{''.join(letters)} {value}"})
        assert presented_credential(request) == value


# Fixes: 6e7d5bd36
@given(
    st.sampled_from(("localhost", "[::1]", "127.0.0.1", "data.example", "192.0.2.5")),
    st.integers(1, 65535),
    st.lists(st.text(string.ascii_lowercase, min_size=1, max_size=6), max_size=3),
)
@example("data.example", 8080, ["items"])
@example("localhost", 8080, [])
def test_a_data_url_allows_plain_http_only_on_loopback(host, port, segments):
    location = "/".join([f"{host}:{port}", *segments])
    secure = f"https://{location}"
    assert service_url(secure + "/", "data") == secure
    local = f"http://{location}"
    if host in {"localhost", "[::1]", "127.0.0.1"}:
        assert service_url(local + "/", "data") == local
    else:
        with pytest.raises(ValueError, match="requires HTTPS outside loopback"):
            DataClient(local, token="example")
