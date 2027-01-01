"""The address a recipe's own evaluation calls reach the service at."""

from __future__ import annotations

import asyncio
from urllib.parse import urlsplit

import pytest
from aiohttp import ClientSession, ClientTimeout, web

from reef.deploy.server.startup import default_served_url


@pytest.mark.property
@pytest.mark.parametrize(
    ("host", "expected"),
    [
        ("0.0.0.0", "http://127.0.0.1:8900"),
        ("::", "http://[::1]:8900"),
        ("", "http://127.0.0.1:8900"),
        ("127.0.0.1", "http://127.0.0.1:8900"),
        ("10.0.0.5", "http://10.0.0.5:8900"),
        ("::1", "http://[::1]:8900"),
        ("fe80::1", "http://[fe80::1]:8900"),
        ("reef.internal", "http://reef.internal:8900"),
    ],
)
def test_the_served_url_names_an_address_the_service_reaches_itself_at(host: str, expected: str) -> None:
    for port in (1, 80, 8900, 65535):
        url = default_served_url(host, port)
        assert url == expected.replace(":8900", f":{port}")
        address = urlsplit(url)
        assert address.port == port
        assert address.hostname not in (None, "", "0.0.0.0", "::")


@pytest.mark.integration
@pytest.mark.parametrize("host", ["0.0.0.0", "::", "127.0.0.1", "::1"])
def test_the_served_url_answers_for_a_real_bind(host: str) -> None:
    """The service binds as aiohttp binds it, and a connection to the served URL reaches it."""

    async def bind_and_connect() -> None:
        app = web.Application()

        async def report_host(request: web.Request) -> web.Response:
            return web.json_response({"host": request.host})

        app.router.add_get("/who", report_host)
        runner = web.AppRunner(app)
        await runner.setup()
        site = web.TCPSite(runner, host, 0)
        try:
            await site.start()
        except OSError as exc:
            await runner.cleanup()
            pytest.skip(f"this host cannot bind {host}: {exc}")
        try:
            server = site._server
            assert server is not None
            port = server.sockets[0].getsockname()[1]
            url = default_served_url(host, port)
            async with (
                ClientSession(timeout=ClientTimeout(total=5)) as session,
                session.get(url + "/who") as response,
            ):
                assert response.status == 200
                assert await response.json() == {"host": urlsplit(url).netloc}
        finally:
            await runner.cleanup()

    asyncio.run(bind_and_connect())


@pytest.mark.integration
@pytest.mark.parametrize("tokens", [("admin",), ()])
def test_the_recipe_evaluation_token_is_its_own_and_opens_the_evaluation_routes_alone(
    idle_dispatcher, monkeypatch: pytest.MonkeyPatch, tmp_path, tokens: tuple[str, ...]
) -> None:
    """The recipe's evaluation calls run candidate code: the service hands them a token of their own, which the app
    accepts on the evaluation routes alone, never a service token. With auth off there is none."""
    from reef.config.settings import ServiceSettings
    from reef.deploy.server import startup as assembly

    seen: dict[str, object] = {}

    def build_dispatcher(settings, **kwargs):
        seen["recipe_token"] = kwargs["evaluation_token"]
        return idle_dispatcher

    from aiohttp.test_utils import TestClient, TestServer

    monkeypatch.setattr(assembly, "build_dispatcher", build_dispatcher)
    app = assembly.build_app(ServiceSettings(agent_record_dir=str(tmp_path), tokens=tokens))
    token = seen["recipe_token"]
    if tokens:
        assert isinstance(token, str) and token not in tokens
    else:
        assert token is None

    async def check() -> None:
        async with TestClient(TestServer(app)) as client:
            admin = {"Authorization": "Bearer admin"} if tokens else {}
            recipe = {"Authorization": f"Bearer {token}"} if token else {}
            assert (await client.get("/reef/scenarios", headers=admin)).status == 200
            assert (await client.get("/reef/scenarios", headers=recipe)).status == (401 if tokens else 200)
            route = "/reef/scenarios/absent/evaluation/v1/chat/completions"
            reference = await client.post(route, json={"model": "active", "messages": []}, headers=admin)
            evaluation = await client.post(route, json={"model": "active", "messages": []}, headers=recipe)
            assert reference.status == evaluation.status
            assert reference.status in (400, 404)
            if tokens:
                assert (await client.post(route, json={})).status == 401

    asyncio.run(check())
