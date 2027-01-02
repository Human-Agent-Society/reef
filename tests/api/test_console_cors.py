"""Browser access must preserve authentication and protect state-changing routes."""

import asyncio

import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer
from hypothesis import example, given, settings
from hypothesis import strategies as st

from reef.config.parsing import service_config_from_mapping
from reef.control.assembly import assemble_dispatcher
from reef.core.http.auth import create_authentication_middleware
from reef.core.http.cors import configure_browser_access
from reef.deploy.server import startup as assembly
from reef.storage.sql.scenario.sqlite import SQLiteScenarioStorage
from tests.support.coordination import memory_coordination

ORIGIN = "https://api.reefinfra.ai"


def make_client(origins=(ORIGIN,)):
    app = web.Application(middlewares=[create_authentication_middleware("local-secret")])
    calls = []

    async def mutation(request):
        calls.append(request.path)
        return web.json_response({"scenario": request.headers.get("x-reef-scenario")})

    async def stream(request):
        response = web.StreamResponse(
            headers={"content-type": "text/event-stream", "x-reef-artifact-id": "artifact-1"}
        )
        await response.prepare(request)
        await response.write(b"data: hello\n\n")
        await response.write_eof()
        return response

    app.router.add_post("/reef/train", mutation)
    app.router.add_get("/stream", stream)
    configure_browser_access(app, origins)
    return TestClient(TestServer(app)), calls


def test_preflight_needs_no_token_but_actual_request_does():
    async def run():
        client, calls = make_client()
        async with client:
            headers = {
                "Origin": ORIGIN,
                "Access-Control-Request-Method": "POST",
                "Access-Control-Request-Headers": "Authorization, Content-Type, X-Reef-Scenario",
                "Access-Control-Request-Private-Network": "true",
            }
            preflight = await client.options("/reef/train", headers=headers)
            assert preflight.status == 204
            assert preflight.headers["Access-Control-Allow-Origin"] == ORIGIN
            assert preflight.headers["Access-Control-Allow-Private-Network"] == "true"
            assert "Access-Control-Allow-Credentials" not in preflight.headers
            denied = await client.post("/reef/train", headers={"Origin": ORIGIN})
            assert denied.status == 401
            assert denied.headers["Access-Control-Allow-Origin"] == ORIGIN
            assert calls == []
            accepted = await client.post(
                "/reef/train",
                headers={"Origin": ORIGIN, "Authorization": "Bearer local-secret", "x-reef-scenario": "mine"},
            )
            assert accepted.status == 200
            assert await accepted.json() == {"scenario": "mine"}
            assert len(calls) == 1

    asyncio.run(run())


def test_untrusted_origins_cannot_execute_even_simple_requests():
    async def run():
        client, calls = make_client()
        async with client:
            for origin in ("https://evil.example", "https://api.reefinfra.ai.evil.example", "null"):
                response = await client.post(
                    "/reef/train", headers={"Origin": origin, "Authorization": "Bearer local-secret"}
                )
                assert response.status == 403
                assert "Access-Control-Allow-Origin" not in response.headers
                body = await response.json()
                assert body["error"]["code"] == "forbidden" and body["request_id"] == response.headers["X-Request-ID"]
            assert calls == []
            # Existing SDKs have no Origin and retain their prior behavior.
            response = await client.post("/reef/train", headers={"Authorization": "Bearer local-secret"})
            assert response.status == 200
            assert "Access-Control-Allow-Origin" not in response.headers

    asyncio.run(run())


def test_untrusted_origin_on_a_model_route_answers_plain_text_403():
    from reef.core.http.errors import MODEL_ROUTES

    async def run():
        app = web.Application(middlewares=[create_authentication_middleware("local-secret")])

        async def model_call(request):
            return web.json_response({"ok": True})

        route = app.router.add_post("/v1/chat/completions", model_call)
        app[MODEL_ROUTES] = {route}
        configure_browser_access(app, (ORIGIN,))
        async with TestClient(TestServer(app)) as client:
            response = await client.post(
                "/v1/chat/completions",
                headers={"Origin": "https://evil.example", "Authorization": "Bearer local-secret"},
            )
            assert response.status == 403
            assert response.content_type == "text/plain"
            assert await response.text() == "console origin is not allowed"

    asyncio.run(run())


def test_preflight_rejects_unlisted_headers_and_methods():
    async def run():
        client, calls = make_client()
        async with client:
            for method, header in (("PATCH", "authorization"), ("POST", "x-forwarded-host")):
                response = await client.options(
                    "/reef/train",
                    headers={
                        "Origin": ORIGIN,
                        "Access-Control-Request-Method": method,
                        "Access-Control-Request-Headers": header,
                    },
                )
                assert response.status == 403
                assert "Access-Control-Allow-Methods" not in response.headers
                assert (await response.json())["error"]["code"] == "forbidden"
            assert calls == []

    asyncio.run(run())


def test_preflight_allows_conditional_delete_with_if_match():
    async def run():
        client, calls = make_client()
        async with client:
            preflight = await client.options(
                "/reef/namespaces/acme/data/sets/benchmark/daily",
                headers={
                    "Origin": ORIGIN,
                    "Access-Control-Request-Method": "DELETE",
                    "Access-Control-Request-Headers": "authorization, if-match",
                },
            )
            assert preflight.status == 204
            allowed = {name.strip().lower() for name in preflight.headers["Access-Control-Allow-Headers"].split(",")}
            assert {"authorization", "if-match"} <= allowed
            assert "DELETE" in preflight.headers["Access-Control-Allow-Methods"]
            assert calls == []

    asyncio.run(run())


@given(
    segment=st.sampled_from(("imports", "exports")),
    others=st.lists(st.sampled_from(("Authorization", "Content-Type", "X-Forwarded-Host")), unique=True),
    place=st.integers(0, 3),
    name=st.sampled_from(("Idempotency-Key", "idempotency-key", "IDEMPOTENCY-KEY")),
)
@example(segment="imports", others=[], place=0, name="idempotency-key")
@settings(max_examples=30, deadline=None)
def test_preflight_of_a_transfer_allows_its_key_beside_any_allowed_headers(segment, others, place, name):
    requested = [*others[:place], name, *others[place:]]

    async def run():
        client, calls = make_client()
        async with client:
            preflight = await client.options(
                f"/reef/namespaces/acme/data/{segment}",
                headers={
                    "Origin": ORIGIN,
                    "Access-Control-Request-Method": "POST",
                    "Access-Control-Request-Headers": ", ".join(requested),
                },
            )
            assert calls == []
            return preflight.status, preflight.headers.get("Access-Control-Allow-Headers", "")

    status, allowed = asyncio.run(run())
    refused = "X-Forwarded-Host" in others
    assert status == (403 if refused else 204)
    assert refused or {value.lower() for value in requested} <= set(allowed.split(", "))


def test_streaming_responses_and_errors_have_cors_headers():
    async def run():
        client, _ = make_client()
        async with client:
            response = await client.get("/stream", headers={"Origin": ORIGIN, "Authorization": "Bearer local-secret"})
            assert response.status == 200
            assert response.headers["Access-Control-Allow-Origin"] == ORIGIN
            exposed = response.headers["Access-Control-Expose-Headers"].lower().split(",")
            assert {"etag", "x-reef-agent-record-id", "x-reef-artifact-id"} <= {name.strip() for name in exposed}
            assert "Origin" in response.headers.getall("Vary")
            assert await response.text() == "data: hello\n\n"
            response = await client.get("/missing", headers={"Origin": ORIGIN, "Authorization": "Bearer local-secret"})
            assert response.status == 404
            assert response.headers["Access-Control-Allow-Origin"] == ORIGIN

    asyncio.run(run())


# Fixes: 8b8309cdb
@settings(max_examples=12, deadline=None)
@given(
    st.builds(
        lambda scheme, port: f"{scheme}://client.example:{port}",
        st.sampled_from(["https", "http"]),
        st.integers(1, 65535),
    )
)
@example(ORIGIN)
@example("http://localhost:8000")
@example("https://console.example")
def test_browser_access_is_disabled_by_default(origin):
    async def run():
        client, calls = make_client(())
        async with client:
            preflight = await client.options(
                "/reef/train", headers={"Origin": origin, "Access-Control-Request-Method": "POST"}
            )
            assert preflight.status == 403
            assert "Access-Control-Allow-Origin" not in preflight.headers
            assert (await preflight.json())["error"]["code"] == "forbidden"
            simple = await client.post(
                "/reef/train",
                headers={
                    "Origin": origin,
                    "Authorization": "Bearer local-secret",
                    "Content-Type": "text/plain",
                },
                data="{}",
            )
            assert simple.status == 403
            assert "Access-Control-Allow-Origin" not in simple.headers
            assert (await simple.json())["error"]["code"] == "forbidden"
            assert calls == []
            non_browser = await client.post("/reef/train", headers={"Authorization": "Bearer local-secret"})
            assert non_browser.status == 200
            assert calls == ["/reef/train"]
            assert "Access-Control-Allow-Origin" not in non_browser.headers

    asyncio.run(run())


def test_unauthenticated_app_with_empty_console_origins_refuses_foreign_origin(dispatcher_stack, monkeypatch):
    dispatcher = dispatcher_stack.enter_context(
        assemble_dispatcher(scenario_storage=SQLiteScenarioStorage(), coordination=memory_coordination()).start()
    )
    monkeypatch.setattr(assembly, "build_dispatcher", lambda *args, **kwargs: dispatcher)
    settings = service_config_from_mapping({"reef": {}})

    async def run():
        async with TestClient(TestServer(assembly.build_app(settings))) as client:
            denied = await client.post(
                "/reef/scenarios",
                headers={"Origin": "https://other.example", "Content-Type": "text/plain"},
                data='{"name": "from-another-origin", "serves": false}',
            )
            assert denied.status == 403
            assert "Access-Control-Allow-Origin" not in denied.headers
            assert (await denied.json())["error"]["code"] == "forbidden"
            listed = await client.get("/reef/scenarios")
            assert listed.status == 200
            assert [row["scenario"] for row in (await listed.json())["scenarios"]] == []

            allowed = await client.post(
                "/reef/scenarios",
                headers={"Content-Type": "text/plain"},
                data='{"name": "from-local-client", "serves": false}',
            )
            assert allowed.status == 201
            listed_after = await client.get("/reef/scenarios")
            assert [row["scenario"] for row in (await listed_after.json())["scenarios"]] == ["from-local-client"]

    asyncio.run(run())


def test_standalone_services_enforce_console_origins(tmp_path):
    from dataclasses import replace

    from reef.config.settings import ServiceSettings
    from reef.deploy.orchestrator import resolve_deployment_config
    from reef.deploy.server.services import build_service_app

    base = ServiceSettings(
        agent_record_dir=str(tmp_path / "records"),
        artifact_work_dir=str(tmp_path / "work"),
        artifact_cache_dir=str(tmp_path / "cache"),
        artifact_backend={
            "module": "tests.support.artifact_backend_plugin:MemoryArtifactBackend",
            "config": {"label": "memory"},
        },
        tokens=("local-secret",),
    )
    raw_training = {
        "inference": {},
        "training": {"backend": "tests.support.training_deployment:LocalDeployment"},
    }
    training_cfg, _ = resolve_deployment_config(raw_training, None, tmp_path / "serve.yaml")
    training_settings = replace(
        service_config_from_mapping(training_cfg),
        agent_record_dir=base.agent_record_dir,
        artifact_work_dir=base.artifact_work_dir,
        artifact_cache_dir=base.artifact_cache_dir,
        artifact_backend=base.artifact_backend,
        tokens=base.tokens,
    )

    async def run():
        for service_name, cfg in (
            ("inference", base),
            ("evaluation", base),
            ("training", training_settings),
        ):
            app = build_service_app(service_name, cfg, environ={})
            async with TestClient(TestServer(app)) as client:
                denied = await client.get("/healthz", headers={"Origin": "https://other.example"})
                assert denied.status == 403
                assert "Access-Control-Allow-Origin" not in denied.headers
                assert (await denied.json())["error"]["code"] == "forbidden"
                ok = await client.get("/healthz")
                assert ok.status == 200

        inference_empty = build_service_app("inference", base, environ={})
        async with TestClient(TestServer(inference_empty)) as client:
            model_denied = await client.post(
                "/v1/chat/completions",
                headers={"Origin": "https://other.example", "Authorization": "Bearer local-secret"},
                json={},
            )
            assert model_denied.status == 403
            assert model_denied.content_type == "text/plain"
            assert await model_denied.text() == "console origin is not allowed"

        inference_allowed = build_service_app("inference", replace(base, console_origins=(ORIGIN,)), environ={})
        async with TestClient(TestServer(inference_allowed)) as client:
            preflight = await client.options(
                "/v1/chat/completions",
                headers={"Origin": ORIGIN, "Access-Control-Request-Method": "POST"},
            )
            assert preflight.status == 204
            assert preflight.headers["Access-Control-Allow-Origin"] == ORIGIN
            unlisted = await client.post(
                "/v1/chat/completions",
                headers={"Origin": "https://other.example", "Authorization": "Bearer local-secret"},
                json={},
            )
            assert unlisted.status == 403

    asyncio.run(run())


@pytest.mark.parametrize(
    "origins",
    [
        ["*"],
        ["null"],
        ["https://api.reefinfra.ai/"],
        ["https://name:secret@example.com"],
        ["https://example.com?a=1"],
        ["https://example.com#fragment"],
        ["https://example.com:bad"],
        [12],
        ORIGIN,
    ],
)
def test_config_rejects_non_origins(origins):
    with pytest.raises(ValueError):
        service_config_from_mapping({"reef": {"console_origins": origins}})


def test_config_defaults_and_explicit_origins():
    assert service_config_from_mapping({"reef": {}}).console_origins == ()
    assert service_config_from_mapping(
        {"reef": {"console_origins": [ORIGIN, "http://localhost:3000", ORIGIN]}}
    ).console_origins == (ORIGIN, "http://localhost:3000")


def test_serve_settings_enable_browser_access_on_real_scenario_routes(dispatcher_stack, monkeypatch):
    dispatcher = dispatcher_stack.enter_context(
        assemble_dispatcher(scenario_storage=SQLiteScenarioStorage(), coordination=memory_coordination()).start()
    )
    dispatcher.lifecycle.registry.get_or_create("existing-local")
    monkeypatch.setattr(assembly, "build_dispatcher", lambda *args, **kwargs: dispatcher)
    settings = service_config_from_mapping({"reef": {"tokens": ["local-secret"], "console_origins": [ORIGIN]}})

    async def run():
        async with TestClient(TestServer(assembly.build_app(settings))) as client:
            preflight = await client.options(
                "/reef/scenarios",
                headers={"Origin": ORIGIN, "Access-Control-Request-Method": "GET"},
            )
            assert preflight.status == 204
            assert preflight.headers["Access-Control-Allow-Origin"] == ORIGIN
            denied = await client.get("/reef/scenarios", headers={"Origin": ORIGIN})
            assert denied.status == 401
            response = await client.get(
                "/reef/scenarios", headers={"Origin": ORIGIN, "Authorization": "Bearer local-secret"}
            )
            assert response.status == 200
            assert response.headers["Access-Control-Allow-Origin"] == ORIGIN
            assert [row["scenario"] for row in (await response.json())["scenarios"]] == ["existing-local"]

    asyncio.run(run())


@pytest.mark.property
@given(st.ip_addresses(), st.lists(st.text("abcXYZ", min_size=1, max_size=8), max_size=3), st.integers(1, 65535))
def test_host_headers_round_trip_allowed_names_and_accept_ip_literals(address, labels, port):
    from reef.core.http.origins import host_header_allowed

    local = ".".join([*labels, "LOCALHOST"])
    foreign = f"{local}.example"
    settings = service_config_from_mapping({"reef": {"allowed_hosts": [foreign, foreign.lower() + "."]}})
    assert settings.allowed_hosts == (foreign.lower(),)
    allowed = frozenset(settings.allowed_hosts)
    for value in (str(address), address.exploded):
        literal = value if address.version == 4 else f"[{value}]"
        assert host_header_allowed(literal, frozenset())
        assert host_header_allowed(f"{literal}:{port}", frozenset())
        assert not host_header_allowed(f"{literal}:0", allowed)
        assert not host_header_allowed(f"{literal}:{port + 65535}", allowed)
    assert not host_header_allowed(f"{address}.example", allowed)
    assert not host_header_allowed("evil-localhost", allowed)
    for suffix in ("", ".", f":{port}", f".:{port}"):
        assert host_header_allowed(local + suffix, frozenset())
        assert not host_header_allowed(foreign + suffix, frozenset())
        assert host_header_allowed(foreign + suffix, allowed)
    with pytest.raises(ValueError):
        service_config_from_mapping({"reef": {"allowed_hosts": [foreign, f"{foreign}:{port}"]}})


@pytest.mark.parametrize(
    "host",
    [
        "",
        " ",
        "*",
        "bad host",
        "https://reef.example",
        ".localhost",
        "a..localhost",
        "localhost..",
        "127.0.0.1.",
        "[127.0.0.1]",
        "[::1",
        "[::1]extra",
        "localhost:",
        "localhost:0",
        "localhost:99999",
        "localhost:" + "9" * 4301,
        "localhost:" + "0" * 4301,
        "localhost:" + "0" * 4300 + "99999",
        "[::1]:" + "9" * 4301,
        "localhost:abc",
        "localhost:80:80",
        "evil@localhost",
        "localhost/path",
        "localhost?q",
        "*.localhost",
        "fe80::1%eth0",
        "[fe80::1%eth0]",
        "a" * 64 + ".example",
        "a" * 63 + "." + "b" * 63 + "." + "c" * 63 + "." + "d" * 62,
        "ü" * 255,
        "ü" * 300,
        "bücher.example..",
        "127.0.0.1\u3002",
        "127\u30020\u30020\u30021",
        "a.example\u3002.",
        "a\uff0fb.example",
        "a\uff1ab.example",
        "a\uff20b.example",
        "a\uff3bb.example",
    ],
)
def test_malformed_hosts_are_invalid_even_when_explicitly_allowed(host):
    from reef.core.http.origins import host_header_allowed

    assert not host_header_allowed(host, frozenset())
    with pytest.raises(ValueError):
        service_config_from_mapping({"reef": {"allowed_hosts": ["valid.example", host]}})


@pytest.mark.property
@given(st.from_regex(r"[a-z]+\.example", fullmatch=True) | st.lists(st.none() | st.integers(), min_size=1))
def test_allowed_hosts_requires_a_list_of_strings(hosts):
    with pytest.raises(ValueError):
        service_config_from_mapping({"reef": {"allowed_hosts": hosts}})


def test_config_defaults_and_normalizes_allowed_hosts():
    assert service_config_from_mapping({"reef": {}}).allowed_hosts == ()
    assert service_config_from_mapping(
        {
            "reef": {
                "allowed_hosts": [
                    "Reef.Internal.",
                    "reef.internal",
                    "bücher.example",
                    "BÜCHER.EXAMPLE.",
                    "xn--bcher-kva.example",
                    "my_service.internal",
                    "10.0.0.5",
                    "[::1]",
                    "0:0:0:0:0:0:0:1",
                ]
            }
        }
    ).allowed_hosts == ("reef.internal", "xn--bcher-kva.example", "my_service.internal", "10.0.0.5", "::1")
    # An unbracketed IPv6 literal belongs in config but not in HTTP Host.
    from reef.core.http.origins import host_header_allowed

    assert not host_header_allowed("::1", frozenset({"::1"}))


def test_host_header_normalizes_idna_and_accepts_leading_zero_ports(monkeypatch):
    import idna

    from reef.core.http.origins import allowed_request_hostnames, host_header_allowed, normalize_dns_hostname

    assert host_header_allowed("localhost:080", frozenset())
    assert normalize_dns_hostname("bücher.example.") == "xn--bcher-kva.example"
    assert normalize_dns_hostname("bücher.example..") is None
    assert normalize_dns_hostname("my_service.internal") == "my_service.internal"
    for allowed in (
        allowed_request_hostnames((), extra_hosts=("bücher.example",)),
        allowed_request_hostnames(("https://bücher.example",)),
        allowed_request_hostnames((), bind_host="bücher.example"),
    ):
        assert allowed == frozenset({"xn--bcher-kva.example"})
        for host in (
            "xn--bcher-kva.example",
            "XN--BCHER-KVA.EXAMPLE:8900",
            "bücher.example",
            "BÜCHER.EXAMPLE.",
        ):
            assert host_header_allowed(host, allowed), host
        assert not host_header_allowed("evil.example", allowed)

    # Non-transitional UTS 46 / IDNA2008 keeps ß distinct from ss across all allowlist sources.
    for allowed in (
        allowed_request_hostnames((), extra_hosts=("faß.example",)),
        allowed_request_hostnames(("https://faß.example",)),
        allowed_request_hostnames((), bind_host="faß.example"),
    ):
        assert allowed == frozenset({"xn--fa-hia.example"})
        assert host_header_allowed("xn--fa-hia.example", allowed)
        assert host_header_allowed("faß.example", allowed)
        assert not host_header_allowed("fass.example", allowed)

    # Overlong non-ASCII hostnames are rejected before calling idna.encode.
    def fail_encode(*args, **kwargs):
        raise AssertionError("idna.encode must not be called for hostnames longer than 254 characters")

    monkeypatch.setattr(idna, "encode", fail_encode)
    assert normalize_dns_hostname("ü" * 255) is None
    assert not host_header_allowed("ü" * 300, frozenset())


def test_unauthenticated_services_enforce_host_header_protection(tmp_path):
    from dataclasses import replace

    from reef.config.settings import ServiceSettings
    from reef.control.api.app import create_harness_app
    from reef.core.http.auth import Caller, RequestAuthorizer
    from reef.deploy.orchestrator import resolve_deployment_config
    from reef.deploy.server.services import build_service_app

    class AllowAllAuthorizer(RequestAuthorizer):
        async def authorize(self, request, route, target):
            return Caller(principal="external", admin=False)

    base = ServiceSettings(
        agent_record_dir=str(tmp_path / "records"),
        artifact_work_dir=str(tmp_path / "work"),
        artifact_cache_dir=str(tmp_path / "cache"),
        artifact_backend={
            "module": "tests.support.artifact_backend_plugin:MemoryArtifactBackend",
            "config": {"label": "memory"},
        },
        tokens=(),
        host="0.0.0.0",
    )
    raw_training = {
        "inference": {},
        "training": {"backend": "tests.support.training_deployment:LocalDeployment"},
    }
    training_cfg, _ = resolve_deployment_config(raw_training, None, tmp_path / "serve.yaml")
    training_settings = replace(
        service_config_from_mapping(training_cfg),
        agent_record_dir=base.agent_record_dir,
        artifact_work_dir=base.artifact_work_dir,
        artifact_cache_dir=base.artifact_cache_dir,
        artifact_backend=base.artifact_backend,
        tokens=(),
        host="0.0.0.0",
    )

    async def run():
        for service_name, cfg in (
            ("control", base),
            ("data", base),
            ("inference", base),
            ("training", training_settings),
            ("evaluation", base),
        ):
            app = build_service_app(service_name, cfg, environ={})
            async with TestClient(TestServer(app)) as client:
                denied = await client.get("/healthz", headers={"Host": "evil.example"})
                assert denied.status == 403, service_name
                body = await denied.json()
                assert body["error"]["code"] == "forbidden", service_name
                for allowed_host in ("localhost:8900", "sub.localhost", "127.0.0.1:8900", "[::1]:8900"):
                    ok = await client.get("/healthz", headers={"Host": allowed_host})
                    assert ok.status == 200, (service_name, allowed_host)

        # Harness service app directly (without requiring a full harness recipe config).
        harness_dispatcher = assemble_dispatcher(
            scenario_storage=SQLiteScenarioStorage(),
            coordination=memory_coordination(),
            components=frozenset({"harness"}),
        ).start()
        harness_app = create_harness_app(harness_dispatcher, tokens=(), bind_host="::")
        async with TestClient(TestServer(harness_app)) as client:
            denied = await client.get("/healthz", headers={"Host": "evil.example"})
            assert denied.status == 403
            assert (await denied.json())["error"]["code"] == "forbidden"
            ok = await client.get("/healthz", headers={"Host": "localhost"})
            assert ok.status == 200

        # Model route refuses foreign Host with plain text 403.
        inference_app = build_service_app("inference", base, environ={})
        async with TestClient(TestServer(inference_app)) as client:
            model_denied = await client.post("/v1/chat/completions", headers={"Host": "evil.example"}, json={})
            assert model_denied.status == 403
            assert model_denied.content_type == "text/plain"
            assert await model_denied.text() == "host header is not allowed"

        # Configured console_origins, allowed_hosts, and non-wildcard bind_host (including IDNA names) are accepted.
        configured = replace(
            base,
            console_origins=("https://console.example",),
            allowed_hosts=("internal.example", "bücher.example", "faß.example"),
            host="bound.example",
        )
        configured_app = build_service_app("evaluation", configured, environ={})
        async with TestClient(TestServer(configured_app)) as client:
            for host in (
                "console.example:8900",
                "internal.example:8900",
                "bound.example:8900",
                "internal.example.",
                "xn--bcher-kva.example:8900",
                "XN--BCHER-KVA.EXAMPLE",
                "xn--fa-hia.example:8900",
            ):
                ok = await client.get("/healthz", headers={"Host": host})
                assert ok.status == 200, host
            for host in ("evil.example", "fass.example", "localhost:" + "9" * 4301):
                denied = await client.get("/healthz", headers={"Host": host})
                assert denied.status == 403, host
                assert (await denied.json())["error"]["code"] == "forbidden"

        # Authenticated deployments (tokens or custom authorizer) do not block DNS Host headers.
        token_app = build_service_app("evaluation", replace(base, tokens=("local-secret",)), environ={})
        async with TestClient(TestServer(token_app)) as client:
            ok = await client.get("/healthz", headers={"Host": "evil.example"})
            assert ok.status == 200
        custom_auth_app = build_service_app("control", base, environ={}, authorizer=AllowAllAuthorizer())
        async with TestClient(TestServer(custom_auth_app)) as client:
            ok = await client.get("/healthz", headers={"Host": "evil.example"})
            assert ok.status == 200
            scenarios = await client.get("/reef/scenarios", headers={"Host": "evil.example"})
            assert scenarios.status == 200

    asyncio.run(run())


def test_duplicate_host_header_is_rejected_when_unauthenticated():
    from aiohttp.test_utils import make_mocked_request
    from multidict import CIMultiDict

    from reef.core.http.web import service_application

    async def run():
        app = service_application()

        async def ok_handler(request):
            return web.json_response({"ok": True})

        configure_browser_access(app, ())
        middleware = app.middlewares[0]
        request = make_mocked_request(
            "GET",
            "/healthz",
            headers=CIMultiDict([("Host", "localhost"), ("Host", "evil.example")]),
            app=app,
        )
        with pytest.raises(web.HTTPError) as exc_info:
            await middleware(request, ok_handler)
        assert exc_info.value.status == 403

    asyncio.run(run())


def test_queue_routes_exempt_from_host_check_unless_enforced(tmp_path):
    from reef.config.settings import ServiceSettings
    from reef.core.http.auth import QUEUE_ROUTES
    from reef.core.http.web import service_application
    from reef.data.app import create_data_app

    base = ServiceSettings(
        agent_record_dir=str(tmp_path / "records"),
        artifact_work_dir=str(tmp_path / "work"),
        artifact_cache_dir=str(tmp_path / "cache"),
        artifact_backend={
            "module": "tests.support.artifact_backend_plugin:MemoryArtifactBackend",
            "config": {"label": "memory"},
        },
        tokens=(),
        host="0.0.0.0",
    )

    async def run():
        dispatcher = assembly.build_dispatcher(base, environ={}, components=frozenset({"data"}))
        data_app = create_data_app(dispatcher, tokens=None, internal_api=("dep", {"control": "secret"}))
        async with TestClient(TestServer(data_app)) as client:
            # Queue route with a DNS Host reaches queue auth instead of hitting the Host check.
            unauth = await client.get("/internal/v1/training/jobs/missing", headers={"Host": "data.example"})
            assert unauth.status == 401
            assert (await unauth.json())["error"]["code"] == "unauthenticated"
            authed = await client.get(
                "/internal/v1/training/jobs/missing",
                headers={
                    "Host": "data.example",
                    "Authorization": "Bearer secret",
                    "X-Reef-Deployment": "dep",
                },
            )
            assert authed.status == 404
            # Public data route, /healthz, and unmatched 404 routes still reject foreign Host headers.
            for path in ("/reef/scenarios", "/healthz", "/does-not-exist"):
                denied = await client.get(path, headers={"Host": "evil.example"})
                assert denied.status == 403, path
                assert (await denied.json())["error"]["code"] == "forbidden"

        # Explicit enforce_host=True still enforces the Host check on QUEUE_ROUTES.
        enforced_app = service_application()

        async def queue_handler(request):
            return web.json_response({"ok": True})

        route = enforced_app.router.add_get("/internal/v1/check", queue_handler)
        enforced_app[QUEUE_ROUTES] = {route}
        configure_browser_access(enforced_app, (), enforce_host=True)
        async with TestClient(TestServer(enforced_app)) as client:
            denied = await client.get("/internal/v1/check", headers={"Host": "data.example"})
            assert denied.status == 403
            assert (await denied.json())["error"]["code"] == "forbidden"

    asyncio.run(run())
