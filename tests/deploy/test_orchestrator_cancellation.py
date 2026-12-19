"""Tests verifying orchestrator HTTP apps enable handler_cancellation on client disconnect."""

from pathlib import Path
from types import SimpleNamespace

from reef.deploy import orchestrator


def test_run_one_service_enables_handler_cancellation(monkeypatch) -> None:
    calls: list[dict] = []

    def fake_run_app(app, **kwargs) -> None:
        calls.append(kwargs)

    fake_listener = object()
    monkeypatch.setattr(
        orchestrator,
        "load_deployment",
        lambda config_path, overrides=None: SimpleNamespace(
            given={},
            resolved={"reef": {}},
            source="test",
            from_file=False,
            listener=fake_listener,
        ),
    )
    monkeypatch.setattr(orchestrator, "local_model_required", lambda resolved: False)
    monkeypatch.setattr(
        orchestrator,
        "service_config_from_mapping",
        lambda resolved: SimpleNamespace(host="127.0.0.1", port=8000),
    )
    monkeypatch.setattr("aiohttp.web.run_app", fake_run_app)
    monkeypatch.setattr("reef.deploy.server.services.build_service_app", lambda service, settings: object())

    assert orchestrator.run_one_service(None, None, "data") == 0
    assert calls == [{"sock": fake_listener, "handler_cancellation": True}]


def test_run_service_standalone_enables_handler_cancellation(monkeypatch, tmp_path: Path) -> None:
    calls: list[dict] = []

    def fake_run_app(app, **kwargs) -> None:
        calls.append(kwargs)

    monkeypatch.delenv("REEF_ROUTING_CONTROL_FILE", raising=False)
    monkeypatch.setattr(orchestrator, "inherited_listener", lambda environ: None)
    monkeypatch.setattr(orchestrator, "load_config", lambda path: {"reef": {}})
    monkeypatch.setattr(
        orchestrator,
        "service_config_from_mapping",
        lambda resolved: SimpleNamespace(host="127.0.0.1", port=9000, routing_manifest=None),
    )
    monkeypatch.setattr("reef.deploy.server.startup.build_app", lambda settings, lifecycle=None: object())
    monkeypatch.setattr("aiohttp.web.run_app", fake_run_app)
    config = tmp_path / "reef.yaml"
    config.write_text("reef: {}\n", encoding="utf-8")

    assert orchestrator.run_service(config) == 0
    assert calls == [{"host": "127.0.0.1", "port": 9000, "handler_cancellation": True}]
