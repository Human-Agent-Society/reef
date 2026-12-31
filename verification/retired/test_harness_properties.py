"""Replay the removed harness installer and its client's session and report flows on their fixed revisions."""

import asyncio
import hashlib
import io
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
import uuid
from collections import namedtuple
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock
from urllib.parse import quote

import pytest
import yaml
from hypothesis import example, given, settings
from hypothesis import strategies as st

from verification.retired.snapshot import functions, source

INSTALLER = "reef/service/install_script.py"
WRAPPER = "reef/harness/client/wrapper.py"
names = st.from_regex("[a-z][a-z0-9]{1,10}", fullmatch=True)


# Fixes: 03d5c1be5
@settings(max_examples=24, deadline=None)
@given(st.lists(names, unique=True, min_size=1, max_size=6), st.integers(1, 6))
def test_compose_location_follows_the_deepest_relocated_parent(parts, levels):
    installer = functions(
        "03d5c1be5234c2ed202e6b64c2e6d2adf4170a93",
        INSTALLER,
        ("_compose_env_var",),
        PurePosixPath=PurePosixPath,
        DescriptorError=ValueError,
    )
    root = "/".join(parts[:levels])
    config = SimpleNamespace(path="/".join([*parts, "profile", "config.json"]))
    env = {"ROOT": "{root}/" + parts[0], "AGENT": "{root}/" + root, "CACHE": "{root}/cache-data"}
    descriptor = SimpleNamespace(config_targets={"primary": config}, env=env)
    assert installer._compose_env_var(descriptor) == ("ROOT" if root == parts[0] else "AGENT", root)


# Fixes: 4a4963a55, a13aa423c, a0a434345
@settings(max_examples=8, deadline=None)
@given(st.text(alphabet="abc 123-_$'\"", min_size=1, max_size=18), names)
@example('a $label in "quotes"', "demo")
def test_reinstall_relinks_the_pinned_wrapper_and_passes_the_scenario_literally(scenario, adapter):
    """Install twice in the same home with a different target between the two installations."""
    installer = functions(
        "4a4963a55899a287b9c7aa4982b7361448093360",
        INSTALLER,
        ("_wrapper_lines", "_python_lines", "_wrapper_quoted", "_double_quoted"),
    )
    wrapper = installer._wrapper_lines(
        SimpleNamespace(name=adapter, binary=adapter), "AGENT_DIR", "tree", "v1", scenario
    )
    script = "\n".join([*installer._python_lines(), *wrapper])
    with TemporaryDirectory() as tmp:
        home = Path(tmp).resolve()
        # A local interpreter double records the generated wrapper's environment and command line.
        python = home / "python3"
        python.write_text(
            '#!/bin/sh\nif [ "$1" = -c ]; then echo "$0"; exit 0; fi\nprintf "%s\\n" "$REEF_HARNESS_SCENARIO" "$@"\n'
        )
        python.chmod(0o700)
        env = {"PATH": f"{home}:/usr/bin:/bin", "BINARY": str(home / adapter), "HOME": str(home)}
        link = home / ".local/bin" / f"reef-{adapter}"
        for dest in ("original", "other", "original"):
            subprocess.run(["sh", "-ec", script], cwd=home, env={**env, "DEST": dest}, check=True, capture_output=True)
            assert link.resolve() == home / dest / link.name
        call = subprocess.run(
            [str(link), "doctor"], env={"PATH": "/usr/bin:/bin"}, text=True, capture_output=True, check=True
        )
        assert call.stdout.splitlines() == [scenario, "-P", "-m", "reef.harness.client.wrapper", "doctor"]


# Fixes: 83cc38eac, 40d4c6ccb
@settings(max_examples=7, deadline=None)
@given(st.booleans(), st.booleans(), names)
def test_reinstall_updates_the_binding_and_warns_only_when_a_required_token_is_missing(expected, supplied, model):
    installer = functions(
        "83cc38eac83b30916bf75af906885bdc54621bac",
        INSTALLER,
        ("_binding_lines", "_write_file_block", "_double_quoted", "_single_quoted", "_heredoc_delimiter"),
        hashlib=hashlib,
        TOKEN_PLACEHOLDER="__REEF_TOKEN__",
        NO_TOKEN_API_KEY="no-key",
    )
    with TemporaryDirectory() as tmp:
        env = {"DEST": tmp, "PYTHON": sys.executable, "PATH": os.defpath}
        if supplied:
            env["REEF_TOKEN"] = "example"
        for version in ("first", model):
            config = {"model": version, "api_key": "__REEF_TOKEN__"}
            script = "\n".join(installer._binding_lines({"binding.json": json.dumps(config)}, expected))
            result = subprocess.run(["sh", "-ec", script], env=env, text=True, capture_output=True, check=True)
            assert ("REEF_TOKEN is not set" in result.stderr) == (expected and not supplied)
            binding = Path(tmp) / "binding.json"
            assert json.loads(binding.read_text()) == {
                "model": version,
                "api_key": "example" if supplied else "no-key",
            }
            assert binding.stat().st_mode & 0o077 == 0


# Fixes: 1c694e4d5
@settings(max_examples=24, deadline=None)
@given(st.one_of(st.none(), names))
def test_the_builtin_reefine_profile_uses_only_the_configured_token(value):
    revision = "1c694e4d58be32d1653756fd0f2f53095bfdf66f"
    profile = yaml.safe_load(source(revision, "reef/service/profiles/reefine.yaml"))
    config = functions(
        revision,
        "reef/service/deploy/config_utils.py",
        ("_deep_interp_env",),
        _ENV_VAR_RE=re.compile(r"\$\{(\w+)(:\?)?\}"),
    )
    env = {} if value is None else {"REEF_TOKEN": value}
    assert config._deep_interp_env(profile, env, {})["reef"]["token"] == (value or "")


# Fixes: 948976a1f
@settings(max_examples=12, deadline=None)
@given(names, st.booleans())
def test_another_shell_can_use_the_installed_binding_or_an_explicit_override(value, override):
    env = {"REEF_TOKEN": "override"} if override else {}
    binding = SimpleNamespace(path=["reef", "apiKey"])
    client = functions(
        "948976a1fe73419ecc12874a5eb48bc0734492a4",
        WRAPPER,
        ("_reef_token", "_extract_reef_token", "_parse_binding_file"),
        os=SimpleNamespace(environ=env),
        Path=Path,
        get_adapter=lambda adapter: adapter,
        _bindings=lambda descriptor, placeholder: [binding],
        _binding_file=lambda descriptor, directory, target: directory / "models.json",
        Mapping=Mapping,
        json=json,
        yaml=yaml,
        WrapperError=RuntimeError,
    )
    with TemporaryDirectory() as tmp:
        providers = {"sample": {"apiKey": "other"}, "reef": {"apiKey": value}}
        (Path(tmp) / "models.json").write_text(json.dumps(providers))
        assert client._reef_token("pi", tmp) == ("override" if override else value)


# Fixes: 5aa1b950d
@settings(max_examples=10, deadline=None)
@given(names, st.integers(1, 20), st.integers(0, 6))
def test_doctor_reads_the_release_catalog_once_and_skips_pending_rows(scenario, served, pending):
    rows = [{"release_id": f"id{i}", "pending": i > served} for i in range(1, served + pending + 1)]
    fetch = Mock(return_value=io.BytesIO(json.dumps({"releases": rows}).encode()))
    printer = Mock()
    client = functions(
        "5aa1b950dd17e12ccc3aa65ae0a2cad2f1ae852b",
        WRAPPER,
        ("doctor", "_doctor_row", "_strip_v1", "_reef_headers"),
        sys=sys,
        Path=Path,
        json=json,
        Mapping=Mapping,
        urllib=SimpleNamespace(request=SimpleNamespace(Request=urllib.request.Request, urlopen=fetch)),
        _extract_reef_url=lambda *args: "http://reef.invalid/v1",
        _reef_token=lambda *args: None,
        _installed_release=lambda directory: f"id{served}",
        get_adapter=lambda name: SimpleNamespace(client_tools=()),
        print=printer,
        subprocess=SimpleNamespace(run=lambda *args, **kwargs: SimpleNamespace(returncode=0, stdout="ok")),
    )
    assert client.doctor(scenario, "pi", "root", sys.executable) == 0
    fetch.assert_called_once()
    request = fetch.call_args.args[0]
    assert request.full_url == "http://reef.invalid/reef/harness/releases"
    assert request.get_header("X-reef-scenario") == scenario
    assert "installed, the served head" in printer.call_args.args[0]


# Fixes: 5c20b2ac0, 7461fc9a5, 49d6a7261
@settings(max_examples=12, deadline=None)
@given(st.lists(names, min_size=2, max_size=4))
def test_repeated_runs_keep_sessions_and_replaced_settings_and_prefer_the_agent_directory(values):
    """Exercise the session setup and cleanup with a stand-in for the interactive binary."""
    state = namedtuple("State", "path kind")
    adapter = SimpleNamespace(
        compose_relocation=lambda: ("APP_HOME", "agent"),
        client_env={},
        client_state=(state("agent/sessions", "directory"), state("agent/settings", "file")),
    )
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        compose = root / "agent"
        compose.mkdir()
        binary = root / "bin" / "agent"
        seen = []

        def session(args, env):
            directory = Path(env["APP_HOME"])
            assert env["PATH"].split(os.pathsep)[0] == str(binary.resolve().parent)
            assert len(list((directory / "sessions").iterdir())) == len(seen)
            if seen:
                assert (directory / "settings").read_text() == seen[-1]
            (directory / "sessions" / str(len(seen))).write_text(args[1])
            new = directory / "settings.next"
            new.write_text(args[1])
            new.replace(directory / "settings")
            seen.append(args[1])
            return SimpleNamespace(returncode=0)

        client = functions(
            "5c20b2ac0a8071dedbcfbece8757c93585c4ffe2",
            WRAPPER,
            ("run_agent", "_create_temp_composition"),
            PurePosixPath=PurePosixPath,
            Path=Path,
            os=os,
            sys=sys,
            shutil=shutil,
            tempfile=tempfile,
            uuid=uuid,
            get_adapter=lambda name: adapter,
            CaptureProxy=Mock(),
            subprocess=SimpleNamespace(run=session),
            _reef_url_of=Mock(return_value="http://reef.invalid"),
            _reef_token=Mock(return_value=None),
            _read_release_info=Mock(return_value={}),
            _read_env_file=Mock(return_value={}),
            _unmet=Mock(return_value=[]),
            _installed_release=Mock(return_value="v1"),
            _rewrite_config=Mock(),
        )
        for value in values:
            with pytest.raises(SystemExit) as exited:
                client.run_agent(str(binary), str(compose), "demo", "app", "APP_HOME", [value])
            assert exited.value.code == 0
        assert seen == values
        assert (compose / "settings").read_text() == values[-1]


# Fixes: ba4d42f8d
@settings(max_examples=12, deadline=None)
@given(st.lists(names, min_size=1, max_size=6, unique=True), st.text(max_size=15))
def test_sessions_copy_only_installed_files_into_the_personal_cache(names, text):
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        cache = root / "cache"
        compose = root / "tree"
        compose.mkdir()
        paths = [PurePosixPath(name + ".md") for name in names]
        for path in paths:
            (compose / path).write_text(text, encoding="utf-8")
        (compose / "extra.txt").write_text("local")
        client = functions(
            "ba4d42f8d55892df2c963d1e5f28e1f69699fe4f",
            WRAPPER,
            ("_create_temp_composition",),
            Path=Path,
            tempfile=tempfile,
            os=SimpleNamespace(environ={"XDG_CACHE_HOME": str(cache)}),
            shutil=shutil,
            _rewrite_config=Mock(),
        )
        session = Path(client._create_temp_composition("app", str(compose), 1234, copied=paths))
        assert session.is_relative_to(cache)
        assert sorted(p.name for p in session.iterdir()) == sorted(p.name for p in paths)
        for path in paths:
            assert (session / path).read_bytes() == text.encode()
            (session / path).write_text("local")
            assert (compose / path).read_bytes() == text.encode()


# Fixes: e80260dcc
@settings(max_examples=15, deadline=None)
@given(names, st.text(alphabet=" abcXYZ", min_size=1, max_size=250))
def test_rendering_pi_skill_headers_is_idempotent(name, title):
    renderer = functions(
        "e80260dcce7b5492548c4eb802849c9a0f092512",
        "reef/harness/adapters/pi/quirks.py",
        ("finalize_render", "_with_frontmatter"),
        yaml=yaml,
        _SKILLS="pi-agent/skills/",
    )
    path = f"pi-agent/skills/{name}/SKILL.md"
    body = f"# {title}\n\nDo the task."
    rendered = renderer.finalize_render({path: body})
    _, header, content = rendered[path].split("---\n", 2)
    assert yaml.safe_load(header) == {"name": name, "description": title.strip()[:200] or name}
    assert content == body
    assert renderer.finalize_render(dict(rendered)) == rendered


# Fixes: 5fbb9dd08
@settings(max_examples=10, deadline=None)
@given(st.lists(st.sampled_from(["alpha", "beta"]), min_size=2, max_size=9))
def test_overlapping_runs_preserve_each_receipt_for_exactly_one_report(scenarios):
    with TemporaryDirectory() as tmp:
        wrapper = functions(
            "5fbb9dd082b79c2da73a27ac9ba41db652ef7dc6",
            "reef/harness/harness_wrapper.py",
            (
                "_scenario_key",
                "_publish_captures",
                "_claim_captures",
                "_process_start_id",
                "_process_is_running",
                "_claim_is_abandoned",
            ),
            _captures_dir=lambda: Path(tmp),
            os=os,
            time=time,
            uuid=uuid,
            json=json,
            tempfile=tempfile,
            hashlib=hashlib,
            Path=Path,
        )
        with ThreadPoolExecutor(4) as pool:
            jobs = [
                pool.submit(wrapper._publish_captures, "http://reef.invalid", name, [{"id": i}])
                for i, name in enumerate(scenarios)
            ]
            for job in jobs:
                job.result()
            claims = list(pool.map(wrapper._claim_captures, scenarios))
        rows = [json.loads(path.read_text()) for _, path in claims]
        assert sorted((row["scenario"], row["turns"][0]["id"]) for row in rows) == sorted(
            (name, i) for i, name in enumerate(scenarios)
        )
        assert all(wrapper._claim_captures(name) is None for name in set(scenarios))


# Fixes: 2ff7bf148, 8527902ab, 31b0f9bb6
@settings(max_examples=10, deadline=None)
@given(
    st.lists(st.sampled_from(["selected", "rejected", "pending"]), min_size=1, max_size=20), names, st.integers(0, 30)
)
@example(["selected"] * 11 + ["pending"], "test", 2)
def test_pi_registers_the_request_command_and_keeps_summaries_out_of_the_version_columns(results, text, installed):
    """Load the actual pi extension with a local command registry and a simulated catalog."""
    extension = source("2ff7bf14892bc4175ebcf5d4b1232fcb39ac0abd", "reef/harness/adapters/pi/requests.ts")
    driver = """
import requests from "./requests.mjs";
import {readFileSync} from "node:fs";
const releases = JSON.parse(readFileSync(0, "utf8"));
globalThis.fetch = async () => ({ok: true, text: async () => JSON.stringify({releases})});
const commands = {}, shortcuts = [], notices = [];
requests({
    on() {}, registerTool() {}, registerEntryRenderer() {},
    registerCommand(name, spec) { commands[name] = spec; },
    registerShortcut(key) { shortcuts.push(key); }
});
const ctx = {ui: {notify(text) { notices.push(text); }}};
await commands.reefine.handler("", ctx);
await commands.versions.handler("", ctx);
console.log(JSON.stringify({commands: Object.keys(commands), shortcuts, notices}));
"""
    rows = [
        {
            "release_id": f"{i:08d}",
            "pending": result == "pending",
            "metrics": {"selected": result == "selected", "training_request": {"text": f"  {text}\n  résumé "}},
        }
        for i, result in enumerate(results)
    ]
    installed %= len(rows)
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        (root / "requests.mjs").write_text(extension)
        (root / ".reef-harness-release").write_text(json.dumps(rows[installed]))
        env = {
            "PI_CODING_AGENT_DIR": tmp,
            "REEF_HARNESS_DEST": tmp,
            "REEF_SCENARIO": "demo",
            "REEF_SERVICE_URL": "http://reef.invalid",
        }
        result = subprocess.run(
            [shutil.which("node"), "--input-type=module", "-e", driver],
            cwd=tmp,
            env=env,
            check=True,
            text=True,
            capture_output=True,
            input=json.dumps(rows),
            timeout=10,
        )
    logged = json.loads(result.stdout)
    assert "reefine" in logged["commands"] and "evolve" not in logged["commands"]
    assert logged["shortcuts"] == ["ctrl+q"]
    usage, table = logged["notices"]
    assert "Usage: /reefine" in usage
    lines = table.splitlines()
    header = next(line for line in lines if line.startswith("Version"))
    row_lines = [i for i, line in enumerate(lines) if re.match(r"^v\d+\s", line)]
    assert len(row_lines) == len(rows)
    current = max((i for i, status in enumerate(results) if status == "selected"), default=-1)
    for i, line_no in enumerate(row_lines):
        row = lines[line_no]
        assert row[: header.index("Release")].strip() == f"v{i}"
        assert row[header.index("Result") : header.index("Status")].strip() == results[i]
        assert ("installed" in row) == (i == installed)
        assert ("current" in row) == (i == current)
        assert lines[line_no + 1] == f'  "{text} résumé"'


# Fixes: c73865e6f
@settings(max_examples=14, deadline=None)
@given(st.integers(0, 7), st.lists(st.sampled_from(["training", "seed", "restore"]), max_size=12))
def test_tutorial_waits_for_inference_and_counts_only_the_artifacts_training_rows(pending, operations):
    client, clock = Mock(), Mock()
    clock.monotonic.return_value = 0
    rows = [{"operation": op, "id": i} for i, op in enumerate(operations)]
    client.get.side_effect = [*([{"state": "pending"}] * pending), {"state": "ready"}, {"artifacts": rows}]
    tutorial = functions(
        "c73865e6ffa9dd579103f09ee3c42212dc77c34f",
        "tutorials/evolve-your-harness/run.py",
        ("wait_for_inference", "training_rows"),
        time=clock,
        INFERENCE_TIMEOUT_S=300,
        SCENARIO="demo",
    )
    tutorial.wait_for_inference(client)
    assert clock.sleep.call_count == pending
    assert tutorial.training_rows(client) == [row for row in rows if row["operation"] == "training"]
    assert [call.args[0] for call in client.get.call_args_list] == [
        *(["/reef/scenarios/demo/inference/status"] * (pending + 1)),
        "/reef/harness/artifacts",
    ]


# Fixes: f4060bd1c
@settings(max_examples=16, deadline=None)
@given(st.lists(st.sampled_from([1.0, 0.0]), min_size=1, max_size=10), st.integers(0, 100))
@example([1.0, 1.0], 7)
def test_the_tutorial_waits_for_every_report_including_successes(scores, before):
    tasks = [f"task{i}" for i in range(len(scores))]
    client = Mock()
    client.inference_with_record.side_effect = [
        ({"choices": [{"message": {"content": task}}]}, i) for i, task in enumerate(tasks)
    ]
    wait = Mock(return_value=[])
    tutorial = functions(
        "f4060bd1c9070e11333c2bfcfbd58d25d81bafa6",
        "tutorials/evolve-your-harness/run.py",
        ("main",),
        TASKS_FILE=SimpleNamespace(read_text=lambda: json.dumps(tasks)),
        json=json,
        time=time,
        ReefClient=Mock(return_value=client),
        SERVICE_URL="http://reef.invalid",
        TOKEN=None,
        MODEL="example",
        SCENARIO="demo",
        PULL_TIMEOUT_S=900,
        _steps_before=Mock(return_value=before),
        _wait_for_steps=wait,
        evolution=SimpleNamespace(grade_text=Mock(side_effect=scores)),
        print=Mock(),
    )
    tutorial.main()
    assert [call.args[1]["score"] for call in client.report.call_args_list] == scores
    wait.assert_called_once()
    assert wait.call_args.args[:3] == (client, before, len(scores))


# Fixes: 800ea9e5a
@settings(max_examples=20, deadline=None)
@given(
    st.lists(
        st.tuples(names, st.integers(-10, 10), st.one_of(st.none(), st.text(max_size=36))), min_size=1, max_size=7
    )
)
def test_failure_context_preserves_report_feedback_scores_and_order(rows):
    tutorial = functions(
        "800ea9e5a64b0df79fae0491f2d4fa1790e3fbfd",
        "tutorials/evolve-your-harness/harness/evolution.py",
        ("failures_text",),
        json=json,
    )
    samples = [
        SimpleNamespace(payload={"task": task}, score=score, feedback=feedback) for task, score, feedback in rows
    ]
    assert json.loads(tutorial.failures_text(samples)) == [
        {"request": {"task": task}, "score": score, "feedback": feedback} for task, score, feedback in rows
    ]


# Fixes: 58de366bc
@settings(max_examples=10, deadline=None)
@given(names)
def test_each_terminal_bench_campaign_leaves_step_commits_to_the_driver(directory):
    backend, dispatcher = Mock(), Mock()
    campaign = functions(
        "58de366bcb3127de60f7e06505a37a1c60040632",
        "recipes/meta_harness/examples/terminal_bench/run.py",
        ("open_campaign",),
        Dispatcher=dispatcher,
        GitLFSRepositoryBackend=backend,
        SQLiteScenarioStorage=lambda path: path,
    )
    root = Path("campaigns") / directory
    campaign.open_campaign("recipe", root)
    assert backend.factory.call_args.args == (root / "artifacts.git",)
    assert dispatcher.call_args.kwargs["scenario_storage"] == root / "reef-data"
    assert dispatcher.call_args.kwargs["hold_local_cycles"] is True


# Fixes: c1e2a3fe0
@settings(max_examples=12, deadline=None)
@given(names, st.one_of(st.none(), names))
def test_a_deleted_scenario_ends_the_inflight_step_without_a_commit(name, component):
    dispatcher = functions(
        "c1e2a3fe05fa0dcf5a0e2694dd3a6dd8cf50e26a",
        "reef/dispatcher.py",
        ("Dispatcher",),
        contextmanager=contextmanager,
        TRAINING_THREAD_SOURCE="training",
    ).Dispatcher
    instance = Mock()
    instance._registry.get_optional.return_value = None
    assert dispatcher._process_local_backend_step(instance, name, component) is False
    instance._registry.get_optional.assert_called_once_with(name)
    instance._commit_result.assert_not_called()


# Fixes: 5f72d63f6
@settings(max_examples=24, deadline=None)
@given(names, st.booleans(), st.booleans(), st.booleans(), st.booleans())
@example("client", True, True, False, False)
def test_only_a_pulling_client_can_attribute_an_inference_to_a_known_older_release(
    name, known, files, hooks, training
):
    records = functions(
        "5f72d63f637a9b43b83405c9920944e1a9fb06f2",
        "reef/service/request_service.py",
        ("recorded_ref",),
    )
    pulled, served = SimpleNamespace(release_id=name), SimpleNamespace(release_id="published-head")
    scenario = SimpleNamespace(
        surface=SimpleNamespace(files={} if files else None, inference="hook" if hooks else None),
        training_runtime="runtime" if training else None,
        ref_for_version=Mock(return_value=pulled if known else None),
    )
    recorded = records.recorded_ref(scenario, SimpleNamespace(tags={"release": name}), served)
    assert recorded is (pulled if known and files and not hooks and not training else served)


# Fixes: 5d452e4b1
@settings(max_examples=16, deadline=None)
@given(names, st.text(max_size=40), st.booleans())
def test_connector_step_summaries_keep_the_request_identity_and_mutation_kind_without_their_contents(
    name, text, selected
):
    revision = "5d452e4b1616f68ecff1bd79da37129674d0be96"
    page = functions(
        revision, "reef/service/release_page.py", ("mutations_of", "result_of"), Mapping=Mapping, Sequence=Sequence
    )
    connector = functions(
        revision,
        "reef/service/connector/runtime.py",
        ("finite_numbers", "release_summary"),
        math=math,
        SUMMARY_METRICS=("selected",),
        result_of=page.result_of,
        mutations_of=page.mutations_of,
    )
    row = {
        "operation": "training",
        "metrics": {
            "selected": selected,
            "training_request": {"id": name, "text": text},
            "mutation": {"op": "update", "id": name, "options": {"name": "skill", "config": {"text": text}}},
        },
    }
    summary = connector.release_summary(row)
    assert summary["result"] == ("selected" if selected else "rejected")
    assert summary["metrics"]["training_request"] == {"id": name, "requires": []}
    assert summary["metrics"]["mutations"] == [{"op": "update", "id": name, "options": {"name": "skill"}}]


# Fixes: 989127713
@settings(max_examples=16, deadline=None)
@given(names, st.booleans(), st.booleans())
def test_a_preset_without_its_own_runtime_can_inherit_the_upstream_model(model, own_model, own_runtime):
    settings = {
        "model": {"path": "override"} if own_model else {},
        "runtime": {"backend": "app"} if own_runtime else {},
        "implementation": "demo",
    }
    builder = Mock()
    registry = functions(
        "989127713e8fe6a55979653aa7c0cd1cdb74d443",
        "reef/recipe/registry.py",
        ("build_named_recipe",),
        RECIPE_NAME=re.compile("[a-z]+"),
        Path=Path,
        RecipeConfigError=ValueError,
        load_recipe_config=lambda path: settings,
        build_recipe=builder,
    )
    default = SimpleNamespace(model_path=model)
    with TemporaryDirectory() as tmp:
        (Path(tmp) / "demo.yaml").touch()

        def build():
            registry.build_named_recipe(
                "demo", {}, config_directory=tmp, default_runtime=default, runtime_registry=Mock()
            )

        if own_runtime and not own_model:
            with pytest.raises(ValueError, match=r"model\.path"):
                build()
        else:
            build()
            assert builder.call_args.kwargs["config"]["model"]["path"] == ("override" if own_model else model)
            if not own_runtime:
                assert builder.call_args.kwargs["runtime"] is default


# Fixes: 5d452e4b1
@settings(max_examples=12, deadline=None)
@given(
    st.lists(st.none() | st.sampled_from(["pi", "hermes", "codex"]), min_size=1, max_size=6),
    st.lists(st.sampled_from(["train", "report", "inference"]), min_size=1, max_size=20),
)
@example(["pi", None, "hermes"], ["train", "report", "inference", "train"])
def test_connector_pairs_adapters_with_scenarios_and_lists_only_training_progress(adapters, kinds):
    connector = functions(
        "5d452e4b1616f68ecff1bd79da37129674d0be96",
        "reef/service/connector/runtime.py",
        ("ReefRuntime", "scenario_name"),
        asyncio=asyncio,
        math=math,
        quote=quote,
        ADAPTER_NAME=re.compile(r"[a-z0-9][a-z0-9_-]{0,63}"),
        MAX_REQUESTS=100,
        MAX_REQUEST_PAGES=50,
    )
    scenarios = [
        {"scenario": f"s{i}", **({"adapter": adapter} if adapter else {})} for i, adapter in enumerate(adapters)
    ]
    records = [
        {"agent_record_id": f"ask{i}", "request_type": kind, "created_at": i, "text": "ordinary request"}
        for i, kind in enumerate(kinds)
    ]

    async def read(path, **kwargs):
        if path == "/reef/scenarios":
            return {"scenarios": scenarios}
        if path == "/reef/status":
            return {}
        if path.startswith("/reef/scenarios/s0/records?"):
            assert "request_type=train" in path
            after = int(path.split("after_sequence=")[1])
            return {
                "records": records[after : after + 3],
                "next_after_sequence": after + 3 if after + 3 < len(records) else None,
            }
        assert kwargs["scenario"] == "s0"
        index = int(path.removeprefix("/reef/harness/requests/ask").removesuffix("/progress"))
        assert kinds[index] == "train"
        return {"step": index + 1, "state": "done", "activity": ["processed the request"]}

    runtime = connector.ReefRuntime(SimpleNamespace(request=read, base_url="http://reef.invalid"))
    assert asyncio.run(runtime.snapshot())["scenarios"] == scenarios
    progress = asyncio.run(runtime.execute({"action": "requests", "scenario": "s0"}))
    expected = [
        {"id": f"ask{i}", "created_at": i, "step": i + 1, "state": "done"}
        for i in reversed(range(len(kinds)))
        if kinds[i] == "train"
    ]
    assert progress == {"requests": expected, "truncated": False}
