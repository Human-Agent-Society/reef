"""The trial of a recipe round in a cloud sandbox of its own (``sandbox.recipe-rounds``), with a stand-in for the
sandbox: what goes in and comes back, the order of the steps, each failure, a stop, and the routes that the relay takes."""

from __future__ import annotations

import asyncio
import random
import shutil
import threading
import time
import urllib.parse
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import aiohttp
import pytest
import yarl
from aiohttp import web
from aiohttp.test_utils import TestServer
from hypothesis import example, given, settings
from hypothesis import strategies as st

from reef.control.recipe.rounds.worker import named_models_url, round_routes_url, served_model_url
from reef.core.plugins import PluginConfigError
from reef.core.recipe_rounds.manifest import RecipeManifest, read_recipe_manifest
from reef.core.recipe_rounds.round_task import RoundContext, RoundNetwork, RoundTask, write_round_task
from reef.execution.processes import CURRENT_PROCESS_SCOPE, ProcessScope
from reef.execution.sandbox import round_machine
from reef.execution.sandbox.config import round_executor, round_executor_class
from reef.execution.sandbox.process import ProcessOutcome, ProgramLaunchError, ProgramTimeoutError
from reef.execution.sandbox.remote import deployment_owner
from reef.execution.sandbox.round_machine import MachineTrials, RoundRoutes
from reef.execution.sandbox.round_trial import RoundTokens, RoundTrial, RoundTrialError
from tests.support.polling import wait_until
from tests.support.remote_sandbox_plugin import STAND_IN_PROVIDER
from tests.support.round_machines import MACHINE_PROVIDER, Machine, MachineExecutor
from tests.support.round_trials import trial_result

ROUND_STEPS = [
    *("open", "command -v dockerd", "write", "start", "docker info", "docker build"),
    *("limit", "forward", "iptables", "harbor run", "read", "close"),
]
#: The seconds of a round whose scripts take 150 s, and ``COPY_SECONDS`` with which that round ends after 0.5 s.
TIMEOUT = 1050.0
SHORT_COPY = 0.5 - TIMEOUT
TOKENS = RoundTokens("src-token", "tests-token")
REEF = RoundNetwork(
    "https://reef.test/base/reef/scenarios/s/rounds/v1",
    "http://models.test:9/reef/scenarios/s/models",
    "http://models.test:9/reef/scenarios/s/evaluation",
)


def plain_round(
    tmp_path: Path, *, egress: Sequence[str] = (), secrets: Sequence[str] = (), tests: bool = True
) -> tuple[RoundTask, RecipeManifest]:
    """The task of a recipe with a carried file and timeouts of 100 s and 50 s."""
    recipe = tmp_path / "plain"
    files = {
        "recipe.yml": (
            'schema: reef.recipe/1\nname: plain\nversion: "1"\n'
            f"src: {{entry: src/run.sh, timeout_sec: 100, egress: [{', '.join(egress)}], "
            f"secrets: [{', '.join(secrets)}]}}\n"
            + ("tests: {entry: tests/test.sh, timeout_sec: 50}\n" if tests else "")
            + "carry: [/work/notes]\n"
        ),
        "environment/Dockerfile": "FROM python:3.12-slim\n",
        "src/run.sh": "#!/bin/bash\n",
        **({"tests/test.sh": "#!/bin/bash\n"} if tests else {}),
    }
    for relative, text in files.items():
        (recipe / relative).parent.mkdir(parents=True, exist_ok=True)
        (recipe / relative).write_text(text)
    manifest = read_recipe_manifest(recipe)
    trials = MachineTrials(MachineExecutor(), tmp_path)
    task = write_round_task(
        recipe,
        manifest,
        RoundContext(manifest.name, manifest.version, 0, 1, None, None, {}, manifest.budget),
        trials.script_network(REEF),
        tmp_path / "task",
        image=trials.image,
    )
    return task, manifest


def run(tmp_path: Path, machine: Machine, task: RoundTask, manifest: RecipeManifest) -> RoundTrial:
    executor = MachineExecutor(machine=machine, owner="owner", timeout_s=60.0)
    return MachineTrials(executor, tmp_path / "work").run(
        task, manifest, TOKENS, tmp_path / "jobs", reef=REEF, secrets={}, timeout_seconds=TIMEOUT
    )


@pytest.mark.integration
def test_a_round_runs_in_one_sandbox_and_its_network_closes_before_a_script_starts(tmp_path: Path) -> None:
    task, manifest = plain_round(tmp_path, egress=["huggingface.co"])
    left = {"result.json": trial_result(rewards={"reward": 0.5}), "artifacts/work/notes": "carried\n"}
    machine = Machine(left=left)
    trial = run(tmp_path, machine, task, manifest)

    assert machine.steps == ROUND_STEPS
    assert (tmp_path / "jobs" / "job" / "trial" / "result.json").exists()
    wait_until(lambda: not list((tmp_path / "work").iterdir()))
    assert trial.src_error is None and trial.check is not None and trial.check.reward == 0.5
    # The sandbox lives as long as the whole trial and the copy of its files may take, under the deployment's owner.
    assert (machine.timeout_s, machine.owner) == (TIMEOUT + round_machine.COPY_SECONDS, "owner")
    assert machine.hosts == ("huggingface.co",)
    assert machine.listens == (round_machine.BRIDGE_ADDRESS, round_machine.ROUND_PORT)

    [docker] = [command for command, *_ in machine.commands if "exec dockerd" in command]
    assert "--init" in docker and f"--bip {round_machine.BRIDGE_ADDRESS}/16" in docker
    # Only Harbor gets the tokens, in its environment and not in its arguments.
    for command, env, _ in machine.commands:
        assert not any(token in command for token in (TOKENS.src, TOKENS.tests))
        has_tokens = "harbor run" in command
        assert (TOKENS.src in env.values(), TOKENS.tests in env.values()) == (has_tokens, has_tokens)
    assert not any(token in text for text in machine.task.values() for token in (TOKENS.src, TOKENS.tests))
    # The image's build leaves the scripts their 150 s.
    [build] = [timeout for command, _, timeout in machine.commands if "docker build --tag" in command]
    assert 800 < build <= 900
    # Harbor uses the image that the build made, and the scripts reach Reef through the relay.
    assert f'docker_image = "{round_machine.ROUND_IMAGE}"' in machine.task["task.toml"]
    base = f"http://{round_machine.BRIDGE_ADDRESS}:{round_machine.ROUND_PORT}"
    assert f'REEF_RECIPE_API_URL = "{base}/base/reef/scenarios/s/rounds/v1"' in machine.task["task.toml"]
    assert f'REEF_MODEL_GATEWAY_URL = "{base}/reef/scenarios/s/evaluation"' in machine.task["task.toml"]
    assert "models.test" not in machine.task["task.toml"] and "reef.test" not in machine.task["task.toml"]


@pytest.mark.property
@settings(max_examples=10, deadline=None)
@given(
    st.booleans(),
    st.lists(st.sampled_from(["pypi.org", "huggingface.co"]), unique=True),
    st.integers(15, 900),
    st.booleans(),
)
@example(False, [], 900, False)
@example(True, [], 900, True)
def test_build_time_reserves_each_script_and_close_failures_preserve_the_verified_result(
    tests, hosts, extra, close_fails
) -> None:
    with TemporaryDirectory() as directory:
        root = Path(directory)
        task, manifest = plain_round(root, tests=tests, egress=hosts)
        reserved = 150.0 if tests else 100.0
        for remaining in (0, extra):
            left = {"result.json": trial_result(rewards={"reward": 1.0}), "artifacts/work/notes": "saved"}
            if not tests:
                left["verifier/decision.json"] = "{}"
            machine = Machine(left=left, close_error=ProgramLaunchError("no answer") if close_fails else None)
            trials = MachineTrials(MachineExecutor(machine=machine), root / "work")
            jobs = root / "jobs"
            if not remaining:
                with pytest.raises(RoundTrialError, match="the round's image did not build: no time was left"):
                    trials.run(task, manifest, TOKENS, jobs, reef=REEF, secrets={}, timeout_seconds=reserved)
                assert not jobs.exists() and machine.steps == [*ROUND_STEPS[:5], "close"]
            else:
                result = trials.run(
                    task, manifest, TOKENS, jobs, reef=REEF, secrets={}, timeout_seconds=reserved + remaining
                )
                assert machine.steps == ROUND_STEPS and machine.hosts == tuple(hosts)
                (build,) = [time for command, _, time in machine.commands if "docker build --tag" in command]
                (harbor,) = [command for command, _, _ in machine.commands if "harbor run" in command]
                assert 0 < build <= remaining
                assert ("--disable-verification" in harbor) == (not tests)
                assert [path.read_text() for path in result.carried.values()] == ["saved"]
                if tests:
                    assert result.check is not None and result.check.reward == 1.0
                else:
                    assert result.check is None
            assert machine.closed
            wait_until(lambda: not list((root / "work").iterdir()))


def failed(stderr: str) -> ProcessOutcome:
    return ProcessOutcome(2, "", stderr)


@pytest.mark.integration
@pytest.mark.parametrize(
    ("step", "answer", "message"),
    [
        ("open", ProgramLaunchError("no quota"), "the round's sandbox failed: no quota"),
        ("open", ImportError("no module e2b"), "the round's sandbox failed: no module e2b"),
        (
            "command -v dockerd",
            failed("harbor: not found"),
            r"Dockerfile\.recipe-round: exit code 2: harbor: not found",
        ),
        ("docker info", failed("no iptables"), "Docker did not start: exit code 2: no iptables"),
        ("docker build", failed("pip failed"), "the round's image did not build: exit code 2: pip"),
        ("docker build", ProgramTimeoutError("slow"), "did not build: it did not finish within"),
        ("limit", ProgramLaunchError("refused"), "the round's sandbox failed: refused"),
        ("iptables", failed("no such chain"), "ports of the sandbox did not close: exit"),
        ("read", ProgramLaunchError("too large"), "the round's sandbox failed: too large"),
    ],
)
def test_a_step_that_fails_ends_the_round_and_deletes_its_sandbox(
    tmp_path: Path, step: str, answer: ProcessOutcome | Exception, message: str
) -> None:
    """Without the image or the limit of the network, no script starts."""
    task, manifest = plain_round(tmp_path)
    machine = Machine(answers={step: answer})
    with pytest.raises(RoundTrialError, match=message):
        run(tmp_path, machine, task, manifest)
    closed = [] if step == "open" else ["close"]
    assert machine.steps == ROUND_STEPS[: ROUND_STEPS.index(step) + 1] + closed


@pytest.mark.integration
@pytest.mark.parametrize(
    ("ending", "message"),
    [
        (failed("Traceback"), "Harbor run failed: exit code 2: Traceback"),
        (ProgramTimeoutError("slow"), "Harbor run failed"),
        (ProgramLaunchError("could not read the command's output"), "could not read the command's output"),
    ],
    ids=["failed", "too long", "no answer"],
)
def test_the_output_of_the_scripts_comes_back_after_a_failed_harbor_run(
    tmp_path: Path, monkeypatch, ending: ProcessOutcome | Exception, message: str
) -> None:
    task, manifest = plain_round(tmp_path)
    left, jobs = {"agent/oracle.txt": "step 1\n"}, tmp_path / "jobs"
    machine = Machine(answers={"harbor run": ending}, left=left)
    with pytest.raises(RoundTrialError, match=message):
        run(tmp_path, machine, task, manifest)
    assert machine.steps == ROUND_STEPS
    assert (jobs / "job" / "trial" / "agent" / "oracle.txt").read_text() == "step 1\n"
    # The reason of the failure stays when the output does not come back, or not before the round's limit.
    shutil.rmtree(jobs)
    lost = Machine(answers={"harbor run": ending, "read": ProgramLaunchError("sandbox lost")})
    with pytest.raises(RoundTrialError, match=message):
        run(tmp_path, lost, task, manifest)
    monkeypatch.setattr(round_machine, "COPY_SECONDS", SHORT_COPY)
    slow = Machine(answers={"harbor run": ending}, left=left, pending="read")
    with pytest.raises(RoundTrialError, match=message):
        run(tmp_path, slow, task, manifest)
    check_nothing_is_left(tmp_path, slow)


#: Each call of a round that can wait for the provider: the start of the sandbox, an upload, the start of a command, a
#: command, a change of the network, and a download.
CALLS = ("open", "command -v dockerd", "write", "start", "docker build", "limit", "forward", "harbor run", "read")


def check_nothing_is_left(tmp_path: Path, machine: Machine) -> None:
    """The call that waited answers now, after its round ended: no further step starts, and its thread deletes what it
    has."""
    before = list(machine.steps)
    machine.released.set()
    wait_until(lambda: not list((tmp_path / "work").iterdir()))
    if machine.pending == "open":
        assert before == ["open"] and machine.steps == ["open", "close"]
    else:
        assert before[-2:] == [machine.pending, "close"] and machine.steps == before
    assert not (tmp_path / "jobs").exists()


@pytest.mark.integration
@pytest.mark.parametrize("pending", CALLS)
def test_a_stop_ends_the_round_at_once_whatever_call_waits(tmp_path: Path, pending: str) -> None:
    task, manifest = plain_round(tmp_path)
    scope = ProcessScope()
    machine = Machine(pending=pending)
    stops: list[float] = []

    def stop() -> None:
        assert machine.waiting.wait(10)
        stops.append(time.monotonic())
        scope.request_stop()

    threading.Thread(target=stop, daemon=True).start()
    binding = CURRENT_PROCESS_SCOPE.set(scope)
    try:
        with pytest.raises(RoundTrialError, match="was stopped"):
            run(tmp_path, machine, task, manifest)
        assert time.monotonic() - stops[0] < 1 and scope.wait_closed(1.0)
        check_nothing_is_left(tmp_path, machine)
    finally:
        CURRENT_PROCESS_SCOPE.reset(binding)


@pytest.mark.integration
def test_a_round_in_a_stopped_scope_never_opens_a_sandbox(tmp_path: Path) -> None:
    task, manifest = plain_round(tmp_path)
    scope = ProcessScope()
    scope.request_stop()
    binding = CURRENT_PROCESS_SCOPE.set(scope)
    try:
        late = Machine()
        with pytest.raises(RoundTrialError, match="did not start"):
            run(tmp_path, late, task, manifest)
        assert late.steps == []
    finally:
        CURRENT_PROCESS_SCOPE.reset(binding)


@pytest.mark.integration
def test_a_late_reply_at_every_provider_boundary_cannot_publish_over_the_next_round(
    tmp_path: Path, monkeypatch
) -> None:
    for pending in ROUND_STEPS[:-1]:
        root = tmp_path / pending
        task, manifest = plain_round(root)
        expired = Machine(pending=pending, left={"result.json": trial_result(rewards={"reward": 0.0})})
        try:
            with monkeypatch.context() as patch:
                patch.setattr(round_machine, "COPY_SECONDS", SHORT_COPY)
                with pytest.raises(RoundTrialError, match="did not finish in time"):
                    run(root, expired, task, manifest)
            assert expired.waiting.is_set() and not (root / "jobs").exists()
            current = Machine(left={"result.json": trial_result(rewards={"reward": 1.0})})
            result = run(root, current, task, manifest)
            assert result.check is not None and result.check.reward == 1.0
        finally:
            expired.released.set()

        def work_is_empty(folder: Path = root) -> bool:
            return not list((folder / "work").iterdir())

        wait_until(work_is_empty)
        assert expired.steps == [*ROUND_STEPS[: ROUND_STEPS.index(pending) + 1], "close"]
        assert current.steps == ROUND_STEPS and current.closed and expired.closed
        assert (result.trial_directory / "result.json").read_text() == current.left["result.json"]


@pytest.mark.integration
def test_rejected_secrets_and_compose_never_open_a_machine_or_poison_a_corrected_submission(tmp_path: Path) -> None:
    invalid, named = plain_round(tmp_path / "secret", secrets=["HF_TOKEN"])
    task, manifest = plain_round(tmp_path / "plain")
    machine = Machine(left={"result.json": trial_result(rewards={"reward": 0.0})})
    jobs, work = tmp_path / "jobs", tmp_path / "work"
    trials = MachineTrials(MachineExecutor(machine=machine), work)
    with pytest.raises(RoundTrialError, match=r"gets no secrets, and the recipe names \['HF_TOKEN'\]"):
        trials.secrets(named)
    assert trials.secrets(manifest) == {}
    for recipe, config in [(invalid, named), (task, manifest)]:
        with pytest.raises(ValueError, match="gets no secrets"):
            trials.run(recipe, config, TOKENS, jobs, reef=REEF, secrets={"HF_TOKEN": "value"}, timeout_seconds=TIMEOUT)
    compose = task.directory / "environment" / "docker-compose.yaml"
    compose.write_text("services: {}\n")
    with pytest.raises(RoundTrialError, match="builds environment/Dockerfile only"):
        trials.run(task, manifest, TOKENS, jobs, reef=REEF, secrets={}, timeout_seconds=TIMEOUT)
    assert machine.steps == [] and not jobs.exists() and not work.exists()
    compose.unlink()
    result = trials.run(task, manifest, TOKENS, jobs, reef=REEF, secrets={}, timeout_seconds=TIMEOUT)
    assert machine.steps == ROUND_STEPS and result.check is not None and result.check.reward == 0.0
    assert all("HF_TOKEN" not in env for _, env, _ in machine.commands)


# The provider that a deployment selects.


@pytest.mark.integration
@pytest.mark.parametrize(
    ("section", "message"),
    [
        ({}, "needs a provider"),
        ({"provider": "none"}, "none does not start a sandbox for each round"),
        ({"provider": "host"}, "host does not start a sandbox for each round"),
        ({"provider": "docker"}, "unknown sandbox.recipe-rounds.provider 'docker'"),
        ({"provider": "modal"}, "modal cannot limit the network of a running sandbox"),
        ({"provider": STAND_IN_PROVIDER}, "cannot limit the network of a running sandbox"),
        ({"provider": "tests.sandbox.no_such_module:Provider"}, "sandbox.recipe-rounds.provider"),
        ({"provider": "e2b", "e2b_templates": "x"}, r"not \['e2b_templates'\]"),
        ({"provider": "e2b"}, r"needs e2b_template: an image with Docker and Harbor.*Dockerfile\.recipe-round"),
        ({"provider": MACHINE_PROVIDER, "image": " "}, "needs image: an image with Docker and Harbor"),
        ({"provider": MACHINE_PROVIDER, "image": "x", "forward_ports": [1]}, r"not \['forward_ports'\]"),
        ({"provider": MACHINE_PROVIDER, "image": "x", "env_from": ["A"]}, r"not \['env_from'\]"),
    ],
)
def test_a_provider_that_cannot_run_a_round_is_refused(
    tmp_path: Path, section: dict[str, object], message: str
) -> None:
    with pytest.raises(PluginConfigError, match=message):
        round_executor_class(section)
    anchor = tmp_path / "rounds"
    with pytest.raises(PluginConfigError, match=message):
        round_executor(section, {}, owner_anchor=anchor)
    assert not anchor.exists()
    recovered = round_executor({"provider": MACHINE_PROVIDER, "image": "x"}, {}, owner_anchor=anchor)
    assert isinstance(recovered, MachineExecutor) and recovered.image == "x"
    assert recovered.owner == deployment_owner(anchor) != deployment_owner(tmp_path)


# The routes that the relay of a round takes.

#: Scenario names with characters that a URL encodes, and one that looks like an encoded name.
SCENARIOS = ("s", "team/a b", "50%", "a%2Fb", "a:b;c", "modèle", "..x")


def routes(scenario: str, *, reef: str = "http://reef.test:8900", served: str | None = None) -> RoundRoutes:
    """The routes of a round of ``scenario`` that has a served model, as the round worker builds them."""
    served = served or reef
    return RoundRoutes.of(
        RoundNetwork(
            round_routes_url(reef, scenario), named_models_url(served, scenario), served_model_url(served, scenario)
        )
    )


def round_path(scenario: str, rest: str) -> str:
    return f"/reef/scenarios/{urllib.parse.quote(scenario, safe='')}/{rest}"


@pytest.mark.property
def test_each_round_route_selects_its_configured_origin_and_rejects_other_scenarios() -> None:
    reef, served = "https://reef.test/base", "http://models.test:9"
    for own in SCENARIOS:
        allowed = routes(own, reef=reef, served=served)
        for scenario in SCENARIOS:
            for method, rest, origin in (
                ("GET", "rounds/v1/state", reef),
                ("GET", "rounds/v1/records?after=3&kind=a%2Fb", reef),
                ("PUT", "rounds/v1/files/a%2Fb", reef),
                ("POST", "models/judge/v1/chat/completions", served),
                ("POST", "evaluation/v1/messages", served),
            ):
                path = round_path(scenario, rest)
                target = urllib.parse.urlsplit(origin).path + path
                if own == scenario:
                    assert allowed.url(method, target) == origin + path
                else:
                    with pytest.raises(ValueError, match="that round only"):
                        allowed.url(method, target)
    assert routes("s").url("GET", "/reef/scenarios/%73/models/x") == "http://reef.test:8900/reef/scenarios/s/models/x"


REFUSED_REST = (
    *("", "/", "/x", "x//y", "x/", ".", "..", "./x", "../x", "x/..", "x/.", "x/../../../other/rounds/v1/state"),
    *("%2e%2e/x", "%2E%2E/x", ".%2e/x", "%2e/x", "x/%2e%2e/y", "%252e%252e/x", "%25252e./x"),
    *("..;/x", "..;a=b/x", "%2e%2e;/x", ";/x", "..%3b/x"),
    *("x%2f..%2fy", "x%2F%2e%2e%2Fy", "%2f", "%2fx", "x%2f%2fy", "x%252f..%252fy", "..%2f..%2fx"),
    *("x\\y", "..\\x", "x%5cy", "x%5C..%5Cy", "x%255cy"),
    *("x%00", "x%0d%0ay", "x%0aHost:evil", "x%2500", "x%7f", "%c2%85"),
    *("%", "x%2", "x%zz", "%ff", "%c0%ae%c0%ae/x", "%e0%80%ae"),
    *("x y", "x\ty", "x\r\nHost: evil", "x#y", "x?a#b", "x?a b", "x?a\x7f", 'x"y', "x<y", "é", "x|y", "x^y", "x`y"),
)


@pytest.mark.property
@pytest.mark.parametrize("method", ["GET", "HEAD", "POST", "PUT", "DELETE"])
def test_rejected_path_components_cannot_become_routes_by_changing_the_method_or_base(method: str) -> None:
    allowed = routes("s")
    for base in ("rounds/v1/", "models/", "evaluation/"):
        valid = round_path("s", base + "state")
        assert allowed.url(method, valid) == "http://reef.test:8900" + valid
        for rest in REFUSED_REST:
            with pytest.raises(ValueError, match=r"path|route|codec"):
                allowed.url(method, round_path("s", base + rest))


@pytest.mark.property
def test_out_of_scope_targets_stay_rejected_for_every_order_of_the_allowed_bases() -> None:
    from itertools import permutations

    targets = [
        *("", "*", "/", "/healthz", "/reef/scenarios", "/reef/scenarios/s", "/reef/scenarios/s/"),
        *("/reef/scenarios/s/rounds/v1", "/reef/scenarios/s/rounds/v1?x=1", "/reef/scenarios/s/rounds/v2/state"),
        *("/reef/scenarios/other/rounds/v1/state", "/reef/scenarios/s/roundsx/v1/state", "/reef/scenarios/s/records"),
        *("/reef/scenarios/S/rounds/v1/state", "/reef/scenarios/s%2Frounds/v1/state", "/reef/scenarios/ss/models/x"),
        *("//reef/scenarios/s/models/x", "//evil.test/reef/scenarios/s/models/x", "/./reef/scenarios/s/models/x"),
        *("/x/../reef/scenarios/s/models/x", "/reef/scenarios/x/../s/models/x", "/reef%2Fscenarios%2Fs%2Fmodels%2Fx"),
        *("http://evil.test/reef/scenarios/s/models/x", "http://reef.test:8900/reef/scenarios/s/models/x"),
        *("evil.test:443", "@evil.test/reef/scenarios/s/models/x", "reef/scenarios/s/models/x"),
        *(
            ":80/reef/scenarios/s/models/x",
            "\\\\evil.test\\x",
            " /reef/scenarios/s/models/x",
            "?x=/reef/scenarios/s/models/x",
        ),
        *("/reef/scenarios/s;x/models/x", "/reef/scenarios/s/models;x/x", "/reef/scenarios/%2573/models/x"),
        *(None, 3, b"/reef/scenarios/s/models/x", ["/reef/scenarios/s/models/x"]),
    ]
    configured = routes("s")
    for order in permutations(configured.bases):
        allowed = RoundRoutes(order)
        for target in targets:
            with pytest.raises(ValueError, match=r"path|route"):
                allowed.url("GET", target)
        for base in order:
            assert allowed.url("GET", urllib.parse.urlsplit(base).path + "/state") == base + "/state"


@pytest.mark.property
def test_other_methods_and_unusable_bases_are_refused() -> None:
    for method in ("CONNECT", "OPTIONS", "TRACE", "PATCH", "get", "GET /x HTTP/1.1\r\n", ""):
        for base in routes("s").bases:
            with pytest.raises(ValueError, match="method"):
                routes("s").url(method, urllib.parse.urlsplit(base).path + "/x")
    for base in (
        "reef.test/a",
        "ftp://reef.test/a",
        "http://reef.test",
        "http://reef.test/a/",
        "http://reef.test/a?b",
    ):
        valid = routes("s").bases
        for i in range(len(valid) + 1):
            with pytest.raises(ValueError, match=r"is not an absolute|has no path"):
                RoundRoutes((*valid[:i], base, *valid[i:]))
    with pytest.raises(ValueError, match="need a base URL"):
        RoundRoutes(())


#: The parts of the random targets: what an attacker would combine, and what a script sends.
PARTS = (
    *("reef", "scenarios", "s", "other", "rounds", "v1", "models", "evaluation", "state", "x"),
    *("/", "/", "/", "/", "//", "%2f", "%2F", "%252f", ".", "..", "%2e", "%2E%2e", "%252e", ";", "%3b", "\\", "%5c"),
    *("?", "?a=/../b", "#", "%", "%00", "%73", "%c3%a9", ":", "@", "~"),
)


@pytest.mark.integration
def test_the_server_reads_each_taken_target_as_a_route_of_the_round() -> None:
    """Send what ``RoundRoutes`` answers with yarl, as an HTTP client does, to an aiohttp server, as Reef's is: the
    server's own reading of the path, also after it is normalized again, stays below the routes of the round."""
    seen: list[web.Request] = []

    async def record(request: web.Request) -> web.Response:
        seen.append(request)
        return web.Response(text=request.match_info["scenario"])

    async def check() -> int:
        app = web.Application()
        for kind in ("rounds/v1", "models", "evaluation"):
            app.router.add_route("*", f"/reef/scenarios/{{scenario}}/{kind}/{{rest:.*}}", record)
        async with TestServer(app) as server:
            generator = random.Random(2370)
            taken = 0
            async with aiohttp.ClientSession() as client:
                for scenario in SCENARIOS:
                    allowed = routes(scenario, reef=str(server.make_url("")).rstrip("/"))
                    prefixes = [round_path(scenario, kind) for kind in ("rounds/v1/", "models/", "evaluation/")]
                    for _ in range(3000):
                        tail = "".join(generator.choices(PARTS, k=generator.randint(1, 8)))
                        target = generator.choice([*prefixes, *prefixes, "/reef/scenarios/", "/", ""]) + tail
                        try:
                            url = allowed.url("GET", target)
                        except ValueError:
                            continue
                        taken += 1
                        async with client.get(yarl.URL(url)) as response:
                            assert response.status == 200, target
                            assert await response.text() == scenario, target
                        path = seen[-1].path
                        for _ in range(4):
                            parts = path.split("/")
                            assert ".." not in parts and "." not in parts and "\\" not in path, target
                            path = urllib.parse.unquote(path)
            return taken

    assert asyncio.run(check()) > 1000


@pytest.mark.integration
def test_round_reserves_copy_time_without_shortening_the_provider_lifetime(tmp_path: Path) -> None:
    minimum = TIMEOUT + round_machine.COPY_SECONDS
    for configured in (minimum - 1, minimum, minimum + 1, 5000):
        root = tmp_path / str(configured)
        task, manifest = plain_round(root)
        machine = Machine(left={"result.json": trial_result(rewards={"reward": 0.0})})
        executor = replace(MachineExecutor(machine=machine), timeout_s=configured)
        result = MachineTrials(executor, root / "work").run(
            task, manifest, TOKENS, root / "jobs", reef=REEF, secrets={}, timeout_seconds=TIMEOUT
        )
        assert result.check is not None and result.check.reward == 0
        assert machine.timeout_s == max(configured, minimum)
        assert executor.timeout_s == configured


# Fixes: 18cd4804d
@pytest.mark.property
@settings(max_examples=10, deadline=None)
@given(st.integers(1, 125), st.sampled_from(("docker", "harbor", "python3", "dockerd")), st.booleans())
def test_each_round_checks_its_own_image_before_uploading(code, missing, tests):
    with TemporaryDirectory() as directory:
        root = Path(directory)
        task, manifest = plain_round(root, tests=tests)
        step = "command -v dockerd"
        machine = Machine(answers={step: ProcessOutcome(code, "", f"{missing} unavailable")})
        with pytest.raises(RoundTrialError, match=f"exit code {code}: {missing} unavailable"):
            run(root, machine, task, manifest)
        assert machine.steps == ["open", step, "close"]

        assert not machine.task and not (root / "jobs").exists()
        # Retrying after the image is fixed must recheck that image and upload only to the new sandbox.
        replacement = Machine(left={"result.json": trial_result(rewards={"reward": 0.5})})
        result = run(root, replacement, task, manifest)
        wait_until(lambda: not list((root / "work").iterdir()))
        assert replacement.steps == ROUND_STEPS
        assert replacement.task and not machine.task
        assert result.src_error is None and (result.check is not None) == tests
