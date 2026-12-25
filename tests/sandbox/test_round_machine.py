"""The trial of a recipe round in a cloud sandbox of its own (``sandbox.recipe-rounds``), with a stand-in for the
sandbox: what goes in and comes back, the order of the steps, each failure, a stop, and the routes that the relay takes."""

from __future__ import annotations

import asyncio
import random
import urllib.parse
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path

import aiohttp
import pytest
import yarl
from aiohttp import web
from aiohttp.test_utils import TestServer
from tests.support.remote_sandbox_plugin import STAND_IN_PROVIDER
from tests.support.round_machines import MACHINE_PROVIDER, Machine, MachineExecutor
from tests.support.round_trials import trial_result

from reef.control.recipe.rounds.worker import named_models_url, round_routes_url, served_model_url
from reef.core.plugins import PluginConfigError
from reef.core.recipe_rounds.manifest import RecipeManifest, read_recipe_manifest
from reef.core.recipe_rounds.round_task import RoundContext, RoundNetwork, RoundTask, write_round_task
from reef.execution.processes import CURRENT_PROCESS_SCOPE, ProcessScope
from reef.execution.sandbox import round_machine
from reef.execution.sandbox.config import round_executor, round_executor_class
from reef.execution.sandbox.process import (
    ProcessOutcome,
    ProgramLaunchError,
    ProgramTimeoutError,
    SandboxUnavailableError,
)
from reef.execution.sandbox.remote import deployment_owner
from reef.execution.sandbox.round_machine import MachineTrials, RoundRoutes
from reef.execution.sandbox.round_trial import RoundTokens, RoundTrial, RoundTrialError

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
    trials = MachineTrials(MachineExecutor())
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
    return MachineTrials(executor).run(
        task, manifest, TOKENS, tmp_path / "jobs", reef=REEF, secrets={}, timeout_seconds=1050.0
    )


@pytest.mark.unit
def test_a_round_runs_in_one_sandbox_and_its_network_closes_before_a_script_starts(tmp_path: Path) -> None:
    task, manifest = plain_round(tmp_path, egress=["huggingface.co"])
    left = {"result.json": trial_result(rewards={"reward": 0.5}), "artifacts/work/notes": "carried\n"}
    machine = Machine(left=left)
    trial = run(tmp_path, machine, task, manifest)

    assert machine.steps == [
        *("open", "write", "start", "docker info", "docker build"),
        *("limit", "forward", "iptables", "harbor run", "read", "close"),
    ]
    assert trial.src_error is None and trial.check is not None and trial.check.reward == 0.5
    # The sandbox lives as long as the whole trial may take, under the deployment's owner.
    assert (machine.timeout_s, machine.owner) == (1050.0, "owner")
    assert machine.hosts == ("huggingface.co",)
    assert machine.listens == (round_machine.BRIDGE_ADDRESS, round_machine.ROUND_PORT)

    assert "--init" in machine.commands[0][0] and f"--bip {round_machine.BRIDGE_ADDRESS}/16" in machine.commands[0][0]
    # Only Harbor gets the tokens, in its environment and not in its arguments.
    for command, env, _ in machine.commands:
        assert not any(token in command for token in (TOKENS.src, TOKENS.tests))
        has_tokens = "harbor run" in command
        assert (TOKENS.src in env.values(), TOKENS.tests in env.values()) == (has_tokens, has_tokens)
    assert not any(token in text for text in machine.task.values() for token in (TOKENS.src, TOKENS.tests))
    # The image's build leaves the scripts their 150 s.
    [build] = [timeout for command, _, timeout in machine.commands if "docker build" in command]
    assert 800 < build <= 900
    # Harbor uses the image that the build made, and the scripts reach Reef through the relay.
    assert f'docker_image = "{round_machine.ROUND_IMAGE}"' in machine.task["task.toml"]
    base = f"http://{round_machine.BRIDGE_ADDRESS}:{round_machine.ROUND_PORT}"
    assert f'REEF_RECIPE_API_URL = "{base}/base/reef/scenarios/s/rounds/v1"' in machine.task["task.toml"]
    assert f'REEF_MODEL_GATEWAY_URL = "{base}/reef/scenarios/s/evaluation"' in machine.task["task.toml"]
    assert "models.test" not in machine.task["task.toml"] and "reef.test" not in machine.task["task.toml"]


@pytest.mark.unit
def test_a_round_without_tests_and_egress_has_no_internet_and_no_verification(tmp_path: Path) -> None:
    task, manifest = plain_round(tmp_path, tests=False)
    machine = Machine(left={"result.json": trial_result(), "verifier/decision.json": "{}"})
    run(tmp_path, machine, task, manifest)
    assert machine.hosts == ()
    assert ["--disable-verification" in command for command, *_ in machine.commands if "harbor run" in command] == [
        True
    ]


def failed(stderr: str) -> ProcessOutcome:
    return ProcessOutcome(2, "", stderr)


@pytest.mark.unit
@pytest.mark.parametrize(
    ("step", "answer", "message", "last_steps"),
    [
        ("open", ProgramLaunchError("no quota"), "the round's sandbox failed: no quota", ["open"]),
        ("docker info", failed("no iptables"), "Docker did not start: exit code 2: no iptables", ["docker info"]),
        ("docker build", failed("pip failed"), "the round's image did not build: exit code 2: pip", ["docker build"]),
        ("docker build", ProgramTimeoutError("slow"), "did not build: it did not finish within", ["docker build"]),
        ("limit", ProgramLaunchError("refused"), "the round's sandbox failed: refused", ["docker build", "limit"]),
        ("iptables", failed("no such chain"), "ports of the sandbox did not close: exit", ["forward", "iptables"]),
        ("harbor run", failed("Traceback"), "Harbor run failed: exit code 2: Traceback", ["harbor run", "read"]),
        ("read", ProgramLaunchError("too large"), "the round's sandbox failed: too large", ["harbor run", "read"]),
        ("harbor run", ProgramLaunchError("sandbox lost"), "sandbox failed: sandbox lost", ["iptables", "harbor run"]),
    ],
)
def test_a_step_that_fails_ends_the_round_and_deletes_its_sandbox(
    tmp_path: Path, step: str, answer: ProcessOutcome | Exception, message: str, last_steps: list[str]
) -> None:
    """Without the image or the limit of the network, no script starts."""
    task, manifest = plain_round(tmp_path)
    machine = Machine(answers={step: answer})
    with pytest.raises(RoundTrialError, match=message):
        run(tmp_path, machine, task, manifest)
    closed = [] if step == "open" else ["close"]
    assert machine.steps[-len(last_steps + closed) :] == last_steps + closed


@pytest.mark.unit
@pytest.mark.parametrize("ending", [failed("Traceback"), ProgramTimeoutError("slow")], ids=["failed", "too long"])
def test_the_output_of_the_scripts_comes_back_after_a_failed_harbor_run(
    tmp_path: Path, ending: ProcessOutcome | Exception
) -> None:
    task, manifest = plain_round(tmp_path)
    machine = Machine(answers={"harbor run": ending}, left={"agent/oracle.txt": "step 1\n"})
    with pytest.raises(RoundTrialError, match="Harbor run failed"):
        run(tmp_path, machine, task, manifest)
    assert (tmp_path / "jobs" / "job" / "trial" / "agent" / "oracle.txt").read_text() == "step 1\n"
    # The reason of the failure stays when the output does not come back either.
    machine.answers["read"] = ProgramLaunchError("sandbox lost")
    with pytest.raises(RoundTrialError, match="Harbor run failed"):
        run(tmp_path, machine, task, manifest)


@pytest.mark.unit
def test_the_build_of_the_image_never_takes_the_time_of_the_scripts(tmp_path: Path) -> None:
    task, manifest = plain_round(tmp_path)
    machine = Machine()
    with pytest.raises(RoundTrialError, match="the round's image did not build: no time was left"):
        MachineTrials(MachineExecutor(machine=machine)).run(
            task, manifest, TOKENS, tmp_path / "jobs", reef=REEF, secrets={}, timeout_seconds=150.0
        )
    assert machine.steps[-1] == "close"


@pytest.mark.unit
def test_a_sandbox_that_is_not_deleted_does_not_lose_the_round(tmp_path: Path) -> None:
    task, manifest = plain_round(tmp_path)
    left = {"result.json": trial_result(rewards={"reward": 1.0})}
    trial = run(tmp_path, Machine(left=left, close_error=ProgramLaunchError("no answer")), task, manifest)
    assert trial.check is not None and trial.check.reward == 1.0


@pytest.mark.unit
def test_a_stop_of_the_round_reaches_the_command_in_the_sandbox(tmp_path: Path) -> None:
    task, manifest = plain_round(tmp_path)
    scope = ProcessScope()
    machine = Machine(stopping=scope)
    binding = CURRENT_PROCESS_SCOPE.set(scope)
    try:
        with pytest.raises(RoundTrialError, match="was stopped"):
            run(tmp_path, machine, task, manifest)
        assert machine.steps[-1] == "close" and scope.wait_closed(1.0)
        # A round that starts after the stop opens no sandbox.
        with pytest.raises(RoundTrialError, match="did not start"):
            run(tmp_path, late := Machine(), task, manifest)
        assert late.steps == []
    finally:
        CURRENT_PROCESS_SCOPE.reset(binding)


@pytest.mark.unit
def test_a_recipe_with_secrets_gets_no_value_and_no_sandbox(tmp_path: Path) -> None:
    task, manifest = plain_round(tmp_path, secrets=["HF_TOKEN"])
    machine = Machine()
    trials = MachineTrials(MachineExecutor(machine=machine))
    with pytest.raises(RoundTrialError, match=r"gets no secrets, and the recipe names \['HF_TOKEN'\]"):
        trials.secrets(manifest)
    with pytest.raises(ValueError, match="gets no secrets"):
        trials.run(
            task, manifest, TOKENS, tmp_path / "jobs", reef=REEF, secrets={"HF_TOKEN": "value"}, timeout_seconds=1050.0
        )
    assert machine.steps == []


@pytest.mark.unit
def test_an_environment_that_needs_more_than_its_dockerfile_gets_no_sandbox(tmp_path: Path) -> None:
    task, manifest = plain_round(tmp_path)
    (task.directory / "environment" / "docker-compose.yaml").write_text("services: {}\n")
    machine = Machine()
    with pytest.raises(RoundTrialError, match="builds environment/Dockerfile only"):
        run(tmp_path, machine, task, manifest)
    assert machine.steps == []


# The provider that a deployment selects.


@pytest.mark.unit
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
        ({"provider": MACHINE_PROVIDER, "image": "x", "forward_ports": [1]}, r"not \['forward_ports'\]"),
        ({"provider": MACHINE_PROVIDER, "image": "x", "env_from": ["A"]}, r"not \['env_from'\]"),
    ],
)
def test_a_provider_that_cannot_run_a_round_is_refused(section: dict[str, object], message: str) -> None:
    with pytest.raises(PluginConfigError, match=message):
        round_executor_class(section)


@pytest.mark.unit
def test_the_executor_of_the_rounds_needs_an_image_and_has_an_owner_of_its_own(tmp_path: Path) -> None:
    with pytest.raises(
        PluginConfigError, match=r"needs image: an image with Docker and Harbor.*Dockerfile\.recipe-round"
    ):
        round_executor({"provider": MACHINE_PROVIDER}, {}, owner_anchor=tmp_path)
    executor = round_executor(
        {"provider": MACHINE_PROVIDER, "image": "x"}, {}, owner_anchor=tmp_path / "recipe-rounds"
    )
    assert isinstance(executor, MachineExecutor) and executor.image == "x"
    assert executor.owner == deployment_owner(tmp_path / "recipe-rounds") != deployment_owner(tmp_path)


@pytest.mark.unit
def test_the_image_check_opens_one_sandbox_without_an_owner() -> None:
    machine = Machine()
    MachineTrials(MachineExecutor(machine=machine, owner="owner")).check_image()
    assert machine.steps == ["open", "command -v dockerd", "close"] and machine.owner == ""

    machine = Machine(answers={"command -v dockerd": failed("harbor: not found")})
    with pytest.raises(SandboxUnavailableError, match=r"Dockerfile\.recipe-round.*harbor: not found"):
        MachineTrials(MachineExecutor(machine=machine)).check_image()
    for error in (ProgramLaunchError("bad key"), ImportError("no module e2b")):
        with pytest.raises(SandboxUnavailableError, match=f"did not start: {error}"):
            MachineTrials(MachineExecutor(machine=Machine(answers={"open": error}))).check_image()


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


@pytest.mark.unit
@pytest.mark.parametrize("scenario", SCENARIOS)
def test_the_routes_of_a_round_go_to_the_address_that_this_process_uses(scenario: str) -> None:
    allowed = routes(scenario, reef="https://reef.test/base", served="http://models.test:9")
    for method, path, base in (
        ("GET", round_path(scenario, "rounds/v1/state"), "https://reef.test/base"),
        ("GET", round_path(scenario, "rounds/v1/records?after=3&kind=a%2Fb"), "https://reef.test/base"),
        ("PUT", round_path(scenario, "rounds/v1/files/a%2Fb"), "https://reef.test/base"),
        ("POST", round_path(scenario, "models/judge/v1/chat/completions"), "http://models.test:9"),
        ("POST", round_path(scenario, "evaluation/v1/messages"), "http://models.test:9"),
    ):
        target = ("/base" if base.endswith("/base") else "") + path
        assert allowed.url(method, target) == base + path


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


@pytest.mark.unit
@pytest.mark.parametrize("rest", REFUSED_REST)
def test_a_path_that_a_server_could_read_in_another_way_is_refused(rest: str) -> None:
    allowed = routes("s")
    for base in ("rounds/v1/", "models/", "evaluation/"):
        with pytest.raises(ValueError, match=r"path|route|codec"):
            allowed.url("GET", round_path("s", base + rest))


@pytest.mark.unit
@pytest.mark.parametrize(
    "target",
    [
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
    ],
)
def test_a_target_outside_the_routes_of_the_round_is_refused(target: object) -> None:
    with pytest.raises(ValueError, match=r"path|route"):
        routes("s").url("GET", target)


@pytest.mark.unit
def test_other_methods_and_unusable_bases_are_refused() -> None:
    for method in ("CONNECT", "OPTIONS", "TRACE", "PATCH", "get", "GET /x HTTP/1.1\r\n", ""):
        with pytest.raises(ValueError, match="method"):
            routes("s").url(method, "/reef/scenarios/s/models/x")
    for base in (
        "reef.test/a",
        "ftp://reef.test/a",
        "http://reef.test",
        "http://reef.test/a/",
        "http://reef.test/a?b",
    ):
        with pytest.raises(ValueError, match=r"is not an absolute|has no path"):
            RoundRoutes((base,))
    with pytest.raises(ValueError, match="need a base URL"):
        RoundRoutes(())


@pytest.mark.unit
def test_a_scenario_reaches_only_its_own_routes_however_it_is_encoded() -> None:
    """The same name in another valid encoding is the same scenario for the server, so the relay takes it."""
    allowed = routes("s")
    assert allowed.url("GET", "/reef/scenarios/%73/models/x") == "http://reef.test:8900/reef/scenarios/s/models/x"
    for own in SCENARIOS:
        for other in SCENARIOS:
            target = round_path(other, "rounds/v1/state")
            if own == other:
                assert routes(own).url("GET", target).endswith(target)
            else:
                with pytest.raises(ValueError, match="that round only"):
                    routes(own).url("GET", target)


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


@pytest.mark.unit
def test_the_executor_of_a_round_keeps_a_longer_timeout_of_its_provider(tmp_path: Path) -> None:
    task, manifest = plain_round(tmp_path)
    machine = Machine(left={"result.json": trial_result(rewards={"reward": 0.0})})
    executor = replace(MachineExecutor(machine=machine), timeout_s=5000.0)
    MachineTrials(executor).run(
        task, manifest, TOKENS, tmp_path / "jobs", reef=REEF, secrets={}, timeout_seconds=1050.0
    )
    assert machine.timeout_s == 5000.0
