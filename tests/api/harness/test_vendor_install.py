"""Server-side vendor resolution of the harness binary: the pin gate, the
vendor command, the install prefix, and the backend that the harness training component builds on it.

Hermetic: the npm-kind tests shim ``npm`` on PATH and run the real
subprocess path; the git-kind test records the install steps instead of
cloning and building a venv.
"""

from __future__ import annotations

import os
import stat
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

from reef.execution.sandbox.bwrap import BwrapExecutor
from reef.execution.sandbox.process import LocalExecutor, ProgramExecutor, SandboxUnavailableError
from reef.harness.adapters import BUILTIN_ADAPTERS, get_adapter
from reef.harness.runs import vendor_install
from reef.harness.runs.vendor_install import (
    DEFAULT_PREFIX_ROOT,
    PIN_FILE,
    PREFIX_ENV,
    AdapterProgram,
    VendorInstallError,
    install_prefix,
    pin_label,
    resolve_binary,
    version_probe_env,
)
from reef.harness.tree.tree import TreePatch
from reef.protocol.training.job_data import JobData
from reef.train.harness_backend.backend import HarnessBackend
from reef.train.harness_backend.state import HarnessState
from reef.train.types.results import TrainingCommit
from tests.support.harness_jobs import (
    PI_FAKE,
    build_harness_backend,
    changed_rules,
    harness_jobs,
    make_pi_binary,
    rebuilt_live,
)
from tests.support.harness_service import backend_step

PI_PIN = "@earendil-works/pi-coding-agent@0.84.2"


def _write_executable(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return path


def _npm_shim(tmp_path: Path, log: Path, *, installs: str | None = None) -> Path:
    """An ``npm`` on PATH that logs its argv and optionally lands a fake binary."""
    body = f'#!/bin/sh\nprintf \'%s\\n\' "$@" >> "{log}"\n'
    if installs is not None:
        body += f'mkdir -p "$(dirname "{installs}")"\n'
        body += f'printf \'%s\\n\' "#!/bin/sh" "echo 0.84.2" > "{installs}"\nchmod +x "{installs}"\n'
    shim = tmp_path / "shim"
    _write_executable(shim / "npm", body)
    return shim


@pytest.fixture
def on_path(monkeypatch):
    """Put a shim directory first on PATH for the duration of one test."""

    def apply(shim: Path) -> None:
        monkeypatch.setenv("PATH", f"{shim}{os.pathsep}{os.environ['PATH']}")

    return apply


@pytest.mark.property
def test_each_probe_creates_exactly_its_declared_state_under_its_own_root(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    for name in BUILTIN_ADAPTERS:
        descriptor = get_adapter(name)
        root = tmp_path / name
        root.mkdir()
        env = version_probe_env(descriptor, root)
        assert version_probe_env(descriptor, root) == env
        expected = {
            root / parent
            for directory in descriptor.writable_paths
            for parent in (Path(directory), *Path(directory).parents)
            if parent != Path(".")
        }
        assert set(root.rglob("*")) == expected
        assert all(path.is_dir() for path in expected)
        assert all("{root}" not in value for value in env.values())
        if name == "opencode":
            assert env["XDG_DATA_HOME"] == str(root / "xdg-data") and (root / "xdg-cache" / "npm").is_dir()
            assert env["OPENCODE_CONFIG_CONTENT"] == f'{{"plugin": ["{root}/plugin"]}}'
            assert {p.name for p in root.iterdir()} == {"opencode", "xdg-cache", "xdg-config", "xdg-data", "xdg-state"}
    assert {path.name for path in tmp_path.iterdir()} == set(BUILTIN_ADAPTERS)


@pytest.mark.property
def test_an_adapter_without_an_install_section_resolves_to_its_bare_binary_name() -> None:
    """Reef's native loop declares no vendor channel: PATH answers, as before."""
    assert get_adapter("native").install is None
    for name in BUILTIN_ADAPTERS:
        descriptor = get_adapter(name)
        if descriptor.install is None:
            assert resolve_binary(descriptor) == descriptor.binary


@pytest.mark.property
def test_vendor_prefixes_are_distinct_for_every_bundled_adapter_under_either_root(monkeypatch, tmp_path) -> None:
    for override in (None, tmp_path / "custom root"):
        if override is None:
            root = Path(DEFAULT_PREFIX_ROOT).expanduser()
            monkeypatch.delenv(PREFIX_ENV, raising=False)
        else:
            root = override
            monkeypatch.setenv(PREFIX_ENV, str(root))
        prefixes = {name: install_prefix(get_adapter(name)) for name in BUILTIN_ADAPTERS}
        assert prefixes == {name: root / name for name in BUILTIN_ADAPTERS}


@pytest.mark.property
def test_only_the_exact_pi_version_is_reused_across_probes(tmp_path, on_path) -> None:
    prefix = tmp_path / "prefix"
    binary = prefix / "node_modules/.bin/pi"
    log = tmp_path / "npm.log"
    on_path(_npm_shim(tmp_path, log, installs=binary))
    version = PI_PIN.rsplit("@", 1)[1]
    expected = []
    for installed in (
        None,
        "0.1.0",
        *(f"{left}{version}{right}" for left in ("", "pi ", "1", "v") for right in ("", " release", "999", "-beta")),
    ):
        if installed is not None:
            _write_executable(binary, f"#!/bin/sh\necho {installed}\n")
        if installed is None or version not in installed.split():
            expected.extend(["install", "--prefix", str(prefix), PI_PIN])
        for _ in range(2):
            assert resolve_binary(get_adapter("pi"), prefix=prefix) == str(binary)
            assert log.read_text(encoding="utf-8").splitlines() == expected


@pytest.mark.property
@settings(max_examples=8, deadline=None)
@given(st.integers(1, 3), st.from_regex(r"v2020\.[0-9]{1,3}\.[0-9]{1,3}", fullmatch=True))
@example(3, "v2020.1.1")
def test_each_interrupted_git_install_clears_its_stale_pin_and_only_a_complete_retry_is_reused(
    fail_at: int, previous: str
) -> None:
    with tempfile.TemporaryDirectory() as folder, pytest.MonkeyPatch.context() as monkeypatch:
        tmp_path = Path(folder)
        descriptor = get_adapter("hermes")
        assert descriptor.install is not None
        prefix = tmp_path / "prefix"
        binary = _write_executable(prefix / descriptor.install.binary_path, "#!/bin/sh\necho 'Hermes Agent v0.21.0'\n")
        prefix.joinpath(PIN_FILE).write_text(
            f"https://github.com/NousResearch/hermes-agent@{previous}\n", encoding="utf-8"
        )
        steps: list[list[str]] = []

        def record(command):
            steps.append(list(command))
            _write_executable(binary, "#!/bin/sh\necho 'Hermes Agent v0.21.0'\n")
            if len(steps) == fail_at:
                raise VendorInstallError("interrupted")

        monkeypatch.setattr("reef.harness.runs.vendor_install.run_install_command", record)

        with pytest.raises(VendorInstallError, match="interrupted"):
            resolve_binary(descriptor, prefix=prefix)
        assert not (prefix / PIN_FILE).exists()
        interrupted = steps.copy()
        fail_at = 0
        steps.clear()
        assert resolve_binary(descriptor, prefix=prefix) == str(binary)
        assert [step[0:2] for step in steps] == [
            ["git", "clone"],
            [sys.executable, "-m"],
            [str(prefix / "venv/bin/python"), "-m"],
        ]
        assert prefix.joinpath(PIN_FILE).read_text(encoding="utf-8").strip() == (
            f"{descriptor.install.repository}@{descriptor.install.ref}[mcp]"
        )
        assert steps[-1][-2:] == ["-e", f"{prefix / 'src'}[mcp]"]
        assert resolve_binary(descriptor, prefix=prefix) == str(binary)
        assert len(steps) == 3
        assert interrupted == steps[: len(interrupted)]


@settings(max_examples=10, deadline=None)
@given(adapter=st.sampled_from(["pi", "hermes", "python"]), callers=st.integers(2, 4))
@example(adapter="pi", callers=2)
@example(adapter="hermes", callers=2)
def test_callers_that_resolve_one_agent_at_once_install_it_once(adapter: str, callers: int) -> None:
    with tempfile.TemporaryDirectory() as folder, pytest.MonkeyPatch.context() as monkeypatch:
        descriptor = get_adapter(adapter)
        assert descriptor.install is not None
        prefix = Path(folder) / "prefix"
        binary = prefix / descriptor.install.binary_path
        installing = threading.Lock()
        installs = []

        def install(install_spec, root):
            assert installing.acquire(blocking=False), "two installs write one prefix"
            try:
                installs.append(root)
                time.sleep(0.02)
                _write_executable(binary, f"#!/bin/sh\necho 'agent {install_spec.version} (build)'\n")
                (root / PIN_FILE).write_text(pin_label(install_spec), encoding="utf-8")
            finally:
                installing.release()

        monkeypatch.setattr("reef.harness.runs.vendor_install.install_pinned", install)
        started = threading.Barrier(callers)

        def resolve(_: int) -> str:
            started.wait(10)
            return resolve_binary(descriptor, prefix=prefix)

        with ThreadPoolExecutor(callers) as pool:
            assert list(pool.map(resolve, range(callers))) == [str(binary)] * callers
        assert installs == [prefix]


def test_the_uv_kind_installs_the_pinned_uv_from_pypi_into_a_venv_of_its_own(tmp_path, monkeypatch) -> None:
    descriptor = get_adapter("python")
    prefix = tmp_path / "prefix"
    steps: list[list[str]] = []

    def record(command):
        steps.append(list(command))
        if "pip" in command:
            _write_executable(
                prefix / descriptor.install.binary_path, "#!/bin/sh\necho 'uv 0.13.4 (1a2b3c 2026-10-20)'\n"
            )

    monkeypatch.setattr("reef.harness.runs.vendor_install.run_install_command", record)

    assert resolve_binary(descriptor, prefix=prefix) == str(prefix / "venv/bin/uv")
    assert steps == [
        [sys.executable, "-m", "venv", str(prefix / "venv")],
        [str(prefix / "venv/bin/python"), "-m", "pip", "install", "--quiet", "uv==0.13.4"],
    ]


# -- the backend's use of it ----------------------------------------------


def _counting_resolver(monkeypatch, result):
    """Stand in for ``resolve_binary`` where the adapter program calls it, counting calls.

    ``result`` is the path a resolution yields, or an exception it raises.
    """
    calls: list[str] = []

    def resolve(descriptor, **kwargs):
        del kwargs
        calls.append(descriptor.name)
        if isinstance(result, Exception):
            raise result
        return result

    monkeypatch.setattr("reef.harness.runs.vendor_install.resolve_binary", resolve)
    return calls


def _backend(
    tmp_path: Path,
    binary: str | None,
    *,
    executor: ProgramExecutor | None = None,
) -> HarnessBackend:
    """The pi backend that the harness training component builds with ``binary``; ``None`` resolves the vendor's binary as the build runs."""
    fields = {} if executor is None else {"executor": executor}

    def method(workspace, services):
        return TreePatch(changed_rules("marker rules\n"))

    jobs, live = harness_jobs(tmp_path, method, binary=binary)
    return build_harness_backend(jobs, rebuilt_live(live, jobs.settings, **fields), "demo")


def _step(backend: HarnessBackend) -> TrainingCommit:
    return backend_step(backend, JobData("demo:1"), HarnessState().to_json())


def test_e2b_backend_never_installs_the_agent_on_the_host(monkeypatch, tmp_path) -> None:
    from reef.execution.sandbox.e2b.executor import E2BExecutor

    calls = _counting_resolver(monkeypatch, VendorInstallError("must not install locally"))
    monkeypatch.setattr(E2BExecutor, "preflight", lambda self: None)
    backend = _backend(tmp_path, None, executor=E2BExecutor(api_key="test-key"))
    try:
        assert calls == []
    finally:
        backend.close()


@pytest.mark.integration
@pytest.mark.parametrize(
    ("script", "message"),
    [
        pytest.param(None, "npm.*not on PATH", id="missing-npm"),
        pytest.param(
            "echo 'installing' >&2\necho 'ERR! 404 not found' >&2\nexit 1",
            "npm exited 1: ERR! 404 not found",
            id="failed-install",
        ),
        pytest.param("exit 0", r"harness\.binary", id="missing-binary"),
    ],
)
def test_backend_construction_surfaces_vendor_failures_once(monkeypatch, tmp_path, script, message) -> None:
    monkeypatch.setenv(PREFIX_ENV, str(tmp_path / "install"))
    shim = tmp_path / "shim"
    monkeypatch.setenv("PATH", str(shim))
    log = tmp_path / "attempts"
    if script is not None:
        _write_executable(shim / "npm", f'#!/bin/sh\necho "$@" >> "{log}"\n{script}\n')
    with pytest.raises(VendorInstallError, match=message):
        _backend(tmp_path, None)
    if script is not None:
        assert log.read_text().splitlines() == [f"install --prefix {tmp_path / 'install/pi'} {PI_PIN}"]

    # Repair the same prefix and start twice. Only the first construction after repair installs.
    prefix = tmp_path / "install/pi"
    recovered = tmp_path / "recovered"
    _npm_shim(tmp_path, recovered, installs=prefix / "node_modules/.bin/pi")
    monkeypatch.setenv("PATH", f"{shim}{os.pathsep}{os.defpath}")
    _backend(tmp_path, None).close()
    _backend(tmp_path, None).close()
    assert recovered.read_text().splitlines() == ["install", "--prefix", str(prefix), PI_PIN]


@pytest.mark.integration
def test_pinned_binary_is_probed_offline_with_disposable_state(monkeypatch, tmp_path, on_path) -> None:
    monkeypatch.setenv("PI_SKIP_VERSION_CHECK", "0")
    monkeypatch.setenv("PI_OFFLINE", "0")
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    prior = tmp_path / "live-agent"
    prior.mkdir()
    monkeypatch.setenv("PI_CODING_AGENT_DIR", str(prior))
    probes = tmp_path / "probes"
    scratch = tmp_path / "tmp"
    scratch.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(scratch))
    prefix = tmp_path / "prefix"
    binary = _write_executable(
        prefix / "node_modules/.bin/pi",
        '#!/bin/sh\n[ "$PI_SKIP_VERSION_CHECK" = 1 ] && [ "$PI_OFFLINE" = 1 ] || exit 1\n'
        'state="${PI_CODING_AGENT_DIR:-$HOME/.pi/agent}"\n'
        f'echo "$state" >> "{probes}"\n'
        'mkdir -p "$state" && touch "$state/probed" && echo 0.84.2\n',
    )
    log = tmp_path / "npm.log"
    on_path(_npm_shim(tmp_path, log))
    assert resolve_binary(get_adapter("pi"), prefix=prefix) == str(binary)
    assert resolve_binary(get_adapter("pi"), prefix=prefix) == str(binary)
    first, second = map(Path, probes.read_text().splitlines())
    assert first != second and all(p.is_relative_to(scratch) and not p.exists() for p in (first, second))
    assert not list(prior.iterdir()) and os.environ["PI_CODING_AGENT_DIR"] == str(prior)
    assert not log.exists() and not (tmp_path / "home" / ".pi").exists()
    assert list(scratch.iterdir()) == []


@pytest.mark.integration
@pytest.mark.parametrize("custom_prefix", [False, True])
def test_only_the_implicit_binary_resolves_once_and_mounts_its_vendor_tree_readonly(
    monkeypatch, tmp_path, custom_prefix
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.delenv(PREFIX_ENV, raising=False)
    if custom_prefix:
        monkeypatch.setenv(PREFIX_ENV, str(tmp_path / "custom-install"))
    prefix = install_prefix(get_adapter("pi"))
    # Match an npm install's symlink: mounting only .bin cannot resolve it.
    source = _write_executable(
        prefix / "node_modules/package/cli.py",
        PI_FAKE.replace(
            "prompt = ",
            'if "--version" in sys.argv:\n    print("0.84.2")\n    sys.exit(0)\nprompt = ',
            1,
        ),
    )
    binary = prefix / "node_modules/.bin/pi"
    binary.parent.mkdir(parents=True)
    binary.symlink_to("../package/cli.py")
    seen = []

    def launch(executor, argv, **kwargs):
        seen.append(executor.bwrap_argv(argv, **{k: v for k, v in kwargs.items() if k not in ("timeout", "env")}))
        return LocalExecutor().launch(argv, **kwargs)

    monkeypatch.setattr(BwrapExecutor, "launch", launch)
    monkeypatch.setattr(BwrapExecutor, "preflight", lambda self: None)
    original = BwrapExecutor(egress_hosts=("localhost",))
    calls = []

    def counted(descriptor, **kwargs):
        calls.append(descriptor.name)
        return resolve_binary(descriptor, **kwargs)

    monkeypatch.setattr(vendor_install, "resolve_binary", counted)
    backend = _backend(tmp_path, None, executor=original)
    assert calls == ["pi"]
    try:
        _step(backend)
    finally:
        backend.close()
    assert calls == ["pi"]
    assert len(seen) == 2
    assert binary.resolve() == source.resolve()
    assert str(prefix) not in original.base_paths
    for argv in seen:
        mounts = [(argv[i], argv[i + 1], argv[i + 2]) for i in range(len(argv)) if argv[i] in ("--bind", "--ro-bind")]
        assert ("--ro-bind", str(prefix), str(prefix)) in mounts
        assert not any(kind == "--bind" and path == str(prefix) for kind, path, _ in mounts)
        assert not any(path == str(prefix.parent) or path == str(Path.home()) for _, path, _ in mounts)
        # The shell before the binary opens the task as its standard input.
        assert argv[argv.index("--") + 6] == str(binary)
        assert "--unshare-net" not in argv

    seen.clear()
    explicit_calls = _counting_resolver(monkeypatch, "/should/not/be/used")
    monkeypatch.setattr(BwrapExecutor, "preflight", lambda self: None)
    sandbox = BwrapExecutor()
    explicit = str(make_pi_binary(tmp_path))
    explicit_backend = _backend(tmp_path, explicit, executor=sandbox)
    try:
        _step(explicit_backend)
    finally:
        explicit_backend.close()
    assert len(seen) == 2
    for argv in seen:
        assert str(prefix) not in argv
        assert argv[argv.index("--") + 6] == explicit
    # The harness component binds the program as the executor does here: an explicit binary keeps the executor's own mounts.
    assert sandbox.for_program(AdapterProgram(get_adapter("pi")), binary=explicit) == (sandbox, explicit)
    assert explicit_calls == []


@pytest.mark.integration
def test_vendor_binary_runs_in_a_real_sandbox_with_a_readonly_install(monkeypatch, tmp_path) -> None:
    sandbox = BwrapExecutor()
    try:
        sandbox.preflight()
    except SandboxUnavailableError as error:
        pytest.skip(str(error))
    monkeypatch.setenv(PREFIX_ENV, str(tmp_path / "install"))
    prefix = install_prefix(get_adapter("pi"))
    _write_executable(
        prefix / "node_modules/package/cli.sh",
        "#!/bin/sh\n"
        'if [ "$1" = --version ]; then echo 0.84.2; exit 0; fi\n'
        'if touch "$1/vendor-write" 2>/dev/null; then exit 1; fi\n'
        "touch workspace-write && echo readonly-install\n",
    )
    binary = prefix / "node_modules/.bin/pi"
    binary.parent.mkdir(parents=True)
    binary.symlink_to("../package/cli.sh")
    _backend(tmp_path, None, executor=sandbox)
    executor, binary = sandbox.for_program(AdapterProgram(get_adapter("pi")))
    root = tmp_path / "rollout"
    workspace = root / "workspace"
    workspace.mkdir(parents=True)
    outcome = executor.launch(
        [binary, str(prefix)],
        root=root,
        workspace=workspace,
        env={},
        timeout=10,
    )
    assert outcome.exit_code == 0, outcome.stderr
    assert outcome.stdout.strip() == "readonly-install"
    assert (workspace / "workspace-write").exists()
    assert not (prefix / "vendor-write").exists()
