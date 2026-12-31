"""Installation choices preserve the dependencies that each consumer needs."""

import shlex
import tomllib
from pathlib import Path

import yaml
from hypothesis import example, given
from hypothesis import strategies as st
from packaging.requirements import Requirement
from packaging.utils import canonicalize_name

ROOT = Path(__file__).resolve().parents[2]
PROJECT = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
PACKAGES = tomllib.loads((ROOT / "uv.lock").read_text())["package"]
LOCKED = {package["name"]: package["version"] for package in PACKAGES if "version" in package}
WORKFLOW = yaml.safe_load((ROOT / ".github/workflows/ci.yml").read_text())


def requirements(entries):
    return {r.name: r for r in map(Requirement, entries)}


# Fixes: 82b3dd2ef, c019bc08a
@given(st.sets(st.sampled_from(["modal", "e2b"]), min_size=1), st.integers(0, 100), st.integers(0, 5))
def test_each_cloud_extra_keeps_the_core_harbor_pin_and_installs_its_own_backend(extras, minor, patch):
    core = requirements(PROJECT["dependencies"])["harbor"]
    for extra in extras:
        backend = requirements(PROJECT["optional-dependencies"][extra])
        harbor = backend["harbor"]
        assert harbor.extras == {extra} and extra in backend
        assert str(harbor.specifier) == str(core.specifier) == "==" + LOCKED["harbor"]
        candidate = f"0.{minor}.{patch}"
        assert harbor.specifier.contains(candidate) == (candidate == LOCKED["harbor"])
    for name in ("test-suites", "package"):
        installs = [
            shlex.split(step["run"])
            for step in WORKFLOW["jobs"][name]["steps"]
            if step.get("run", "").startswith("uv pip install ") and "pytest-xdist" in step["run"]
        ]
        (install,) = installs
        assert install[install.index("-r") + 1] == "pyproject.toml"
        assert install[install.index("--extra") + 1] == "e2b"


# Fixes: 5ccf4b796
@given(st.sampled_from(PROJECT["dependencies"]), st.sampled_from(["tttd", "reef"]))
def test_every_final_image_installs_reef_with_core_dependencies(dependency, stage):
    image = (ROOT / "docker/Dockerfile.reef").read_text().replace("\\\n", " ")
    assert f"FROM reef-common AS {stage}" in image
    common = image.split(" AS reef-common", 1)[1].split("\nFROM ", 1)[0]
    commands = [
        shlex.split(command)
        for command in common.replace("&&", "\n").splitlines()
        if "pip install" in command and not command.lstrip().startswith("#")
    ]
    editable = next(command for command in commands if "-e" in command)
    assert editable[editable.index("-e") + 1] == "." and "--no-deps" not in editable
    requirement = Requirement(dependency)
    assert requirement.specifier.contains(LOCKED[canonicalize_name(requirement.name)])


# Fixes: 4154968c3
@given(st.sampled_from(WORKFLOW["jobs"]["test-suites"]["strategy"]["matrix"]["suite"]))
def test_only_the_sandbox_matrix_runs_on_the_runner_with_nested_jails(suite):
    runner = WORKFLOW["jobs"]["test-suites"]["runs-on"]
    tokens = shlex.split(runner.removeprefix("${{").removesuffix("}}"))
    assert tokens[:2] == ["matrix.suite", "=="] and tokens[3::2] == ["&&", "||"]
    selected = tokens[4] if suite == tokens[2] else tokens[6]
    assert (selected == "ubuntu-24.04") == (suite == "sandbox")


EXAMPLES = [
    path
    for path in sorted(ROOT.glob("recipes/**/examples/*/pyproject.toml"))
    if any("reef_eval" in file.read_text() for file in path.parent.glob("**/*.py"))
]


# Fixes: 4f2906679
@given(st.sampled_from(EXAMPLES))
def test_examples_importing_reef_eval_declare_it_and_resolve_harbor_at_the_right_boundary(path):
    requirements_by_name = requirements(tomllib.loads(path.read_text())["project"]["dependencies"])
    launcher = path.parent / "run.sh"
    separate = launcher.is_file() and "reef-eval[harbor]" in launcher.read_text()
    assert requirements_by_name["reef-eval"].extras == ({"harbor"} if separate else set())
    if not separate:
        assert requirements_by_name["harbor"].specifier.contains(LOCKED["harbor"])


# Fixes: 9d89c79aa
@given(st.integers(0, 25), st.integers(0, 9))
@example(21, 0)
@example(21, 1)
@example(21, 2)
def test_tokenizer_minimum_is_enforced_by_both_project_and_locked_requirements(minor, patch):
    from packaging.specifiers import SpecifierSet

    declared = requirements(PROJECT["dependencies"])["tokenizers"]
    [reef] = [p for p in PACKAGES if p["name"] == "reef-infra"]
    [locked] = [r for r in reef["metadata"]["requires-dist"] if r["name"] == "tokenizers"]
    assert declared.marker is None and "marker" not in locked
    for spec in (declared.specifier, SpecifierSet(locked["specifier"])):
        assert spec.contains(f"0.{minor}.{patch}") == ((minor, patch) >= (21, 2))
        assert spec.contains(LOCKED["tokenizers"])
