"""The shipped example directories, and the loading of an example's harness."""

from __future__ import annotations

import importlib
import importlib.util
import sys
from pathlib import Path
from types import ModuleType


ROOT = Path(__file__).resolve().parents[2]


# An example lives beside its method under recipes/<method>/examples/; the
# record-only ``basic`` example has no method package.
EXAMPLE_DIRS = {
    "basic": ROOT / "recipes" / "basic" / "examples" / "arithmetic",
    "sao": ROOT / "recipes" / "sao" / "examples" / "imo_answerbench",
    "tttd": ROOT / "recipes" / "tttd" / "examples" / "tttd",
    "guidance_ttt": ROOT / "recipes" / "tttd" / "examples" / "guidance_ttt",
    "ceobench": ROOT / "recipes" / "sao" / "examples" / "ceobench",
}


def install_harbor_protocol(monkeypatch) -> None:
    """Supply only the Harbor types used for annotations and inheritance."""

    class BaseAgent:
        pass

    modules = {
        "harbor": ModuleType("harbor"),
        "harbor.agents": ModuleType("harbor.agents"),
        "harbor.agents.base": ModuleType("harbor.agents.base"),
        "harbor.environments": ModuleType("harbor.environments"),
        "harbor.environments.base": ModuleType("harbor.environments.base"),
        "harbor.models": ModuleType("harbor.models"),
        "harbor.models.agent": ModuleType("harbor.models.agent"),
        "harbor.models.agent.context": ModuleType("harbor.models.agent.context"),
    }
    modules["harbor.agents.base"].BaseAgent = BaseAgent
    modules["harbor.environments.base"].BaseEnvironment = object
    modules["harbor.models.agent.context"].AgentContext = object
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)


def load_harness(monkeypatch, example: str):
    install_harbor_protocol(monkeypatch)
    package_name = f"_reef_{example}_example_harness"
    package_dir = EXAMPLE_DIRS[example] / "harness"
    spec = importlib.util.spec_from_file_location(
        package_name,
        package_dir / "__init__.py",
        submodule_search_locations=[str(package_dir)],
    )
    assert spec is not None and spec.loader is not None
    package = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, package_name, package)
    spec.loader.exec_module(package)
    return importlib.import_module(f"{package_name}.agent"), importlib.import_module(f"{package_name}.report")
