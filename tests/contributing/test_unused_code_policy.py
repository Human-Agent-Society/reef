import ast
import importlib.util
import sys
from pathlib import Path
from types import ModuleType


def load_policy() -> ModuleType:
    script = Path(__file__).parents[2] / ".github" / "scripts" / "check_unused_code.py"
    spec = importlib.util.spec_from_file_location("check_unused_code", script)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def unused(sources: dict[str, str]) -> list[str]:
    """The qualified names that the policy refuses in ``sources``, a map from repository paths to Python code."""
    policy = load_policy()
    index = policy.Index()
    for path, source in sources.items():
        tree = ast.parse(source)
        policy.read_uses(tree, index, path.startswith(policy.PUBLIC_PREFIXES))
        if path.startswith("reef/"):
            policy.read_definitions(tree, path, index)
    return [definition.qualified_name for definition in policy.unused_definitions(index)]


def test_the_policy_refuses_code_that_only_its_definition_and_docstrings_name() -> None:
    source = '''
"""``only_tests`` and ``Store.only_tests_too`` appear in this docstring."""

def used() -> None: ...

def only_tests() -> None: ...

class Store:
    def read(self) -> None: ...

    def only_tests_too(self) -> None: ...

    def __init__(self) -> None: ...

__all__ = ["only_tests"]
'''
    caller = "from reef.store import Store, used\nused()\nStore().read()\n"
    assert unused({"reef/store.py": source, "reef/caller.py": caller}) == ["only_tests", "Store.only_tests_too"]


def test_public_names_framework_methods_registered_definitions_and_references_need_no_caller() -> None:
    source = """
from aiohttp import web
from reef.registry import register

class Handler(web.View):
    def do_get(self) -> None: ...

class Plugin:
    def hook(self) -> None: ...

@register
def registered() -> None: ...

def referenced() -> None: ...

ROUTES = [Handler]
"""
    public = "from reef.module import Plugin\n"
    reference = 'TARGET = "reef.module:referenced"\n'
    assert unused({"reef/module.py": source, "reef/plugins/kind.py": public, "recipes/run.py": reference}) == []
