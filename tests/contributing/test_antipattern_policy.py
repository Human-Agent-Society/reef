import ast
import importlib.util
import sys
from pathlib import Path
from types import ModuleType


def _load_policy() -> ModuleType:
    script = Path(__file__).parents[2] / ".github" / "scripts" / "check_antipatterns.py"
    spec = importlib.util.spec_from_file_location("check_antipatterns", script)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_antipattern_policy_flags_unsafe_extractall_and_async_time_sleep() -> None:
    policy = _load_policy()
    findings = policy.inspect_source(
        """
import time

tar.extractall(path)
tar.extractall(path, filter="fully_trusted")
tar.extractall(path, filter=None)
tar.extractall(path, filter="data")
tar.extractall(path, **opts)
tar.extractall(path, **{"filter": "fully_trusted"})
tar.extractall(path, **{"filter": "data"})
tar.extractall(path, **{})
tar.extractall(path, **{"other": 1})
tar.extractall(path, **{"filter": "data", **{"filter": None}})
tar.extractall(path, **{"filter": None, **{"filter": "data"}})
tar.extractall(path, **{"filter": None}, **opts)

async def handle():
    time.sleep(1)
    def helper(x=time.sleep(1)):
        time.sleep(1)
    async def inner():
        time.sleep(1)
""",
        "reef/example.py",
    )
    assert [finding.line for finding in findings] == [4, 5, 6, 9, 11, 12, 13, 15, 18, 19, 22]


def test_antipattern_policy_passes_on_reef_source() -> None:
    policy = _load_policy()
    assert policy.main() == 0


def test_remote_inference_main_enables_handler_cancellation() -> None:
    target = Path(__file__).parents[2] / "reef" / "inference" / "remote" / "__main__.py"
    tree = ast.parse(target.read_text(encoding="utf-8"), filename=str(target))
    calls = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "run_app"
    ]
    assert len(calls) == 2
    for call in calls:
        values = {kw.arg: kw.value for kw in call.keywords}
        flag = values.get("handler_cancellation")
        assert isinstance(flag, ast.Constant)
        assert flag.value is True
