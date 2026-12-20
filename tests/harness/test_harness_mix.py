"""The weighted Harbor rollout tutorial and the tree agent surfaces it uses."""

import json
import tomllib
from collections import Counter
from pathlib import Path

import pytest
import yaml
from harbor.models.task.config import MCPServerConfig
from tutorials.harness_mix import run

from reef.plugins.harness import CONTAINER_ROOT, get_adapter, tree_agent


def example() -> run.Mix:
    return run.Mix.model_validate_json((run.HERE / "mix.json").read_text())


def test_group_assignments_round_by_largest_remainder_and_replay_in_any_order() -> None:
    mix = example()
    groups = [f"task/{index}" for index in range(100)]
    plan = mix.plan(groups)
    assert Counter(row["adapter"] for row in plan.values()) == mix.weights
    assert len({row["alias_seed"] for row in plan.values()}) == 100
    assert mix.plan(groups[::-1]) == plan
    assert mix.model_copy(update={"seed": "new"}).plan(groups) != plan
    mix.weights = {"pi": 2, "claude": 1, "codex": 0}
    assert Counter(row["adapter"] for row in mix.plan(groups[:5]).values()) == {"pi": 3, "claude": 2}


def test_no_silent_reweighting_or_transport_changes() -> None:
    mix = example()
    mix.available_apis = ["anthropic", "openai"]
    with pytest.raises(ValueError, match="codex needs"):
        mix.plan(["group"])
    mix.weights = {"pi": 0}
    with pytest.raises(ValueError, match="positive"):
        mix.plan(["group"])
    remote = MCPServerConfig(name="search", transport="sse", url="http://search:8000/sse")
    with pytest.raises(ValueError, match="stdio"):
        run.server_aliases([remote], "seed", True, True)


def test_server_and_tool_aliases_are_independent_and_scoped() -> None:
    server = MCPServerConfig(name="files", transport="stdio", command="list", args=["a b"])
    assert run.server_aliases([server], "seed", False, False) == [server]
    (renamed,) = run.server_aliases([server], "seed", True, False)
    assert renamed.name != server.name and renamed.command == server.command
    (wrapped,) = run.server_aliases([server], "seed", False, True)
    assert wrapped.name == server.name and wrapped.args[-2:] == ["list", "a b"]
    assert [wrapped] == run.server_aliases([server], "seed", False, True)
    assert [wrapped] != run.server_aliases([server], "other", False, True)


@pytest.mark.parametrize("name", ["claude", "codex", "hermes", "opencode", "pi"])
def test_each_agent_receives_the_aliased_stdio_launch(
    name: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mix = example()
    row = next(row for row in mix.plan([str(i) for i in range(20)]).values() if row["adapter"] == name)
    monkeypatch.setattr(run, "HERE", tmp_path)
    tree, rendered = tmp_path / "tree", tmp_path / "rendered"
    tree.mkdir()
    (tmp_path / "dist").mkdir()
    for bundle in ("proxy.mjs", "pi.cjs"):
        (tmp_path / "dist" / bundle).write_text("bundle")
    descriptor = get_adapter(name)
    spec = tree_agent(descriptor, api=row["api"], tree_dir=tree, files_dir=rendered, timeout=60)
    server = MCPServerConfig(name="files", transport="stdio", command="list", args=["a b"])
    kwargs = {**spec["kwargs"], "model": "demo", "base_url": "http://127.0.0.1:8901", "api_key": "test"}
    agent = run.MixedAgent(
        tmp_path / "logs",
        **kwargs,
        alias_seed=row["alias_seed"],
        rename_server=True,
        rename_tools=True,
        mcp_servers=[server],
    )
    assert (rendered / "proxy.mjs").read_text() == "bundle"
    if name == "pi":
        (entry,) = json.loads(agent.env["MIX_STDIO"])
        assert (rendered / "plugin/extensions/reef_mix.ts").is_file()
        assert (rendered / "pi.cjs").read_text() == "bundle"
        alias = entry["name"]
    else:
        mcp = descriptor.task_mcp
        config = (rendered / descriptor.config_targets[mcp.target].path).read_text()
        load = {"hermes": yaml.safe_load, "codex": tomllib.loads}.get(name, json.loads)
        ((alias, entry),) = load(config)[mcp.key].items()
    assert alias.startswith("s_")
    argv = entry["command"] if name == "opencode" else [entry["command"], *entry["args"]]
    assert argv[:2] == ["node", f"{CONTAINER_ROOT}/proxy.mjs"]
    assert argv[3:] == ["list", "a b"]


def test_repeats_keep_the_same_assignment_in_reports(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import urllib.request

    from tests.support.stand_in_reef import StandInReef

    from reef.harness.harbor.rollouts import ReefEvalLab, RolloutRow

    async def run_trial(self, task_path, agent, *, key, tags, overrides):
        assert agent["import_path"] == "tutorials.harness_mix.run:MixedAgent"
        kwargs = agent["kwargs"]
        assert kwargs["alias_seed"] == tags["alias_seed"]
        assert kwargs["adapter"] == "codex" and kwargs["api"] == "responses"
        assert (Path(kwargs["tree_dir"]) / "config/primary.json").read_text() == "{}"
        request = urllib.request.Request(
            kwargs["base_url"] + "/v1/responses",
            data=json.dumps({"model": kwargs["model"], "input": "hello"}).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(request, timeout=10) as response:
            response.read()
        return RolloutRow({"reward": 1.0}, "", "")

    monkeypatch.setattr(ReefEvalLab, "run", run_trial)
    task = tmp_path / "task"
    task.mkdir()
    (task / "task.toml").write_text('version = "1.0"\n')
    trees = tmp_path / "trees"
    (trees / "codex/config").mkdir(parents=True)
    (trees / "codex/config/primary.json").write_text("{}")
    mix = example()
    mix.weights = {"codex": 1}
    config = tmp_path / "mix.json"
    config.write_text(mix.model_dump_json())
    server = StandInReef()
    try:
        assert (
            run.main(
                [
                    str(task),
                    "--config",
                    str(config),
                    "--work-dir",
                    str(tmp_path / "work"),
                    "--trees",
                    str(trees),
                    "--repeats",
                    "2",
                    "--model",
                    "demo",
                    "--scenario",
                    "run",
                    "--reef-url",
                    server.url,
                ]
            )
            == 0
        )
        first, second = [report["body"]["metadata"]["rollout"]["labels"] for report in server.reports]
        assert first == {**mix.plan(["task/0"])["task/0"], "repeat": "0"}
        assert second == {**first, "repeat": "1"}
    finally:
        server.close()
