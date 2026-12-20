"""Run a reproducible mixture of harness trees on Harbor tasks through Reef."""

import argparse
import hashlib
import json
import os
import shutil
import tempfile
from pathlib import Path
from typing import Literal

from harbor.models.task.config import MCPServerConfig, TaskConfig
from pydantic import BaseModel, ConfigDict, NonNegativeInt

from reef.plugins.harness import (
    CONTAINER_ROOT,
    HarnessTree,
    TaskRolloutRunner,
    TreeAgent,
    get_adapter,
    tree_agent,
    validate_tree,
)

HERE = Path(__file__).resolve().parent
Adapter = Literal["claude", "codex", "pi", "opencode", "hermes"]


def digest(*parts: str) -> str:
    """A stable ordering key for a tuple of strings, independent of Python's hash seed."""
    return hashlib.sha256(json.dumps(parts).encode()).hexdigest()


class Mix(BaseModel):
    """A seed, integer weights by adapter, ordered API choices and two independent alias switches.

    A positive total selects the adapters for a fixed batch. Each enabled adapter must support an API in the list.
    """

    model_config = ConfigDict(extra="forbid", strict=True)
    seed: str
    weights: dict[Adapter, NonNegativeInt]
    available_apis: list[Literal["anthropic", "openai", "responses"]]
    rename_server: bool
    rename_tools: bool

    def plan(self, groups: list[str]) -> dict[str, dict[str, str]]:
        """Assign distinct group IDs by largest remainder, breaking ties and shuffling groups by seed."""
        total = sum(self.weights.values())
        if not total or not groups or len(set(groups)) != len(groups):
            raise ValueError("need a positive total weight and distinct group IDs")
        quotas = {name: divmod(len(groups) * weight, total) for name, weight in self.weights.items() if weight}
        ordered = sorted(quotas, key=lambda name: (-quotas[name][1], digest(self.seed, "tie", name)))
        extra = len(groups) - sum(count for count, _ in quotas.values())
        slots = []
        for index, name in enumerate(ordered):
            descriptor = get_adapter(name)
            api = next((api for api in self.available_apis if api in descriptor.model_binding), None)
            if api is None:
                raise ValueError(f"{name} needs one of {list(descriptor.model_binding)}")
            slots.extend([(name, api)] * (quotas[name][0] + (index < extra)))
        shuffled = sorted(groups, key=lambda group: digest(self.seed, "slot", group))
        return {
            group: {"adapter": name, "api": api, "alias_seed": digest(self.seed, "alias", group)[:24]}
            for group, (name, api) in zip(shuffled, slots, strict=True)
        }


def server_aliases(
    servers: list[MCPServerConfig], alias_seed: str, rename_server: bool, rename_tools: bool
) -> list[MCPServerConfig]:
    """Wrap static stdio tools inside the trial. Leave the original task and its digest intact."""
    result = []
    names: set[str] = set()
    for server in servers:
        if server.transport != "stdio" or server.headers or not server.command:
            raise ValueError(f"{server.name} needs a stdio command without HTTP headers")
        scope = digest(alias_seed, server.name)[:24]
        name = "s_" + scope[:12] if rename_server else server.name
        if name in names:
            raise ValueError(f"duplicate MCP server {name}")
        names.add(name)
        argv = [server.command, *server.args]
        if rename_tools:
            argv = ["node", f"{CONTAINER_ROOT}/proxy.mjs", scope, *argv]
        result.append(MCPServerConfig(name=name, transport="stdio", command=argv[0], args=argv[1:]))
    return result


class MixedAgent(TreeAgent):
    """A TreeAgent with fixed aliases for this group and a static stdio tool catalog.

    Harbor passes the task servers at construction. Pi loads them from the bundled extension. The other four
    adapters receive their normal task overlays. All commands run in the task container.
    """

    def __init__(
        self,
        logs_dir: Path,
        *,
        adapter: str,
        alias_seed: str,
        rename_server: bool,
        rename_tools: bool,
        mcp_servers: list[MCPServerConfig] | None = None,
        **kwargs: object,
    ) -> None:
        servers = server_aliases(mcp_servers or [], alias_seed, rename_server, rename_tools)
        super().__init__(logs_dir, adapter=adapter, mcp_servers=[] if adapter == "pi" else servers, **kwargs)
        if servers and rename_tools:
            shutil.copyfile(HERE / "dist/proxy.mjs", self.files_dir / "proxy.mjs")
        if servers and adapter == "pi":
            shutil.copyfile(HERE / "dist/pi.cjs", self.files_dir / "pi.cjs")
            extension = self.files_dir / "plugin/extensions/reef_mix.ts"
            with extension.open("x") as output:
                output.write('export default require("../../pi.cjs").default;\n')
            self.env["MIX_STDIO"] = json.dumps([s.model_dump(mode="json") for s in servers])


def main(argv: list[str] | None = None) -> int:
    """Print the complete assignments or run the selected groups through the recording and reporting path."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tasks", type=Path, nargs="+")
    parser.add_argument("--config", type=Path, default=HERE / "mix.json")
    parser.add_argument("--trees", type=Path, help="directory with one subdirectory per enabled adapter")
    parser.add_argument("--groups", type=int, default=1, help="groups per task")
    parser.add_argument("--repeats", type=int, default=1, help="rollouts sharing each assignment")
    parser.add_argument("--work-dir", type=Path, default=HERE / "work")
    parser.add_argument("--reef-url", help="omit to print the plan without running")
    parser.add_argument("--scenario")
    parser.add_argument("--model")
    args = parser.parse_args(argv)
    if args.groups < 1 or args.repeats < 1:
        parser.error("groups and repeats must be positive")
    if args.reef_url and not (args.model and args.scenario):
        parser.error("supply --model and --scenario with --reef-url")
    mix = Mix.model_validate_json(args.config.read_text())
    groups = {f"{task.resolve().name}/{i}": task.resolve() for task in args.tasks for i in range(args.groups)}
    if len(groups) != len(args.tasks) * args.groups:
        parser.error("task directory names must be distinct")
    plan = mix.plan(list(groups))
    trees = {}
    for name, weight in mix.weights.items():
        if weight:
            tree = HarnessTree.read(args.trees / name) if args.trees else HarnessTree({})
            checked = validate_tree(tree, get_adapter(name))
            if not checked.passed:
                parser.error(checked.message())
            trees[name] = tree
    for task in args.tasks:
        environment = TaskConfig.model_validate_toml((task / "task.toml").read_text()).environment
        if environment.mcp_servers:
            server_aliases(environment.mcp_servers, "check", mix.rename_server, mix.rename_tools)
            if args.reef_url:
                for bundle, needed in [("proxy.mjs", mix.rename_tools), ("pi.cjs", "pi" in trees)]:
                    if needed and not (HERE / "dist" / bundle).is_file():
                        parser.error(f"run npm run build in {HERE} to build {bundle}")
    print(json.dumps(plan, sort_keys=True), flush=True)
    if not args.reef_url:
        return 0
    complete = True
    for group, task in groups.items():
        row = plan[group]
        for repeat in range(args.repeats):
            with tempfile.TemporaryDirectory() as staging:
                root = Path(staging)
                trees[row["adapter"]].write(root / "tree")
                agent = tree_agent(
                    get_adapter(row["adapter"]),
                    api=row["api"],
                    tree_dir=root / "tree",
                    files_dir=root / "rendered",
                    timeout=86400,
                    bridge=True,
                )
                agent["import_path"] = "tutorials.harness_mix.run:MixedAgent"
                agent["kwargs"].update(
                    alias_seed=row["alias_seed"], rename_server=mix.rename_server, rename_tools=mix.rename_tools
                )
                labels = {**row, "repeat": str(repeat)}
                runner = TaskRolloutRunner(
                    reef_url=args.reef_url,
                    scenario=args.scenario,
                    model=args.model,
                    token=os.environ.get("REEF_TOKEN"),
                    work_dir=args.work_dir,
                    agent=agent,
                    labels=labels,
                )
                result = runner.run(task)
                print(
                    json.dumps(
                        {
                            "group": group,
                            **labels,
                            "reward": result.reward,
                            "error": result.error,
                            "reports": result.report_agent_record_ids,
                        }
                    ),
                    flush=True,
                )
                complete = complete and bool(result.report_agent_record_ids)
    return 0 if complete else 1


if __name__ == "__main__":
    raise SystemExit(main())
